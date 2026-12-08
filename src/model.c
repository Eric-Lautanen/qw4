/* Qwen4 forward pass: Gated DeltaNet + sparse attention + MoE, one token at a time. */
#define QW4_MATH_IMPL 1
#include "qw4.h"
#include "gpu_accel.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

/* root mean square normalisation via the selected kernel */
static void norm_to(float *out, const float *in, const float *w, int n, float eps)
{
    g_kern.rmsnorm(out, in, w, n, eps);
}

static float silu(float x) { return x / (1.0f + qw4_expf(-x)); }
static float sigmoid(float x) { return 1.0f / (1.0f + qw4_expf(-x)); }
static float softplus(float x)
{
    /* log(1+exp(x)) without overflow */
    return x > 20.0f ? x : (x < -20.0f ? qw4_expf(x) : logf(1.0f + qw4_expf(x)));
}

typedef struct {
    float *S;          /* [n_v_heads][d_v][d_k] */
    float *conv;       /* [conv_len][channels], newest first */
} gdn_cache;

typedef struct {
    float *k, *v;      /* [n_ctx][kv_heads*head_dim] */
    float *idxk;       /* [n_ctx][idx_head_dim] */
    float *idxpool;    /* [nblk][idx_head_dim] cached pooled+normed+roped block keys */
    uint8_t *idxpool_ok; /* per-block cache validity (0 after reset/restore) */
    int idxpool_nblk;
} sa_cache;

typedef struct { float score; int idx; } cand;

/* (conv_kernel-1)*dilation + 1 PLE conv frames, the widest reach of the kernel */
#define PLE_HIST 10

/* Per-phase decode clock. QW4_PHASE=1 turns it on; unset, every hook is one
 * predictable branch and nothing else.
 *
 * It exists because the phase numbers scattered through this tree were taken in
 * different page-cache states and cannot be added up: the pin comment below
 * records a 22 ms head, 163 ms of MoE and 89 ms of attention, which is 274 ms
 * against a 198 ms warm token. A budget has to come out of one run, and the
 * question it has to answer is not "where does a token go" but "which phase
 * stops scaling" - that is what the same prompt at 1, 4 and 8 threads shows,
 * and it decides between a kernel fix, a dispatch fix and a bytes fix.
 *
 * Two qw4_time_ms() pairs per phase per layer is ~480 calls a token, ~10 us at
 * clock_gettime's cost, and only when the variable is set. The default path
 * keeps R5's rule: no clock inside a per-token loop. */
enum { PH_PLE, PH_MIX, PH_ATTN, PH_MOE, PH_HEAD, PH_REST, PH_N };
static const char *const ph_name[PH_N] = { "ple", "mix", "attn", "moe", "head", "rest" };

/* The chunked prefill path needs its own budget: a prefill token is not a
 * decode token. The projections run once per chunk with rows staying in L1, the
 * recurrence still runs once per token in order, and the experts are read once
 * per distinct expert in the chunk. A decode phase table cannot say which of
 * those a prefill second goes to, and every estimate made without it has been
 * arithmetic on byte counts. Same switch, same two-calls-per-stage cost. */
enum { PF_EMBED, PF_HC, PF_PROJ, PF_RECUR, PF_OUT, PF_MOE, PF_N };
static const char *const pf_name[PF_N] = { "embed", "hc", "proj", "recur", "out", "moe" };

struct qw4_state {
    const qw4_model *m;
    int n_ctx, pos, n_threads, use_ngram;

    gdn_cache *gdn;
    sa_cache  *sa;
    int *hist;

    float *x, *xn, *mix, *proj;
    float *res, *hc_scratch, *inject;   /* wide residual: hc streams of n_embd */
    int    hc, hc_dim;
    float *gqk, *gv, *gz, *gout, *comb, *ga, *gb;
    float *sq, *skv, *so, *sidx_q, *sidx_k;
    float *idx_pool;                      /* one mean-pooled indexer block key */
    const float **idx_qnorm, **idx_knorm; /* per-layer indexer norms, or NULL */
    float *sqg, *sgate;                 /* fused [q|gate] output when cfg.qq_gate */
    float *gate, *up, *moe_out, *logits, *router;
    float *scores, *bscores, *inv_freq;
    float *scores_h, *hmx, *hsum;  /* token-outer attention: [n_q_heads][nsel_cap] */
    int    nsel_cap;
    int   *sel, *selblk;
    cand  *heap;
    float *grtmp;
    float *ngbuf;
    /* PLE: hashed n-gram embedding gathered per token, then gated into every
     * stream. ple_hist is a ring of the last PLE_HIST normalised frames. */
    float *ple_emb, *ple_k, *ple_n, *ple_q, *ple_v, *ple_g, *ple_hist;

    qw4_ecache **ec;   /* one per layer, or NULL */
    int n_ec;

    int    idxcache_on;           /* QW4_IDXCACHE: closed-block pooled-key cache (default on) */
    int    kv_f16;                /* QW4_KVF16: KV cache stored fp16 (halves KV bytes; quality-gated) */
    int    kv_q8;                 /* QW4_KV8: KV cache stored as QT_Q8H blocks (34B/32 elem) */
    int    idxstats_on;           /* QW4_IDXSTATS: indexer counters + scoring-loop timer below */
    long long ix_blocks, ix_hits, ix_miss, ix_heap, ix_nsel, ix_idxk_bytes, ix_kv_bytes, ix_calls; /* 64-bit: byte totals pass 2^32 on long runs (Windows long is 32-bit) */
    double ix_score_ms;
    int    idxdbg_on;             /* QW4_IDXDBG=1: dump selected blocks per SA layer/token to stderr (test oracle) */
    int    phase_on;              /* QW4_PHASE=1: fill the arrays below */
    long   ph_tokens;
    double ph_wall_ms;            /* whole forward, for the "other" line */
    double ph_ms[PH_N];
    long   ph_calls[PH_N];
    long   pf_tokens;             /* prefill tokens, for the same switch */
    double pf_ms[PF_N];
    /* What the expert phase actually read, so its bandwidth is measured rather
     * than inferred from an estimate of how many experts a chunk routes to. */
    long   pf_layers;             /* layer-chunks the moe phase ran */
    long   pf_union;              /* distinct experts summed over those */
    double pf_union_bytes;
};

static double ph_t0(const qw4_state *s) { return s->phase_on ? qw4_time_ms() : 0.0; }

static void ph_close(qw4_state *s, int k, double t0)
{
    double dt;
    if (!s->phase_on) return;
    dt = qw4_time_ms() - t0;
    s->ph_ms[k] += dt;
    s->ph_calls[k]++;
    if (k == PH_HEAD) {
        /* QW4_PHASE_TOK=<path>: per-token head ms dump ("pos ms" lines), so a
         * phase mean over decode tokens can be split into min/median instead
         * of trusting one possibly-cold first token (auditor #2320). Off
         * unless the env names a path; one predictable branch when PHASE on. */
        static FILE *ptf;
        static int ptried;
        if (!ptried) {
            const char *pp;
            ptried = 1;
            pp = getenv("QW4_PHASE_TOK");
            if (pp) ptf = fopen(pp, "w");
        }
        if (ptf) { fprintf(ptf, "%ld %.3f\n", s->pos, dt); fflush(ptf); }
    }
}

static double pf_t0(const qw4_state *s) { return s->phase_on ? qw4_time_ms() : 0.0; }

static void pf_close(qw4_state *s, int k, double t0)
{
    if (!s->phase_on) return;
    s->pf_ms[k] += qw4_time_ms() - t0;
}

/* The two figures on the moe line are the same bytes in the same unit:
 * MiB/token at ms/token, scaled by 1000/1024, is GiB/s. They are computed from
 * separate divisors so that agreement is a real check and not a tautology, and
 * qw4_moe_units_ok is a selftest case - a column relabelled without its divisor
 * (the "96.9 MB/token at 1.69 GiB/s" that sat in the README for a day) fails it
 * instead of printing two numbers that disagree.
 *
 * 2^20 and 2^30 rather than 1e6 and 1e9: every size this line is read against
 * is binary - the 1.875 MiB expert slab and its 640 KiB matrices, the 8.34 GiB/s
 * buffered and 1.54 GiB/s unbuffered rates from qw4-directread - so MiB/token
 * lets a reader divide 96.9 by 1.875 and get the 51.7 slabs a token reads. */
#define MOE_MIB 1048576.0
#define MOE_GIB 1073741824.0

int qw4_moe_units_ok(double mib_per_token, double ms_per_token, double gib_per_s)
{
    double implied;
    if (!(mib_per_token > 0.0) || !(ms_per_token > 0.0) || !(gib_per_s > 0.0))
        return 0;
    implied = mib_per_token / ms_per_token * 1000.0 / 1024.0;
    return fabs(implied - gib_per_s) <= 0.005 * gib_per_s + 0.005;
}

/* Indexer counters (QW4_IDXSTATS): exact counts for the long-context cost
 * model - blocks scanned, cache hits/misses, heap pushes, selected tokens,
 * idxk bytes read in scoring, KV bytes read in attention, and wall time of
 * the scoring loop alone. Printed cumulative at prefill end and at free. */
static void idxstats_report(const qw4_state *s, const char *tag)
{
    if (!s->idxstats_on) return;
    fprintf(stderr,
            "idxstats %s: calls=%lld blocks=%lld hits=%lld miss=%lld heap_try=%lld nsel=%lld "
            "idxk_bytes=%lld kv_bytes=%lld score_ms=%.2f kvd=%d group=%d\n",
            tag, s->ix_calls, s->ix_blocks, s->ix_hits, s->ix_miss, s->ix_heap,
            s->ix_nsel, s->ix_idxk_bytes, s->ix_kv_bytes, s->ix_score_ms,
            s->m->cfg.n_kv_heads * s->m->cfg.head_dim,
            s->m->cfg.n_kv_heads > 0 ? s->m->cfg.n_q_heads / s->m->cfg.n_kv_heads : 0);
}

/* ms per prefill token per stage, so it adds up against the wall clock the same
 * way ph_report does: the stages are the whole of what the chunk path calls. */
static void pf_report(const qw4_state *s)
{
    double sum = 0.0, n = (double)(s->pf_tokens > 0 ? s->pf_tokens : 1);
    int k;
    for (k = 0; k < PF_N; k++) sum += s->pf_ms[k];
    fprintf(stdout, "\nprefill phases: %ld tokens, %.2f ms/token summed\n",
            s->pf_tokens, sum / n);
    for (k = 0; k < PF_N; k++)
        fprintf(stdout, "  %-6s %8.2f ms/token %5.1f%%\n", pf_name[k],
                s->pf_ms[k] / n, sum > 0.0 ? 100.0 * s->pf_ms[k] / sum : 0.0);
    if (s->pf_layers > 0 && s->pf_union_bytes > 0.0) {
        /* Total bytes over total moe seconds, and per-token bytes over
         * per-token ms: pairing a total with a per-token figure inflates the
         * rate by the token count, which is what the check below caught the
         * first time this line was written. */
        double ms_tok = s->pf_ms[PF_MOE] / n;
        double sec = s->pf_ms[PF_MOE] / 1000.0;
        double mib_tok = s->pf_union_bytes / (MOE_MIB * n);
        double gib_s = sec > 0.0 ? s->pf_union_bytes / MOE_GIB / sec : 0.0;
        fprintf(stdout,
                "  moe reads: %.1f experts/layer/chunk, %.1f MiB/token, "
                "%.2f GiB/s over the moe phase\n",
                (double)s->pf_union / (double)s->pf_layers, mib_tok, gib_s);
        if (!qw4_moe_units_ok(mib_tok, ms_tok, gib_s))
            fprintf(stderr,
                    "qw4: moe instrument units disagree: %.1f MiB/token at"
                    " %.2f ms/token is %.2f GiB/s\n",
                    mib_tok, ms_tok, mib_tok / ms_tok * 1000.0 / 1024.0);
    }
    idxstats_report(s, "prefill");
}

/* ms/token per phase, its share of the summed phases, and the wall clock the
 * same tokens actually took. "other" is wall minus the phases rather than a
 * residual folded into the nearest one, so work outside these hooks (token
 * dequant, history, sampling handoff) is visible instead of hidden. */
static void ph_report(const qw4_state *s)
{
    double tok = (double)s->ph_tokens, sum = 0.0;
    int k;
    for (k = 0; k < PH_N; k++) sum += s->ph_ms[k];
    fprintf(stderr, "phase    ms/tok   share   calls/tok\n");
    for (k = 0; k < PH_N; k++)
        fprintf(stderr, "  %-6s %7.2f %6.1f%% %10.1f\n", ph_name[k],
                s->ph_ms[k] / tok, sum > 0 ? 100.0 * s->ph_ms[k] / sum : 0.0,
                (double)s->ph_calls[k] / tok);
    fprintf(stderr, "  %-6s %7.2f\n", "sum", sum / tok);
    fprintf(stderr, "  %-6s %7.2f   %.2f tok/s wall\n", "wall",
            s->ph_wall_ms / tok, tok * 1000.0 / (s->ph_wall_ms > 0 ? s->ph_wall_ms : 1));
    fprintf(stderr, "  %-6s %7.2f\n", "other", (s->ph_wall_ms - sum) / tok);
}

static void *xalloc(size_t n, size_t sz, char *err, size_t errlen)
{
    void *p = calloc(n ? n : 1, sz);
    if (!p && err && errlen) snprintf(err, errlen, "out of memory allocating %zu bytes", n * sz);
    return p;
}

/* fp32 -> fp16, round-to-nearest-even (same conversion the converter uses
 * for f16 block scales; here for f16 KV storage under QW4_KVF16). */
static uint16_t f32_to_half_rn_m(float f)
{
    uint32_t x, sign, mant, hm;
    int exp;
    memcpy(&x, &f, 4);
    sign = (x >> 16) & 0x8000u;
    exp = (int)((x >> 23) & 0xFFu) - 112;
    mant = x & 0x7FFFFFu;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0u));
    if (exp <= 0) {
        int shift;
        uint32_t rem, halfway;
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        shift = 14 - exp;
        hm = mant >> shift;
        rem = mant & ((1u << shift) - 1u);
        halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (hm & 1u))) hm++;
        return (uint16_t)(sign | hm);
    }
    hm = mant >> 13;
    if ((mant & 0x1FFFu) > 0x1000u || ((mant & 0x1FFFu) == 0x1000u && (hm & 1u))) {
        hm++;
        if (hm & 0x400u) {
            hm = 0;
            if (++exp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (hm & 0x3FFu));
}

/* Q8 KV row quantizer (QT_Q8H blocks): same rules as the converter's
 * f16-scale requant (quantise against the rounded scale). n % 32 == 0. */
static void kv_q8_store_row(uint8_t *dst, const float *src, int n)
{
    int b, j;
    for (b = 0; b < n / 32; b++) {
        const float *row = src + b * 32;
        uint8_t *o = dst + (size_t)b * QT_Q8H_BYTES;
        int8_t *q = (int8_t *)(o + 2);
        float amax = 0.0f, d;
        uint16_t sh;
        for (j = 0; j < 32; j++) {
            float v = row[j] < 0 ? -row[j] : row[j];
            if (v > amax) amax = v;
        }
        if (amax == 0.0f) { memset(o, 0, QT_Q8H_BYTES); continue; }
        d = amax / 127.0f;
        sh = f32_to_half_rn_m(d);
        d = qw4_half_to_f32(sh);
        if (d == 0.0f) { sh = 1; d = qw4_half_to_f32(sh); }
        memcpy(o, &sh, 2);
        for (j = 0; j < 32; j++) {
            float v = row[j] / d;
            int qv = (int)(v + (v >= 0 ? 0.5f : -0.5f));
            if (qv > 127) qv = 127;
            if (qv < -127) qv = -127;
            q[j] = (int8_t)qv;
        }
    }
}

qw4_state *qw4_state_new(const qw4_model *m, int n_threads, int n_ctx, char *err, size_t errlen)
{
    const qw4_config *c = &m->cfg;
    qw4_state *s;
    int l;
    int gqk_dim = 2 * c->n_gdn_qk_heads * c->gdn_head_dim;
    int gv_dim = c->n_gdn_v_heads * c->gdn_head_dim;
    int sq_dim = c->n_q_heads * c->head_dim;
    int skv_dim = 2 * c->n_kv_heads * c->head_dim;
    int idx_q_dim = c->idx_heads * c->idx_head_dim;

    /* The oom path checks err[0] to avoid overwriting a better message, so the
     * buffer has to start known-zero rather than whatever the caller had. */
    if (err && errlen) err[0] = 0;

    /* GPU matvec: follows the hardware probe unless QW4_GPU overrides it. */
    qw4_gpu_accel_init();
    s = (qw4_state *)xalloc(1, sizeof(*s), err, errlen);
    if (!s) return NULL;
    s->m = m;
    s->n_ctx = n_ctx;
    s->pos = 0;
    s->n_threads = n_threads > 0 ? n_threads : 1;
    s->use_ngram = 1;

    s->gdn = (gdn_cache *)xalloc((size_t)c->n_layer, sizeof(gdn_cache), err, errlen);
    s->sa = (sa_cache *)xalloc((size_t)c->n_layer, sizeof(sa_cache), err, errlen);
    s->hist = (int *)xalloc((size_t)n_ctx, sizeof(int), err, errlen);
    if (!s->gdn || !s->sa || !s->hist) goto oom;

    s->x = (float *)xalloc((size_t)c->n_embd, 4, err, errlen);
    s->xn = (float *)xalloc((size_t)c->n_embd, 4, err, errlen);
    s->mix = (float *)xalloc((size_t)c->n_embd, 4, err, errlen);
    s->proj = (float *)xalloc((size_t)c->n_embd, 4, err, errlen);
    s->moe_out = (float *)xalloc((size_t)c->n_embd, 4, err, errlen);
    s->logits = (float *)xalloc((size_t)m->lm_head.rows, 4, err, errlen);
    s->router = (float *)xalloc((size_t)c->n_expert, 4, err, errlen);
    s->gate = (float *)xalloc((size_t)(c->moe_ff > c->n_embd ? c->moe_ff : c->n_embd), 4, err, errlen);
    s->up = (float *)xalloc((size_t)(c->moe_ff > c->n_embd ? c->moe_ff : c->n_embd), 4, err, errlen);
    s->gqk = (float *)xalloc((size_t)gqk_dim, 4, err, errlen);
    s->gv = (float *)xalloc((size_t)gv_dim, 4, err, errlen);
    s->gz = (float *)xalloc((size_t)gv_dim, 4, err, errlen);
    s->gout = (float *)xalloc((size_t)gv_dim, 4, err, errlen);
    s->comb = (float *)xalloc((size_t)(gqk_dim + gv_dim), 4, err, errlen);
    s->ga = (float *)xalloc((size_t)c->n_gdn_v_heads, 4, err, errlen);
    s->gb = (float *)xalloc((size_t)c->n_gdn_v_heads, 4, err, errlen);
    s->sq = (float *)xalloc((size_t)sq_dim, 4, err, errlen);
    if (c->qq_gate) {
        s->sqg = (float *)xalloc((size_t)sq_dim * 2, 4, err, errlen);
        s->sgate = (float *)xalloc((size_t)sq_dim, 4, err, errlen);
        if (!s->sqg || !s->sgate) goto oom;
    }
    s->skv = (float *)xalloc((size_t)skv_dim, 4, err, errlen);
    s->so = (float *)xalloc((size_t)sq_dim, 4, err, errlen);
    s->sidx_q = (float *)xalloc((size_t)idx_q_dim, 4, err, errlen);
    s->sidx_k = (float *)xalloc((size_t)c->idx_head_dim, 4, err, errlen);
    s->idx_pool = (float *)xalloc((size_t)c->idx_head_dim, 4, err, errlen);
    s->idx_qnorm = (const float **)xalloc((size_t)c->n_layer, sizeof(const float *), err, errlen);
    s->idx_knorm = (const float **)xalloc((size_t)c->n_layer, sizeof(const float *), err, errlen);
    if (!s->idx_pool || !s->idx_qnorm || !s->idx_knorm) goto oom;
    {
        int l;
        char nm[QW4_NAME_MAX];
        const qw4_tensor_hdr *t;
        for (l = 0; l < c->n_layer; l++) {
            snprintf(nm, sizeof(nm), "blk.%d.sa.idx_q_norm.weight", l);
            if ((t = qw4_tensor_find(m, nm))) s->idx_qnorm[l] = (const float *)(m->map + t->offset);
            snprintf(nm, sizeof(nm), "blk.%d.sa.idx_k_norm.weight", l);
            if ((t = qw4_tensor_find(m, nm))) s->idx_knorm[l] = (const float *)(m->map + t->offset);
        }
    }
    s->grtmp = (float *)xalloc((size_t)(c->gr_rank > c->n_embd ? c->gr_rank : c->n_embd), 4, err, errlen);
    if (!s->x || !s->xn || !s->mix || !s->proj || !s->moe_out || !s->logits || !s->router ||
        !s->gate || !s->up || !s->gqk || !s->gv || !s->gz || !s->gout || !s->comb ||
        !s->ga || !s->gb || !s->sq || !s->skv || !s->so || !s->sidx_q || !s->sidx_k || !s->grtmp)
        goto oom;

    if (c->hc > 0) {
        s->hc = c->hc;
        s->hc_dim = c->hc * c->n_embd;
        s->res = (float *)xalloc((size_t)s->hc_dim, 4, err, errlen);
        s->inject = (float *)xalloc((size_t)c->hc, 4, err, errlen);
        s->hc_scratch = (float *)xalloc(qw4_hc_scratch_floats(c->n_embd, c->hc, c->hc_rank),
                                       4, err, errlen);
        if (!s->res || !s->inject || !s->hc_scratch) goto oom;
    }

    {
        int nsel = (c->sparse_budget > 0 ? c->sparse_budget : 2048) + c->sparse_block;
        s->scores = (float *)xalloc((size_t)nsel, 4, err, errlen);
        s->sel = (int *)xalloc((size_t)nsel, sizeof(int), err, errlen);
        s->selblk = (int *)xalloc((size_t)(nsel / (c->sparse_block ? c->sparse_block : 1) + 2),
                                  sizeof(int), err, errlen);
        s->heap = (cand *)xalloc((size_t)(nsel / (c->sparse_block ? c->sparse_block : 1) + 4),
                                 sizeof(cand), err, errlen);
        {
            int sb = c->sparse_block > 0 ? c->sparse_block : 4;
            int pl = c->idx_kpool > 0 ? c->idx_kpool : sb;
            int bs = sb < pl ? sb : pl;
            s->bscores = (float *)xalloc((size_t)(n_ctx / bs + 2), 4, err, errlen);
        }
        s->nsel_cap = nsel;
        s->scores_h = (float *)xalloc((size_t)nsel * (size_t)(c->n_q_heads > 0 ? c->n_q_heads : 1), 4, err, errlen);
        s->hmx = (float *)xalloc((size_t)(c->n_q_heads > 0 ? c->n_q_heads : 1), 4, err, errlen);
        s->hsum = (float *)xalloc((size_t)(c->n_q_heads > 0 ? c->n_q_heads : 1), 4, err, errlen);
        if (!s->scores || !s->sel || !s->selblk || !s->heap || !s->bscores ||
            !s->scores_h || !s->hmx || !s->hsum) goto oom;
    }

    s->inv_freq = (float *)xalloc((size_t)(c->rope_dim / 2 + 1), 4, err, errlen);
    if (!s->inv_freq) goto oom;
    {
        int i;
        int half = c->rope_dim / 2;
        for (i = 0; i < half; i++) {
            /* theta^(-2i/d) computed without powf */
            double base = (double)c->rope_theta;
            double expo = 2.0 * (double)i / (double)c->rope_dim;
            double v = exp(log(base) * -expo);
            s->inv_freq[i] = (float)v;
        }
    }

    /* ngram_add dequantises m->ngram.cols floats into this buffer, so it has to
     * hold whichever of ngram.cols / n_embd is larger -- sizing it from a
     * condition the writer does not share overflowed for cols != n_embd. */
    {
        size_t ngw = (size_t)c->n_embd;
        if (m->ngram.rows > 0 && (size_t)m->ngram.cols > ngw) ngw = (size_t)m->ngram.cols;
        s->ngbuf = (float *)xalloc(ngw, 4, err, errlen);
    }
    if (!s->ngbuf) goto oom;

    if (c->ple_layer >= 0 && m->ple_table.p && s->hc > 0) {
        size_t ew = (size_t)c->ple_heads * (size_t)c->ple_head_dim;
        size_t hd = (size_t)s->hc_dim;
        s->ple_emb = (float *)xalloc(ew, 4, err, errlen);
        s->ple_k = (float *)xalloc(hd, 4, err, errlen);
        s->ple_n = (float *)xalloc(hd, 4, err, errlen);
        s->ple_q = (float *)xalloc(hd, 4, err, errlen);
        s->ple_v = (float *)xalloc((size_t)c->n_embd, 4, err, errlen);
        s->ple_g = (float *)xalloc(hd, 4, err, errlen);
        s->ple_hist = (float *)xalloc(hd * PLE_HIST, 4, err, errlen);
        if (!s->ple_emb || !s->ple_k || !s->ple_n || !s->ple_q || !s->ple_v || !s->ple_g ||
            !s->ple_hist)
            goto oom;
    }

    for (l = 0; l < c->n_layer; l++) {
        if (m->layers[l].is_linear) {
            size_t n = (size_t)c->n_gdn_v_heads * c->gdn_head_dim * c->gdn_head_dim;
            size_t ch = (size_t)gqk_dim + gv_dim;
            s->gdn[l].S = (float *)xalloc(n, 4, err, errlen);
            s->gdn[l].conv = (float *)xalloc(ch * (size_t)(c->gdn_conv > 0 ? c->gdn_conv : 1), 4, err, errlen);
            if (!s->gdn[l].S || !s->gdn[l].conv) goto oom;
        } else {
            size_t kvd = (size_t)c->n_kv_heads * c->head_dim;
            int blk = c->idx_kpool > 0 ? c->idx_kpool :
                      (c->sparse_block > 0 ? c->sparse_block : 4);
            int nblk = n_ctx / blk + 2;
            {
                const char *ke = getenv("QW4_KVF16");
                const char *qe = getenv("QW4_KV8");
                int kvq = (qe && *qe && *qe != '0' && (kvd % 32) == 0) ? 1 : 0;
                int kvf = (ke && *ke && *ke != '0' && !kvq) ? 1 : 0;
                s->kv_q8 = kvq;
                s->kv_f16 = kvf;
                if (kvq) {
                    s->sa[l].k = (float *)xalloc((size_t)n_ctx * (kvd / 32), QT_Q8H_BYTES, err, errlen);
                    s->sa[l].v = (float *)xalloc((size_t)n_ctx * (kvd / 32), QT_Q8H_BYTES, err, errlen);
                } else {
                    size_t kesz = kvf ? 2 : 4;
                    s->sa[l].k = (float *)xalloc((size_t)n_ctx * kvd, kesz, err, errlen);
                    s->sa[l].v = (float *)xalloc((size_t)n_ctx * kvd, kesz, err, errlen);
                }
            }
            s->sa[l].idxk = (float *)xalloc((size_t)n_ctx * c->idx_head_dim, 4, err, errlen);
            s->sa[l].idxpool = (float *)xalloc((size_t)nblk * (size_t)c->idx_head_dim, 4, err, errlen);
            s->sa[l].idxpool_ok = (uint8_t *)xalloc((size_t)nblk, 1, err, errlen);
            s->sa[l].idxpool_nblk = nblk;
            if (!s->sa[l].k || !s->sa[l].v || !s->sa[l].idxk ||
                !s->sa[l].idxpool || !s->sa[l].idxpool_ok) goto oom;
        }
    }
    {
        const char *pe = getenv("QW4_PHASE");
        const char *ce = getenv("QW4_IDXCACHE");
        const char *de = getenv("QW4_IDXDBG");
        s->phase_on = (pe && *pe && *pe != '0') ? 1 : 0;
        /* read once here, never in the token loop (R5); 0 disables */
        s->idxcache_on = (!ce || !*ce || *ce != '0') ? 1 : 0;
        /* kv_f16/kv_q8 are set in the SA alloc branch (they size the KV buffers) */
        s->idxdbg_on = (de && *de && *de != '0') ? 1 : 0;
        {
            const char *se = getenv("QW4_IDXSTATS");
            s->idxstats_on = (se && *se && *se != '0') ? 1 : 0;
        }
    }
    return s;

oom:
    if (err && errlen && !err[0]) snprintf(err, errlen, "out of memory building state");
    qw4_state_free(s);
    return NULL;
}

void qw4_state_free(qw4_state *s)
{
    const qw4_model *m;
    int l;
    if (!s) return;
    m = s->m;
    if (s->phase_on && s->ph_tokens > 0) ph_report(s);
    if (s->phase_on && s->pf_tokens > 0) pf_report(s);
    idxstats_report(s, "total");
    if (m) {
        for (l = 0; l < m->cfg.n_layer; l++) {
            free(s->gdn[l].S);
            free(s->gdn[l].conv);
            free(s->sa[l].k);
            free(s->sa[l].v);
            free(s->sa[l].idxk);
            free(s->sa[l].idxpool);
            free(s->sa[l].idxpool_ok);
        }
    }
    if (s->ec) {
        for (l = 0; l < s->n_ec; l++) qw4_ecache_free(s->ec[l]);
        free(s->ec);
        s->ec = NULL;
        s->n_ec = 0;
    }
    free(s->gdn); free(s->sa); free(s->hist);
    free(s->res); free(s->hc_scratch); free(s->inject);
    free(s->x); free(s->xn); free(s->mix); free(s->proj); free(s->moe_out);
    free(s->logits); free(s->router); free(s->gate); free(s->up);
    free(s->gqk); free(s->gv); free(s->gz); free(s->gout); free(s->comb);
    free(s->ga); free(s->gb);     free(s->sq); free(s->skv); free(s->so); free(s->sqg); free(s->sgate);
    free(s->sidx_q); free(s->sidx_k); free(s->grtmp); free(s->scores);
    free(s->ple_emb); free(s->ple_k); free(s->ple_n); free(s->ple_q);
    free(s->ple_v); free(s->ple_g); free(s->ple_hist);
    free(s->sel); free(s->selblk); free(s->heap); free(s->bscores);
    free(s->inv_freq); free(s->ngbuf);
    free(s->scores_h); free(s->hmx); free(s->hsum);
    free(s);
}

int qw4_pos(const qw4_state *s) { return s ? s->pos : 0; }
const int *qw4_state_hist(const qw4_state *s) { return s ? s->hist : NULL; }
float *qw4_logits(qw4_state *s) { return s ? s->logits : NULL; }

double qw4_kv_bytes(const qw4_state *s)
{
    const qw4_config *c = &s->m->cfg;
    double per_tok = 0.0;
    int l;
    for (l = 0; l < c->n_layer; l++) {
        if (s->m->layers[l].is_linear) continue;
        /* k *and* v, plus the indexer key: the state allocates all three, and
         * counting only one of them under-reported the cache by 1.8x. */
        per_tok += 2.0 * c->n_kv_heads * c->head_dim * (s->kv_q8 ? (34.0 / 32.0) : (s->kv_f16 ? 2.0 : 4.0));
        per_tok += 4.0 * c->idx_head_dim;
    }
    return per_tok * s->n_ctx;
}

typedef struct {
    FILE *f;          /* file-backed when non-NULL */
    uint8_t *buf;     /* memory-backed otherwise (growable on write) */
    size_t len, cap, pos;
} snapio;

static int snap_put(snapio *io, const void *p, size_t n)
{
    if (io->f) return fwrite(p, 1, n, io->f) == n ? 0 : -1;
    if (io->pos + n > io->cap) {
        size_t nc = io->cap ? io->cap : (1u << 20);
        uint8_t *nb;
        while (nc < io->pos + n) nc *= 2;
        nb = (uint8_t *)realloc(io->buf, nc);
        if (!nb) return -1;
        io->buf = nb;
        io->cap = nc;
    }
    memcpy(io->buf + io->pos, p, n);
    io->pos += n;
    if (io->pos > io->len) io->len = io->pos;
    return 0;
}

static int snap_get(snapio *io, void *p, size_t n)
{
    if (io->f) return fread(p, 1, n, io->f) == n ? 0 : -1;
    if (io->pos + n > io->len) return -1;
    memcpy(p, io->buf + io->pos, n);
    io->pos += n;
    return 0;
}

#define SNAP_WR(p, n) do { if (snap_put(io, (p), (n)) != 0) goto fail; } while (0)
#define SNAP_RD(p, n) do { if (snap_get(io, (p), (n)) != 0) goto fail; } while (0)

static int snapshot_core(const qw4_state *s, snapio *io, char *err, size_t errlen)
{
    const qw4_config *c = &s->m->cfg;
    uint32_t hdr[10];
    int l, convlen = c->gdn_conv > 0 ? c->gdn_conv : 1;
    size_t sn = (size_t)c->n_gdn_v_heads * (size_t)c->gdn_head_dim * (size_t)c->gdn_head_dim;
    size_t ch = (size_t)(2 * c->n_gdn_qk_heads * c->gdn_head_dim +
                         c->n_gdn_v_heads * c->gdn_head_dim) * (size_t)convlen;
    size_t kvd = (size_t)c->n_kv_heads * (size_t)c->head_dim;
    hdr[0] = 0x32535751u; /* "QWS2" */
    hdr[1] = (uint32_t)s->pos;
    hdr[2] = (uint32_t)c->n_layer;
    hdr[3] = (uint32_t)(s->hc > 0 ? s->hc_dim : 0);
    hdr[4] = (uint32_t)(s->ple_hist ? (size_t)s->hc_dim * PLE_HIST : 0);
    hdr[5] = (uint32_t)s->m->lm_head.rows;
    hdr[6] = (uint32_t)(s->m->map_size & 0xffffffffu);
    hdr[7] = (uint32_t)(s->m->map_size >> 32);
    {
        uint32_t mh = 2166136261u;
        size_t mi;
        for (mi = 0; mi < s->m->meta_len; mi++) {
            mh ^= (uint8_t)s->m->meta[mi];
            mh *= 16777619u;
        }
        hdr[8] = mh;
    }
    hdr[9] = 0;
    SNAP_WR(hdr, sizeof(hdr));
    SNAP_WR(s->hist, (size_t)s->pos * sizeof(int));
    if (s->hc > 0 && s->res) SNAP_WR(s->res, (size_t)s->hc_dim * sizeof(float));
    SNAP_WR(s->logits, (size_t)s->m->lm_head.rows * sizeof(float));
    if (s->ple_hist) SNAP_WR(s->ple_hist, (size_t)s->hc_dim * PLE_HIST * sizeof(float));
    SNAP_WR(s->idx_pool, (size_t)c->idx_head_dim * sizeof(float));
    for (l = 0; l < c->n_layer; l++) {
        if (s->m->layers[l].is_linear) {
            SNAP_WR(s->gdn[l].S, sn * sizeof(float));
            SNAP_WR(s->gdn[l].conv, ch * sizeof(float));
        } else {
            if (!s->kv_f16 && !s->kv_q8) {
                SNAP_WR(s->sa[l].k, (size_t)s->pos * kvd * sizeof(float));
                SNAP_WR(s->sa[l].v, (size_t)s->pos * kvd * sizeof(float));
            } else {
                /* snapshot format stays f32 regardless of KV storage */
                float *tmp = (float *)malloc((size_t)(s->pos > 0 ? s->pos : 1) * kvd * sizeof(float));
                size_t nn, j;
                if (!tmp) goto fail;
                nn = (size_t)s->pos * kvd;
                if (s->kv_q8) {
                    const uint8_t *kb = (const uint8_t *)s->sa[l].k;
                    const uint8_t *vb = (const uint8_t *)s->sa[l].v;
                    for (j = 0; j < nn; j++) {
                        uint16_t sh;
                        memcpy(&sh, kb + (j / 32) * QT_Q8H_BYTES, 2);
                        tmp[j] = qw4_half_to_f32(sh) * (float)((const int8_t *)(kb + (j / 32) * QT_Q8H_BYTES + 2))[j % 32];
                    }
                    SNAP_WR(tmp, nn * sizeof(float));
                    for (j = 0; j < nn; j++) {
                        uint16_t sh;
                        memcpy(&sh, vb + (j / 32) * QT_Q8H_BYTES, 2);
                        tmp[j] = qw4_half_to_f32(sh) * (float)((const int8_t *)(vb + (j / 32) * QT_Q8H_BYTES + 2))[j % 32];
                    }
                } else {
                    for (j = 0; j < nn; j++) tmp[j] = qw4_half_to_f32(((const uint16_t *)s->sa[l].k)[j]);
                    SNAP_WR(tmp, nn * sizeof(float));
                    for (j = 0; j < nn; j++) tmp[j] = qw4_half_to_f32(((const uint16_t *)s->sa[l].v)[j]);
                }
                SNAP_WR(tmp, nn * sizeof(float));
                free(tmp);
            }
            SNAP_WR(s->sa[l].idxk, (size_t)s->pos * (size_t)c->idx_head_dim * sizeof(float));
        }
    }
    return 0;
fail:
    if (err && errlen) snprintf(err, errlen, "snapshot write failed");
    return -1;
}

int qw4_state_snapshot(const qw4_state *s, const char *path, char *err, size_t errlen)
{
    FILE *f = fopen(path, "wb");
    int rc;
    if (!f) {
        if (err && errlen) snprintf(err, errlen, "cannot open snapshot %s", path);
        return -1;
    }
    {
        snapio io;
        memset(&io, 0, sizeof(io));
        io.f = f;
        rc = snapshot_core(s, &io, err, errlen);
    }
    if (fclose(f) != 0 && rc == 0) {
        if (err && errlen) snprintf(err, errlen, "snapshot close failed");
        rc = -1;
    }
    return rc;
}

int qw4_state_snapshot_mem(const qw4_state *s, uint8_t **out, size_t *outlen)
{
    snapio io;
    int rc;
    memset(&io, 0, sizeof(io));
    rc = snapshot_core(s, &io, NULL, 0);
    if (rc != 0) { free(io.buf); return -1; }
    *out = io.buf;
    *outlen = io.len;
    return 0;
}

static int restore_core(qw4_state *s, snapio *io, const int *ids, int nids, char *err, size_t errlen)
{
    const qw4_config *c = &s->m->cfg;
    uint32_t hdr[10];
    int l, pos, convlen = c->gdn_conv > 0 ? c->gdn_conv : 1;
    size_t sn = (size_t)c->n_gdn_v_heads * (size_t)c->gdn_head_dim * (size_t)c->gdn_head_dim;
    size_t ch = (size_t)(2 * c->n_gdn_qk_heads * c->gdn_head_dim +
                         c->n_gdn_v_heads * c->gdn_head_dim) * (size_t)convlen;
    size_t kvd = (size_t)c->n_kv_heads * (size_t)c->head_dim;
    SNAP_RD(hdr, sizeof(hdr));
    pos = (int)hdr[1];
    {
        uint32_t mh = 2166136261u;
        size_t mi;
        for (mi = 0; mi < s->m->meta_len; mi++) {
            mh ^= (uint8_t)s->m->meta[mi];
            mh *= 16777619u;
        }
        if (hdr[8] != mh) {
            if (err && errlen) snprintf(err, errlen, "snapshot meta hash mismatch");
            return -1;
        }
    }
    if (hdr[0] != 0x32535751u || (int)hdr[2] != c->n_layer ||
        (int)hdr[3] != (s->hc > 0 ? s->hc_dim : 0) ||
        (int)hdr[5] != s->m->lm_head.rows || pos < 0 || pos > s->n_ctx || pos > nids ||
        (int)hdr[4] != (s->ple_hist ? s->hc_dim * PLE_HIST : 0) ||
        (((uint64_t)hdr[6] | ((uint64_t)hdr[7] << 32)) != (uint64_t)s->m->map_size)) {
        if (err && errlen) snprintf(err, errlen, "snapshot header mismatch");
        return -1;
    }
    SNAP_RD(s->hist, (size_t)pos * sizeof(int));
    if (memcmp(s->hist, ids, (size_t)pos * sizeof(int)) != 0) {
        if (err && errlen) snprintf(err, errlen, "snapshot prefix does not match prompt");
        return -2;
    }
    if (s->hc > 0 && s->res) SNAP_RD(s->res, (size_t)s->hc_dim * sizeof(float));
    SNAP_RD(s->logits, (size_t)s->m->lm_head.rows * sizeof(float));
    if (s->ple_hist) SNAP_RD(s->ple_hist, (size_t)s->hc_dim * PLE_HIST * sizeof(float));
    SNAP_RD(s->idx_pool, (size_t)c->idx_head_dim * sizeof(float));
    for (l = 0; l < c->n_layer; l++) {
        if (s->m->layers[l].is_linear) {
            SNAP_RD(s->gdn[l].S, sn * sizeof(float));
            SNAP_RD(s->gdn[l].conv, ch * sizeof(float));
        } else {
            if (!s->kv_f16 && !s->kv_q8) {
                SNAP_RD(s->sa[l].k, (size_t)pos * kvd * sizeof(float));
                SNAP_RD(s->sa[l].v, (size_t)pos * kvd * sizeof(float));
            } else {
                float *tmp = (float *)malloc((size_t)(pos > 0 ? pos : 1) * kvd * sizeof(float));
                size_t nn, j;
                if (!tmp) goto fail;
                nn = (size_t)pos * kvd;
                if (s->kv_q8) {
                    int r;
                    SNAP_RD(tmp, nn * sizeof(float));
                    for (r = 0; r < pos; r++)
                        kv_q8_store_row((uint8_t *)s->sa[l].k + (size_t)r * (kvd / 32) * QT_Q8H_BYTES,
                                        tmp + (size_t)r * kvd, kvd);
                    SNAP_RD(tmp, nn * sizeof(float));
                    for (r = 0; r < pos; r++)
                        kv_q8_store_row((uint8_t *)s->sa[l].v + (size_t)r * (kvd / 32) * QT_Q8H_BYTES,
                                        tmp + (size_t)r * kvd, kvd);
                } else {
                    SNAP_RD(tmp, nn * sizeof(float));
                    for (j = 0; j < nn; j++) ((uint16_t *)s->sa[l].k)[j] = f32_to_half_rn_m(tmp[j]);
                    SNAP_RD(tmp, nn * sizeof(float));
                    for (j = 0; j < nn; j++) ((uint16_t *)s->sa[l].v)[j] = f32_to_half_rn_m(tmp[j]);
                }
                free(tmp);
            }
            SNAP_RD(s->sa[l].idxk, (size_t)pos * (size_t)c->idx_head_dim * sizeof(float));
            /* restored idxk bytes may differ from any cached pooled keys */
            if (s->sa[l].idxpool_ok)
                memset(s->sa[l].idxpool_ok, 0, (size_t)s->sa[l].idxpool_nblk);
        }
    }
    s->pos = pos;
    return pos;
fail:
    if (err && errlen) snprintf(err, errlen, "snapshot read failed");
    return -1;
}

int qw4_state_restore(qw4_state *s, const char *path, const int *ids, int nids, char *err, size_t errlen)
{
    FILE *f = fopen(path, "rb");
    int rc;
    if (!f) {
        if (err && errlen) snprintf(err, errlen, "cannot open snapshot %s", path);
        return -1;
    }
    {
        snapio io;
        memset(&io, 0, sizeof(io));
        io.f = f;
        rc = restore_core(s, &io, ids, nids, err, errlen);
    }
    fclose(f);
    return rc;
}

int qw4_state_restore_mem(qw4_state *s, const uint8_t *buf, size_t len, const int *ids, int nids, char *err, size_t errlen)
{
    snapio io;
    memset(&io, 0, sizeof(io));
    io.buf = (uint8_t *)buf;
    io.len = len;
    io.cap = len;
    return restore_core(s, &io, ids, nids, err, errlen);
}

#undef SNAP_WR
#undef SNAP_RD

int qw4_reset(qw4_state *s)
{
    const qw4_config *c = &s->m->cfg;
    int l;
    s->pos = 0;
    for (l = 0; l < c->n_layer; l++) {
        if (s->m->layers[l].is_linear) {
            size_t n = (size_t)c->n_gdn_v_heads * c->gdn_head_dim * c->gdn_head_dim;
            memset(s->gdn[l].S, 0, n * 4);
            memset(s->gdn[l].conv, 0,
                   ((size_t)(2 * c->n_gdn_qk_heads * c->gdn_head_dim) +
                    (size_t)c->n_gdn_v_heads * c->gdn_head_dim) * (size_t)c->gdn_conv * 4);
        } else {
            size_t kvd = (size_t)c->n_kv_heads * c->head_dim;
            memset(s->sa[l].k, 0, s->kv_q8 ? (size_t)s->n_ctx * (kvd / 32) * QT_Q8H_BYTES : (size_t)s->n_ctx * kvd * (s->kv_f16 ? 2 : 4));
            memset(s->sa[l].v, 0, s->kv_q8 ? (size_t)s->n_ctx * (kvd / 32) * QT_Q8H_BYTES : (size_t)s->n_ctx * kvd * (s->kv_f16 ? 2 : 4));
            memset(s->sa[l].idxk, 0, (size_t)s->n_ctx * c->idx_head_dim * 4);
            if (s->sa[l].idxpool_ok)
                memset(s->sa[l].idxpool_ok, 0, (size_t)s->sa[l].idxpool_nblk);
        }
    }
    memset(s->hist, 0, (size_t)s->n_ctx * sizeof(int));
    /* ple_hist is a shift ring: without this, the first tokens of the next
     * request in a long-lived process consume the previous request's PLE
     * frames (calloc in state_new only cleans the first request). */
    if (s->ple_hist)
        memset(s->ple_hist, 0, (size_t)s->hc_dim * PLE_HIST * sizeof(float));
    return 0;
}

/* ---------------- expert cache ---------------- */
int qw4_set_expert_cache(qw4_state *s, int total_slots, char *err, size_t errlen)
{
    const qw4_model *m;
    int l, per;

    if (!s || total_slots <= 0) return 0;
    if (s->ec) return s->n_ec > 0 ? total_slots / s->n_ec : 0;
    m = s->m;
    if (!m || m->cfg.n_layer <= 0 || m->cfg.n_expert <= 0) return 0;

    per = total_slots / m->cfg.n_layer;
    if (per < 1) per = 1;
    if (per > m->cfg.n_expert) per = m->cfg.n_expert;

    s->ec = (qw4_ecache **)calloc((size_t)m->cfg.n_layer, sizeof(*s->ec));
    if (!s->ec) { if (err && errlen) snprintf(err, errlen, "out of memory"); return -1; }
    s->n_ec = m->cfg.n_layer;

    for (l = 0; l < m->cfg.n_layer; l++) {
        const qw4_layer *L = &m->layers[l];
        s->ec[l] = qw4_ecache_new(m->path, &L->e_gate, &L->e_up, &L->e_down,
                                  m->cfg.n_expert, per, err, errlen);
        if (!s->ec[l]) {
            int k;
            for (k = 0; k < l; k++) qw4_ecache_free(s->ec[k]);
            free(s->ec);
            s->ec = NULL;
            s->n_ec = 0;
            return -1;
        }
    }
    return per;
}

void qw4_expert_cache_stats(const qw4_state *s, uint64_t *hits, uint64_t *misses,
                            uint64_t *bytes_read, int *slots)
{
    uint64_t h = 0, mi = 0, b = 0;
    int sl = 0, l;
    if (!s || !s->ec) {
        if (hits) *hits = 0;
        if (misses) *misses = 0;
        if (bytes_read) *bytes_read = 0;
        if (slots) *slots = 0;
        return;
    }
    for (l = 0; l < s->n_ec; l++) {
        uint64_t lh = 0, lm = 0, lb = 0;
        int ls = 0;
        qw4_ecache_stats(s->ec[l], &lh, &lm, &lb, &ls);
        h += lh; mi += lm; b += lb; sl += ls;
    }
    if (hits) *hits = h;
    if (misses) *misses = mi;
    if (bytes_read) *bytes_read = b;
    if (slots) *slots = sl;
}

/* ---------------- rotary ---------------- */
static void rope_apply(qw4_state *s, float *v, int n_heads, int hd, int pos)
{
    const qw4_config *c = &s->m->cfg;
    int half = c->rope_dim / 2, h, i;
    float *inv = s->inv_freq;
    for (h = 0; h < n_heads; h++) {
        float *p = v + (size_t)h * hd;
        for (i = 0; i < half; i++) {
            float ang = (float)pos * inv[i];
            float sn, cs;
            {
                /* sin/cos via reduction + Taylor, no libm dependency */
                float x = ang;
                float k = (float)(int)(x * 0.15915494309189535f + (x >= 0 ? 0.5f : -0.5f));
                float x2;
                x -= k * 6.283185307179586f;
                x2 = x * x;
                sn = x * (1.0f - x2 / 6.0f + x2 * x2 / 120.0f - x2 * x2 * x2 / 5040.0f +
                          x2 * x2 * x2 * x2 / 362880.0f);
                cs = 1.0f - x2 / 2.0f + x2 * x2 / 24.0f - x2 * x2 * x2 / 720.0f +
                     x2 * x2 * x2 * x2 / 40320.0f;
            }
            {
                float a = p[i], b = p[i + half];
                p[i] = a * cs - b * sn;
                p[i + half] = a * sn + b * cs;
            }
        }
    }
}

/* ---------------- gated delta net ---------------- */
typedef struct { qw4_state *s; int l; } gdn_task;

/* One value head of the delta rule. `head` is the pool share when this runs as a
 * task, a head index when it runs inline. */
static void gdn_head_worker(void *ctx, int head)
{
    gdn_task *gt = (gdn_task *)ctx;
    qw4_state *s = gt->s;
    const qw4_layer *L = &s->m->layers[gt->l];
    gdn_cache *gc = &s->gdn[gt->l];
    int dk = s->m->cfg.gdn_head_dim;
    int nqk = s->m->cfg.n_gdn_qk_heads;
    int nv = s->m->cfg.n_gdn_v_heads;
    int h = head, i;

    if (h < 0 || h >= nv) return;
    {
        int qh = nqk > 0 ? h % nqk : 0;
        const float *q = s->gqk + (size_t)qh * dk;
        const float *k = s->gqk + (size_t)(nqk * dk) + (size_t)qh * dk;
        const float *v = s->gv + (size_t)h * dk;
        float *S = gc->S + (size_t)h * dk * dk;
        float *out = s->gout + (size_t)h * dk;
        float decay, beta, a_in;

        a_in = s->ga[h];
        if (L->dt_bias) a_in += L->dt_bias[h];
        {
            /* the checkpoint stores ssm_a already as -exp(A_log), which is the
             * negative decay rate itself: exponentiating it again inverts every
             * head, turning a fast decay into none at all */
            float a_neg = L->alog ? L->alog[h] : 0.0f;
            decay = qw4_expf(a_neg * softplus(a_in));
        }
        beta = sigmoid(s->gb[h]);

        g_kern.vec_scale(S, decay, dk * dk);
        for (i = 0; i < dk; i++) {
            float kv = g_kern.dot_f32(S + (size_t)i * dk, k, dk);
            float delta = (v[i] - kv) * beta;
            g_kern.vec_axpy(S + (size_t)i * dk, delta, k, dk);
            out[i] = g_kern.dot_f32(S + (size_t)i * dk, q, dk);
        }
    }
}

/* GDN recurrence shared by the token path and batched prefill: conv, L2
 * norm, delta rule and the z gate, over projections already in the state
 * buffers (s->gqk/gv/ga/gb/gz, s->comb scratch). The out projection stays
 * with callers -- decode runs it in gdn_forward, prefill batches it. */
static void gdn_recur(qw4_state *s, int l)
{
    const qw4_config *c = &s->m->cfg;
    const qw4_layer *L = &s->m->layers[l];
    gdn_cache *gc = &s->gdn[l];
    int dk = c->gdn_head_dim;
    int qk_dim = 2 * c->n_gdn_qk_heads * dk;
    int v_dim = c->n_gdn_v_heads * dk;
    int ch = qk_dim + v_dim;
    int clen = c->gdn_conv;
    int h, i, t;

    memcpy(s->comb, s->gqk, (size_t)qk_dim * 4);
    memcpy(s->comb + qk_dim, s->gv, (size_t)v_dim * 4);

    /* Depthwise causal conv over the concatenated q|k|v stream. The history
     * must hold the RAW projections, newest first, and it has to be filled
     * before the conv runs - storing the post-conv activation here instead
     * fed the filter its own output, which starts at zero and stays there.
     * The file lays tap 0 out as the oldest sample, so taps read back to front. */
    memmove(gc->conv + ch, gc->conv, (size_t)(clen - 1) * ch * sizeof(float));
    memcpy(gc->conv, s->comb, (size_t)ch * sizeof(float));
    for (t = 0; t < ch; t++) {
        float acc = 0.0f;
        const float *w = L->conv_w + (size_t)t * clen;
        for (i = 0; i < clen; i++)
            acc += w[i] * gc->conv[(size_t)(clen - 1 - i) * ch + t];
        s->comb[t] = acc;
    }
    /* the activation is the same for every element, so it is one pass over the
     * block instead of 8192 out-of-line calls per layer (245k a token) */
    g_kern.vec_silu(s->comb, ch);
    memcpy(s->gqk, s->comb, (size_t)qk_dim * 4);
    memcpy(s->gv, s->comb + qk_dim, (size_t)v_dim * 4);

    /* qwen4exp L2-normalises q and k per head after the conv (no learned
     * gamma). Skipping it leaves the delta rule integrating an unnormalised
     * key, which drifts with the residual magnitude instead of rotating. */
    /* delta-net scales q by 1/sqrt(dk) after the L2 norm; without it every
     * linear-attention layer writes sqrt(128) times too much into the residual,
     * which swamps the signal and flattens the logits */
    {
        const float qscale = 1.0f / qw4_sqrtf((float)dk);
        for (h = 0; h < c->n_gdn_qk_heads; h++) {
            float *qv = s->gqk + (size_t)h * dk;
            float *kv = s->gqk + qk_dim / 2 + (size_t)h * dk;
            float nq = g_kern.dot_f32(qv, qv, dk);
            float nk = g_kern.dot_f32(kv, kv, dk);
            float iq = qscale / qw4_sqrtf(nq + c->rms_eps);
            float ik = 1.0f / qw4_sqrtf(nk + c->rms_eps);
            for (i = 0; i < dk; i++) { qv[i] *= iq; kv[i] *= ik; }
        }
    }

    /* the reference broadcasts k onto the 32 value heads with ggml_repeat, which
     * tiles the head axis, so value head h reads key head h % n_qk. Pairing them
     * h / 2 instead (the HF repeat_interleave idiom) gives the wrong key to 15 of
     * 16 heads and turns the output into prompt echo - it was the last bug. */
    /* Heads are independent, and each one is dk*dk of state with two passes
     * over it: at 32 heads this was the largest single-threaded stretch left in
     * the token. Shares are static so no thread waits inside the delta rule. */
    {
        gdn_task gt;
        gt.s = s;
        gt.l = l;
        if (c->n_gdn_v_heads > 1 && qw4_pool_threads() > 1)
            qw4_parallel_for(c->n_gdn_v_heads, gdn_head_worker, &gt);
        else
            for (h = 0; h < c->n_gdn_v_heads; h++) gdn_head_worker(&gt, h);
        /* one task per head: the pool's share assignment is the partition, so no
         * head can be skipped or done twice whatever the thread count */
    }

    if (L->gdn_norm) {
        /* qwen4exp: per-head rms norm, then a SIGMOID output gate. Qwen3.5 used
         * silu here; using it on this model is a different function, not a
         * numeric difference. */
        for (h = 0; h < c->n_gdn_v_heads; h++) {
            float *o = s->gout + (size_t)h * dk;
            const float *z = s->gz + (size_t)h * dk;
            float ss = 0.0f;
            for (i = 0; i < dk; i++) ss += o[i] * o[i];
            {
                float inv = 1.0f / qw4_sqrtf(ss / (float)dk + c->rms_eps);
                for (i = 0; i < dk; i++)
                    o[i] = o[i] * inv * L->gdn_norm[i] * sigmoid(z[i]);
            }
        }
    } else {
        for (i = 0; i < v_dim; i++) s->gout[i] *= silu(s->gz[i]);
    }
}

static void gdn_forward(qw4_state *s, int l)
{
    const qw4_layer *L = &s->m->layers[l];

    qw4_matvec(s->gqk, &L->qk, s->xn);
    qw4_matvec(s->gv, &L->v, s->xn);
    qw4_matvec(s->ga, &L->a, s->xn);
    qw4_matvec(s->gb, &L->b, s->xn);
    /* z depends only on xn, so it joins the projection group (prefill
     * batches all five); the recurrence does not modify xn. */
    qw4_matvec(s->gz, &L->z, s->xn);
    gdn_recur(s, l);
    qw4_matvec(s->proj, &L->out, s->gout);
}

/* ---------------- qwen sparse attention ---------------- */
static void heap_push(cand *h, int *n, int cap, float sc, int idx)
{
    int i;
    if (cap <= 0) return;
    if (*n < cap) {
        i = (*n)++;
        h[i].score = sc;
        h[i].idx = idx;
        while (i > 0) {
            int p = (i - 1) / 2;
            if (h[p].score <= h[i].score) break;
            { cand tmp = h[p]; h[p] = h[i]; h[i] = tmp; }
            i = p;
        }
    } else if (sc > h[0].score) {
        h[0].score = sc;
        h[0].idx = idx;
        i = 0;
        for (;;) {
            int a = 2 * i + 1, b = 2 * i + 2, sm = i;
            if (a < *n && h[a].score < h[sm].score) sm = a;
            if (b < *n && h[b].score < h[sm].score) sm = b;
            if (sm == i) break;
            { cand tmp = h[sm]; h[sm] = h[i]; h[i] = tmp; }
            i = sm;
        }
    }
}

static int cmp_int(const void *a, const void *b)
{
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

/* SA recurrence shared by token path and batched prefill: norms, rope,
 * KV write, indexer scoring and attention over projections already in
 * the state buffers. The wo projection stays with callers (decode runs
 * it in sa_forward, prefill batches it). */
static void sa_recur(qw4_state *s, int l)
{
    const qw4_model *m = s->m;
    const qw4_config *c = &m->cfg;
    const qw4_layer *L = &m->layers[l];
    sa_cache *sc = &s->sa[l];
    int hd = c->head_dim;
    int idim = c->idx_head_dim;
    int kvd = c->n_kv_heads * hd;
    int pos = s->pos;
    int n_tok = pos + 1;
    if (s->idxstats_on) s->ix_calls++;
    /* the indexer pools raw keys over exactly the sparse token block */
    int kpool = c->idx_kpool > 0 ? c->idx_kpool : 0;
    int block = kpool > 0 ? kpool : (c->sparse_block > 0 ? c->sparse_block : 4);
    int nb = (n_tok + block - 1) / block;
    int budget_blocks = c->sparse_budget / block;
    int nsel = 0, i, h, t;
    int group = c->n_q_heads / (c->n_kv_heads ? c->n_kv_heads : 1);
    float scale;
    int nblk_sel = 0;

    /* indexer queries get their own norm and rope, like the SA heads */
    if (s->idx_qnorm[l])
        for (h = 0; h < c->idx_heads; h++)
            g_kern.rmsnorm(s->sidx_q + (size_t)h * idim, s->sidx_q + (size_t)h * idim,
                           s->idx_qnorm[l], idim, c->rms_eps);
    if (c->rope_dim > 0)
        rope_apply(s, s->sidx_q, c->idx_heads, idim, pos);

    /* per-head rms norms before rope, as the reference does */
    if (L->sa_qnorm)
        for (h = 0; h < c->n_q_heads; h++)
            g_kern.rmsnorm(s->sq + (size_t)h * hd, s->sq + (size_t)h * hd,
                           L->sa_qnorm, hd, c->rms_eps);
    if (L->sa_knorm)
        for (h = 0; h < c->n_kv_heads; h++)
            g_kern.rmsnorm(s->skv + (size_t)h * hd, s->skv + (size_t)h * hd,
                           L->sa_knorm, hd, c->rms_eps);

    if (c->rope_dim > 0) {
        rope_apply(s, s->sq, c->n_q_heads, hd, pos);
        rope_apply(s, s->skv, c->n_kv_heads, hd, pos);
    }

    if (s->kv_q8) {
        kv_q8_store_row((uint8_t *)sc->k + (size_t)pos * (kvd / 32) * QT_Q8H_BYTES, s->skv, kvd);
        kv_q8_store_row((uint8_t *)sc->v + (size_t)pos * (kvd / 32) * QT_Q8H_BYTES, s->skv + kvd, kvd);
    } else if (!s->kv_f16) {
        memcpy(sc->k + (size_t)pos * kvd, s->skv, (size_t)kvd * 4);
        memcpy(sc->v + (size_t)pos * kvd, s->skv + kvd, (size_t)kvd * 4);
    } else {
        uint16_t *kd = (uint16_t *)sc->k + (size_t)pos * kvd;
        uint16_t *vd = (uint16_t *)sc->v + (size_t)pos * kvd;
        int j;
        for (j = 0; j < kvd; j++) {
            kd[j] = f32_to_half_rn_m(s->skv[j]);
            vd[j] = f32_to_half_rn_m(s->skv[kvd + j]);
        }
    }
    memcpy(sc->idxk + (size_t)pos * c->idx_head_dim, s->sidx_k,
           (size_t)c->idx_head_dim * 4);

    /* --- indexer: score blocks, keep the top `budget_blocks` ---
     * With idx_kpool the reference mean-pools the raw keys of each block,
     * norms and ropes the pooled key at the block's first position, then sums
     * q.k over all indexer heads with equal weight. A softmax over blocks is
     * implied but cannot change the ranking, so only the ranking is kept. */
    if (nb <= budget_blocks) {
        if (s->idxstats_on) s->ix_blocks += nb;
        for (i = 0; i < nb; i++) s->selblk[nblk_sel++] = i;
    } else {
        int cap = budget_blocks;
        int *hn = &nblk_sel;
        double ixt0 = s->idxstats_on ? qw4_time_ms() : 0.0;
        *hn = 0;
        for (i = 0; i < nb; i++) {
            float best = -1e30f;
            int t0 = i * block, t1 = t0 + block;
            if (t1 > n_tok) t1 = n_tok;
            if (kpool > 0) {
                int j, qh;
                /* the pooled branch SUMS over heads (see above), so it must
                 * start from 0: starting from -1e30f made every block score
                 * -1e30f in f32 and the heap kept the first blocks regardless
                 * of content -- silent attention corruption above 2048 tokens,
                 * invisible below (the indexer is bypassed there). */
                best = 0.0f;
                /* Closed-block pooled-key cache: idxk rows are immutable once
                 * written, so a full block's pooled+normed+roped key never
                 * changes until reset/restore (both invalidate). The open
                 * (last, partial) block is recomputed every token. Exact:
                 * the cached bytes are the same values this code computes,
                 * produced directly in the cache slot (no copy either way);
                 * QW4_IDXCACHE=0 disables (verification oracle). Memory:
                 * idim/block x n_ctx floats per SA layer, a quarter of idxk. */
                {
                    const float *key;
                    int closed = (t1 - t0) == block;
                    int use_cache = s->idxcache_on && sc->idxpool_ok &&
                                    i < sc->idxpool_nblk;
                    if (use_cache && closed && sc->idxpool_ok[i]) {
                        key = sc->idxpool + (size_t)i * idim;
                        if (s->idxstats_on) {
                            s->ix_hits++;
                            s->ix_idxk_bytes += (long)idim * 4;
                        }
                    } else {
                        float *dst = (use_cache && closed)
                                   ? sc->idxpool + (size_t)i * idim : s->idx_pool;
                        float inv = 1.0f / (float)(t1 - t0);
                        if (s->idxstats_on) {
                            s->ix_miss++;
                            s->ix_idxk_bytes += (long)(t1 - t0) * idim * 4;
                        }
                        memset(dst, 0, (size_t)idim * 4);
                        for (t = t0; t < t1; t++) {
                            const float *ik = sc->idxk + (size_t)t * idim;
                            for (j = 0; j < idim; j++) dst[j] += ik[j];
                        }
                        for (j = 0; j < idim; j++) dst[j] *= inv;
                        if (s->idx_knorm[l])
                            g_kern.rmsnorm(dst, dst, s->idx_knorm[l], idim, c->rms_eps);
                        if (c->rope_dim > 0) rope_apply(s, dst, 1, idim, t0);
                        if (dst != s->idx_pool) sc->idxpool_ok[i] = 1;
                        key = dst;
                    }
                    for (qh = 0; qh < c->idx_heads; qh++)
                        best += g_kern.dot_f32(s->sidx_q + (size_t)qh * idim, key, idim);
                }
                best /= qw4_sqrtf((float)idim);
            } else {
                if (s->idxstats_on) s->ix_idxk_bytes += (long)(t1 - t0) * idim * 4;
                for (t = t0; t < t1; t++) {
                    const float *ik = sc->idxk + (size_t)t * idim;
                    int qh;
                    for (qh = 0; qh < c->idx_heads; qh++) {
                        float v = g_kern.dot_f32(s->sidx_q + (size_t)qh * idim, ik, idim);
                        if (v > best) best = v;
                    }
                }
            }
            if (s->idxstats_on) { s->ix_blocks++; s->ix_heap++; }
            s->bscores[i] = best;
            heap_push(s->heap, hn, cap, best, i);
        }
        if (s->idxstats_on) s->ix_score_ms += qw4_time_ms() - ixt0;
        for (i = 0; i < *hn; i++) s->selblk[i] = s->heap[i].idx;
        nblk_sel = *hn;
    }
    /* always keep the local block so short-range chatter survives sparsity */
    if (nb > 0) {
        int last = nb - 1, found = 0;
        for (i = 0; i < nblk_sel; i++) if (s->selblk[i] == last) { found = 1; break; }
        if (!found) {
            if (nblk_sel < budget_blocks) s->selblk[nblk_sel++] = last;
            else s->selblk[0] = last;
        }
    }
    for (i = 0; i < nblk_sel; i++) {
        int t0 = s->selblk[i] * block, t1 = t0 + block;
        if (t1 > n_tok) t1 = n_tok;
        for (t = t0; t < t1 && nsel < (int)(c->sparse_budget + block); t++)
            s->sel[nsel++] = t;
    }
    if (nsel > 1) qsort(s->sel, (size_t)nsel, sizeof(int), cmp_int);
    if (s->idxstats_on) {
        s->ix_nsel += nsel;
        s->ix_kv_bytes += s->kv_q8 ? (long long)nsel * (kvd / 32) * QT_Q8H_BYTES * 2 : (long long)nsel * kvd * (s->kv_f16 ? 2 : 4) * 2; /* K rows + V rows */
    }
    if (s->idxdbg_on) {
        int di;
        fprintf(stderr, "idxdbg l=%d pos=%d nb=%d nsel=%d blocks:", l, pos, nb, nblk_sel);
        for (di = 0; di < nblk_sel; di++) fprintf(stderr, " %d", s->selblk[di]);
        fprintf(stderr, "\n");
    }

    scale = 1.0f / qw4_sqrtf((float)hd);
    /* Token-outer attention: each selected K/V row is read once and serves
     * every query head in its KV group. The head-outer form re-streamed
     * every row `group` times (group = n_q_heads/n_kv_heads, 8 here), which
     * is the long-context cost the counters exposed. Per-head accumulation
     * order over i ascending is preserved in all three passes, so results
     * are bit-identical to the head-outer form. */
    {
        int cap = s->nsel_cap;
        for (h = 0; h < c->n_q_heads; h++) { s->hmx[h] = -1e30f; s->hsum[h] = 0.0f; }
        for (i = 0; i < nsel; i++) {
            int tok = s->sel[i];
            for (h = 0; h < c->n_q_heads; h++) {
                int kh = group > 0 ? h / group : 0;
                float sc_;
                if (s->kv_q8) {
                    sc_ = g_kern.dot_q8h(s->sq + (size_t)h * hd,
                                         (const uint8_t *)sc->k + ((size_t)kh * hd + (size_t)tok * kvd) / 32 * QT_Q8H_BYTES, hd) * scale;
                } else if (!s->kv_f16) {
                    sc_ = g_kern.dot_f32(s->sq + (size_t)h * hd,
                                         sc->k + (size_t)kh * hd + (size_t)tok * kvd, hd) * scale;
                } else {
                    const uint16_t *kr = (const uint16_t *)sc->k + (size_t)kh * hd + (size_t)tok * kvd;
                    sc_ = g_kern.dot_f16(s->sq + (size_t)h * hd, kr, hd) * scale;
                }
                s->scores_h[(size_t)h * cap + i] = sc_;
                if (sc_ > s->hmx[h]) s->hmx[h] = sc_;
            }
        }
        for (h = 0; h < c->n_q_heads; h++) {
            float *row = s->scores_h + (size_t)h * cap;
            float sum = 0.0f;
            for (i = 0; i < nsel; i++) {
                float e = qw4_expf(row[i] - s->hmx[h]);
                row[i] = e;
                sum += e;
            }
            s->hsum[h] = sum > 0.0f ? sum : 1.0f;
        }
        memset(s->so, 0, (size_t)c->n_q_heads * hd * 4);
        for (i = 0; i < nsel; i++) {
            int tok = s->sel[i];
            for (h = 0; h < c->n_q_heads; h++) {
                int kh = group > 0 ? h / group : 0;
                float w = s->scores_h[(size_t)h * cap + i] / s->hsum[h];
                float *out = s->so + (size_t)h * hd;
                int j;
                if (s->kv_q8) {
                    const uint8_t *vb = (const uint8_t *)sc->v + ((size_t)kh * hd + (size_t)tok * kvd) / 32 * QT_Q8H_BYTES;
                    for (j = 0; j < hd; j++) {
                        uint16_t sh;
                        memcpy(&sh, vb + (size_t)(j / 32) * QT_Q8H_BYTES, 2);
                        out[j] += w * (qw4_half_to_f32(sh) *
                                       (float)((const int8_t *)(vb + (size_t)(j / 32) * QT_Q8H_BYTES + 2))[j % 32]);
                    }
                } else if (!s->kv_f16) {
                    const float *vv = sc->v + (size_t)kh * hd + (size_t)tok * kvd;
                    for (j = 0; j < hd; j++) out[j] += w * vv[j];
                } else {
                    const uint16_t *vv = (const uint16_t *)sc->v + (size_t)kh * hd + (size_t)tok * kvd;
                    g_kern.vaxpy_f16(out, w, vv, hd);
                }
            }
        }
        if (s->sgate)
            for (h = 0; h < c->n_q_heads; h++) {
                float *out = s->so + (size_t)h * hd;
                for (i = 0; i < hd; i++) out[i] *= sigmoid(s->sgate[(size_t)h * hd + i]);
            }
    }

}

static void sa_forward(qw4_state *s, int l)
{
    const qw4_config *c = &s->m->cfg;
    const qw4_layer *L = &s->m->layers[l];
    int hd = c->head_dim;
    int h;

    if (c->qq_gate) {
        /* wq emits [q | gate] per head, interleaved: head h owns rows
         * h*2*hd .. h*2*hd+2*hd. The gate is not part of the query. */
        int rows = 2 * hd;
        qw4_matvec(s->sqg, &L->wq, s->xn);
        for (h = 0; h < c->n_q_heads; h++) {
            memcpy(s->sq + (size_t)h * hd, s->sqg + (size_t)h * rows, (size_t)hd * 4);
            memcpy(s->sgate + (size_t)h * hd, s->sqg + (size_t)h * rows + hd, (size_t)hd * 4);
        }
    } else {
        qw4_matvec(s->sq, &L->wq, s->xn);
    }
    qw4_matvec(s->skv, &L->wkv, s->xn);
    qw4_matvec(s->sidx_q, &L->wq_idx, s->xn);
    qw4_matvec(s->sidx_k, &L->wk_idx, s->xn);
    sa_recur(s, l);
    qw4_matvec(s->proj, &L->wo, s->so);
}

/* ---------------- mixture of experts ---------------- */
typedef struct { float w; int e; } route;

/* DROPMASS probe (env QW4_DROPMASS=1): per-layer mean dropped routing
 * mass at k=6 (1 - sum of the six largest pre-renorm probabilities over
 * all experts), accumulated over every routed token and printed at
 * exit. Screens which layers could take k=6 at ~zero routing weight.
 * Measurement only; the branch is one predictable check when unset. */
static double dm_sum[128];
static double dm_sum8[128];
static long dm_n[128];
static int dm_on = -1;
static void dm_print(void)
{
    int l;
    for (l = 0; l < 128; l++)
        if (dm_n[l]) {
            double top6 = 1.0 - dm_sum[l] / (double)dm_n[l];
            double top8 = dm_sum8[l] / (double)dm_n[l];
            fprintf(stderr, "DROPMASS layer=%d mean=%.5f top8=%.5f rel78=%.5f n=%ld\n",
                    l, dm_sum[l] / (double)dm_n[l], top8,
                    top8 > 0 ? (top8 - top6) / top8 : 0.0, dm_n[l]);
        }
}

static int moe_route(qw4_state *s, int l, const float *xn, route *top)
{
    const qw4_model *m = s->m;
    const qw4_config *c = &m->cfg;
    const qw4_layer *L = &m->layers[l];
    int ne = c->n_expert;
    int k = c->n_expert_used;
    int i, e;
    float mx = -1e30f, sum = 0.0f;

    qw4_matvec(s->router, &L->router, xn);
    for (i = 0; i < ne; i++) if (s->router[i] > mx) mx = s->router[i];
    for (i = 0; i < ne; i++) { s->router[i] = qw4_expf(s->router[i] - mx); sum += s->router[i]; }

    if (k > 32) k = 32;
    /* `e` must start valid: if the router produces a NaN for every expert the
     * comparison below never fires and the slot would keep stack garbage, which
     * then indexes the weight tensor out of bounds. */
    for (i = 0; i < k; i++) { top[i].w = -1.0f; top[i].e = ne > 0 ? (i % ne) : 0; }

    for (e = 0; e < ne; e++) {
        float p = s->router[e] / sum;
        int worst = 0;
        for (i = 1; i < k; i++) if (top[i].w < top[worst].w) worst = i;
        if (p > top[worst].w) { top[worst].w = p; top[worst].e = e; }
    }
    if (dm_on < 0) {
        dm_on = getenv("QW4_DROPMASS") ? 1 : 0;
        if (dm_on) atexit(dm_print);
    }
    if (dm_on && l >= 0 && l < 128) {
        float top6 = 0.0f;
        int t, e2;
        for (t = 0; t < 6; t++) {
            float best = -1.0f;
            for (e2 = 0; e2 < ne; e2++) {
                float p = s->router[e2] / sum;
                if (p > best) best = p;
            }
            top6 += best;
            for (e2 = 0; e2 < ne; e2++)
                if (s->router[e2] / sum == best) { s->router[e2] = 0.0f; break; }
        }
        dm_sum[l] += 1.0 - (double)top6;
        {
            double t8 = 0.0;
            int i2;
            for (i2 = 0; i2 < k; i2++) t8 += (double)top[i2].w;
            dm_sum8[l] += t8;
        }
        dm_n[l]++;
    }
    {   /* renormalise the selected routing weights */
        float tot = 0.0f;
        for (i = 0; i < k; i++) tot += top[i].w;
        if (tot <= 0.0f) tot = 1.0f;
        for (i = 0; i < k; i++) top[i].w /= tot;
    }

    return k;
}

/* Gate+up fusion, on by default (QW4_FUSEGU=0 restores the two-dispatch
 * form for A/B). One dispatch computes both rows per output row instead of
 * two matvec dispatches: 960 expert dispatches per token become 640, and
 * the activation read for the up row is still in L1 from the gate row.
 * Same dots, same order per row -- scheduling only, no arithmetic change.
 * Measured (slim, France, warm): moe 51 -> 44 ms/token, decode
 * 7.7 -> 8.15 tok/s; cold-evicted pair: moe 268 -> 259 ms. */
static int fuse_gu_on(void)
{
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("QW4_FUSEGU");
        v = !(e && *e == '0');
    }
    return v;
}

/* Silu epilogue in the gate+up worker (QW4_SILUEP=0 keeps the callers'
 * serial silu loop): 163k serial silu() calls per token become part of
 * the parallel row work they follow. Same values, same order per row. */
static int siluep_on(void)
{
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("QW4_SILUEP");
        v = !(e && *e == '0');
    }
    return v;
}

typedef struct {
    const qw4_mat *mg, *mu;
    const float *x;
    float *gate, *up;
    int col, rows, nt, siluep;
} gu_task;

static void gu_worker(void *ctx, int t)
{
    gu_task *g = (gu_task *)ctx;
    int chunk = (g->rows + g->nt - 1) / g->nt;
    int r0 = t * chunk, r1 = r0 + chunk, r;
    if (r1 > g->rows) r1 = g->rows;
    for (r = r0; r < r1; r++) {
        g->gate[r] = qw4_row_dot(g->x, g->mg, g->col + r);
        g->up[r] = qw4_row_dot(g->x, g->mu, g->col + r);
        if (g->siluep) g->gate[r] = silu(g->gate[r]) * g->up[r];
    }
}

static void matvec_gateup(float *gate, float *up, const qw4_mat *mg,
                          const qw4_mat *mu, const float *x, int col, int rows)
{
    gu_task g;
    int nt = qw4_pool_threads();
    g.mg = mg; g.mu = mu; g.x = x; g.gate = gate; g.up = up;
    g.col = col; g.rows = rows; g.nt = nt > 0 ? nt : 1;
    g.siluep = siluep_on();
    if (nt > 1) qw4_parallel_for(nt, gu_worker, &g);
    else gu_worker(&g, 0);
}

/* The shared expert, added into `out`: two matvecs, the silu product, the down
 * projection, then the one scalar gate the branch needs. */
static void moe_shared(qw4_state *s, int l, const float *xn, float *out)
{
    const qw4_config *c = &s->m->cfg;
    const qw4_layer *L = &s->m->layers[l];
    int ff = c->moe_ff, j;

    if (fuse_gu_on())
        matvec_gateup(s->gate, s->up, &L->sh_gate, &L->sh_up, xn, 0, ff);
    else {
        qw4_matvec(s->gate, &L->sh_gate, xn);
        qw4_matvec(s->up, &L->sh_up, xn);
    }
    if (!(fuse_gu_on() && siluep_on()))
        for (j = 0; j < ff; j++) s->gate[j] = silu(s->gate[j]) * s->up[j];
    qw4_matvec(s->proj, &L->sh_down, s->gate);
    /* the shared expert has its own sigmoided gate: one scalar per token from a
     * [n_embd] vector, applied to the whole shared-expert output. Without it the
     * shared branch is always fully on, which is a different function. */
    if (L->sh_gate_inp) {
        float g = 0.0f;
        for (j = 0; j < c->n_embd; j++) g += xn[j] * L->sh_gate_inp[j];
        g = sigmoid(g);
        for (j = 0; j < c->n_embd; j++) s->proj[j] *= g;
    }
    g_kern.vec_add(out, s->proj, c->n_embd);
}

/* One routed expert, scaled by its routing weight and accumulated into `out`. */
static void moe_expert(qw4_state *s, int l, const float *xn, int e, float w, float *out)
{
    const qw4_config *c = &s->m->cfg;
    const qw4_layer *L = &s->m->layers[l];
    const qw4_mat *mg = &L->e_gate, *mu = &L->e_up, *md = &L->e_down;
    int ff = c->moe_ff, ne = c->n_expert, col = 0, dcol = 0, j;
    qw4_mat cg, cu, cd;

    /* Clamp before the id is used: col/dcol below are computed from e, so a
     * guard placed after them would leave the offsets pointing outside the
     * tensor while the clamp looked reassuring. */
    if (e < 0 || e >= ne) e = 0;
    if (s->ec && s->ec[l] && qw4_ecache_get(s->ec[l], e, &cg, &cu, &cd)) {
        mg = &cg; mu = &cu; md = &cd;
    } else {
        col = e * ff;
        dcol = e * c->n_embd;
    }
    if (fuse_gu_on())
        matvec_gateup(s->gate, s->up, mg, mu, xn, col, ff);
    else {
        qw4_matvec_ex(s->gate, mg, xn, col, col + ff);
        qw4_matvec_ex(s->up, mu, xn, col, col + ff);
    }
    if (!(fuse_gu_on() && siluep_on()))
        for (j = 0; j < ff; j++) s->gate[j] = silu(s->gate[j]) * s->up[j];
    qw4_matvec_ex(s->proj, md, s->gate, dcol, dcol + c->n_embd);
    for (j = 0; j < c->n_embd; j++) out[j] += w * s->proj[j];
}

/* One switch for the slab prefetch, so it can be A/B'd without a rebuild. */
/* QW4_PREFETCH: unset = the platform default, union = hint every routed expert
 * once per chunk in one batched call, 1 = the two-group lookahead, 0 = no hints.
 * Union is the default on Windows, where it was measured: -21% wall at 9.4 GB
 * free and -9.7% with free RAM held at 2 GB, where the union (6.5 GB a chunk)
 * does not fit and thrashing was the thing to rule out. POSIX keeps the
 * lookahead: there the union is ~250 sequential madvise calls a layer a chunk, a
 * path nobody has timed, and a batch that is free on Windows is not free there. */
static int g_prefetch = -2;
static int prefetch_mode(void)
{
    if (g_prefetch == -2) {
        const char *e = getenv("QW4_PREFETCH");
        if (!e || !e[0]) {
#ifdef _WIN32
            g_prefetch = 2;
#else
            g_prefetch = 1;
#endif
        } else if (e[0] == '0') g_prefetch = 0;
        else if (e[0] == '1') g_prefetch = 1;
        else g_prefetch = 2;
    }
    return g_prefetch;
}
static int prefetch_on(void) { return prefetch_mode() != 0; }

static void prefetch_experts(qw4_state *s, int l, const int *ids, int n)
{
    if (!prefetch_on() || (s->ec && s->ec[l])) return;
    {
        const qw4_layer *L = &s->m->layers[l];
        int ff = s->m->cfg.moe_ff, ne = s->m->cfg.n_embd, nex = s->m->cfg.n_expert, i;
        for (i = 0; i < n; i++) {
            int e = ids[i];
            if (e < 0 || e >= nex) e = 0;
            qw4_prefetch_rows(&L->e_gate, e * ff, (e + 1) * ff);
            qw4_prefetch_rows(&L->e_up, e * ff, (e + 1) * ff);
            qw4_prefetch_rows(&L->e_down, e * ne, (e + 1) * ne);
        }
    }
}

static void moe_forward(qw4_state *s, int l)
{
    const qw4_config *c = &s->m->cfg;
    route top[32];
    int k = moe_route(s, l, s->xn, top), i;

    memset(s->moe_out, 0, (size_t)c->n_embd * 4);
    moe_shared(s, l, s->xn, s->moe_out);

    /* No slab prefetch here, on purpose: with one token there is no compute to
     * overlap it with, and starting 24 read ranges at once measured *slower*
     * than faulting them in turn (5.27 -> 4.22 tok/s, three interleaved rounds).
     * The chunk path, where a group's compute hides the next group's reads, is
     * where the same call measured 32% faster. */

    /* Routed experts. Start every slab the token needs at once: on a model that
     * does not fit in RAM these reads are most of the wall time, and issuing
     * them serially used one drive queue while the pool idled. This is I/O
     * scheduling, not arithmetic, so it stays in C (R2 puts I/O outside the
     * hot-path mandate). */
    if (s->ec && s->ec[l]) {
        int ids[32];
        for (i = 0; i < k; i++) ids[i] = top[i].e;
        qw4_ecache_prefetch(s->ec[l], k, ids);
    }

    for (i = 0; i < k; i++) moe_expert(s, l, s->xn, top[i].e, top[i].w, s->moe_out);
}

/* ---------------- gated residual + ngram ---------------- */
static void gated_residual(qw4_state *s, int l)
{
    const qw4_config *c = &s->m->cfg;
    const qw4_layer *L = &s->m->layers[l];
    int b, i;
    if (!L->gr_u.p || c->gr_branches <= 0) return;
    for (b = 0; b < c->gr_branches; b++) {
        int rank = L->gr_u.rows / (c->gr_branches > 0 ? c->gr_branches : 1);
        qw4_matvec_ex(s->grtmp, &L->gr_u, s->xn, b * rank, (b + 1) * rank);
        for (i = 0; i < rank; i++) s->grtmp[i] = silu(s->grtmp[i]);
        qw4_matvec_ex(s->proj, &L->gr_v, s->grtmp, b * c->n_embd, (b + 1) * c->n_embd);
        if (L->gr_g.p) {
            qw4_matvec_ex(s->gate, &L->gr_g, s->xn, b * c->n_embd, (b + 1) * c->n_embd);
            for (i = 0; i < c->n_embd; i++)
                s->x[i] += sigmoid(s->gate[i]) * s->proj[i];
        } else {
            for (i = 0; i < c->n_embd; i++) s->x[i] += s->proj[i];
        }
    }
}

static void ngram_add(qw4_state *s)
{
    const qw4_model *m = s->m;
    const qw4_config *c = &m->cfg;
    uint64_t h, base;
    int i, r;
    if (!m->ngram.p || m->ngram_vocab == 0 || !s->use_ngram) return;
    {
        int t1 = s->pos >= 1 ? s->hist[s->pos - 1] : 0;
        int t2 = s->pos >= 2 ? s->hist[s->pos - 2] : 0;
        h = (uint64_t)(uint32_t)t1 * 1000003u ^ (uint64_t)(uint32_t)t2 * 2654435761u;
        h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
        base = (h % m->ngram_vocab) * (uint64_t)c->ngram_rows;
    }
    /* The n-gram table is the second huge tensor in this architecture (tens of
     * GB in the released sizes). The rows are contiguous, so ask the OS for the
     * whole window at once instead of taking one fault per row. */
    {
        size_t rb = 0;
        switch (m->ngram.dtype) {
        case QT_F32: rb = (size_t)m->ngram.cols * 4u; break;
        case QT_F16: rb = (size_t)m->ngram.cols * 2u; break;
        case QT_Q8:  rb = (size_t)(m->ngram.cols / 32) * QT_Q8_BYTES; break;
        case QT_Q4:  rb = (size_t)(m->ngram.cols / 32) * QT_Q4_BYTES; break;
        case QT_Q8H: rb = (size_t)(m->ngram.cols / 32) * QT_Q8H_BYTES; break;
        case QT_Q4H: rb = (size_t)(m->ngram.cols / 32) * QT_Q4H_BYTES; break;
        default:     break;
        }
        if (rb && base < (uint64_t)m->ngram.rows) {
            uint64_t rows = (uint64_t)c->ngram_rows;
            if (base + rows > (uint64_t)m->ngram.rows) rows = (uint64_t)m->ngram.rows - base;
            if (rows * rb > (size_t)8u << 20) rows = ((size_t)8u << 20) / rb;
            qw4_prefetch_mem(m->ngram.p + base * rb, (size_t)rows * rb);
        }
    }
    for (r = 0; r < c->ngram_rows; r++) {
        uint64_t row = base + (uint64_t)r;
        if (row >= (uint64_t)m->ngram.rows) break;
        qw4_dequant_row(s->ngbuf, &m->ngram, (int)row);
        for (i = 0; i < c->n_embd; i++) s->x[i] += s->ngbuf[i] / (float)c->ngram_rows;
    }
}

/* ---------------- full forward, wide residual ---------------- */
/* qwen4exp keeps hc streams of the hidden state and replaces every layer norm
 * with a hyper-connection mixer. Two mixers per block: one feeds the token
 * mixer, one feeds the MoE; the block output goes back into every stream with
 * its own weight. The final mixer is the output norm. */
/* Per-layer embedding. Each token hashes 8 bigram and 8 trigram ids into a 14 GB
 * row table; those rows form one 2048-float embedding, which is projected to one
 * shared value vector and one key per stream. The normalised stream gates the
 * value (sigmoid of sign(sqrt(|s|))), and a dilated depthwise conv of the gated
 * value is added on top, so the result is gated_value + conv(gated_value). */
static void ple_apply(qw4_state *s, int l)
{
    const qw4_model *m = s->m;
    const qw4_config *c = &m->cfg;
    const qw4_layer *L = &m->layers[l];
    int n_embd = c->n_embd, hc = s->hc, hd = s->hc_dim;
    int ngram = c->ple_ngram > 1 ? c->ple_ngram : 3;
    int per = c->ple_heads / (ngram - 1);
    int t = s->pos, n, j, h, st, i, prev_eos = -1;

    if (!m->ple_table.p || !L->ple_key.p || per <= 0 || hc <= 0) return;

    /* an n-gram window never reaches past an eos: those positions read eos */
    for (i = 0; i < t; i++) if ((uint32_t)s->hist[i] == m->token_eos) prev_eos = i;

    memset(s->ple_emb, 0, (size_t)c->ple_heads * (size_t)c->ple_head_dim * 4);
    for (n = 2; n <= ngram; n++) {
        int64_t mixed = 0;
        for (j = 0; j < n; j++) {
            int src = t - j;
            uint32_t tok = (src < 0 || (j > 0 && src <= prev_eos)) ? m->token_eos
                                                                   : (uint32_t)s->hist[src];
            uint64_t h64 = (uint64_t)tok * m->ple_mult[j];
            if (j == 0) mixed = (int64_t)h64;
            else mixed ^= (int64_t)h64;
        }
        for (h = 0; h < per; h++) {
            int hi = (n - 2) * per + h;
            uint64_t sz = m->ple_size[hi];
            int64_t r, row;
            if (!sz) continue;
            r = mixed % (int64_t)sz;
            if (r < 0) r += (int64_t)sz;      /* torch.remainder floors */
            row = (int64_t)m->ple_off[hi] + r;
            if (row < 0 || row >= m->ple_table.rows) continue;
            qw4_dequant_row(s->ple_emb + (size_t)hi * c->ple_head_dim, &m->ple_table, (int)row);
        }
    }

    qw4_matvec(s->ple_k, &L->ple_key, s->ple_emb);
    qw4_matvec(s->ple_v, &L->ple_value, s->ple_emb);

    for (st = 0; st < hc; st++) {
        size_t off = (size_t)st * n_embd;
        float dot, g, mag;
        g_kern.rmsnorm(s->ple_n + off, s->ple_k + off, L->ple_norm_key + off, n_embd, c->rms_eps);
        g_kern.rmsnorm(s->ple_q + off, s->res + off, L->ple_norm_query + off, n_embd, c->rms_eps);
        dot = g_kern.dot_f32(s->ple_n + off, s->ple_q + off, n_embd) / qw4_sqrtf((float)n_embd);
        mag = dot < 0 ? -dot : dot;
        if (mag < 1e-6f) mag = 1e-6f;
        g = qw4_sqrtf(mag);
        g = sigmoid(dot < 0 ? -g : g);
        for (i = 0; i < n_embd; i++) s->ple_g[off + i] = g * s->ple_v[i];
    }
    for (st = 0; st < hc; st++) {
        size_t off = (size_t)st * n_embd;
        g_kern.rmsnorm(s->ple_n + off, s->ple_g + off, L->ple_norm_conv + off, n_embd, c->rms_eps);
    }
    memmove(s->ple_hist + hd, s->ple_hist, (size_t)(PLE_HIST - 1) * hd * 4);
    memcpy(s->ple_hist, s->ple_n, (size_t)hd * 4);

    /* causal depthwise conv, zero-padded before the first frame: out[t] sees
     * frames t, t-ngram, t-2*ngram, t-3*ngram, oldest tap last */
    for (i = 0; i < hd; i++) {
        float acc = 0.0f;
        for (j = 0; j < 4; j++)
            acc += L->ple_conv1d[(size_t)i * 4 + (size_t)(3 - j)] *
                   s->ple_hist[(size_t)(j * ngram) * hd + i];
        /* the reference adds BOTH terms: output = gated_value +
         * silu(conv(normed gated_value)) (HF Qwen4MoeTextPLELayer.forward;
         * llama.cpp qwen4exp returns hidden + gated + conv_out). Dropping
         * the gated value was worth a wrong PLE contribution on every
         * token the PLE layer touches. */
        s->res[i] += s->ple_g[i] + silu(acc);
    }
}

/* Bytes behind a weight matrix. */
static size_t mat_bytes_(const qw4_mat *m)
{
    if (!m || !m->p || m->rows <= 0 || m->cols <= 0) return 0;
    switch (m->dtype) {
    case QT_F32: return (size_t)m->rows * (size_t)m->cols * 4u;
    case QT_F16: return (size_t)m->rows * (size_t)m->cols * 2u;
    case QT_Q8:  return (size_t)m->rows * (size_t)(m->cols / QT_Q8_BLOCK) * QT_Q8_BYTES;
    case QT_Q4:  return (size_t)m->rows * (size_t)(m->cols / QT_Q4_BLOCK) * QT_Q4_BYTES;
    case QT_Q8H: return (size_t)m->rows * (size_t)(m->cols / QT_Q8_BLOCK) * QT_Q8H_BYTES;
    case QT_Q4H: return (size_t)m->rows * (size_t)(m->cols / QT_Q4_BLOCK) * QT_Q4H_BYTES;
    default:     return 0;
    }
}

/* Copy one weight matrix out of the file mapping into RAM, once.
 *
 * This is the answer to "we have 15.6 GB and read 1.7 GB per token". About 1 GB
 * of the model — every attention/GDN projection, the shared expert, the router
 * and the LM head — is read in full on *every* token, while 760 MB of freshly
 * routed expert slabs arrive between layers and push those same pages out of the
 * page cache. The mixer then pulls them back in at file speed, which the profile
 * shows as 89 ms of attention plus 22 ms of head for 954 MB, about 8 GB/s, when
 * the same bytes in DRAM should cost a quarter of that.
 *
 * Copying costs 1 GB of RAM and one memcpy at load; after that those tensors are
 * never faulted again, and the page cache is left to the expert stream that
 * actually needs it. The PLE table (14 GB, 16 rows a token) and the 24 GB of
 * expert slabs are deliberately not pinned — they do not fit and do not repeat. */
static size_t pin_mat(qw4_mat *m)
{
    size_t n = mat_bytes_(m);
    void *d;
    if (n == 0) return 0;
    d = malloc(n);
    if (!d) return 0;
    memcpy(d, m->p, n);
    m->p = (const uint8_t *)d;
    return n;
}

/* mode 0: nothing (the default), 1: the LM head only, 2: every non-expert
 * weight. The default is 0 because unset QW4_PIN leaves `mode` at 0 and the
 * function returns before pinning anything - so every published tok/s figure
 * in this repo is mode 0, unpinned. Mode 1 is an opt-in arm that was measured;
 * it is not the shipping configuration and was never anyone's headline number.
 * The three were measured against each other, and the answer was not what the
 * mechanism suggested:
 *
 *   head only   4.30-4.63 tok/s   head 22 ms -> 3.7 ms, MoE unchanged
 *   everything  1.63-1.76 tok/s   head 3.7 ms, but MoE 163 ms -> 509 ms
 *   nothing     4.30-4.63 tok/s   head 22 ms
 *
 * Copying the head removes its own fault cost - the head phase drops 22 -> 3.7
 * ms - but it does not move the token time: head-only and nothing both read
 * 4.30-4.63 tok/s. The saving is absorbed elsewhere and the absorber is
 * unidentified (the row in docs/experiments.md says the same; do not read this
 * comment as "pinning the head pays"). Copying the other 714 MB is worse: those
 * pages were already being served from the page cache, and taking a gigabyte
 * away from it costs the expert stream three times more than the copy saves.
 * RAM is already doing useful work. */
int qw4_model_pin_hot(qw4_model *m)
{
    size_t total = 0;
    int l, mode = 0;
    const char *e = getenv("QW4_PIN");
    if (e) mode = atoi(e);
    if (!m || m->cfg.n_layer <= 0 || mode <= 0) return 0;

    total += pin_mat(&m->lm_head);
    if (mode < 2) return (int)(total >> 20);

    for (l = 0; l < m->cfg.n_layer; l++) {
        qw4_layer *L = &m->layers[l];
        total += pin_mat(&L->qk);      total += pin_mat(&L->v);
        total += pin_mat(&L->a);       total += pin_mat(&L->b);
        total += pin_mat(&L->z);       total += pin_mat(&L->out);
        total += pin_mat(&L->wq);      total += pin_mat(&L->wkv);
        total += pin_mat(&L->wo);      total += pin_mat(&L->wq_idx);
        total += pin_mat(&L->wk_idx);  total += pin_mat(&L->router);
        total += pin_mat(&L->sh_gate); total += pin_mat(&L->sh_up);
        total += pin_mat(&L->sh_down); total += pin_mat(&L->ple_key);
        total += pin_mat(&L->ple_value);
    }
    return (int)(total >> 20);
}

static int forward_hc(qw4_state *s, int token, float **logits, int head)
{
    const qw4_model *m = s->m;
    const qw4_config *c = &m->cfg;
    int l, s_i;
    int n_embd = c->n_embd, hc = s->hc;
    double tw = ph_t0(s), t;

    if (s->pos >= s->n_ctx) return -1;
    s->hist[s->pos] = token;
    if (token < 0 || token >= m->tok_embd.rows) return -2;

    qw4_dequant_row(s->x, &m->tok_embd, token);
    for (s_i = 0; s_i < hc; s_i++)
        memcpy(s->res + (size_t)s_i * n_embd, s->x, (size_t)n_embd * 4);

    for (l = 0; l < c->n_layer; l++) {
        const qw4_layer *L = &m->layers[l];

        t = ph_t0(s);
        if (l == c->ple_layer) ple_apply(s, l);
        ph_close(s, PH_PLE, t);

        t = ph_t0(s);
        qw4_hc_mix(s->xn, s->inject, s->res, &L->hc_attn, n_embd, hc, c->rms_eps,
                   s->hc_scratch);
        ph_close(s, PH_MIX, t);

        t = ph_t0(s);
        if (L->is_linear) gdn_forward(s, l);
        else sa_forward(s, l);
        ph_close(s, PH_ATTN, t);

        t = ph_t0(s);
        qw4_hc_combine(s->res, s->proj, s->inject, n_embd, hc);
        qw4_hc_mix(s->xn, s->inject, s->res, &L->hc_ffn, n_embd, hc, c->rms_eps,
                   s->hc_scratch);
        ph_close(s, PH_MIX, t);

        /* moe_forward fills s->moe_out, and the combine below consumes it:
         * the two must stay in this order (71c7136 grouped the combines
         * together and silently dropped the MoE result on the floor). */
        t = ph_t0(s);
        moe_forward(s, l);
        ph_close(s, PH_MOE, t);

        t = ph_t0(s);
        qw4_hc_combine(s->res, s->moe_out, s->inject, n_embd, hc);
        ph_close(s, PH_MIX, t);
    }

    qw4_hc_mix(s->xn, NULL, s->res, &m->hc_head, n_embd, hc, c->rms_eps, s->hc_scratch);
    {   /* QW4_DUMP_HIDDEN=<path>: exact pre-head hidden (this s->xn is the
         * vector lm_head consumes below), f32 records, head=1 calls only. */
        static FILE *hdump;
        static int htried;
        if (!htried) {
            const char *hp;
            htried = 1;
            hp = getenv("QW4_DUMP_HIDDEN");
            if (hp) hdump = fopen(hp, "wb");
        }
        if (hdump && head) fwrite(s->xn, sizeof(float), (size_t)n_embd, hdump);
    }
    t = ph_t0(s);
    if (head) qw4_matvec(s->logits, &m->lm_head, s->xn);
    ph_close(s, PH_HEAD, t);
    if (s->phase_on) { s->ph_wall_ms += qw4_time_ms() - tw; s->ph_tokens++; }
    s->pos++;
    if (logits) *logits = head ? s->logits : NULL;
    return 0;
}

/* ---------------- full forward ---------------- */
/* head = 0 runs the whole stack except the output projection. That projection
 * is 545 MB of q8 weights -- a quarter of a token's traffic -- and only the
 * last token of a prompt is ever sampled, so prefill skips it for the rest. */
static int qw4_forward_opts(qw4_state *s, int token, float **logits, int head)
{
    const qw4_model *m = s->m;
    const qw4_config *c = &m->cfg;
    int l;
    double tw, t;

    if (c->hc > 0) return forward_hc(s, token, logits, head);
    tw = ph_t0(s);

    if (s->pos >= s->n_ctx) return -1;
    s->hist[s->pos] = token;

    if (token < 0 || token >= m->tok_embd.rows) return -2;
    qw4_dequant_row(s->x, &m->tok_embd, token);

    for (l = 0; l < c->n_layer; l++) {
        const qw4_layer *L = &m->layers[l];
        t = ph_t0(s);
        norm_to(s->xn, s->x, L->attn_norm, c->n_embd, c->rms_eps);
        ph_close(s, PH_REST, t);

        t = ph_t0(s);
        if (L->is_linear) gdn_forward(s, l);
        else sa_forward(s, l);
        ph_close(s, PH_ATTN, t);

        t = ph_t0(s);
        g_kern.vec_add(s->x, s->proj, c->n_embd);
        if (c->ngram_layer >= 0 && l == c->ngram_layer) ngram_add(s);
        norm_to(s->xn, s->x, L->ffn_norm, c->n_embd, c->rms_eps);
        ph_close(s, PH_REST, t);

        t = ph_t0(s);
        moe_forward(s, l);
        ph_close(s, PH_MOE, t);

        t = ph_t0(s);
        g_kern.vec_add(s->x, s->moe_out, c->n_embd);
        gated_residual(s, l);
        ph_close(s, PH_REST, t);
    }

    t = ph_t0(s);
    norm_to(s->xn, s->x, (const float *)m->out_norm.p, c->n_embd, c->rms_eps);
    ph_close(s, PH_REST, t);
    t = ph_t0(s);
    if (head) qw4_matvec(s->logits, &m->lm_head, s->xn);
    ph_close(s, PH_HEAD, t);
    if (s->phase_on) { s->ph_wall_ms += qw4_time_ms() - tw; s->ph_tokens++; }
    s->pos++;
    if (logits) *logits = head ? s->logits : NULL;
    return 0;
}

int qw4_forward(qw4_state *s, int token, float **logits)
{
    return qw4_forward_opts(s, token, logits, 1);
}

int qw4_forward_prefill(qw4_state *s, int token)
{
    return qw4_forward_opts(s, token, NULL, 0);
}

/* ---------------- batched prefill ---------------- */
/* Layer-major prefill.
 *
 * Attention and the GDN recurrence stay token-serial: they carry state and
 * causality, and their weights are the RAM-resident ~714 MB, not the stream.
 * The MoE is position-independent, so a chunk of prompt tokens is routed first
 * and then executed expert by expert: each expert's three slabs (1.9 MB) are
 * read once for every token in the chunk that chose it, and come out in expert
 * order instead of routing order. That sharing is the only reason prefill can
 * beat decode at all -- both read 760 MiB of expert slabs per token, and decode
 * has no second token to share them with.
 *
 * The size of the win is geometry, not tuning: a chunk of B tokens touches
 * min(union, 256) of the 256 experts per layer, and that union fills up fast.
 * B=8 averages ~30 distinct experts for 64 draws, so experts are read twice
 * instead of eight times; B=128 touches ~250 of 256, so the whole expert set is
 * read once for 128 tokens. A five-token prompt draws 40 slots from 256 and
 * shares almost nothing -- short prompts cannot be made much faster this way.
 *
 * Returns the number of tokens consumed, or -1 if the path cannot run here, in
 * which case the caller must use qw4_forward per token. */
typedef struct {
    float *slots;            /* per token: res[hc*n_embd] | xn | inject | moe_out */
    size_t per;              /* floats per slot */
    route *rt;
    int   *cnt, *start, *ptok;
    float *pw;
    float *gxb;              /* gathered activations, one row per token */
    float *ggb, *gub, *gob;  /* gate / up / down results */
    float *sdm;              /* shared-expert down result */
    float *hxn, *hlo, *hgate; /* batched hc_mix workspace, one row per token */
    float *w_gqk, *w_gv, *w_ga, *w_gb, *w_gz, *w_gout, *w_proj; /* batched GDN */
    float *w_sqg, *w_sq, *w_sgate, *w_skv, *w_sidxq, *w_sidxk, *w_so; /* batched SA */
    int b, hc, ne, ff, k, nex, rank;   /* nex = experts, ne = n_embd: not the same thing */
    int qk_dim, v_dim, gab_rows;
    int sq_dim, kv_tot, idxq_dim, idxk_dim;
    /* ranges for the union-wide prefetch: three per expert, 256 experts */
    const void *pf_ptr[3 * 256];
    size_t      pf_len[3 * 256];
} pref_sc;

static void bind_slot(qw4_state *s, float *slot, int hc, int ne)
{
    s->res = slot;
    s->xn = slot + (size_t)hc * (size_t)ne;
    s->inject = s->xn + ne;
    s->moe_out = s->inject + ne;
}

/* Batched hc_mix over the chunk: the two projections (down_inject, up) are
 * the same matvec_multi shape as the MoE chunk -- weight rows read once
 * per chunk instead of once per token, activations per token. The norm,
 * silu and sigmoid-mix remainders are per-token and stay in loops. Same
 * dots per (token,row) as qw4_hc_mix, so output is identical. */
static void hc_mix_batch(qw4_state *s, pref_sc *q, const qw4_hc *h)
{
    const qw4_config *c = &s->m->cfg;
    int ne = q->ne, hc = q->hc, b = q->b, rank = q->rank;
    int hd = ne * hc, i, st, j;
    float inv = 1.0f / (float)hc;

    for (i = 0; i < b; i++) {
        float *res = q->slots + (size_t)i * q->per;
        float *xnh = q->hxn + (size_t)i * hd;
        for (st = 0; st < hc; st++)
            g_kern.rmsnorm(xnh + (size_t)st * ne, res + (size_t)st * ne,
                           h->norm + (size_t)st * ne, ne, c->rms_eps);
    }
    qw4_matvec_multi(q->hlo, (size_t)(rank + hc), &h->down_inject,
                     q->hxn, (size_t)hd, b, 0, rank + hc);
    for (i = 0; i < b; i++) {
        float *lo = q->hlo + (size_t)i * (rank + hc);
        float *inject = q->slots + (size_t)i * q->per + (size_t)hc * ne + ne;
        for (j = 0; j < rank; j++) lo[j] = silu(lo[j] * inv);
        for (st = 0; st < hc; st++) inject[st] = 2.0f * sigmoid(lo[rank + st] * inv);
    }
    qw4_matvec_multi(q->hgate, (size_t)hd, &h->up,
                     q->hlo, (size_t)(rank + hc), b, 0, hd);
    for (i = 0; i < b; i++) {
        float *mixed = q->slots + (size_t)i * q->per + (size_t)hc * ne;
        float *xnh = q->hxn + (size_t)i * hd;
        float *gate = q->hgate + (size_t)i * hd;
        memset(mixed, 0, (size_t)ne * sizeof(float));
        for (st = 0; st < hc; st++)
            for (j = 0; j < ne; j++)
                mixed[j] += xnh[(size_t)st * ne + j] * sigmoid(gate[(size_t)st * ne + j]);
        for (j = 0; j < ne; j++) mixed[j] *= inv;
    }
}

/* Batched GDN projections for prefill: qk/v/a/b/z are pure functions of
 * each token's xn, so they take the same one-row-pass-per-chunk shape as
 * the MoE. The recurrence (conv history, delta state) stays per token in
 * order -- gdn_recur over rebound per-token buffers. */
static void gdn_project_batch(qw4_state *s, pref_sc *q, const qw4_layer *L)
{
    const float *xbase = q->slots + (size_t)q->hc * q->ne;
    int b = q->b;
    (void)s;
    qw4_matvec_multi(q->w_gqk, (size_t)q->qk_dim, &L->qk, xbase, q->per, b, 0, L->qk.rows);
    qw4_matvec_multi(q->w_gv, (size_t)q->v_dim, &L->v, xbase, q->per, b, 0, L->v.rows);
    qw4_matvec_multi(q->w_ga, (size_t)q->gab_rows, &L->a, xbase, q->per, b, 0, L->a.rows);
    qw4_matvec_multi(q->w_gb, (size_t)q->gab_rows, &L->b, xbase, q->per, b, 0, L->b.rows);
    qw4_matvec_multi(q->w_gz, (size_t)q->v_dim, &L->z, xbase, q->per, b, 0, L->z.rows);
}

static void gdn_out_batch(pref_sc *q, const qw4_layer *L)
{
    qw4_matvec_multi(q->w_proj, (size_t)q->ne, &L->out,
                     q->w_gout, (size_t)q->v_dim, q->b, 0, L->out.rows);
}

/* Batched SA projections for prefill (wq/wkv/indexer from each token's
 * xn); the recurrence (norms, rope, KV write, indexer, attention) stays
 * per token in order. */
static void sa_project_batch(qw4_state *s, pref_sc *q, const qw4_layer *L)
{
    const qw4_config *c = &s->m->cfg;
    const float *xbase = q->slots + (size_t)q->hc * q->ne;
    int b = q->b, i, h, hd = c->head_dim;
    if (c->qq_gate) {
        qw4_matvec_multi(q->w_sqg, (size_t)(2 * q->sq_dim), &L->wq,
                         xbase, q->per, b, 0, L->wq.rows);
        for (i = 0; i < b; i++) {
            float *src = q->w_sqg + (size_t)i * 2 * q->sq_dim;
            float *dstq = q->w_sq + (size_t)i * q->sq_dim;
            float *dstg = q->w_sgate + (size_t)i * q->sq_dim;
            for (h = 0; h < c->n_q_heads; h++) {
                memcpy(dstq + (size_t)h * hd, src + (size_t)h * 2 * hd, (size_t)hd * 4);
                memcpy(dstg + (size_t)h * hd, src + (size_t)h * 2 * hd + hd, (size_t)hd * 4);
            }
        }
    } else {
        qw4_matvec_multi(q->w_sq, (size_t)q->sq_dim, &L->wq,
                         xbase, q->per, b, 0, L->wq.rows);
    }
    qw4_matvec_multi(q->w_skv, (size_t)q->kv_tot, &L->wkv, xbase, q->per, b, 0, L->wkv.rows);
    qw4_matvec_multi(q->w_sidxq, (size_t)q->idxq_dim, &L->wq_idx, xbase, q->per, b, 0, L->wq_idx.rows);
    qw4_matvec_multi(q->w_sidxk, (size_t)q->idxk_dim, &L->wk_idx, xbase, q->per, b, 0, L->wk_idx.rows);
}

static void sa_out_batch(pref_sc *q, const qw4_layer *L)
{
    qw4_matvec_multi(q->w_proj, (size_t)q->ne, &L->wo,
                     q->w_so, (size_t)q->sq_dim, q->b, 0, L->wo.rows);
}

/* The whole routed set for one chunk, hinted before the expert loop starts.
 * Issuing the union up front lets the drive work on it while the CPU is still
 * in the shared expert; the lookahead below only ever has two groups in flight,
 * and each group is ~2 MB, so a 2.5 GB/s drive is fed by hand. */
static void prefetch_union(qw4_state *s, int l, pref_sc *q)
{
    const qw4_layer *L = &s->m->layers[l];
    size_t rgb, rbu, rbd;
    int e, n = 0, cap = (int)(sizeof(q->pf_ptr) / sizeof(q->pf_ptr[0]));
    if (s->ec && s->ec[l]) return;      /* the cache path reads for itself */
    rgb = qw4_row_bytes(&L->e_gate);
    rbu = qw4_row_bytes(&L->e_up);
    rbd = qw4_row_bytes(&L->e_down);
    if (!rgb || !rbu || !rbd) return;
    for (e = 0; e < q->nex && n + 3 <= cap; e++) {
        if (q->start[e] >= q->start[e + 1]) continue;
        q->pf_ptr[n] = L->e_gate.p + (size_t)e * (size_t)q->ff * rgb;
        q->pf_len[n++] = (size_t)q->ff * rgb;
        q->pf_ptr[n] = L->e_up.p + (size_t)e * (size_t)q->ff * rbu;
        q->pf_len[n++] = (size_t)q->ff * rbu;
        q->pf_ptr[n] = L->e_down.p + (size_t)e * (size_t)q->ne * rbd;
        q->pf_len[n++] = (size_t)q->ne * rbd;
    }
    if (n) qw4_prefetch_many(q->pf_ptr, q->pf_len, n);
}

static void prefill_moe_chunk(qw4_state *s, int l, pref_sc *q)
{
    const qw4_layer *L = &s->m->layers[l];
    int ne = q->ne, nex = q->nex, ff = q->ff, hc = q->hc, b = q->b, i, j, e, p;
    size_t per = q->per;
    size_t xoff = (size_t)hc * (size_t)ne;
    size_t moff = xoff + 2 * (size_t)ne;
    /* One routed expert's three tensors, for the byte count below */
    size_t slab_bytes = (size_t)ff * qw4_row_bytes(&L->e_gate) +
                        (size_t)ff * qw4_row_bytes(&L->e_up) +
                        (size_t)ne * qw4_row_bytes(&L->e_down);
    if (s->phase_on) s->pf_layers++;

    for (i = 0; i < b; i++) memset(q->slots + (size_t)i * per + moff, 0, (size_t)ne * 4);

    /* Shared expert over the whole chunk: three row passes instead of 3*b. */
    qw4_matvec_multi(q->gxb, (size_t)ff, &L->sh_gate, q->slots + xoff, per, b, 0, ff);
    qw4_matvec_multi(q->ggb, (size_t)ff, &L->sh_up, q->slots + xoff, per, b, 0, ff);
    for (i = 0; i < b; i++) {
        float *g = q->gxb + (size_t)i * ff, *u = q->ggb + (size_t)i * ff;
        for (j = 0; j < ff; j++) g[j] = silu(g[j]) * u[j];
    }
    qw4_matvec_multi(q->sdm, (size_t)ne, &L->sh_down, q->gxb, (size_t)ff, b, 0, ne);
    for (i = 0; i < b; i++) {
        float *xn = q->slots + (size_t)i * per + xoff;
        float *out = q->slots + (size_t)i * per + moff;
        float *sd = q->sdm + (size_t)i * ne;
        float g = 1.0f;
        if (L->sh_gate_inp) {
            float d = 0.0f;
            for (j = 0; j < ne; j++) d += xn[j] * L->sh_gate_inp[j];
            g = sigmoid(d);
        }
        for (j = 0; j < ne; j++) out[j] += g * sd[j];
    }

    /* Bucket (token, expert, weight) by expert: a counting sort over 256 ids.
     * Grouping is the whole point -- it is what turns b reads of a slab into
     * one, and it sorts the reads into expert order on the way. */
    memset(q->cnt, 0, (size_t)(nex + 1) * sizeof(int));
    for (i = 0; i < b; i++)
        for (j = 0; j < q->k; j++) {
            e = q->rt[(size_t)i * 32 + j].e;
            if (e < 0 || e >= nex) e = 0;
            q->cnt[e]++;
        }
    q->start[0] = 0;
    for (e = 0; e < nex; e++) q->start[e + 1] = q->start[e] + q->cnt[e];
    memcpy(q->cnt, q->start, (size_t)nex * sizeof(int));
    for (i = 0; i < b; i++)
        for (j = 0; j < q->k; j++) {
            e = q->rt[(size_t)i * 32 + j].e;
            if (e < 0 || e >= nex) e = 0;
            p = q->cnt[e]++;
            q->ptok[p] = i;
            q->pw[p] = q->rt[(size_t)i * 32 + j].w;
        }

    if (prefetch_mode() == 2) prefetch_union(s, l, q);

    for (e = 0; e < nex; e++) {
        const qw4_mat *mg = &L->e_gate, *mu = &L->e_up, *md = &L->e_down;
        qw4_mat cg, cu, cd;
        int s0 = q->start[e], s1 = q->start[e + 1], col = 0, dcol = 0, nt = s1 - s0;
        if (nt <= 0) continue;
        if (s->phase_on) { s->pf_union++; s->pf_union_bytes += (double)slab_bytes; }
        /* Keep the drive busy: the next two non-empty groups start their reads
         * while this one is computed. */
        if (prefetch_mode() == 1 && !(s->ec && s->ec[l])) {
            int look, seen = 0;
            for (look = e + 1; look < nex && seen < 2; look++) {
                if (q->start[look] < q->start[look + 1]) {
                    int ids[1];
                    ids[0] = look;
                    prefetch_experts(s, l, ids, 1);
                    seen++;
                }
            }
        }
        if (s->ec && s->ec[l] && qw4_ecache_get(s->ec[l], e, &cg, &cu, &cd)) {
            mg = &cg; mu = &cu; md = &cd;
        } else {
            col = e * ff;
            dcol = e * ne;
        }
        for (p = s0; p < s1; p++)
            memcpy(q->gxb + (size_t)(p - s0) * ne,
                   q->slots + (size_t)q->ptok[p] * per + xoff, (size_t)ne * 4);
        qw4_matvec_multi(q->ggb, (size_t)ff, mg, q->gxb, (size_t)ne, nt, col, col + ff);
        qw4_matvec_multi(q->gub, (size_t)ff, mu, q->gxb, (size_t)ne, nt, col, col + ff);
        for (i = 0; i < nt; i++) {
            float *g = q->ggb + (size_t)i * ff, *u = q->gub + (size_t)i * ff;
            for (j = 0; j < ff; j++) g[j] = silu(g[j]) * u[j];
        }
        qw4_matvec_multi(q->gob, (size_t)ne, md, q->ggb, (size_t)ff, nt, dcol, dcol + ne);
        for (p = s0; p < s1; p++) {
            float *out = q->slots + (size_t)q->ptok[p] * per + moff;
            float *o = q->gob + (size_t)(p - s0) * ne;
            float w = q->pw[p];
            for (j = 0; j < ne; j++) out[j] += w * o[j];
        }
    }
}

int qw4_prefill_batch(qw4_state *s, const int *ids, int n, int batch)
{
    const qw4_model *m = s->m;
    const qw4_config *c = &m->cfg;
    int hc = s->hc, ne = c->n_embd, ff = c->moe_ff, k = c->n_expert_used;
    float *or_ = s->res, *oxn = s->xn, *oinj = s->inject, *omoe = s->moe_out;
    float *ogqk = s->gqk, *ogv = s->gv, *oga = s->ga, *ogb = s->gb;
    float *ogz = s->gz, *ogout = s->gout, *oproj = s->proj;
    float *osq = s->sq, *osgate = s->sgate, *oskv = s->skv;
    float *osidxq = s->sidx_q, *osidxk = s->sidx_k, *oso = s->so;
    pref_sc q;
    int off, l, i, j, done = 0;
    double t0;

    if (hc <= 0 || c->n_expert <= 0 || c->n_expert > 256 || n <= 0 || batch <= 0) return -1;
    if (batch > 256) batch = 256;
    if (k > 32) k = 32;
    memset(&q, 0, sizeof(q));
    q.per = (size_t)hc * (size_t)ne + 3 * (size_t)ne;
    q.hc = hc; q.ne = ne; q.ff = ff; q.k = k; q.b = batch; q.nex = c->n_expert;
    q.rank = c->hc_rank > 0 ? c->hc_rank : 256;
    q.slots = (float *)malloc((size_t)batch * q.per * sizeof(float));
    q.rt    = (route *)malloc((size_t)batch * 32 * sizeof(route));
    q.cnt   = (int *)malloc((size_t)(c->n_expert + 1) * sizeof(int));
    q.start = (int *)malloc((size_t)(c->n_expert + 1) * sizeof(int));
    q.ptok  = (int *)malloc((size_t)batch * 32 * sizeof(int));
    q.pw    = (float *)malloc((size_t)batch * 32 * sizeof(float));
    /* gxb doubles as the shared expert's gate buffer (stride ff) and as the
     * gathered activations (stride ne), so it must hold the wider of the two. */
    q.gxb   = (float *)malloc((size_t)batch * (size_t)(ff > ne ? ff : ne) * sizeof(float));
    q.ggb   = (float *)malloc((size_t)batch * (size_t)ff * sizeof(float));
    q.gub   = (float *)malloc((size_t)batch * (size_t)ff * sizeof(float));
    q.gob   = (float *)malloc((size_t)batch * (size_t)ne * sizeof(float));
    q.sdm   = (float *)malloc((size_t)batch * (size_t)ne * sizeof(float));
    q.hxn   = (float *)malloc((size_t)batch * (size_t)hc * (size_t)ne * sizeof(float));
    q.hlo   = (float *)malloc((size_t)batch * (size_t)(q.rank + hc) * sizeof(float));
    q.hgate = (float *)malloc((size_t)batch * (size_t)hc * (size_t)ne * sizeof(float));
    q.qk_dim = 2 * c->n_gdn_qk_heads * c->gdn_head_dim;
    q.v_dim = c->n_gdn_v_heads * c->gdn_head_dim;
    q.gab_rows = 0;
    for (i = 0; i < c->n_layer; i++)
        if (((const qw4_layer *)&m->layers[i])->is_linear &&
            m->layers[i].a.rows > q.gab_rows)
            q.gab_rows = m->layers[i].a.rows;
    q.w_gqk  = (float *)malloc((size_t)batch * (size_t)(q.qk_dim > 0 ? q.qk_dim : 1) * sizeof(float));
    q.w_gv   = (float *)malloc((size_t)batch * (size_t)(q.v_dim > 0 ? q.v_dim : 1) * sizeof(float));
    q.w_ga   = (float *)malloc((size_t)batch * (size_t)(q.gab_rows > 0 ? q.gab_rows : 1) * sizeof(float));
    q.w_gb   = (float *)malloc((size_t)batch * (size_t)(q.gab_rows > 0 ? q.gab_rows : 1) * sizeof(float));
    q.w_gz   = (float *)malloc((size_t)batch * (size_t)(q.v_dim > 0 ? q.v_dim : 1) * sizeof(float));
    q.w_gout = (float *)malloc((size_t)batch * (size_t)(q.v_dim > 0 ? q.v_dim : 1) * sizeof(float));
    q.w_proj = (float *)malloc((size_t)batch * (size_t)ne * sizeof(float));
    q.sq_dim = c->n_q_heads * c->head_dim;
    q.kv_tot = 2 * c->n_kv_heads * c->head_dim;
    q.idxq_dim = c->idx_heads * c->idx_head_dim;
    q.idxk_dim = c->idx_head_dim;
    q.w_sqg   = (float *)malloc((size_t)batch * (size_t)(2 * q.sq_dim > 0 ? 2 * q.sq_dim : 1) * sizeof(float));
    q.w_sq    = (float *)malloc((size_t)batch * (size_t)(q.sq_dim > 0 ? q.sq_dim : 1) * sizeof(float));
    q.w_sgate = (float *)malloc((size_t)batch * (size_t)(q.sq_dim > 0 ? q.sq_dim : 1) * sizeof(float));
    q.w_skv   = (float *)malloc((size_t)batch * (size_t)(q.kv_tot > 0 ? q.kv_tot : 1) * sizeof(float));
    q.w_sidxq = (float *)malloc((size_t)batch * (size_t)(q.idxq_dim > 0 ? q.idxq_dim : 1) * sizeof(float));
    q.w_sidxk = (float *)malloc((size_t)batch * (size_t)(q.idxk_dim > 0 ? q.idxk_dim : 1) * sizeof(float));
    q.w_so    = (float *)malloc((size_t)batch * (size_t)(q.sq_dim > 0 ? q.sq_dim : 1) * sizeof(float));
    if (!q.slots || !q.rt || !q.cnt || !q.start || !q.ptok || !q.pw ||
        !q.gxb || !q.ggb || !q.gub || !q.gob || !q.sdm ||
        !q.hxn || !q.hlo || !q.hgate ||
        !q.w_gqk || !q.w_gv || !q.w_ga || !q.w_gb || !q.w_gz ||
        !q.w_gout || !q.w_proj ||
        !q.w_sqg || !q.w_sq || !q.w_sgate || !q.w_skv ||
        !q.w_sidxq || !q.w_sidxk || !q.w_so) { done = -1; goto out; }

    for (off = 0; off < n; off += batch) {
        int b = n - off, base = s->pos;
        if (base >= s->n_ctx) break;
        if (b > batch) b = batch;
        /* Never split a chunk at the context edge: a half-processed layer would
         * leave the GDN state advanced and the attention cache half written. */
        if (b > s->n_ctx - base) b = s->n_ctx - base;
        q.b = b;
        s->pf_tokens += b;

        t0 = pf_t0(s);
        for (i = 0; i < b; i++) {
            float *slot = q.slots + (size_t)i * q.per;
            int tok = ids[off + i] % m->tok_embd.rows;
            bind_slot(s, slot, hc, ne);
            s->hist[base + i] = tok;
            qw4_dequant_row(s->x, &m->tok_embd, tok);
            for (j = 0; j < hc; j++)
                memcpy(s->res + (size_t)j * ne, s->x, (size_t)ne * 4);
        }
        pf_close(s, PF_EMBED, t0);

        for (l = 0; l < c->n_layer; l++) {
            const qw4_layer *L = &m->layers[l];
            for (i = 0; i < b; i++) {
                bind_slot(s, q.slots + (size_t)i * q.per, hc, ne);
                s->pos = base + i;
                if (l == c->ple_layer) ple_apply(s, l);
            }
            t0 = pf_t0(s);
            hc_mix_batch(s, &q, &L->hc_attn);
            pf_close(s, PF_HC, t0);
            t0 = pf_t0(s);
            if (L->is_linear) {
                gdn_project_batch(s, &q, L);
                pf_close(s, PF_PROJ, t0);
                t0 = pf_t0(s);
                for (i = 0; i < b; i++) {
                    bind_slot(s, q.slots + (size_t)i * q.per, hc, ne);
                    s->pos = base + i;
                    s->gqk = q.w_gqk + (size_t)i * q.qk_dim;
                    s->gv = q.w_gv + (size_t)i * q.v_dim;
                    s->ga = q.w_ga + (size_t)i * q.gab_rows;
                    s->gb = q.w_gb + (size_t)i * q.gab_rows;
                    s->gz = q.w_gz + (size_t)i * q.v_dim;
                    s->gout = q.w_gout + (size_t)i * q.v_dim;
                    gdn_recur(s, l);
                }
                pf_close(s, PF_RECUR, t0);
                t0 = pf_t0(s);
                gdn_out_batch(&q, L);
                for (i = 0; i < b; i++) {
                    bind_slot(s, q.slots + (size_t)i * q.per, hc, ne);
                    s->proj = q.w_proj + (size_t)i * ne;
                    qw4_hc_combine(s->res, s->proj, s->inject, ne, hc);
                }
                pf_close(s, PF_OUT, t0);
            } else {
                sa_project_batch(s, &q, L);
                pf_close(s, PF_PROJ, t0);
                t0 = pf_t0(s);
                for (i = 0; i < b; i++) {
                    bind_slot(s, q.slots + (size_t)i * q.per, hc, ne);
                    s->pos = base + i;
                    s->sq = q.w_sq + (size_t)i * q.sq_dim;
                    s->sgate = c->qq_gate ? q.w_sgate + (size_t)i * q.sq_dim : NULL;
                    s->skv = q.w_skv + (size_t)i * q.kv_tot;
                    s->sidx_q = q.w_sidxq + (size_t)i * q.idxq_dim;
                    s->sidx_k = q.w_sidxk + (size_t)i * q.idxk_dim;
                    s->so = q.w_so + (size_t)i * q.sq_dim;
                    sa_recur(s, l);
                }
                pf_close(s, PF_RECUR, t0);
                t0 = pf_t0(s);
                sa_out_batch(&q, L);
                for (i = 0; i < b; i++) {
                    bind_slot(s, q.slots + (size_t)i * q.per, hc, ne);
                    s->proj = q.w_proj + (size_t)i * ne;
                    qw4_hc_combine(s->res, s->proj, s->inject, ne, hc);
                }
                pf_close(s, PF_OUT, t0);
            }
            t0 = pf_t0(s);
            hc_mix_batch(s, &q, &L->hc_ffn);
            for (i = 0; i < b; i++) {
                bind_slot(s, q.slots + (size_t)i * q.per, hc, ne);
                moe_route(s, l, s->xn, q.rt + (size_t)i * 32);
            }
            prefill_moe_chunk(s, l, &q);
            for (i = 0; i < b; i++) {
                bind_slot(s, q.slots + (size_t)i * q.per, hc, ne);
                qw4_hc_combine(s->res, s->moe_out, s->inject, ne, hc);
            }
            pf_close(s, PF_MOE, t0);
        }
        s->pos = base + b;
        done = off + b;
    }
out:
    s->res = or_; s->xn = oxn; s->inject = oinj; s->moe_out = omoe;
    s->gqk = ogqk; s->gv = ogv; s->ga = oga; s->gb = ogb;
    s->gz = ogz; s->gout = ogout; s->proj = oproj;
    s->sq = osq; s->sgate = osgate; s->skv = oskv;
    s->sidx_q = osidxq; s->sidx_k = osidxk; s->so = oso;
    free(q.slots); free(q.rt); free(q.cnt); free(q.start); free(q.ptok);
    free(q.pw); free(q.gxb); free(q.ggb); free(q.gub); free(q.gob); free(q.sdm);
    free(q.hxn); free(q.hlo); free(q.hgate);
    free(q.w_gqk); free(q.w_gv); free(q.w_ga); free(q.w_gb);
    free(q.w_gz); free(q.w_gout); free(q.w_proj);
    free(q.w_sqg); free(q.w_sq); free(q.w_sgate); free(q.w_skv);
    free(q.w_sidxq); free(q.w_sidxk); free(q.w_so);
    return done;
}
