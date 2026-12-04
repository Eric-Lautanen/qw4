/* Qwen4 forward pass: Gated DeltaNet + sparse attention + MoE, one token at a time. */
#define QW4_MATH_IMPL 1
#include "qw4.h"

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
} sa_cache;

typedef struct { float score; int idx; } cand;

struct qw4_state {
    const qw4_model *m;
    int n_ctx, pos, n_threads, use_ngram;

    gdn_cache *gdn;
    sa_cache  *sa;
    int *hist;

    float *x, *xn, *mix, *proj;
    float *gqk, *gv, *gz, *gout, *comb, *ga, *gb;
    float *sq, *skv, *so, *sidx_q, *sidx_k;
    float *gate, *up, *moe_out, *logits, *router;
    float *scores, *bscores, *inv_freq;
    int   *sel, *selblk;
    cand  *heap;
    float *grtmp;
    float *ngbuf;

    qw4_ecache **ec;   /* one per layer, or NULL */
    int n_ec;
};

static void *xalloc(size_t n, size_t sz, char *err, size_t errlen)
{
    void *p = calloc(n ? n : 1, sz);
    if (!p && err && errlen) snprintf(err, errlen, "out of memory allocating %zu bytes", n * sz);
    return p;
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
    s->skv = (float *)xalloc((size_t)skv_dim, 4, err, errlen);
    s->so = (float *)xalloc((size_t)sq_dim, 4, err, errlen);
    s->sidx_q = (float *)xalloc((size_t)idx_q_dim, 4, err, errlen);
    s->sidx_k = (float *)xalloc((size_t)c->idx_head_dim, 4, err, errlen);
    s->grtmp = (float *)xalloc((size_t)(c->gr_rank > c->n_embd ? c->gr_rank : c->n_embd), 4, err, errlen);
    if (!s->x || !s->xn || !s->mix || !s->proj || !s->moe_out || !s->logits || !s->router ||
        !s->gate || !s->up || !s->gqk || !s->gv || !s->gz || !s->gout || !s->comb ||
        !s->ga || !s->gb || !s->sq || !s->skv || !s->so || !s->sidx_q || !s->sidx_k || !s->grtmp)
        goto oom;

    {
        int nsel = (c->sparse_budget > 0 ? c->sparse_budget : 2048) + c->sparse_block;
        s->scores = (float *)xalloc((size_t)nsel, 4, err, errlen);
        s->sel = (int *)xalloc((size_t)nsel, sizeof(int), err, errlen);
        s->selblk = (int *)xalloc((size_t)(nsel / (c->sparse_block ? c->sparse_block : 1) + 2),
                                  sizeof(int), err, errlen);
        s->heap = (cand *)xalloc((size_t)(nsel / (c->sparse_block ? c->sparse_block : 1) + 4),
                                 sizeof(cand), err, errlen);
        s->bscores = (float *)xalloc((size_t)(n_ctx / (c->sparse_block ? c->sparse_block : 1) + 2),
                                     4, err, errlen);
        if (!s->scores || !s->sel || !s->selblk || !s->heap || !s->bscores) goto oom;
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

    s->ngbuf = (float *)xalloc((size_t)(m->ngram.rows > 0 && m->ngram.cols == c->n_embd ? c->n_embd : 1),
                               4, err, errlen);
    if (!s->ngbuf) goto oom;

    for (l = 0; l < c->n_layer; l++) {
        if (m->layers[l].is_linear) {
            size_t n = (size_t)c->n_gdn_v_heads * c->gdn_head_dim * c->gdn_head_dim;
            size_t ch = (size_t)gqk_dim + gv_dim;
            s->gdn[l].S = (float *)xalloc(n, 4, err, errlen);
            s->gdn[l].conv = (float *)xalloc(ch * (size_t)(c->gdn_conv > 0 ? c->gdn_conv : 1), 4, err, errlen);
            if (!s->gdn[l].S || !s->gdn[l].conv) goto oom;
        } else {
            size_t kvd = (size_t)c->n_kv_heads * c->head_dim;
            s->sa[l].k = (float *)xalloc((size_t)n_ctx * kvd, 4, err, errlen);
            s->sa[l].v = (float *)xalloc((size_t)n_ctx * kvd, 4, err, errlen);
            s->sa[l].idxk = (float *)xalloc((size_t)n_ctx * c->idx_head_dim, 4, err, errlen);
            if (!s->sa[l].k || !s->sa[l].v || !s->sa[l].idxk) goto oom;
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
    if (m) {
        for (l = 0; l < m->cfg.n_layer; l++) {
            free(s->gdn[l].S);
            free(s->gdn[l].conv);
            free(s->sa[l].k);
            free(s->sa[l].v);
            free(s->sa[l].idxk);
        }
    }
    if (s->ec) {
        for (l = 0; l < s->n_ec; l++) qw4_ecache_free(s->ec[l]);
        free(s->ec);
        s->ec = NULL;
        s->n_ec = 0;
    }
    free(s->gdn); free(s->sa); free(s->hist);
    free(s->x); free(s->xn); free(s->mix); free(s->proj); free(s->moe_out);
    free(s->logits); free(s->router); free(s->gate); free(s->up);
    free(s->gqk); free(s->gv); free(s->gz); free(s->gout); free(s->comb);
    free(s->ga); free(s->gb); free(s->sq); free(s->skv); free(s->so);
    free(s->sidx_q); free(s->sidx_k); free(s->grtmp); free(s->scores);
    free(s->sel); free(s->selblk); free(s->heap); free(s->bscores);
    free(s->inv_freq); free(s->ngbuf);
    free(s);
}

int qw4_pos(const qw4_state *s) { return s ? s->pos : 0; }
float *qw4_logits(qw4_state *s) { return s ? s->logits : NULL; }

double qw4_kv_bytes(const qw4_state *s)
{
    const qw4_config *c = &s->m->cfg;
    double per_tok = 0.0;
    int l;
    for (l = 0; l < c->n_layer; l++) {
        if (s->m->layers[l].is_linear) continue;
        per_tok += 4.0 * c->n_kv_heads * c->head_dim;
        per_tok += 4.0 * c->idx_head_dim;
    }
    return per_tok * s->n_ctx;
}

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
            memset(s->sa[l].k, 0, (size_t)s->n_ctx * kvd * 4);
            memset(s->sa[l].v, 0, (size_t)s->n_ctx * kvd * 4);
            memset(s->sa[l].idxk, 0, (size_t)s->n_ctx * c->idx_head_dim * 4);
        }
    }
    memset(s->hist, 0, (size_t)s->n_ctx * sizeof(int));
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
static void gdn_forward(qw4_state *s, int l)
{
    const qw4_model *m = s->m;
    const qw4_config *c = &m->cfg;
    const qw4_layer *L = &m->layers[l];
    gdn_cache *gc = &s->gdn[l];
    int dk = c->gdn_head_dim;
    int qk_dim = 2 * c->n_gdn_qk_heads * dk;
    int v_dim = c->n_gdn_v_heads * dk;
    int ch = qk_dim + v_dim;
    int per_qk = c->n_gdn_v_heads / (c->n_gdn_qk_heads ? c->n_gdn_qk_heads : 1);
    int clen = c->gdn_conv;
    int h, i, t;

    qw4_matvec(s->gqk, &L->qk, s->xn);
    qw4_matvec(s->gv, &L->v, s->xn);
    qw4_matvec(s->ga, &L->a, s->xn);
    qw4_matvec(s->gb, &L->b, s->xn);

    memcpy(s->comb, s->gqk, (size_t)qk_dim * 4);
    memcpy(s->comb + qk_dim, s->gv, (size_t)v_dim * 4);
    memcpy(s->gqk, s->comb, (size_t)qk_dim * 4);

    /* depthwise causal conv over the concatenated q|k|v stream */
    for (t = 0; t < ch; t++) {
        float acc = 0.0f;
        const float *w = L->conv_w + (size_t)t * clen;
        for (i = 0; i < clen; i++) acc += w[i] * gc->conv[(size_t)i * ch + t];
        s->comb[t] = silu(acc);
    }
    memmove(gc->conv + ch, gc->conv, (size_t)(clen - 1) * ch * sizeof(float));
    memcpy(gc->conv, s->comb, (size_t)ch * sizeof(float));
    memcpy(s->gqk, s->comb, (size_t)qk_dim * 4);
    memcpy(s->gv, s->comb + qk_dim, (size_t)v_dim * 4);

    for (h = 0; h < c->n_gdn_v_heads; h++) {
        int qh = per_qk > 0 ? h / per_qk : 0;
        const float *q = s->gqk + (size_t)qh * dk;
        const float *k = s->gqk + qk_dim / 2 + (size_t)qh * dk;
        const float *v = s->gv + (size_t)h * dk;
        float *S = gc->S + (size_t)h * dk * dk;
        float *out = s->gout + (size_t)h * dk;
        float decay, beta, a_in;

        a_in = s->ga[h];
        if (L->dt_bias) a_in += L->dt_bias[h];
        {
            float alog = L->alog ? L->alog[h] : 0.0f;
            decay = qw4_expf(-qw4_expf(alog) * softplus(a_in));
        }
        beta = sigmoid(s->gb[h]);

        g_kern.vec_scale(S, decay, dk * dk);
        /* kv = S @ k   (dk x dk) */
        for (i = 0; i < dk; i++) {
            float kv = g_kern.dot_f32(S + (size_t)i * dk, k, dk);
            float delta = (v[i] - kv) * beta;
            /* rank-1 update S[i][:] += delta * k[:] */
            for (t = 0; t < dk; t++) S[(size_t)i * dk + t] += delta * k[t];
            out[i] = g_kern.dot_f32(S + (size_t)i * dk, q, dk);
        }
    }

    qw4_matvec(s->gz, &L->z, s->xn);
    for (i = 0; i < v_dim; i++) s->gout[i] *= silu(s->gz[i]);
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

static void sa_forward(qw4_state *s, int l)
{
    const qw4_model *m = s->m;
    const qw4_config *c = &m->cfg;
    const qw4_layer *L = &m->layers[l];
    sa_cache *sc = &s->sa[l];
    int hd = c->head_dim;
    int kvd = c->n_kv_heads * hd;
    int q_dim = c->n_q_heads * hd;
    int pos = s->pos;
    int n_tok = pos + 1;
    int block = c->sparse_block > 0 ? c->sparse_block : 4;
    int nb = (n_tok + block - 1) / block;
    int budget_blocks = c->sparse_budget / block;
    int nsel = 0, i, h, t;
    int group = c->n_q_heads / (c->n_kv_heads ? c->n_kv_heads : 1);
    float scale;
    int nblk_sel = 0;

    qw4_matvec(s->sq, &L->wq, s->xn);
    qw4_matvec(s->skv, &L->wkv, s->xn);
    qw4_matvec(s->sidx_q, &L->wq_idx, s->xn);
    qw4_matvec(s->sidx_k, &L->wk_idx, s->xn);

    if (c->rope_dim > 0) {
        rope_apply(s, s->sq, c->n_q_heads, hd, pos);
        rope_apply(s, s->skv, c->n_kv_heads, hd, pos);
    }

    memcpy(sc->k + (size_t)pos * kvd, s->skv, (size_t)kvd * 4);
    memcpy(sc->v + (size_t)pos * kvd, s->skv + kvd, (size_t)kvd * 4);
    memcpy(sc->idxk + (size_t)pos * c->idx_head_dim, s->sidx_k,
           (size_t)c->idx_head_dim * 4);

    /* --- indexer: score blocks, keep the top `budget_blocks` --- */
    if (nb <= budget_blocks) {
        for (i = 0; i < nb; i++) s->selblk[nblk_sel++] = i;
    } else {
        int cap = budget_blocks;
        int *hn = &nblk_sel;
        *hn = 0;
        for (i = 0; i < nb; i++) {
            float best = -1e30f;
            int t0 = i * block, t1 = t0 + block;
            if (t1 > n_tok) t1 = n_tok;
            for (t = t0; t < t1; t++) {
                const float *ik = sc->idxk + (size_t)t * c->idx_head_dim;
                int qh;
                for (qh = 0; qh < c->idx_heads; qh++) {
                    float v = g_kern.dot_f32(s->sidx_q + (size_t)qh * c->idx_head_dim, ik,
                                             c->idx_head_dim);
                    if (v > best) best = v;
                }
            }
            heap_push(s->heap, hn, cap, best, i);
        }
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

    scale = 1.0f / qw4_sqrtf((float)hd);
    for (h = 0; h < c->n_q_heads; h++) {
        const float *q = s->sq + (size_t)h * hd;
        int kh = group > 0 ? h / group : 0;
        const float *kbase = sc->k + (size_t)kh * hd;
        const float *vbase = sc->v + (size_t)kh * hd;
        float mx = -1e30f, sum = 0.0f;
        float *out = s->so + (size_t)h * hd;

        for (i = 0; i < nsel; i++) {
            float sc_ = g_kern.dot_f32(q, kbase + (size_t)s->sel[i] * kvd, hd) * scale;
            s->scores[i] = sc_;
            if (sc_ > mx) mx = sc_;
        }
        for (i = 0; i < nsel; i++) {
            float e = qw4_expf(s->scores[i] - mx);
            s->scores[i] = e;
            sum += e;
        }
        if (sum <= 0.0f) sum = 1.0f;
        memset(out, 0, (size_t)hd * 4);
        for (i = 0; i < nsel; i++) {
            float w = s->scores[i] / sum;
            const float *vv = vbase + (size_t)s->sel[i] * kvd;
            int j;
            for (j = 0; j < hd; j++) out[j] += w * vv[j];
        }
    }

    qw4_matvec(s->proj, &L->wo, s->so);
}

/* ---------------- mixture of experts ---------------- */
typedef struct { float w; int e; } route;

static void moe_forward(qw4_state *s, int l)
{
    const qw4_model *m = s->m;
    const qw4_config *c = &m->cfg;
    const qw4_layer *L = &m->layers[l];
    int ff = c->moe_ff;
    int ne = c->n_expert;
    int k = c->n_expert_used;
    int i, j, e;
    route top[32];
    float mx = -1e30f, sum = 0.0f;

    qw4_matvec(s->router, &L->router, s->xn);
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
    {   /* renormalise the selected routing weights */
        float tot = 0.0f;
        for (i = 0; i < k; i++) tot += top[i].w;
        if (tot <= 0.0f) tot = 1.0f;
        for (i = 0; i < k; i++) top[i].w /= tot;
    }

    memset(s->moe_out, 0, (size_t)c->n_embd * 4);

    /* shared expert */
    qw4_matvec(s->gate, &L->sh_gate, s->xn);
    qw4_matvec(s->up, &L->sh_up, s->xn);
    for (j = 0; j < ff; j++) s->gate[j] = silu(s->gate[j]) * s->up[j];
    qw4_matvec(s->proj, &L->sh_down, s->gate);
    g_kern.vec_add(s->moe_out, s->proj, c->n_embd);

    /* routed experts */
    if (s->ec && s->ec[l]) {
        /* Pull every routed expert in before computing any of them: the three
         * slabs per expert are small enough that issuing all of the I/O at once
         * keeps the drive busy instead of stalling between experts. */
        qw4_mat dg, du, dd;
        for (i = 0; i < k; i++) qw4_ecache_get(s->ec[l], top[i].e, &dg, &du, &dd);
    }
    for (i = 0; i < k; i++) {
        const qw4_mat *mg = &L->e_gate, *mu = &L->e_up, *md = &L->e_down;
        int col = 0, dcol = 0, nrow = ff, dnrow = c->n_embd;
        qw4_mat cg, cu, cd;
        e = top[i].e;
        if (s->ec && s->ec[l] && qw4_ecache_get(s->ec[l], e, &cg, &cu, &cd)) {
            mg = &cg; mu = &cu; md = &cd;
        } else {
            col = e * ff;
            dcol = e * c->n_embd;
        }
        if (e < 0 || e >= ne) e = top[i].e = 0;   /* never index outside the experts */
        qw4_matvec_ex(s->gate, mg, s->xn, col, col + nrow);
        qw4_matvec_ex(s->up, mu, s->xn, col, col + nrow);
        for (j = 0; j < ff; j++) s->gate[j] = silu(s->gate[j]) * s->up[j];
        qw4_matvec_ex(s->proj, md, s->gate, dcol, dcol + dnrow);
        {
            float w = top[i].w;
            for (j = 0; j < c->n_embd; j++) s->moe_out[j] += w * s->proj[j];
        }
    }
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

/* ---------------- full forward ---------------- */
int qw4_forward(qw4_state *s, int token, float **logits)
{
    const qw4_model *m = s->m;
    const qw4_config *c = &m->cfg;
    int l;

    if (s->pos >= s->n_ctx) return -1;
    s->hist[s->pos] = token;

    if (token < 0 || token >= m->tok_embd.rows) return -2;
    qw4_dequant_row(s->x, &m->tok_embd, token);

    for (l = 0; l < c->n_layer; l++) {
        const qw4_layer *L = &m->layers[l];
        norm_to(s->xn, s->x, L->attn_norm, c->n_embd, c->rms_eps);

        if (L->is_linear) gdn_forward(s, l);
        else sa_forward(s, l);
        g_kern.vec_add(s->x, s->proj, c->n_embd);

        if (c->ngram_layer >= 0 && l == c->ngram_layer) ngram_add(s);

        norm_to(s->xn, s->x, L->ffn_norm, c->n_embd, c->rms_eps);
        moe_forward(s, l);
        g_kern.vec_add(s->x, s->moe_out, c->n_embd);

        gated_residual(s, l);
    }

    norm_to(s->xn, s->x, (const float *)m->out_norm.p, c->n_embd, c->rms_eps);
    qw4_matvec(s->logits, &m->lm_head, s->xn);
    s->pos++;
    if (logits) *logits = s->logits;
    return 0;
}
