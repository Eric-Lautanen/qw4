/* Safetensors (BF16) -> .qw4 converter.
 *
 * Streams the official BF16 checkpoint (33 shards, ~106 GiB) into the
 * quantised container the engine runs, in one pass: no concatenated
 * master, no full-tensor staging. Source rows are read from the shard
 * that holds them, widened BF16->f32 exactly (h<<16), requantised by
 * tensor class, and appended through tools/qw4out.c.
 *
 * Why a new tool instead of extending gguf2qw4: the HF tensor names and
 * fusions differ from the GGUF's (experts are one expert-major tensor,
 * in_proj_a/b are separate, hyper-connections are four tensors), and
 * every failure this project has already paid for in the GGUF tool -
 * a cap that silently stopped storing tensors, a lookup under the wrong
 * name, a split with no divisibility check, a beta/alpha swap - came
 * from assuming instead of asserting. So: mapping as data, coverage
 * asserted both ways (every expected tensor present, every present
 * tensor consumed or on the counted vision/mtp skiplist), shapes
 * asserted at every split/concat, dtypes refused by name.
 *
 * Modes:
 *   qw4-safetensors2qw4 --plan    <srcdir> [recipe flags]   print the plan
 *   qw4-safetensors2qw4 --check   <srcdir> [recipe flags]   coverage + joins
 *   qw4-safetensors2qw4 --verify  <srcdir> <container>      structural reopen
 *   qw4-safetensors2qw4 --synthetic-test                    segment rules
 *   qw4-safetensors2qw4 <srcdir> <out.qw4> --vocab-blob F --merges-blob F [--plan-print]
 *
 * Recipe flags mirror gguf2qw4's where the names mean the same thing.
 * The default recipe table is the slim-hcq8 container's dtypes, one
 * array printed by --plan: flags override single rows, nothing drifts.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdarg.h>
#include <math.h>
#include <time.h>
#include <dirent.h>
#include <sys/stat.h>

#include "qw4.h"
#include "qw4out.h"

#ifdef _WIN32
#define QSEEK _fseeki64
#define QTELL _ftelli64
#else
#define QSEEK fseeko
#define QTELL ftello
#endif

#define MAX_ST 2048
#define MAX_OT 2600
#define MAX_SHARD 64
#define CHUNK_ROWS 64

/* ------------------------------------------------------------------ */
/* safetensors table                                                  */
/* ------------------------------------------------------------------ */
enum { STD_BF16 = 0, STD_F32 = 1, STD_F16 = 2, STD_I64 = 3, STD_OTHER = 4 };

typedef struct {
    char     name[192];
    int      shard;
    int      dtype;            /* STD_* */
    int      ndim;
    uint64_t shape[8];         /* vision tensors are 5-D (conv3d); we only
                                  * ever PLAN from <=3-D language tensors */
    uint64_t off;              /* byte offset inside the shard data section */
    uint64_t nbytes;
} st_tensor;

static st_tensor g_st[MAX_ST];
static int       g_nst;
static char      g_shard_name[MAX_SHARD][80];
static int       g_nshard;
static uint64_t  g_shard_data_off[MAX_SHARD];   /* 8 + header length */
static char      g_dir[512];
static int       g_bad;
static uint64_t  conv_rate_bps;   /* --max-mbps for the conversion read pacing */
static int       conv_f16scales;  /* --f16-scales: QT_Q8/QT_Q4 -> QT_Q8H/QT_Q4H, container v2 */

/* effective output dtype under the recipe + --f16-scales */
static int eff_dtype(int d)
{
    if (!conv_f16scales) return d;
    return d == QT_Q8 ? QT_Q8H : d == QT_Q4 ? QT_Q4H : d;
}

static uint64_t st_elems(const st_tensor *t)
{
    uint64_t n = 1;
    int i;
    for (i = 0; i < t->ndim; i++) n *= t->shape[i];
    return n;
}
static uint64_t st_cols(const st_tensor *t) { return t->shape[t->ndim - 1]; }
static uint64_t st_rows(const st_tensor *t)
{
    uint64_t c = st_cols(t);
    return c ? st_elems(t) / c : 0;
}
static int st_elem_bytes(int dtype)
{
    return dtype == STD_BF16 || dtype == STD_F16 ? 2 :
           dtype == STD_F32 ? 4 : dtype == STD_I64 ? 8 : 0;
}

static int find_st(const char *name)
{
    int i;
    for (i = 0; i < g_nst; i++)
        if (!strcmp(g_st[i].name, name)) return i;
    return -1;
}

/* minimal JSON cursor over a shard header (flat object of objects;
 * strings here never contain escapes beyond \" in practice) */
typedef struct { const char *p; } js;

static void js_ws(js *j) { while (*j->p == ' ' || *j->p == '\n' || *j->p == '\t' || *j->p == '\r') j->p++; }

static int js_string(js *j, char *out, size_t cap)
{
    size_t n = 0;
    js_ws(j);
    if (*j->p != '"') return -1;
    j->p++;
    while (*j->p && *j->p != '"') {
        char c = *j->p++;
        if (c == '\\' && *j->p) c = *j->p++;
        if (out && n + 1 < cap) out[n++] = c;
    }
    if (*j->p != '"') return -1;
    j->p++;
    if (out) out[n] = 0;
    return 0;
}

static int js_skip_value(js *j);

static int js_skip_composite(js *j, char open, char close)
{
    int depth = 0;
    while (*j->p) {
        char c = *j->p;
        if (c == '"') { char tmp[8]; if (js_string(j, tmp, sizeof(tmp)) < 0) return -1; continue; }
        if (c == open) depth++;
        else if (c == close) { depth--; j->p++; if (!depth) return 0; continue; }
        j->p++;
    }
    return -1;
}

static int js_skip_value(js *j)
{
    js_ws(j);
    if (*j->p == '"') { char tmp[8]; return js_string(j, tmp, sizeof(tmp)); }
    if (*j->p == '{') return js_skip_composite(j, '{', '}');
    if (*j->p == '[') return js_skip_composite(j, '[', ']');
    while (*j->p && *j->p != ',' && *j->p != '}' && *j->p != ']') j->p++;
    return 0;
}

static int js_ints(js *j, uint64_t *vals, int maxn, int *outn)
{
    int n = 0;
    js_ws(j);
    if (*j->p != '[') return -1;
    j->p++;
    for (;;) {
        char *end;
        long long v;
        js_ws(j);
        if (*j->p == ']') { j->p++; break; }
        v = strtoll(j->p, &end, 10);
        if (end == j->p) return -1;
        j->p = end;
        if (n < maxn) vals[n] = (uint64_t)v;
        n++;
        js_ws(j);
        if (*j->p == ',') { j->p++; continue; }
        if (*j->p == ']') { j->p++; break; }
        return -1;
    }
    *outn = n;
    return 0;
}

static int cmp_str(const void *a, const void *b)
{
    return strcmp((const char *)a, (const char *)b);
}

static void parse_shard(int shard, const char *path)
{
    FILE *f = fopen(path, "rb");
    uint8_t lenb[8];
    uint64_t hlen, i;
    char *hdr;
    js j;

    if (!f) { printf("cannot open shard %s\n", path); g_bad = 1; return; }
    if (fread(lenb, 1, 8, f) != 8) { printf("short shard header %s\n", path); g_bad = 1; fclose(f); return; }
    hlen = 0;
    for (i = 0; i < 8; i++) hlen |= (uint64_t)lenb[i] << (8 * i);
    if (hlen > (64ull << 20)) { printf("implausible header length %" PRIu64 " in %s\n", hlen, path); g_bad = 1; fclose(f); return; }
    g_shard_data_off[shard] = 8 + hlen;
    hdr = (char *)malloc((size_t)hlen + 1);
    if (!hdr || fread(hdr, 1, (size_t)hlen, f) != hlen) {
        printf("short shard header body %s\n", path); g_bad = 1; free(hdr); fclose(f); return;
    }
    hdr[hlen] = 0;
    fclose(f);

    j.p = hdr;
    js_ws(&j);
    if (*j.p != '{') { printf("bad shard header JSON %s\n", path); g_bad = 1; free(hdr); return; }
    j.p++;
    for (;;) {
        char key[192];
        st_tensor *t;
        js_ws(&j);
        if (*j.p == '}') break;
        if (js_string(&j, key, sizeof(key)) < 0) { printf("bad header key in %s\n", path); g_bad = 1; break; }
        js_ws(&j);
        if (*j.p != ':') { printf("bad header separator in %s\n", path); g_bad = 1; break; }
        j.p++;
        if (!strcmp(key, "__metadata__")) {
            if (js_skip_value(&j) < 0) { g_bad = 1; break; }
        } else {
            char dt[16] = "";
            uint64_t shape[8];
            uint64_t offs[2] = {0, 0};
            int nshape = 0, nofs = 0, seen_dt = 0, seen_sh = 0, seen_of = 0;
            js_ws(&j);
            if (*j.p != '{') { printf("bad tensor entry %s\n", key); g_bad = 1; break; }
            j.p++;
            for (;;) {
                char mk[32];
                js_ws(&j);
                if (*j.p == '}') { j.p++; break; }
                if (js_string(&j, mk, sizeof(mk)) < 0) { g_bad = 1; break; }
                js_ws(&j);
                if (*j.p != ':') { g_bad = 1; break; }
                j.p++;
                if (!strcmp(mk, "dtype")) { if (js_string(&j, dt, sizeof(dt)) < 0) { g_bad = 1; break; } seen_dt = 1; }
                else if (!strcmp(mk, "shape")) { if (js_ints(&j, shape, 8, &nshape) < 0) { g_bad = 1; break; } seen_sh = 1; }
                else if (!strcmp(mk, "data_offsets")) { if (js_ints(&j, offs, 2, &nofs) < 0) { g_bad = 1; break; } seen_of = 1; }
                else if (js_skip_value(&j) < 0) { g_bad = 1; break; }
                js_ws(&j);
                if (*j.p == ',') { j.p++; continue; }
                if (*j.p == '}') { j.p++; break; }
                g_bad = 1; break;
            }
            if (g_bad) break;
            if (!seen_dt || !seen_sh || !seen_of || nshape < 1 || nshape > 8 || nofs != 2) {
                printf("incomplete header entry for %s\n", key); g_bad = 1; break;
            }
            if (g_nst >= MAX_ST) { printf("tensor table overflow at %s\n", key); g_bad = 1; break; }
            t = &g_st[g_nst++];
            snprintf(t->name, sizeof(t->name), "%s", key);
            t->shard = shard;
            t->ndim = nshape;
            for (i = 0; i < 8; i++) t->shape[i] = i < (uint64_t)nshape ? shape[i] : 1;
            t->off = offs[0];
            t->nbytes = offs[1] - offs[0];
            t->dtype = !strcmp(dt, "BF16") ? STD_BF16 :
                       !strcmp(dt, "F32") ? STD_F32 :
                       !strcmp(dt, "F16") ? STD_F16 :
                       !strcmp(dt, "I64") ? STD_I64 : STD_OTHER;
            if (t->dtype == STD_OTHER)
                printf("  note: %s has unhandled dtype %s\n", key, dt);
        }
        js_ws(&j);
        if (*j.p == ',') { j.p++; continue; }
        if (*j.p == '}') break;
        printf("bad header punctuation in %s\n", path); g_bad = 1; break;
    }
    free(hdr);
}

static int load_shards(const char *dir)
{
    DIR *d = opendir(dir);
    struct dirent *e;
    char names[MAX_SHARD][80];
    int i;
    if (!d) { printf("cannot open source dir %s\n", dir); return -1; }
    g_nshard = 0;
    while ((e = readdir(d)) != NULL) {
        size_t L = strlen(e->d_name);
        /* the suffix is 12 bytes; L-11 compared "safetensors" with
         * ".safetensors" and so matched nothing, which is why every run
         * reported 0 shards from a directory full of them */
        if (L > 12 && !strcmp(e->d_name + L - 12, ".safetensors")) {
            if (g_nshard >= MAX_SHARD) { printf("too many shards\n"); closedir(d); return -1; }
            snprintf(names[g_nshard], sizeof(names[0]), "%s", e->d_name);
            g_nshard++;
        }
    }
    closedir(d);
    qsort(names, (size_t)g_nshard, sizeof(names[0]), cmp_str);
    for (i = 0; i < g_nshard; i++) {
        char path[1024];
        snprintf(g_shard_name[i], sizeof(g_shard_name[i]), "%s", names[i]);
        snprintf(path, sizeof(path), "%s/%s", dir, names[i]);
        parse_shard(i, path);
        if (g_bad) return -1;
    }
    printf("parsed %d tensors from %d shards\n", g_nst, g_nshard);
    return 0;
}

/* ------------------------------------------------------------------ */
/* config.json (small; key search is enough for flat numeric fields)  */
/* ------------------------------------------------------------------ */
typedef struct {
    int64_t n_layer, n_embd, vocab, gdn_qk, gdn_v, gdn_head_dim, gdn_conv;
    int64_t q_heads, kv_heads, head_dim, rope_dim;
    double  rope_theta, eps;
    int64_t idx_heads, idx_head_dim, idx_top_k, compress;
    int64_t n_expert, n_expert_used, moe_ff, hc, hc_rank;
    int64_t ctx, eos32, bos32;
    int64_t ple_ngram, ple_heads_per, ple_head_dim, ple_base, ple_divisor;
    int64_t ple_layer;          /* zero-based HF layer index (ple_layer_ids[0] - 1) */
    int     is_full[64];
} hf_cfg;

static char *read_small_file(const char *path, size_t *len_out)
{
    FILE *f = fopen(path, "rb");
    long n;
    char *buf;
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    n = ftell(f);
    if (n < 0 || n > (64 << 20)) { fclose(f); return NULL; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    buf = (char *)malloc((size_t)n + 1);
    if (!buf) { fclose(f); return NULL; }
    if (n && fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return NULL; }
    buf[n] = 0;
    fclose(f);
    if (len_out) *len_out = (size_t)n;
    return buf;
}

/* find "key" at depth 1 of the JSON object at `obj` (which must point at
 * its '{'). Bare strstr finds nested objects' keys first - in this
 * config mtp (a child of text_config) carries its own
 * num_hidden_layers=1 BEFORE text_config's 40, which is exactly how a
 * first-occurrence search silently built a 1-layer plan in rev 1 of
 * this tool. Depth-1 lookup is the fix (frontier audit 1.1). */
static const char *json_find(const char *obj, const char *key)
{
    char pat[96];
    size_t pl;
    int depth = 0;
    const char *p;
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    pl = strlen(pat);
    for (p = obj; *p; p++) {
        if (*p == '"') {
            if (depth == 1 && !strncmp(p, pat, pl)) {
                const char *q = p + pl;
                while (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r') q++;
                if (*q == ':') return q + 1;
            }
            for (p++; *p && *p != '"'; p++)
                if (*p == '\\' && p[1]) p++;
            if (!*p) break;
        } else if (*p == '{' || *p == '[') depth++;
        else if (*p == '}' || *p == ']') { if (--depth == 0) break; }
    }
    return NULL;
}

static int cfg_int(const char *text, const char *key, int64_t *out)
{
    const char *p = json_find(text, key);
    char *end;
    long long v;
    if (!p) return -1;
    v = strtoll(p, &end, 10);
    if (end == p) return -1;
    *out = (int64_t)v;
    return 0;
}

static int cfg_double(const char *text, const char *key, double *out)
{
    const char *p = json_find(text, key);
    char *end;
    double v;
    if (!p) return -1;
    v = strtod(p, &end);
    if (end == p) return -1;
    *out = v;
    return 0;
}

static int load_config(const char *dir, hf_cfg *c)
{
    char path[1024];
    char *text, *tcbuf = NULL;
    const char *lt, *tc;
    int i, depth = 0;
    double prf = 0.0;

    memset(c, 0, sizeof(*c));
    snprintf(path, sizeof(path), "%s/config.json", dir);
    text = read_small_file(path, NULL);
    if (!text) { printf("cannot read %s\n", path); return -1; }

    /* Scope every key search to the text_config object. The file also
     * carries mtp/vision_config objects with same-named keys, and
     * mtp's num_hidden_layers (=1) appears FIRST in the file: an
     * unscoped search builds a 1-layer plan and reports the other 39
     * layers UNMAPPED (kepler review of a98fa1f). */
    tc = strstr(text, "\"text_config\"");
    if (!tc) { printf("config has no text_config\n"); free(text); return -1; }
    tc = strchr(tc, '{');
    if (!tc) { printf("config text_config not an object\n"); free(text); return -1; }
    {
        const char *p = tc;
        int in_str = 0;
        while (*p) {
            if (in_str) {
                if (*p == '\\') p++;
                else if (*p == '"') in_str = 0;
            } else if (*p == '"') in_str = 1;
            else if (*p == '{') depth++;
            else if (*p == '}' && --depth == 0) break;
            p++;
        }
        if (depth != 0) { printf("config text_config unbalanced\n"); free(text); return -1; }
        tcbuf = (char *)malloc((size_t)(p - tc) + 2);
        if (!tcbuf) { free(text); return -1; }
        memcpy(tcbuf, tc, (size_t)(p - tc) + 1);
        tcbuf[p - tc + 1] = 0;
    }
    free(text);
    text = tcbuf;

#define NEED_INT(field, key) do { if (cfg_int(text, key, &c->field) < 0) { printf("config missing %s\n", key); free(text); return -1; } } while (0)
    NEED_INT(n_layer, "num_hidden_layers");
    NEED_INT(n_embd, "hidden_size");
    NEED_INT(vocab, "vocab_size");
    NEED_INT(gdn_qk, "linear_num_key_heads");
    NEED_INT(gdn_v, "linear_num_value_heads");
    NEED_INT(gdn_head_dim, "linear_key_head_dim");
    NEED_INT(gdn_conv, "linear_conv_kernel_dim");
    NEED_INT(q_heads, "num_attention_heads");
    NEED_INT(kv_heads, "num_key_value_heads");
    NEED_INT(head_dim, "head_dim");
    NEED_INT(idx_heads, "indexer_n_heads");
    NEED_INT(idx_head_dim, "indexer_head_dim");
    NEED_INT(idx_top_k, "indexer_budget");
    NEED_INT(compress, "indexer_compress_ratio");
    NEED_INT(n_expert, "num_experts");
    NEED_INT(n_expert_used, "num_experts_per_tok");
    NEED_INT(moe_ff, "moe_intermediate_size");
    NEED_INT(hc, "hc_count");
    NEED_INT(hc_rank, "hc_lowrank");
    NEED_INT(ctx, "max_position_embeddings");
    NEED_INT(eos32, "eos_token_id");
    NEED_INT(ple_ngram, "ngram_size");
    NEED_INT(ple_heads_per, "heads_per_ngram");
    NEED_INT(ple_base, "ngram_vocab_size_base");
    NEED_INT(ple_divisor, "make_ngram_vocab_size_divisible_by");
    NEED_INT(ple_head_dim, "ple_embed_dim");
#undef NEED_INT
    if (cfg_double(text, "rms_norm_eps", &c->eps) < 0 ||
        cfg_double(text, "partial_rotary_factor", &prf) < 0) {
        printf("config missing a float field\n");
        free(text);
        return -1;
    }
    {
        /* rope_theta lives inside rope_parameters, not at depth 1 */
        const char *rp = json_find(text, "rope_parameters");
        if (!rp || cfg_double(rp, "rope_theta", &c->rope_theta) < 0) {
            printf("config missing rope_parameters.rope_theta\n");
            free(text);
            return -1;
        }
    }
    {
        /* invariants worth failing loudly on (frontier audit 1.7) */
        int64_t vdim = -1, sff = -1;
        if (cfg_int(text, "linear_value_head_dim", &vdim) < 0 || vdim != c->gdn_head_dim) {
            printf("config linear_value_head_dim != linear_key_head_dim\n");
            free(text);
            return -1;
        }
        if (cfg_int(text, "shared_expert_intermediate_size", &sff) < 0 || sff != c->moe_ff) {
            printf("config shared_expert_intermediate_size != moe_intermediate_size\n");
            free(text);
            return -1;
        }
    }
    {
        /* ple_layer_ids is one-based in HF config ([2] = second layer);
         * the engine and tensor names use the zero-based index (1) */
        const char *pl = json_find(text, "ple_layer_ids");
        long long first = -1;
        char *end = NULL;
        if (pl) {
            while (*pl && *pl != '[') pl++;
            if (*pl == '[') first = strtoll(pl + 1, &end, 10);
        }
        if (!end || end == pl + 1 || first < 1 || first > c->n_layer) {
            printf("config ple_layer_ids missing/implausible\n");
            free(text);
            return -1;
        }
        c->ple_layer = (int64_t)first - 1;
    }
    if (cfg_int(text, "bos_token_id", &c->bos32) < 0) c->bos32 = c->eos32;
    c->rope_dim = (int64_t)(c->head_dim * prf + 0.5);
    if (c->rope_dim <= 0 || c->n_layer > 64) { printf("implausible config\n"); free(text); return -1; }

    lt = json_find(text, "layer_types");
    if (!lt) { printf("config missing layer_types\n"); free(text); return -1; }
    /* the bracket opens the list once; it must not be tested per element,
     * which passed only while the mtp bug pinned n_layer to 1 */
    {
        js j;
        j.p = lt;
        js_ws(&j);
        if (*j.p != '[') { printf("bad layer_types\n"); free(text); return -1; }
        lt = j.p + 1;
    }
    for (i = 0; i < c->n_layer; i++) {
        char tmp[64];
        js jj;
        jj.p = lt;
        if (js_string(&jj, tmp, sizeof(tmp)) < 0) { printf("bad layer_types entry\n"); free(text); return -1; }
        lt = jj.p;
        while (*lt == ' ' || *lt == '\t' || *lt == '\n' || *lt == '\r' || *lt == ',') lt++;
        /* an unlisted kind used to become GDN by default: a wrong plan,
         * built quietly. The two the engine implements are the only two. */
        if (!strcmp(tmp, "full_attention")) c->is_full[i] = 1;
        else if (!strcmp(tmp, "linear_attention")) c->is_full[i] = 0;
        else { printf("unknown layer_types entry '%s'\n", tmp); free(text); return -1; }
    }
    /* invariant: num_hidden_layers must equal the layer_types count, or
     * a mis-scoped key (see above) builds a wrong-sized plan silently */
    while (*lt == ' ' || *lt == ',') lt++;
    if (*lt != ']') {
        printf("config layer_types count != num_hidden_layers (%" PRId64 ")\n", c->n_layer);
        free(text);
        return -1;
    }
    free(text);
    return 0;
}

/* ------------------------------------------------------------------ */
/* output plan                                                        */
/* ------------------------------------------------------------------ */
typedef struct { int src; uint64_t row0; uint64_t nrows; } seg_t;

/* Value transforms applied to a row after reading, before requantising.
 * HF storage differs from the engine's container contract in exactly
 * three places, all of which the GGUF conversion folds in (llama.cpp
 * conversion/qwen4exp.py and _LinearAttentionVReorderBase in qwen.py);
 * copying HF values raw is faithful bytes for a different model:
 *   XF_PLUS1   Qwen4MoeTextRMSNorm stores (gamma - 1) and computes with
 *              (1 + weight); the engine's rmsnorm takes gamma directly.
 *              Every plain RMSNorm gets this. The exception is the GDN
 *              gated norm (RMSNormGated multiplies by the weight as-is).
 *   XF_NEGEXP  HF A_log is log(A); the engine's decay is
 *              exp(a_log * softplus(...)) with a_log already -A.
 *   XF_COLPERM GDN out_proj input columns are grouped by v head in HF;
 *              the engine reads them in tiled v-head order (see the
 *              row permutation in build_plan), so column blocks permute
 *              identically. With block=1 it is the same permutation on
 *              the one-row-per-layer scalars (dt_bias; A_log combines
 *              it with the neg-exp as XF_NEGEXP_PERM). */
enum { XF_NONE = 0, XF_PLUS1, XF_NEGEXP, XF_COLPERM, XF_NEGEXP_PERM };

typedef struct {
    char     name[QW4_NAME_MAX];
    int      dtype;
    uint32_t cols;
    seg_t   *seg;
    int      nseg, segcap;
    uint64_t rows;
    int      group;
    int      xform;      /* XF_* */
    int      xf_block;   /* XF_COLPERM: values per head block */
    int      xf_blocks;  /* XF_COLPERM: number of head blocks */
    int      xf_ratio;   /* XF_COLPERM: v heads per qk head */
} otensor2;

/* Tiled v-head order: new (container) head h holds HF (grouped) head
 * (h % nqk) * r + h / nqk, r = nv / nqk. HF pairs value head h with key
 * head h / r (repeat_interleave); the engine pairs container head h
 * with key head h % nqk (ggml_repeat tiling). Under this map both
 * pairings name the same HF key head for every h. */
static int gdn_v_head(int h, int nv, int nqk)
{
    int r = nv / nqk;
    return (h % nqk) * r + h / nqk;
}

static otensor2 g_o[MAX_OT];
static int      g_no;
static char     g_consumed[MAX_ST];

enum {
    GRP_EXP_GATE, GRP_EXP_UP, GRP_EXP_DOWN, GRP_SHARED_GU, GRP_SHARED_DOWN,
    GRP_ROUTER, GRP_SA_Q, GRP_SA_KV, GRP_SA_O, GRP_IDX, GRP_GDN_QKVZ,
    GRP_GDN_OUT, GRP_GDN_AB, GRP_HC, GRP_HC_HEAD, GRP_EMB, GRP_OUT,
    GRP_PLE_PROJ, GRP_PLE_TABLE, GRP_VEC, GRP_N
};

typedef struct { int dtype[GRP_N]; } recipe_t;

static const char *group_name(int g)
{
    static const char *names[GRP_N] = {
        "exp_gate", "exp_up", "exp_down", "shared_gate_up", "shared_down",
        "router", "sa_q", "sa_kv", "sa_o", "idx", "gdn_qkvz", "gdn_out",
        "gdn_ab", "hc", "hc_head", "token_embd", "output", "ple_proj",
        "ple_table", "vec(f32)"
    };
    return (g >= 0 && g < GRP_N) ? names[g] : "?";
}

static void recipe_default(recipe_t *r)
{
    /* the slim-hcq8 container's dtypes, by tensor class (README recipe:
     * --ple --ple-q4 --down-q4 --hc-q8 on gguf2qw4's dst_dtype table) */
    r->dtype[GRP_EXP_GATE]   = QT_Q4;
    r->dtype[GRP_EXP_UP]     = QT_Q4;
    r->dtype[GRP_EXP_DOWN]   = QT_Q4;
    r->dtype[GRP_SHARED_GU]  = QT_Q4;
    r->dtype[GRP_SHARED_DOWN]= QT_Q8;
    r->dtype[GRP_ROUTER]     = QT_F32;
    r->dtype[GRP_SA_Q]       = QT_Q4;
    r->dtype[GRP_SA_KV]      = QT_Q4;
    r->dtype[GRP_SA_O]       = QT_Q8;
    r->dtype[GRP_IDX]        = QT_F32;
    r->dtype[GRP_GDN_QKVZ]   = QT_Q4;
    r->dtype[GRP_GDN_OUT]    = QT_Q8;
    r->dtype[GRP_GDN_AB]     = QT_F32;
    r->dtype[GRP_HC]         = QT_Q8;
    r->dtype[GRP_HC_HEAD]    = QT_Q8;
    r->dtype[GRP_EMB]        = QT_Q8;
    r->dtype[GRP_OUT]        = QT_Q8;
    r->dtype[GRP_PLE_PROJ]   = QT_F32;
    r->dtype[GRP_PLE_TABLE]  = QT_Q4;
    r->dtype[GRP_VEC]        = QT_F32;
}

static int failf(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    printf("REFUSE ");
    vprintf(fmt, ap);
    printf("\n");
    va_end(ap);
    g_bad = 1;
    return -1;
}

static int must_st(const char *name)
{
    int i = find_st(name);
    if (i < 0) failf("missing source tensor %s", name);
    return i;
}

/* try name, then name without a trailing .weight, then with one */
static int must_st2(const char *a, const char *b)
{
    int i = find_st(a);
    if (i >= 0) return i;
    i = find_st(b);
    if (i >= 0) return i;
    return must_st(a);
}

static int add_out(const char *name, int group, const recipe_t *rec, uint32_t cols, int oidx_hint)
{
    otensor2 *o;
    (void)oidx_hint;
    if (g_no >= MAX_OT) { failf("output tensor overflow at %s", name); return -1; }
    if (strlen(name) > QW4_NAME_MAX - 1) { failf("output name too long %s", name); return -1; }
    o = &g_o[g_no];
    memset(o, 0, sizeof(*o));
    snprintf(o->name, sizeof(o->name), "%s", name);
    o->dtype = eff_dtype(rec->dtype[group]);
    o->cols = cols;
    o->group = group;
    return g_no++;
}

static int add_seg(int oidx, int src, uint64_t row0, uint64_t nrows)
{
    otensor2 *o = &g_o[oidx];
    if (src < 0) return -1;
    if (o->nseg == o->segcap) {
        int nc = o->segcap ? o->segcap * 2 : 8;
        seg_t *ns = (seg_t *)realloc(o->seg, (size_t)nc * sizeof(seg_t));
        if (!ns) { failf("out of memory planning %s", o->name); return -1; }
        o->seg = ns;
        o->segcap = nc;
    }
    if (row0 + nrows > st_rows(&g_st[src]))
        return failf("%s segment rows [%" PRIu64 ", +%" PRIu64 ") outside %s (%" PRIu64 " rows)",
                     o->name, row0, nrows, g_st[src].name, st_rows(&g_st[src]));
    if (st_cols(&g_st[src]) != o->cols)
        return failf("%s cols %u but source %s has %u", o->name, o->cols,
                     g_st[src].name, (unsigned)st_cols(&g_st[src]));
    g_consumed[src] = 1;
    o->seg[o->nseg].src = src;
    o->seg[o->nseg].row0 = row0;
    o->seg[o->nseg].nrows = nrows;
    o->nseg++;
    o->rows += nrows;
    return 0;
}

/* whole source tensor -> one output (segment = everything) */
static int add_map_f(const char *outname, const char *srcname, int group, const recipe_t *rec,
                     int xf, int xf_block, int xf_blocks, int xf_ratio)
{
    int s = must_st(srcname);
    int o;
    if (s < 0) return -1;
    if (g_st[s].dtype != STD_BF16 && g_st[s].dtype != STD_F32 && g_st[s].dtype != STD_F16)
        return failf("%s dtype %d cannot be represented (expect BF16/F32)", srcname, g_st[s].dtype);
    o = add_out(outname, group, rec, (uint32_t)st_cols(&g_st[s]), 0);
    if (o < 0) return -1;
    g_o[o].xform = xf;
    g_o[o].xf_block = xf_block;
    g_o[o].xf_blocks = xf_blocks;
    g_o[o].xf_ratio = xf_ratio;
    return add_seg(o, s, 0, st_rows(&g_st[s]));
}

static int add_map(const char *outname, const char *srcname, int group, const recipe_t *rec)
{
    return add_map_f(outname, srcname, group, rec, XF_NONE, 0, 0, 0);
}

static int add_map2_f(const char *outname, const char *src_a, const char *src_b, int group, const recipe_t *rec,
                      int xf, int xf_block, int xf_blocks, int xf_ratio)
{
    int s = must_st2(src_a, src_b);
    int o;
    if (s < 0) return -1;
    if (g_st[s].dtype != STD_BF16 && g_st[s].dtype != STD_F32 && g_st[s].dtype != STD_F16)
        return failf("%s dtype %d cannot be represented (expect BF16/F32)", g_st[s].name, g_st[s].dtype);
    o = add_out(outname, group, rec, (uint32_t)st_cols(&g_st[s]), 0);
    if (o < 0) return -1;
    g_o[o].xform = xf;
    g_o[o].xf_block = xf_block;
    g_o[o].xf_blocks = xf_blocks;
    g_o[o].xf_ratio = xf_ratio;
    return add_seg(o, s, 0, st_rows(&g_st[s]));
}

static int add_map2(const char *outname, const char *src_a, const char *src_b, int group, const recipe_t *rec)
{
    return add_map2_f(outname, src_a, src_b, group, rec, XF_NONE, 0, 0, 0);
}

/* keyed by layer: blk.<L>.<suffix> */
static void blk_name(char *buf, size_t cap, int layer, const char *suffix)
{
    snprintf(buf, cap, "blk.%d.%s", layer, suffix);
}

static int build_hc_block(int layer, const char *hf_mod, const char *out_up,
                          const char *out_down, const char *out_norm,
                          const hf_cfg *cfg, const recipe_t *rec)
{
    char src[256], out[80];
    int s_up, s_dn, s_inj, s_nm, o;
    snprintf(src, sizeof(src), "model.language_model.layers.%d.%s.input_mix_weight_up.weight", layer, hf_mod);
    s_up = must_st(src);
    if (s_up < 0) return -1;
    blk_name(out, sizeof(out), layer, out_up);
    o = add_out(out, GRP_HC, rec, (uint32_t)st_cols(&g_st[s_up]), 0);
    if (o < 0 || add_seg(o, s_up, 0, st_rows(&g_st[s_up])) < 0) return -1;

    snprintf(src, sizeof(src), "model.language_model.layers.%d.%s.input_mix_weight_down.weight", layer, hf_mod);
    s_dn = must_st(src);
    snprintf(src, sizeof(src), "model.language_model.layers.%d.%s.block_inject_weight.weight", layer, hf_mod);
    s_inj = must_st(src);
    if (s_dn < 0 || s_inj < 0) return -1;
    if (st_rows(&g_st[s_dn]) != (uint64_t)cfg->hc_rank ||
        st_rows(&g_st[s_inj]) != (uint64_t)cfg->hc)
        return failf("layer %d %s down/inject rows %" PRIu64 "/%" PRIu64 ", config rank/hc %"
                     PRId64 "/%" PRId64, layer, hf_mod, st_rows(&g_st[s_dn]),
                     st_rows(&g_st[s_inj]), cfg->hc_rank, cfg->hc);
    if (st_cols(&g_st[s_dn]) != st_cols(&g_st[s_inj]))
        return failf("layer %d %s down/inject cols differ", layer, hf_mod);
    blk_name(out, sizeof(out), layer, out_down);
    o = add_out(out, GRP_HC, rec, (uint32_t)st_cols(&g_st[s_dn]), 0);
    if (o < 0) return -1;
    /* load-bearing order: mix-down rows first, then the hc block-inject rows */
    if (add_seg(o, s_dn, 0, st_rows(&g_st[s_dn])) < 0) return -1;
    if (add_seg(o, s_inj, 0, st_rows(&g_st[s_inj])) < 0) return -1;

    snprintf(src, sizeof(src), "model.language_model.layers.%d.%s.hc_norm.weight", layer, hf_mod);
    s_nm = must_st(src);
    if (s_nm < 0) return -1;
    blk_name(out, sizeof(out), layer, out_norm);
    o = add_out(out, GRP_VEC, rec, (uint32_t)st_cols(&g_st[s_nm]), 0);
    if (o < 0) return -1;
    g_o[o].xform = XF_PLUS1;   /* Qwen4MoeTextRMSNorm: gamma = 1 + weight */
    return add_seg(o, s_nm, 0, st_rows(&g_st[s_nm]));
}

static int build_plan(const hf_cfg *cfg, const recipe_t *rec, int *ple_nmult)
{
    char src[256], out[80];
    int L, i, ngdn = 0, nsa = 0;

    memset(g_consumed, 0, sizeof(g_consumed));
    g_no = 0;
    memset(g_o, 0, sizeof(g_o));

    /* top level */
    if (add_map("token_embd.weight", "model.language_model.embed_tokens.weight", GRP_EMB, rec) < 0) return -1;
    if (add_map("output.weight", "lm_head.weight", GRP_OUT, rec) < 0) return -1;

    /* output hyper-connection mixer (the model-level one) */
    {
        int s_up = must_st("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight");
        int s_dn = must_st("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight");
        /* the head mixer has NO block_inject_weight (only per-layer blocks
         * do): the engine calls qw4_hc_mix with NULL inject for the head,
         * so hc_head_down is the 256-row down matrix alone */
        int s_inj = find_st("model.language_model.hyper_connection_mixer.block_inject_weight.weight");
        int s_nm = must_st("model.language_model.hyper_connection_mixer.hc_norm.weight");
        int o;
        if (s_up < 0 || s_dn < 0 || s_nm < 0) return -1;
        o = add_out("hc_head_up.weight", GRP_HC_HEAD, rec, (uint32_t)st_cols(&g_st[s_up]), 0);
        if (o < 0 || add_seg(o, s_up, 0, st_rows(&g_st[s_up])) < 0) return -1;
        o = add_out("hc_head_down.weight", GRP_HC_HEAD, rec, (uint32_t)st_cols(&g_st[s_dn]), 0);
        if (o < 0) return -1;
        if (s_inj >= 0) {
            if (st_rows(&g_st[s_dn]) != (uint64_t)cfg->hc_rank ||
                st_rows(&g_st[s_inj]) != (uint64_t)cfg->hc)
                return failf("output mixer down/inject rows disagree with config");
            if (add_seg(o, s_dn, 0, st_rows(&g_st[s_dn])) < 0) return -1;
            if (add_seg(o, s_inj, 0, st_rows(&g_st[s_inj])) < 0) return -1;
        } else {
            if (st_rows(&g_st[s_dn]) != (uint64_t)cfg->hc_rank)
                return failf("output mixer down rows %" PRIu64 ", config rank %" PRId64,
                             st_rows(&g_st[s_dn]), cfg->hc_rank);
            if (add_seg(o, s_dn, 0, st_rows(&g_st[s_dn])) < 0) return -1;
        }
        o = add_out("hc_head_norm.weight", GRP_VEC, rec, (uint32_t)st_cols(&g_st[s_nm]), 0);
        if (o < 0) return -1;
        g_o[o].xform = XF_PLUS1;   /* Qwen4MoeTextRMSNorm: gamma = 1 + weight */
        if (add_seg(o, s_nm, 0, st_rows(&g_st[s_nm])) < 0) return -1;
    }

    for (L = 0; L < cfg->n_layer; L++) {
        if (build_hc_block(L, "attn_hyper_connection", "hc_attn_up.weight",
                           "hc_attn_down_inject.weight", "hc_attn_norm.weight", cfg, rec) < 0) return -1;
        if (build_hc_block(L, "mlp_hyper_connection", "hc_ffn_up.weight",
                           "hc_ffn_down_inject.weight", "hc_ffn_norm.weight", cfg, rec) < 0) return -1;

        if (!cfg->is_full[L]) {
            int s_qkv, s_z, s_a, s_b, o;
            uint64_t qk_each, vrows;
            ngdn++;
            snprintf(src, sizeof(src), "model.language_model.layers.%d.linear_attn.in_proj_qkv.weight", L);
            s_qkv = must_st(src);
            snprintf(src, sizeof(src), "model.language_model.layers.%d.linear_attn.in_proj_z.weight", L);
            s_z = must_st(src);
            if (s_qkv < 0 || s_z < 0) return -1;
            vrows = st_rows(&g_st[s_z]);
            if (st_rows(&g_st[s_qkv]) <= vrows || ((st_rows(&g_st[s_qkv]) - vrows) % 2))
                return failf("layer %d in_proj_qkv %" PRIu64 " rows vs in_proj_z %" PRIu64, L,
                             st_rows(&g_st[s_qkv]), vrows);
            qk_each = (st_rows(&g_st[s_qkv]) - vrows) / 2;
            if (qk_each != (uint64_t)(cfg->gdn_qk * cfg->gdn_head_dim))
                return failf("layer %d gdn q rows %" PRIu64 ", config heads*dim %" PRId64, L,
                             qk_each, cfg->gdn_qk * cfg->gdn_head_dim);
            blk_name(out, sizeof(out), L, "gdn.qk.weight");
            o = add_out(out, GRP_GDN_QKVZ, rec, (uint32_t)st_cols(&g_st[s_qkv]), 0);
            if (o < 0) return -1;
            if (add_seg(o, s_qkv, 0, qk_each) < 0) return -1;
            if (add_seg(o, s_qkv, qk_each, qk_each) < 0) return -1;
            /* V-head reorder, grouped -> tiled (gdn_v_head): every
             * per-v-head tensor permutes identically. q/k rows never move. */
            if (cfg->gdn_v <= 0 || cfg->gdn_qk <= 0 || cfg->gdn_v % cfg->gdn_qk)
                return failf("layer %d gdn v/qk heads %d/%d not a whole ratio",
                             L, (int)cfg->gdn_v, (int)cfg->gdn_qk);
            {
                int nv = (int)cfg->gdn_v, nqk = (int)cfg->gdn_qk, dk = (int)cfg->gdn_head_dim, h;
                if ((uint64_t)nv * (uint64_t)dk != vrows)
                    return failf("layer %d gdn v rows %" PRIu64 " != v_heads*dim %d", L, vrows, nv * dk);
                blk_name(out, sizeof(out), L, "gdn.v.weight");
                o = add_out(out, GRP_GDN_QKVZ, rec, (uint32_t)st_cols(&g_st[s_qkv]), 0);
                if (o < 0) return -1;
                for (h = 0; h < nv; h++)
                    if (add_seg(o, s_qkv, 2 * qk_each + (uint64_t)gdn_v_head(h, nv, nqk) * dk, dk) < 0) return -1;
                blk_name(out, sizeof(out), L, "gdn.z.weight");
                o = add_out(out, GRP_GDN_QKVZ, rec, (uint32_t)st_cols(&g_st[s_z]), 0);
                if (o < 0) return -1;
                for (h = 0; h < nv; h++)
                    if (add_seg(o, s_z, (uint64_t)gdn_v_head(h, nv, nqk) * dk, dk) < 0) return -1;
            }

            snprintf(src, sizeof(src), "model.language_model.layers.%d.linear_attn.in_proj_a.weight", L);
            s_a = must_st(src);
            snprintf(src, sizeof(src), "model.language_model.layers.%d.linear_attn.in_proj_b.weight", L);
            s_b = must_st(src);
            if (s_a < 0 || s_b < 0) return -1;
            if (st_elems(&g_st[s_a]) != st_elems(&g_st[s_b]))
                return failf("layer %d in_proj_a/b shapes differ", L);
            {
                int nv = (int)cfg->gdn_v, nqk = (int)cfg->gdn_qk, h;
                blk_name(out, sizeof(out), L, "gdn.a.weight");
                o = add_out(out, GRP_GDN_AB, rec, (uint32_t)st_cols(&g_st[s_a]), 0);
                if (o < 0) return -1;
                for (h = 0; h < nv; h++)
                    if (add_seg(o, s_a, (uint64_t)gdn_v_head(h, nv, nqk), 1) < 0) return -1;
                blk_name(out, sizeof(out), L, "gdn.b.weight");
                o = add_out(out, GRP_GDN_AB, rec, (uint32_t)st_cols(&g_st[s_b]), 0);
                if (o < 0) return -1;
                for (h = 0; h < nv; h++)
                    if (add_seg(o, s_b, (uint64_t)gdn_v_head(h, nv, nqk), 1) < 0) return -1;
            }

            snprintf(src, sizeof(src), "model.language_model.layers.%d.linear_attn.out_proj.weight", L);
            {
                int s_out = must_st(src);
                if (s_out < 0) return -1;
                /* the colperm apply loop is in bounds only if the head
                 * blocks tile the row exactly; assert it where the
                 * parameters are chosen, not after a silent overwrite */
                if (st_cols(&g_st[s_out]) != (uint32_t)((uint64_t)cfg->gdn_v * (uint64_t)cfg->gdn_head_dim))
                    return failf("layer %d out_proj cols %u != v_heads*head_dim %" PRId64,
                                 L, (unsigned)st_cols(&g_st[s_out]),
                                 cfg->gdn_v * cfg->gdn_head_dim);
            }
            blk_name(out, sizeof(out), L, "gdn.out.weight");
            if (add_map_f(out, src, GRP_GDN_OUT, rec, XF_COLPERM,
                          (int)cfg->gdn_head_dim, (int)cfg->gdn_v,
                          (int)(cfg->gdn_v / cfg->gdn_qk)) < 0) return -1;
            snprintf(src, sizeof(src), "model.language_model.layers.%d.linear_attn.conv1d.weight", L);
            {
                int s_conv = must_st(src);
                int nv = (int)cfg->gdn_v, nqk = (int)cfg->gdn_qk, dk = (int)cfg->gdn_head_dim, h;
                uint64_t qk_ch;
                if (s_conv < 0) return -1;
                qk_ch = 2 * qk_each;   /* conv channels: q|k first, then v */
                if (st_rows(&g_st[s_conv]) != qk_ch + (uint64_t)nv * dk)
                    return failf("layer %d conv1d rows %" PRIu64 " != qk+v channels %" PRIu64,
                                 L, st_rows(&g_st[s_conv]), qk_ch + (uint64_t)nv * dk);
                blk_name(out, sizeof(out), L, "gdn.conv.weight");
                o = add_out(out, GRP_VEC, rec, (uint32_t)st_cols(&g_st[s_conv]), 0);
                if (o < 0) return -1;
                if (add_seg(o, s_conv, 0, qk_ch) < 0) return -1;
                for (h = 0; h < nv; h++)
                    if (add_seg(o, s_conv, qk_ch + (uint64_t)gdn_v_head(h, nv, nqk) * dk, dk) < 0) return -1;
            }
            snprintf(src, sizeof(src), "model.language_model.layers.%d.linear_attn.norm.weight", L);
            blk_name(out, sizeof(out), L, "gdn.norm.weight");
            if (add_map(out, src, GRP_VEC, rec) < 0) return -1;
            {
                /* Per-v-head scalars stored as ONE row of nv values, so
                 * the permutation is an element permute at write time
                 * (XF_COLPERM with block=1), not row segments. A_log
                 * additionally negates+exps (XF_NEGEXP_PERM). */
                char alt[256];
                int nv = (int)cfg->gdn_v, s_v;
                snprintf(src, sizeof(src), "model.language_model.layers.%d.linear_attn.A_log", L);
                snprintf(alt, sizeof(alt), "model.language_model.layers.%d.linear_attn.A_log.weight", L);
                s_v = must_st2(src, alt);
                if (s_v < 0) return -1;
                if ((int)st_cols(&g_st[s_v]) != nv)
                    return failf("layer %d A_log cols %u != v heads %d", L,
                                 (unsigned)st_cols(&g_st[s_v]), nv);
                blk_name(out, sizeof(out), L, "gdn.a_log");
                o = add_out(out, GRP_VEC, rec, (uint32_t)st_cols(&g_st[s_v]), 0);
                if (o < 0) return -1;
                g_o[o].xform = XF_NEGEXP_PERM;
                g_o[o].xf_block = 1;
                g_o[o].xf_blocks = nv;
                g_o[o].xf_ratio = nv / (int)cfg->gdn_qk;
                if (add_seg(o, s_v, 0, st_rows(&g_st[s_v])) < 0) return -1;
                snprintf(src, sizeof(src), "model.language_model.layers.%d.linear_attn.dt_bias", L);
                snprintf(alt, sizeof(alt), "model.language_model.layers.%d.linear_attn.dt_bias.weight", L);
                s_v = must_st2(src, alt);
                if (s_v < 0) return -1;
                if ((int)st_cols(&g_st[s_v]) != nv)
                    return failf("layer %d dt_bias cols %u != v heads %d", L,
                                 (unsigned)st_cols(&g_st[s_v]), nv);
                blk_name(out, sizeof(out), L, "gdn.dt.bias");
                o = add_out(out, GRP_VEC, rec, (uint32_t)st_cols(&g_st[s_v]), 0);
                if (o < 0) return -1;
                g_o[o].xform = XF_COLPERM;
                g_o[o].xf_block = 1;
                g_o[o].xf_blocks = nv;
                g_o[o].xf_ratio = nv / (int)cfg->gdn_qk;
                if (add_seg(o, s_v, 0, st_rows(&g_st[s_v])) < 0) return -1;
            }
        } else {
            int s_k, s_v, s_iq, o;
            uint64_t tot, qrows, krows;
            nsa++;
            snprintf(src, sizeof(src), "model.language_model.layers.%d.self_attn.q_proj.weight", L);
            blk_name(out, sizeof(out), L, "sa.q.weight");
            if (add_map(out, src, GRP_SA_Q, rec) < 0) return -1;
            snprintf(src, sizeof(src), "model.language_model.layers.%d.self_attn.k_proj.weight", L);
            s_k = must_st(src);
            snprintf(src, sizeof(src), "model.language_model.layers.%d.self_attn.v_proj.weight", L);
            s_v = must_st(src);
            if (s_k < 0 || s_v < 0) return -1;
            if (st_elems(&g_st[s_k]) != st_elems(&g_st[s_v]) ||
                st_cols(&g_st[s_k]) != st_cols(&g_st[s_v]))
                return failf("layer %d k/v proj shapes differ", L);
            blk_name(out, sizeof(out), L, "sa.kv.weight");
            o = add_out(out, GRP_SA_KV, rec, (uint32_t)st_cols(&g_st[s_k]), 0);
            if (o < 0) return -1;
            /* engine reads k from rows [0,kvd) and v from [kvd,2*kvd) */
            if (add_seg(o, s_k, 0, st_rows(&g_st[s_k])) < 0) return -1;
            if (add_seg(o, s_v, 0, st_rows(&g_st[s_v])) < 0) return -1;
            snprintf(src, sizeof(src), "model.language_model.layers.%d.self_attn.o_proj.weight", L);
            blk_name(out, sizeof(out), L, "sa.o.weight");
            if (add_map(out, src, GRP_SA_O, rec) < 0) return -1;
            snprintf(src, sizeof(src), "model.language_model.layers.%d.self_attn.q_norm.weight", L);
            blk_name(out, sizeof(out), L, "sa.q_norm.weight");
            if (add_map_f(out, src, GRP_VEC, rec, XF_PLUS1, 0, 0, 0) < 0) return -1;
            snprintf(src, sizeof(src), "model.language_model.layers.%d.self_attn.k_norm.weight", L);
            blk_name(out, sizeof(out), L, "sa.k_norm.weight");
            if (add_map_f(out, src, GRP_VEC, rec, XF_PLUS1, 0, 0, 0) < 0) return -1;

            snprintf(src, sizeof(src), "model.language_model.layers.%d.self_attn.indexer.index_qk_proj.weight", L);
            s_iq = must_st(src);
            if (s_iq < 0) return -1;
            tot = st_rows(&g_st[s_iq]);
            krows = (uint64_t)cfg->idx_head_dim;
            if (tot <= krows) return failf("layer %d index_qk_proj %" PRIu64 " rows", L, tot);
            qrows = tot - krows;
            if (qrows != (uint64_t)(cfg->idx_heads * cfg->idx_head_dim))
                return failf("layer %d indexer fused rows %" PRIu64 "+%" PRIu64 ", config %"
                             PRId64 "x%" PRId64, L, qrows, krows, cfg->idx_heads, cfg->idx_head_dim);
            blk_name(out, sizeof(out), L, "sa.idx.q.weight");
            o = add_out(out, GRP_IDX, rec, (uint32_t)st_cols(&g_st[s_iq]), 0);
            if (o < 0 || add_seg(o, s_iq, 0, qrows) < 0) return -1;
            blk_name(out, sizeof(out), L, "sa.idx.k.weight");
            o = add_out(out, GRP_IDX, rec, (uint32_t)st_cols(&g_st[s_iq]), 0);
            if (o < 0 || add_seg(o, s_iq, qrows, krows) < 0) return -1;
            snprintf(src, sizeof(src), "model.language_model.layers.%d.self_attn.indexer.q_layernorm.weight", L);
            blk_name(out, sizeof(out), L, "sa.idx_q_norm.weight");
            if (add_map_f(out, src, GRP_VEC, rec, XF_PLUS1, 0, 0, 0) < 0) return -1;
            snprintf(src, sizeof(src), "model.language_model.layers.%d.self_attn.indexer.k_layernorm.weight", L);
            blk_name(out, sizeof(out), L, "sa.idx_k_norm.weight");
            if (add_map_f(out, src, GRP_VEC, rec, XF_PLUS1, 0, 0, 0) < 0) return -1;
        }

        /* mlp */
        {
            int s_gu, s_dn, o;
            uint64_t nexp, per, gate_rows;
            snprintf(src, sizeof(src), "model.language_model.layers.%d.mlp.gate.weight", L);
            blk_name(out, sizeof(out), L, "moe.router.weight");
            if (add_map(out, src, GRP_ROUTER, rec) < 0) return -1;
            snprintf(src, sizeof(src), "model.language_model.layers.%d.mlp.shared_expert_gate.weight", L);
            blk_name(out, sizeof(out), L, "moe.shexp_gate.weight");
            if (add_map(out, src, GRP_ROUTER, rec) < 0) return -1;

            snprintf(src, sizeof(src), "model.language_model.layers.%d.mlp.experts.gate_up_proj", L);
            s_gu = must_st(src);
            snprintf(src, sizeof(src), "model.language_model.layers.%d.mlp.experts.down_proj", L);
            s_dn = must_st(src);
            if (s_gu < 0 || s_dn < 0) return -1;
            if (g_st[s_gu].ndim != 3 || g_st[s_dn].ndim != 3)
                return failf("layer %d experts tensors are not 3-D", L);
            nexp = g_st[s_gu].shape[0];
            per = g_st[s_gu].shape[1];
            if (nexp != (uint64_t)cfg->n_expert || per % 2 ||
                g_st[s_gu].shape[2] != (uint64_t)cfg->n_embd ||
                g_st[s_dn].shape[0] != nexp || g_st[s_dn].shape[2] != per / 2)
                return failf("layer %d experts shapes disagree with config", L);
            gate_rows = per / 2;
            blk_name(out, sizeof(out), L, "moe.exp.gate");
            o = add_out(out, GRP_EXP_GATE, rec, (uint32_t)g_st[s_gu].shape[2], 0);
            if (o < 0) return -1;
            for (i = 0; i < (int)nexp; i++)
                if (add_seg(o, s_gu, (uint64_t)i * per, gate_rows) < 0) return -1;
            blk_name(out, sizeof(out), L, "moe.exp.up");
            o = add_out(out, GRP_EXP_UP, rec, (uint32_t)g_st[s_gu].shape[2], 0);
            if (o < 0) return -1;
            for (i = 0; i < (int)nexp; i++)
                if (add_seg(o, s_gu, (uint64_t)i * per + gate_rows, gate_rows) < 0) return -1;
            blk_name(out, sizeof(out), L, "moe.exp.down");
            o = add_out(out, GRP_EXP_DOWN, rec, (uint32_t)g_st[s_dn].shape[2], 0);
            if (o < 0 || add_seg(o, s_dn, 0, st_rows(&g_st[s_dn])) < 0) return -1;

            snprintf(src, sizeof(src), "model.language_model.layers.%d.mlp.shared_expert.gate_proj.weight", L);
            blk_name(out, sizeof(out), L, "moe.shared.gate");
            if (add_map(out, src, GRP_SHARED_GU, rec) < 0) return -1;
            snprintf(src, sizeof(src), "model.language_model.layers.%d.mlp.shared_expert.up_proj.weight", L);
            blk_name(out, sizeof(out), L, "moe.shared.up");
            if (add_map(out, src, GRP_SHARED_GU, rec) < 0) return -1;
            snprintf(src, sizeof(src), "model.language_model.layers.%d.mlp.shared_expert.down_proj.weight", L);
            blk_name(out, sizeof(out), L, "moe.shared.down");
            if (add_map(out, src, GRP_SHARED_DOWN, rec) < 0) return -1;
        }
    }
    if (ngdn + nsa != (int)cfg->n_layer)
        return failf("layer type counts %d GDN + %d SA != %d layers", ngdn, nsa, (int)cfg->n_layer);

    /* PLE tensors (dst names exactly as container.c need()s them) */
    {
        static const char *srcs[6] = {
            "ple.key_proj", "ple.value_proj", "ple.norm_key",
            "ple.norm_query", "ple.norm_conv", "ple.conv1d",
        };
        static const char *dsts[6] = {
            "ple.key.weight", "ple.value.weight", "ple.norm_key.weight",
            "ple.norm_query.weight", "ple.norm_conv.weight", "ple.conv1d.weight",
        };
        char dstnm[80];
        int o;
        for (i = 0; i < 6; i++) {
            char alt[256];
            snprintf(dstnm, sizeof(dstnm), "blk.%d.%s", (int)cfg->ple_layer, dsts[i]);
            snprintf(src, sizeof(src), "model.language_model.layers.%d.%s.weight",
                     (int)cfg->ple_layer, srcs[i]);
            snprintf(alt, sizeof(alt), "model.language_model.layers.%d.%s",
                     (int)cfg->ple_layer, srcs[i]);
            /* indices 2..4 are the three PLE RMSNorms: gamma = 1 + weight */
            if (i >= 2 && i <= 4) {
                if (add_map2_f(dstnm, src, alt, GRP_PLE_PROJ, rec, XF_PLUS1, 0, 0, 0) < 0) return -1;
            } else if (add_map2(dstnm, src, alt, GRP_PLE_PROJ, rec) < 0) return -1;
        }
        /* fused ngram table: shard_0..127 numeric order, asserted */
        {
            uint64_t total_rows = 0;
            int nsh = 0, k;
            o = -1;
            for (k = 0; k < 1024; k++) {
                char nm[256];
                int s;
                snprintf(nm, sizeof(nm),
                         "model.language_model.layers.%d.ple.ple_embedding.ngram_embedding.shard_%d.weight",
                         (int)cfg->ple_layer, k);
                s = find_st(nm);
                if (s < 0) {
                    snprintf(nm, sizeof(nm),
                             "model.language_model.layers.%d.ple.ple_embedding.ngram_embedding.shard_%d",
                             (int)cfg->ple_layer, k);
                    s = find_st(nm);
                }
                if (s < 0) break;
                if (o < 0) {
                    o = add_out("per_layer_token_embd.weight", GRP_PLE_TABLE, rec,
                                (uint32_t)st_cols(&g_st[s]), 0);
                    if (o < 0) return -1;
                }
                if (st_cols(&g_st[s]) != g_o[o].cols)
                    return failf("PLE shard %s cols differ", g_st[s].name);
                if (add_seg(o, s, 0, st_rows(&g_st[s])) < 0) return -1;
                total_rows += st_rows(&g_st[s]);
                nsh++;
            }
            if (nsh == 0) return failf("no PLE ngram shards found");
            printf("PLE table: %d shards, %" PRIu64 " rows x %u cols\n", nsh, total_rows, g_o[o].cols);
        }
        /* multipliers + head offset/size buffers are metadata, not
         * segments; mark consumed here (build_meta reads their values
         * and asserts offsets/sizes against the prime computation) */
        {
            char n1[256], n2[280];
            int s, so, sv, k;
            snprintf(n1, sizeof(n1), "model.language_model.layers.%d.ple.ple_embedding.layer_multipliers",
                     (int)cfg->ple_layer);
            snprintf(n2, sizeof(n2), "%s.weight", n1);
            s = must_st2(n1, n2);
            if (s < 0) return -1;
            g_consumed[s] = 1;
            *ple_nmult = (int)st_elems(&g_st[s]);
            snprintf(n1, sizeof(n1), "model.language_model.layers.%d.ple.ple_embedding.ngram_heads_offsets",
                     (int)cfg->ple_layer);
            snprintf(n2, sizeof(n2), "%s.weight", n1);
            so = must_st2(n1, n2);
            snprintf(n1, sizeof(n1), "model.language_model.layers.%d.ple.ple_embedding.ngram_heads_vocab_sizes",
                     (int)cfg->ple_layer);
            snprintf(n2, sizeof(n2), "%s.weight", n1);
            sv = must_st2(n1, n2);
            if (so < 0 || sv < 0) return -1;
            g_consumed[so] = 1;
            g_consumed[sv] = 1;
            for (k = 0; k < 2; k++) {
                int t = k ? sv : so;
                if (g_st[t].dtype != STD_I64)
                    return failf("%s dtype %d, expected I64", g_st[t].name, g_st[t].dtype);
            }
        }
    }

    /* coverage: every source tensor consumed or on the skiplist */
    {
        int skipl = 0, unconsumed = 0;
        for (i = 0; i < g_nst; i++) {
            if (g_consumed[i]) continue;
            if (!strncmp(g_st[i].name, "model.visual.", 13) || !strncmp(g_st[i].name, "mtp.", 4)) {
                skipl++;
                continue;
            }
            if (unconsumed < 10) printf("  UNMAPPED %s\n", g_st[i].name);
            unconsumed++;
        }
        printf("coverage: %d consumed, %d skiplisted (vision/mtp), %d unmapped\n",
               g_nst - skipl - unconsumed, skipl, unconsumed);
        if (unconsumed) return failf("%d source tensors unmapped (see above)", unconsumed);
    }
    printf("planned %d output tensors\n", g_no);
    return 0;
}

/* ------------------------------------------------------------------ */
/* PLE head ranges: nth prime after (base-1), cumulative offsets.      */
/* Deterministic from config alone (upstream Qwen4MoeTextNGram-       */
/* Embedding); the converter asserts round_up(sum, divisor) equals    */
/* the actual PLE shard row total, so a wrong base fails loudly       */
/* instead of silently disabling the PLE branch in the loader.        */
/* ------------------------------------------------------------------ */
static int is_prime64(uint64_t v)
{
    uint64_t d, r;
    if (v < 2) return 0;
    if (v % 2 == 0) return v == 2;
    r = (uint64_t)sqrt((double)v);
    for (d = 3; d <= r; d += 2)
        if (v % d == 0) return 0;
    return 1;
}

static int ple_ranges(const hf_cfg *cfg, uint64_t *off, uint64_t *size,
                      int *nheads_out, uint64_t *padded_out)
{
    int nh = (int)((cfg->ple_ngram - 1) * cfg->ple_heads_per);
    int i;
    uint64_t prime = cfg->ple_base - 1, total = 0;
    if (nh <= 0 || nh > 64) return failf("implausible PLE head count %d", nh);
    for (i = 0; i < nh; i++) {
        prime++;
        while (!is_prime64(prime)) prime++;
        size[i] = prime;
        off[i] = total;
        total += prime;
    }
    *nheads_out = nh;
    *padded_out = (total + (uint64_t)cfg->ple_divisor - 1) /
                  (uint64_t)cfg->ple_divisor * (uint64_t)cfg->ple_divisor;
    return 0;
}

/* read a whole I64 tensor (layer_multipliers) from its shard.
 * Values are read straight into host int64_t: safetensors is
 * little-endian, so this assumes a little-endian host - true for the
 * whole R3 target set (x86-64, AArch64 LE), not portable to BE. */
static int read_i64_tensor(const char *name, int64_t *vals, int maxn, int *outn)
{
    int s = find_st(name);
    uint64_t n;
    FILE *f;
    char path[1024];
    if (s < 0) {
        char alt[256];
        snprintf(alt, sizeof(alt), "%s.weight", name);
        s = find_st(alt);
    }
    if (s < 0) return failf("missing %s", name);
    if (g_st[s].dtype != STD_I64) return failf("%s dtype %d, expected I64", name, g_st[s].dtype);
    n = st_elems(&g_st[s]);
    if (n > (uint64_t)maxn) return failf("%s has %" PRIu64 " values, buffer %d", name, n, maxn);
    snprintf(path, sizeof(path), "%s/%s", g_dir, g_shard_name[g_st[s].shard]);
    f = fopen(path, "rb");
    if (!f) return failf("cannot open %s", path);
    if (QSEEK(f, (long long)(g_shard_data_off[g_st[s].shard] + g_st[s].off), SEEK_SET) != 0 ||
        fread(vals, 8, (size_t)n, f) != (size_t)n) {
        fclose(f);
        return failf("short read on %s", name);
    }
    fclose(f);
    *outn = (int)n;
    return 0;
}

static int meta_app(char *buf, size_t cap, size_t *used, const char *fmt, ...)
{
    va_list ap;
    int w;
    if (*used >= cap) return -1;
    va_start(ap, fmt);
    w = vsnprintf(buf + *used, cap - *used, fmt, ap);
    va_end(ap);
    if (w < 0 || (size_t)w >= cap - *used) return -1;
    *used += (size_t)w;
    return 0;
}

/* metadata text, same keys/format gguf2qw4 writes (see its convert_file) */
static int build_meta(const hf_cfg *cfg, char *buf, size_t cap, size_t *out_len)
{
    size_t used = 0;
    int mf = 0, i, nh = 0;
    uint64_t off[64], size[64], padded = 0;
    int64_t mult[8];
    int nmult = 0;

    mf = meta_app(buf, cap, &used,
             "arch = qwen4exp\n"
             "quant_version = %d\n"
             "n_layer = %" PRId64 "\n"
             "n_embd = %" PRId64 "\n"
             "vocab = %" PRId64 "\n"
             "gdn_qk_heads = %" PRId64 "\n"
             "gdn_v_heads = %" PRId64 "\n"
             "gdn_head_dim = %" PRId64 "\n"
             "gdn_conv = %" PRId64 "\n"
             "q_heads = %" PRId64 "\n"
             "kv_heads = %" PRId64 "\n"
             "head_dim = %" PRId64 "\n"
             "rope_dim = %" PRId64 "\n"
             "rope_theta = %.0f\n"
             "idx_heads = %" PRId64 "\n"
             "idx_head_dim = %" PRId64 "\n"
             "idx_kpool = %" PRId64 "\n"
             "sparse_block = %" PRId64 "\n"
             "sparse_budget = %" PRId64 "\n"
             "n_expert = %" PRId64 "\n"
             "n_expert_used = %" PRId64 "\n"
             "n_shared_expert = 1\n"
             "moe_ff = %" PRId64 "\n"
             "hc = %" PRId64 "\n"
             "hc_rank = %" PRId64 "\n"
             "qq_gate = 1\n"
             "ngram_layer = -1\n"
             "ngram_rows = 0\n"
             "gr_branches = 0\n"
             "rms_eps = %.9g\n"
             "ctx_max = %" PRId64 "\n"
             "eos = %" PRId64 "\n"
             "bos = %" PRId64 "\n",
             (int)(conv_f16scales ? QW4_VERSION_F16 : QW4_VERSION),
             cfg->n_layer, cfg->n_embd, cfg->vocab,
             cfg->gdn_qk, cfg->gdn_v, cfg->gdn_head_dim, cfg->gdn_conv,
             cfg->q_heads, cfg->kv_heads, cfg->head_dim, cfg->rope_dim,
             cfg->rope_theta, cfg->idx_heads, cfg->idx_head_dim,
             cfg->compress, cfg->compress, cfg->idx_top_k,
             cfg->n_expert, cfg->n_expert_used, cfg->moe_ff,
             cfg->hc, cfg->hc_rank, cfg->eps, cfg->ctx, cfg->eos32, cfg->bos32);
    if (mf) return -1;

    /* im_start/im_end: the loader reads them and serve uses them to emit
     * the special tokens; without them chat prompts are assembled from
     * the wrong token boundaries silently. tokenizer_config.json stores
     * added tokens as {"248045": {"content": "<|im_start|>", ...}} - the
     * id is the KEY - so the vocabulary blob itself is the authority:
     * convert mode asserts entry[im_start] is "<|im_start|>" (and the
     * same for im_end/eos/bos) before writing anything. The constants
     * here are this model's known ids, gated by that assert. */
    if (!mf) {
        mf = meta_app(buf, cap, &used, "im_start = 248045\nim_end = 248046\n");
    }
    if (mf) return -1;

    if (ple_ranges(cfg, off, size, &nh, &padded) < 0) return -1;
    /* ple_head_dim in the container is the PER-HEAD row width
     * (ple_embed_dim / ngram_heads = 2048/16 = 128), not ple_embed_dim:
     * writing 2048 makes the loader stride heads by 2048 with 128 real
     * values each and PLE silently becomes noise (kepler review S1). */
    {
        int64_t head_dim = cfg->ple_head_dim / nh;
        int64_t ck_off[64], ck_size[64];
        char nm[256];
        int nck = 0, o = -1, k2;
        if (cfg->ple_head_dim % nh || head_dim <= 0)
            return failf("ple_embed_dim %" PRId64 " not divisible by %d heads",
                         cfg->ple_head_dim, nh);
        for (i = 0; i < g_no; i++)
            if (!strcmp(g_o[i].name, "per_layer_token_embd.weight")) o = i;
        if (o < 0) return failf("PLE table missing from plan");
        if (g_o[o].rows != padded)
            return failf("PLE padded rows %" PRIu64 " != shard row sum %" PRIu64
                         " (prime base or ple_layer_index wrong?)", padded, g_o[o].rows);
        if (g_o[o].cols != (uint32_t)head_dim)
            return failf("PLE table cols %u, expect ple_head_dim %" PRId64, g_o[o].cols, head_dim);
        snprintf(nm, sizeof(nm), "blk.%d.ple.key.weight", (int)cfg->ple_layer);
        for (i = 0; i < g_no; i++) {
            if (!strcmp(g_o[i].name, nm) &&
                g_o[i].cols != (uint32_t)(nh * head_dim))
                return failf("ple.key cols %u, expect nh*head_dim %d", g_o[i].cols, nh * (int)head_dim);
        }
        /* checkpoint is the source of truth; primes are the cross-check */
        snprintf(nm, sizeof(nm), "model.language_model.layers.%d.ple.ple_embedding.ngram_heads_offsets",
                 (int)cfg->ple_layer);
        if (read_i64_tensor(nm, ck_off, 64, &nck) < 0) return -1;
        if (nck != nh) return failf("checkpoint ngram_heads_offsets count %d, computed %d", nck, nh);
        for (k2 = 0; k2 < nh; k2++)
            if (ck_off[k2] < 0 || (uint64_t)ck_off[k2] != off[k2])
                return failf("checkpoint head offset[%d] %" PRId64 ", prime computation %" PRIu64, k2, ck_off[k2], off[k2]);
        snprintf(nm, sizeof(nm), "model.language_model.layers.%d.ple.ple_embedding.ngram_heads_vocab_sizes",
                 (int)cfg->ple_layer);
        if (read_i64_tensor(nm, ck_size, 64, &nck) < 0) return -1;
        if (nck != nh) return failf("checkpoint ngram_heads_vocab_sizes count %d, computed %d", nck, nh);
        for (k2 = 0; k2 < nh; k2++)
            if (ck_size[k2] < 0 || (uint64_t)ck_size[k2] != size[k2])
                return failf("checkpoint head size[%d] %" PRId64 ", prime computation %" PRIu64, k2, ck_size[k2], size[k2]);
    }
    {
        char nm[256];
        snprintf(nm, sizeof(nm), "model.language_model.layers.%d.ple.ple_embedding.layer_multipliers",
                 (int)cfg->ple_layer);
        if (read_i64_tensor(nm, mult, 8, &nmult) < 0) return -1;
    }

    mf = meta_app(buf, cap, &used,
             "ple_layer = %" PRId64 "\nple_ngram = %" PRId64 "\nple_heads = %d\n"
             "ple_head_dim = %" PRId64 "\n",
             cfg->ple_layer, cfg->ple_ngram, nh, cfg->ple_head_dim / nh);
    if (!mf) {
        mf = meta_app(buf, cap, &used, "ple_head_ranges = ");
        for (i = 0; i < nh && !mf; i++)
            mf = meta_app(buf, cap, &used, "%s%" PRIu64 ":%" PRIu64,
                          i ? "," : "", off[i], size[i]);
        if (!mf) mf = meta_app(buf, cap, &used, "\n");
    }
    if (!mf) {
        mf = meta_app(buf, cap, &used, "ple_layer_multipliers = ");
        for (i = 0; i < nmult && !mf; i++)
            mf = meta_app(buf, cap, &used, "%s%" PRId64, i ? "," : "", mult[i]);
        if (!mf) mf = meta_app(buf, cap, &used, "\n");
    }
    if (mf) return -1;
    *out_len = used;
    return 0;
}

/* ------------------------------------------------------------------ */
/* row readers + convert core                                         */
/* ------------------------------------------------------------------ */
typedef int (*row_reader)(void *ctx, int src, uint64_t row0, uint64_t nrows,
                          float *dst, uint32_t cols);

static float half_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t bits;
    float f;
    if (exp == 31) bits = sign | (0xffu << 23) | (mant << 13);
    else if (exp == 0) bits = sign | (mant << 13);
    else               bits = sign | (exp << 23) | (mant << 13);
    memcpy(&f, &bits, 4);
    return f;
}

typedef struct {
    FILE   *sh[MAX_SHARD];
    uint8_t *scratch;
    size_t  scratch_cap;
    /* read pacing (--max-mbps): sleep while ahead of the target rate so
     * a 106 GiB conversion does not saturate the SSD under the user */
    uint64_t rate_bps;        /* 0 = unlimited */
    uint64_t bytes_read;
    struct timespec t0;
    int      t0_set;
} file_reader;

static double ts_elapsed(const struct timespec *a, const struct timespec *b)
{
    return (double)(b->tv_sec - a->tv_sec) + (double)(b->tv_nsec - a->tv_nsec) / 1e9;
}

static void pace_reads(file_reader *fr, uint64_t added)
{
    fr->bytes_read += added;
    if (!fr->rate_bps) return;
    if (!fr->t0_set) {
        clock_gettime(CLOCK_MONOTONIC, &fr->t0);
        fr->t0_set = 1;
        return;
    }
    for (;;) {
        struct timespec now;
        double el, allow;
        clock_gettime(CLOCK_MONOTONIC, &now);
        el = ts_elapsed(&fr->t0, &now);
        allow = (double)fr->bytes_read / (double)fr->rate_bps;
        if (allow <= el) break;
        {
            double wait = allow - el;
            struct timespec req;
            if (wait > 0.25) wait = 0.25;
            req.tv_sec = (time_t)wait;
            req.tv_nsec = (long)((wait - (double)req.tv_sec) * 1e9);
            nanosleep(&req, NULL);
        }
    }
}

static int read_rows_file(void *ctx, int src, uint64_t row0, uint64_t nrows,
                          float *dst, uint32_t cols)
{
    file_reader *fr = (file_reader *)ctx;
    const st_tensor *t = &g_st[src];
    int eb = st_elem_bytes(t->dtype);
    uint64_t row_elems = st_cols(t);
    uint64_t bytes;
    FILE *f;
    uint64_t i, n;

    if (eb == 0) return failf("%s dtype %d cannot be read as floats", t->name, t->dtype);
    if (row_elems != cols)
        return failf("%s row elems %" PRIu64 " != plan cols %u", t->name, row_elems, cols);
    bytes = nrows * row_elems * (uint64_t)eb;
    if (bytes > fr->scratch_cap) {
        uint8_t *ns = (uint8_t *)realloc(fr->scratch, (size_t)bytes);
        if (!ns) return failf("out of memory reading %s", t->name);
        fr->scratch = ns;
        fr->scratch_cap = (size_t)bytes;
    }
    if (!fr->sh[t->shard]) {
        char path[1024];
        snprintf(path, sizeof(path), "%s/%s", g_dir, g_shard_name[t->shard]);
        fr->sh[t->shard] = fopen(path, "rb");
        if (!fr->sh[t->shard]) return failf("cannot open shard %s", path);
    }
    f = fr->sh[t->shard];
    if (QSEEK(f, (long long)(g_shard_data_off[t->shard] + t->off +
                             row0 * row_elems * (uint64_t)eb), SEEK_SET) != 0)
        return failf("seek failed in %s", t->name);
    if (fread(fr->scratch, 1, (size_t)bytes, f) != (size_t)bytes)
        return failf("short read in %s", t->name);
    pace_reads(fr, bytes);

    n = nrows * row_elems;
    if (t->dtype == STD_F32) {
        memcpy(dst, fr->scratch, (size_t)bytes);
    } else if (t->dtype == STD_BF16) {
        for (i = 0; i < n; i++) {
            uint16_t h = (uint16_t)(fr->scratch[2 * i] | (fr->scratch[2 * i + 1] << 8));
            uint32_t bits = (uint32_t)h << 16;
            memcpy(&dst[i], &bits, 4);
        }
    } else if (t->dtype == STD_F16) {
        for (i = 0; i < n; i++) {
            uint16_t h = (uint16_t)(fr->scratch[2 * i] | (fr->scratch[2 * i + 1] << 8));
            dst[i] = half_to_f32(h);
        }
    }
    return 0;
}

static void file_reader_close(file_reader *fr)
{
    int i;
    for (i = 0; i < MAX_SHARD; i++) if (fr->sh[i]) fclose(fr->sh[i]);
    free(fr->scratch);
}

static uint64_t blob_size(FILE *f)
{
    long long cur, end;
    if (!f) return 0;
    cur = (long long)QTELL(f);
    if (QSEEK(f, 0, SEEK_END) != 0) return 0;
    end = (long long)QTELL(f);
    QSEEK(f, cur, SEEK_SET);
    return end < 0 ? 0 : (uint64_t)end;
}

static int copy_stream(qw4out *w, FILE *in, uint64_t expect)
{
    uint8_t buf[65536];
    uint64_t done = 0;
    size_t r;
    if (QSEEK(in, 0, SEEK_SET) != 0) return -1;
    while ((r = fread(buf, 1, sizeof(buf), in)) > 0) {
        if (qw4out_write(w, buf, r) != 0) return -1;
        done += r;
    }
    return done == expect ? 0 : -1;
}

static float half_to_f32_local(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    int32_t e2 = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FFu, bits;
    float f;
    if (e2 == 0) {
        if (mant == 0) bits = sign;
        else {
            e2 = 1;
            while (!(mant & 0x400u)) { mant <<= 1; e2--; }
            mant &= 0x3FFu;
            bits = sign | ((uint32_t)(e2 + 112) << 23) | (mant << 13);
        }
    } else if (e2 == 31) bits = sign | 0x7F800000u | (mant << 13);
    else bits = sign | ((uint32_t)(e2 + 112) << 23) | (mant << 13);
    memcpy(&f, &bits, 4);
    return f;
}

/* inverse of qw4out_requant_row, for the per-tensor error report */
static void dequant_row_local(float *dst, const uint8_t *src, int cols, int dtype)
{
    int b, j;
    if (dtype == QT_F32) { memcpy(dst, src, (size_t)cols * 4); return; }
    if (dtype == QT_Q8) {
        for (b = 0; b < cols / 32; b++) {
            const uint8_t *blk = src + (size_t)b * 36;
            float d;
            memcpy(&d, blk, 4);
            for (j = 0; j < 32; j++)
                dst[b * 32 + j] = d * (float)((const int8_t *)(blk + 4))[j];
        }
    } else if (dtype == QT_Q8H) {
        for (b = 0; b < cols / 32; b++) {
            const uint8_t *blk = src + (size_t)b * QT_Q8H_BYTES;
            uint16_t sh;
            float d;
            memcpy(&sh, blk, 2);
            d = half_to_f32_local(sh);
            for (j = 0; j < 32; j++)
                dst[b * 32 + j] = d * (float)((const int8_t *)(blk + 2))[j];
        }
    } else if (dtype == QT_Q4H) {
        for (b = 0; b < cols / 32; b++) {
            const uint8_t *blk = src + (size_t)b * QT_Q4H_BYTES;
            uint16_t sh;
            float d;
            memcpy(&sh, blk, 2);
            d = half_to_f32_local(sh);
            for (j = 0; j < 16; j++) {
                uint8_t byte = blk[2 + j];
                dst[b * 32 + j] = d * (float)((int)(byte & 15) - 8);
                dst[b * 32 + 16 + j] = d * (float)((int)(byte >> 4) - 8);
            }
        }
    } else {
        for (b = 0; b < cols / 32; b++) {
            const uint8_t *blk = src + (size_t)b * 20;
            float d;
            memcpy(&d, blk, 4);
            for (j = 0; j < 16; j++) {
                uint8_t byte = blk[4 + j];
                dst[b * 32 + j] = d * (float)((int)(byte & 15) - 8);
                dst[b * 32 + 16 + j] = d * (float)((int)(byte >> 4) - 8);
            }
        }
    }
}

/* the one convert loop: plan segments -> reader -> requantise -> file.
 * Used for the real conversion (file reader) and --synthetic-test
 * (memory reader) alike, so the test exercises the production path.
 * Per-tensor relative RMSE (quantised vs source) is printed as each
 * tensor lands: that report is the measurement loop every recipe
 * change is judged against (frontier audit 4.1). */
static int convert_plan(otensor2 *plan, int nplan, row_reader rd, void *rctx,
                        const char *outpath, const char *meta, size_t meta_len,
                        FILE *blobv, FILE *blobm)
{
    qw4out_tensor *qt;
    qw4out *w;
    float *fbuf, *dqbuf = NULL;
    uint8_t *obuf;
    uint64_t vbytes = blob_size(blobv), mbytes = blob_size(blobm);
    uint32_t maxcols = 0;
    int i, rc = -1;

    qt = (qw4out_tensor *)calloc((size_t)(nplan ? nplan : 1), sizeof(*qt));
    if (!qt) return -1;
    for (i = 0; i < nplan; i++) {
        qt[i].name = plan[i].name;
        qt[i].dtype = plan[i].dtype;
        qt[i].cols = plan[i].cols;
        qt[i].rows = plan[i].rows;
        if (plan[i].cols > maxcols) maxcols = plan[i].cols;
    }
    w = qw4out_open_ex(outpath, meta, meta_len, qt, nplan, vbytes, mbytes,
                       conv_f16scales ? QW4_VERSION_F16 : QW4_VERSION);
    free(qt);
    if (!w) { printf("cannot create %s\n", outpath); return -1; }

    fbuf = (float *)malloc((size_t)maxcols * 4 * CHUNK_ROWS);
    obuf = (uint8_t *)malloc((size_t)maxcols * 4 + 64);
    dqbuf = (float *)malloc((size_t)maxcols * 4);
    if (!fbuf || !obuf || !dqbuf) { printf("out of memory\n"); goto done; }

    for (i = 0; i < nplan; i++) {
        otensor2 *o = &plan[i];
        int j;
        double err2 = 0.0, ref2 = 0.0;
        printf("  %-40s %7.2f MB\n", o->name,
               (double)qw4out_tensor_bytes(o->dtype, o->cols, o->rows) / 1e6);
        if ((o->xform == XF_COLPERM || o->xform == XF_NEGEXP_PERM) &&
            o->xf_blocks * o->xf_block != (int)o->cols) {
            printf("REFUSE %s: xf_blocks*xf_block (%d*%d) != cols %u\n",
                   o->name, o->xf_blocks, o->xf_block, o->cols);
            goto done;
        }
        if (qw4out_next(w) != 0) { printf("write failed (align) in %s\n", o->name); goto done; }
        for (j = 0; j < o->nseg; j++) {
            seg_t *sg = &o->seg[j];
            uint64_t done_rows = 0;
            while (done_rows < sg->nrows) {
                uint64_t chunk64 = sg->nrows - done_rows;
                uint64_t r;
                if (chunk64 > CHUNK_ROWS) chunk64 = CHUNK_ROWS;
                if (rd(rctx, sg->src, sg->row0 + done_rows, chunk64, fbuf, o->cols) < 0)
                    goto done;
                for (r = 0; r < chunk64; r++) {
                    float *srow = fbuf + (size_t)r * o->cols;
                    uint32_t cc;
                    if (o->xform == XF_PLUS1) {
                        for (cc = 0; cc < o->cols; cc++) srow[cc] += 1.0f;
                    } else if (o->xform == XF_NEGEXP) {
                        for (cc = 0; cc < o->cols; cc++) srow[cc] = -expf(srow[cc]);
                    } else if (o->xform == XF_NEGEXP_PERM) {
                        int nb = o->xf_blocks, blk = o->xf_block, hb;
                        int nqk = nb / o->xf_ratio;
                        for (hb = 0; hb < nb; hb++)
                            memcpy(dqbuf + (size_t)hb * blk,
                                   srow + (size_t)gdn_v_head(hb, nb, nqk) * blk,
                                   (size_t)blk * 4);
                        memcpy(srow, dqbuf, (size_t)o->cols * 4);
                        for (cc = 0; cc < o->cols; cc++) srow[cc] = -expf(srow[cc]);
                    } else if (o->xform == XF_COLPERM) {
                        int nb = o->xf_blocks, blk = o->xf_block, hb;
                        int nqk = nb / o->xf_ratio;
                        for (hb = 0; hb < nb; hb++)
                            memcpy(dqbuf + (size_t)hb * blk,
                                   srow + (size_t)gdn_v_head(hb, nb, nqk) * blk,
                                   (size_t)blk * 4);
                        memcpy(srow, dqbuf, (size_t)o->cols * 4);
                    }
                    if (qw4out_requant_row_checked(obuf, srow,
                                                   (int)o->cols, o->dtype) < 0) {
                        printf("non-finite or unrepresentable input in %s row %" PRIu64 "\n",
                               o->name, done_rows + r);
                        goto done;
                    }
                    if (qw4out_write(w, obuf,
                                     (size_t)qw4out_row_bytes(o->dtype, o->cols)) != 0) {
                        printf("write failed in %s\n", o->name);
                        goto done;
                    }
                    if (o->dtype != QT_F32) {
                        dequant_row_local(dqbuf, obuf, (int)o->cols, o->dtype);
                        for (cc = 0; cc < o->cols; cc++) {
                            double d = (double)srow[cc] - (double)dqbuf[cc];
                            err2 += d * d;
                            ref2 += (double)srow[cc] * (double)srow[cc];
                        }
                    }
                }
                done_rows += chunk64;
            }
        }
        if (o->dtype != QT_F32)
            printf("    relRMSE %.6f\n", ref2 > 0 ? sqrt(err2 / ref2) : 0.0);
        fflush(stdout);
    }

    if (qw4out_next(w) != 0) { printf("write failed (vocab align)\n"); goto done; }
    if (blobv && copy_stream(w, blobv, vbytes) != 0) { printf("vocab blob copy failed\n"); goto done; }
    if (qw4out_next(w) != 0) { printf("write failed (merges align)\n"); goto done; }
    if (blobm && copy_stream(w, blobm, mbytes) != 0) { printf("merges blob copy failed\n"); goto done; }

    printf("wrote %s (%.2f GB)\n", outpath, (double)qw4out_file_size(w) / 1e9);
    rc = 0;
done:
    free(fbuf);
    free(dqbuf);
    free(obuf);
    if (qw4out_close(w) != 0 && rc == 0) rc = -1;
    return rc;
}

/* ------------------------------------------------------------------ */
/* synthetic segment test: every split/concat rule on tagged rows     */
/* ------------------------------------------------------------------ */
typedef struct {
    const float *data[16];
    uint32_t     cols[16];
    int          nsrc;
} fake_ctx;

static int read_rows_fake(void *ctx_, int src, uint64_t row0, uint64_t nrows,
                          float *dst, uint32_t cols)
{
    fake_ctx *fc = (fake_ctx *)ctx_;
    if (src < 0 || src >= fc->nsrc || cols != fc->cols[src]) return -1;
    memcpy(dst, fc->data[src] + (size_t)row0 * cols,
           (size_t)(nrows * cols) * sizeof(float));
    return 0;
}

static int syn_out(otensor2 *plan, int *np, const char *name, uint32_t cols)
{
    otensor2 *o = &plan[*np];
    memset(o, 0, sizeof(*o));
    snprintf(o->name, sizeof(o->name), "%s", name);
    o->dtype = QT_F32;
    o->cols = cols;
    return (*np)++;
}

static int syn_seg(otensor2 *plan, int oidx, int src, uint64_t row0, uint64_t nrows)
{
    otensor2 *o = &plan[oidx];
    if (o->nseg == o->segcap) {
        int nc = o->segcap ? o->segcap * 2 : 4;
        o->seg = (seg_t *)realloc(o->seg, (size_t)nc * sizeof(seg_t));
        if (!o->seg) return -1;
        o->segcap = nc;
    }
    o->seg[o->nseg].src = src;
    o->seg[o->nseg].row0 = row0;
    o->seg[o->nseg].nrows = nrows;
    o->nseg++;
    o->rows += nrows;
    return 0;
}

static float tag_val(int src, uint64_t row, uint32_t col)
{
    return (float)(src * 100000 + (int)row * 10 + (int)col);
}

static int synthetic_test(void)
{
    /* fake sources: [0]=qkv 12x4, [1]=z 4x4, [2]=k 4x4, [3]=v 4x4,
     * [4]=gate_up 24x2 (3 experts x 8 rows), [5]=mix-down 6x2,
     * [6]=inject 2x2, [7..9]=ple shards 3x2 */
    static float buf0[48], buf1[16], buf2[16], buf3[16], buf4[48];
    static float buf5[12], buf6[4], buf7[6], buf8[6], buf9[6];
    static float buf10[64], buf11[64];
    static float buf12[8], buf13[8], buf14[32];
    fake_ctx fc;
    otensor2 plan[20];
    int np = 0, o, e, fails = 0;
    const char *path = "stconv-synth-disposable.qw4";
    const char *meta = "arch = synth\n";
    float *bufs[15] = {buf0, buf1, buf2, buf3, buf4, buf5, buf6, buf7, buf8, buf9, buf10, buf11,
                       buf12, buf13, buf14};
    uint32_t colsof[15] = {4, 4, 4, 4, 2, 2, 2, 2, 2, 2, 32, 32, 4, 8, 16};
    int rowsof[15] = {12, 4, 4, 4, 24, 6, 2, 3, 3, 3, 2, 2, 2, 1, 2};
    int s, r;
    uint32_t c;

    memset(&fc, 0, sizeof(fc));
    memset(plan, 0, sizeof(plan));
    fc.nsrc = 15;
    for (s = 0; s < 15; s++) {
        fc.data[s] = bufs[s];
        fc.cols[s] = colsof[s];
        for (r = 0; r < rowsof[s]; r++)
            for (c = 0; c < colsof[s]; c++)
                bufs[s][r * (int)colsof[s] + (int)c] = tag_val(s, (uint64_t)r, c);
    }

    /* qkv split: q|k concat into qk, then v; z separate */
    o = syn_out(plan, &np, "t.qk", 4);
    syn_seg(plan, o, 0, 0, 4); syn_seg(plan, o, 0, 4, 4);
    o = syn_out(plan, &np, "t.v", 4);
    syn_seg(plan, o, 0, 8, 4);
    o = syn_out(plan, &np, "t.z", 4);
    syn_seg(plan, o, 1, 0, 4);
    /* kv concat: k first, then v */
    o = syn_out(plan, &np, "t.kv", 4);
    syn_seg(plan, o, 2, 0, 4); syn_seg(plan, o, 3, 0, 4);
    /* experts: gate/up split INSIDE each expert (8 rows = 4 gate + 4 up) */
    o = syn_out(plan, &np, "t.gate", 2);
    for (e = 0; e < 3; e++) syn_seg(plan, o, 4, (uint64_t)e * 8, 4);
    o = syn_out(plan, &np, "t.up", 2);
    for (e = 0; e < 3; e++) syn_seg(plan, o, 4, (uint64_t)e * 8 + 4, 4);
    /* down_inject concat: mix-down rows, then inject rows */
    o = syn_out(plan, &np, "t.downinj", 2);
    syn_seg(plan, o, 5, 0, 6); syn_seg(plan, o, 6, 0, 2);
    /* PLE shard concat in numeric order */
    o = syn_out(plan, &np, "t.ple", 2);
    syn_seg(plan, o, 7, 0, 3); syn_seg(plan, o, 8, 0, 3); syn_seg(plan, o, 9, 0, 3);
    /* quantised round-trip tensors (checked separately below) */
    for (r = 0; r < 2; r++)
        for (c = 0; c < 32; c++) {
            buf10[r * 32 + (int)c] = ((int)((r * 32 + c) % 17) - 8) * 0.3f * (r + 1);
            buf11[r * 32 + (int)c] = ((int)((r * 32 + c) % 23) - 11) * 0.17f * (r + 1);
        }
    o = syn_out(plan, &np, "t.qq4", 32);
    plan[o].dtype = QT_Q4;
    syn_seg(plan, o, 10, 0, 2);
    o = syn_out(plan, &np, "t.qq8", 32);
    plan[o].dtype = QT_Q8;
    syn_seg(plan, o, 11, 0, 2);
    /* value transforms: expectations are written by hand below, never
     * derived from gdn_v_head or the plan fields under test */
    buf13[0] = 0.5f; buf13[1] = -1.0f; buf13[2] = 2.0f; buf13[3] = 0.25f;
    buf13[4] = 0.125f; buf13[5] = 1.5f; buf13[6] = -0.75f; buf13[7] = 3.0f;
    o = syn_out(plan, &np, "t.norm", 4);
    plan[o].xform = XF_PLUS1;
    syn_seg(plan, o, 12, 0, 2);
    o = syn_out(plan, &np, "t.alog", 8);
    plan[o].xform = XF_NEGEXP_PERM;
    plan[o].xf_block = 1; plan[o].xf_blocks = 8; plan[o].xf_ratio = 2;
    syn_seg(plan, o, 13, 0, 1);
    o = syn_out(plan, &np, "t.out", 16);
    plan[o].xform = XF_COLPERM;
    plan[o].xf_block = 2; plan[o].xf_blocks = 8; plan[o].xf_ratio = 2;
    syn_seg(plan, o, 14, 0, 2);

    if (convert_plan(plan, np, read_rows_fake, &fc, path, meta, strlen(meta),
                     NULL, NULL) < 0) {
        printf("SYNTHETIC FAIL: convert_plan failed\n");
        return 1;
    }

    /* expected (src,row) sequence per output, written from the rules,
     * not derived from the plan segments under test */
    {
        struct exp { int src; int row; };
        static const struct exp exp_qk[] = {{0,0},{0,1},{0,2},{0,3},{0,4},{0,5},{0,6},{0,7}};
        static const struct exp exp_v[] = {{0,8},{0,9},{0,10},{0,11}};
        static const struct exp exp_z[] = {{1,0},{1,1},{1,2},{1,3}};
        static const struct exp exp_kv[] = {{2,0},{2,1},{2,2},{2,3},{3,0},{3,1},{3,2},{3,3}};
        static const struct exp exp_gate[] = {{4,0},{4,1},{4,2},{4,3},{4,8},{4,9},{4,10},{4,11},{4,16},{4,17},{4,18},{4,19}};
        static const struct exp exp_up[] = {{4,4},{4,5},{4,6},{4,7},{4,12},{4,13},{4,14},{4,15},{4,20},{4,21},{4,22},{4,23}};
        static const struct exp exp_di[] = {{5,0},{5,1},{5,2},{5,3},{5,4},{5,5},{6,0},{6,1}};
        static const struct exp exp_ple[] = {{7,0},{7,1},{7,2},{8,0},{8,1},{8,2},{9,0},{9,1},{9,2}};
        const struct exp *exps[8] = {exp_qk, exp_v, exp_z, exp_kv, exp_gate, exp_up, exp_di, exp_ple};
        const char *names[13] = {"t.qk", "t.v", "t.z", "t.kv", "t.gate", "t.up", "t.downinj", "t.ple", "t.qq4", "t.qq8",
                                 "t.norm", "t.alog", "t.out"};
        FILE *f = fopen(path, "rb");
        qw4_disk_hdr dh;
        int ti;
        if (!f) { printf("SYNTHETIC FAIL: cannot reopen output\n"); return 1; }
        if (fread(&dh, 1, sizeof(dh), f) != sizeof(dh) || memcmp(dh.magic, "QW4C", 4) ||
            dh.n_tensors != (uint32_t)(np + 2)) {
            printf("SYNTHETIC FAIL: bad container header\n"); fclose(f); remove(path); return 1;
        }
        for (ti = 0; ti < np; ti++) {
            qw4_tensor_hdr th;
            uint64_t nrows = dh.tensor_hdr_off && 1 ? 0 : 0;
            float *got;
            int ri;
            (void)nrows;
            if (QSEEK(f, (long long)(dh.tensor_hdr_off + (uint64_t)ti * 128), SEEK_SET) != 0 ||
                fread(&th, 1, sizeof(th), f) != sizeof(th)) {
                printf("SYNTHETIC FAIL: cannot read directory\n"); fails++; continue;
            }
            if (strcmp(th.name, names[ti])) {
                printf("SYNTHETIC FAIL: tensor %d name '%s', want '%s'\n", ti, th.name, names[ti]);
                fails++;
            }
            if (ti >= 10) {
                /* xform tensors: hand-written expectations.
                 * t.norm: tag+1. t.alog: -exp(src[[0,2,4,6,1,3,5,7]]).
                 * t.out: block perm [0,2,4,6,1,3,5,7] over 2-wide blocks. */
                static const int blkperm[8] = {0, 2, 4, 6, 1, 3, 5, 7};
                static const float alog_src[8] = {0.5f, -1.0f, 2.0f, 0.25f,
                                                  0.125f, 1.5f, -0.75f, 3.0f};
                static const int alog_perm[8] = {0, 2, 4, 6, 1, 3, 5, 7};
                float *xgot = (float *)malloc((size_t)(th.shape[0] * th.shape[1]) * 4);
                int ri2;
                if (!xgot || QSEEK(f, (long long)th.offset, SEEK_SET) != 0 ||
                    fread(xgot, 4, (size_t)(th.shape[0] * th.shape[1]), f) != (size_t)(th.shape[0] * th.shape[1])) {
                    printf("SYNTHETIC FAIL: cannot read xform tensor %s\n", th.name);
                    fails++; free(xgot); continue;
                }
                for (ri2 = 0; (uint64_t)ri2 < plan[ti].rows; ri2++) {
                    uint32_t cc2;
                    for (cc2 = 0; cc2 < plan[ti].cols; cc2++) {
                        float want, gv = xgot[(size_t)ri2 * plan[ti].cols + cc2];
                        if (ti == 10) {
                            want = tag_val(12, (uint64_t)ri2, cc2) + 1.0f;
                        } else if (ti == 11) {
                            want = -expf(alog_src[alog_perm[cc2]]);
                        } else {
                            uint32_t oc = (uint32_t)(blkperm[cc2 / 2] * 2 + (int)(cc2 % 2));
                            want = tag_val(14, (uint64_t)ri2, oc);
                        }
                        if (fabsf(gv - want) > 1e-5f + 1e-5f * fabsf(want)) {
                            if (fails < 8)
                                printf("SYNTHETIC FAIL: %s row %d col %u got %g want %g\n",
                                       th.name, ri2, cc2, (double)gv, (double)want);
                            fails++;
                        }
                    }
                }
                free(xgot);
                continue;
            }
            if (ti >= 8) {
                /* quantised round-trip: per-element error <= scale/2 */
                uint8_t *raw = (uint8_t *)malloc((size_t)th.nbytes);
                float *dq = (float *)malloc((size_t)plan[ti].cols * 4);
                const float *srcvals = bufs[ti == 8 ? 10 : 11];
                uint64_t rr;
                if (!raw || !dq || QSEEK(f, (long long)th.offset, SEEK_SET) != 0 ||
                    fread(raw, 1, (size_t)th.nbytes, f) != (size_t)th.nbytes) {
                    printf("SYNTHETIC FAIL: cannot read quantised tensor %s\n", th.name);
                    fails++; free(raw); free(dq); continue;
                }
                for (rr = 0; rr < plan[ti].rows; rr++) {
                    size_t rb = (size_t)qw4out_row_bytes(plan[ti].dtype, plan[ti].cols);
                    float d;
                    uint32_t cc;
                    memcpy(&d, raw + (size_t)rr * rb, 4);
                    dequant_row_local(dq, raw + (size_t)rr * rb, (int)plan[ti].cols, plan[ti].dtype);
                    for (cc = 0; cc < plan[ti].cols; cc++) {
                        float want = srcvals[(size_t)rr * plan[ti].cols + cc];
                        float gv = dq[cc];
                        float tol = d * 0.5f * 1.01f + 1e-5f;
                        if (fabsf(gv - want) > tol) {
                            if (fails < 8)
                                printf("SYNTHETIC FAIL: %s row %" PRIu64 " col %u err %g > tol %g (d=%g)\n",
                                       th.name, rr, cc, (double)fabsf(gv - want), (double)tol, (double)d);
                            fails++;
                        }
                    }
                }
                free(raw); free(dq);
                continue;
            }
            got = (float *)malloc((size_t)(th.shape[0] * th.shape[1]) * 4);
            if (!got || QSEEK(f, (long long)th.offset, SEEK_SET) != 0 ||
                fread(got, 4, (size_t)(th.shape[0] * th.shape[1]), f) != (size_t)(th.shape[0] * th.shape[1])) {
                printf("SYNTHETIC FAIL: cannot read tensor %s\n", th.name);
                fails++; free(got); continue;
            }
            {
                const struct exp *ex = exps[ti];
                uint64_t want_rows = plan[ti].rows;
                for (ri = 0; (uint64_t)ri < want_rows; ri++) {
                    uint32_t cc;
                    for (cc = 0; cc < plan[ti].cols; cc++) {
                        float want = tag_val(ex[ri].src, (uint64_t)ex[ri].row, cc);
                        float gv = got[(size_t)ri * plan[ti].cols + cc];
                        if (gv != want) {
                            if (fails < 8)
                                printf("SYNTHETIC FAIL: %s row %d col %u got %g want %g (src %d row %d)\n",
                                       th.name, ri, cc, (double)gv, (double)want, ex[ri].src, ex[ri].row);
                            fails++;
                        }
                    }
                }
            }
            free(got);
        }
        fclose(f);
    }
    for (s = 0; s < np; s++) free(plan[s].seg);
    remove(path);
    printf(fails ? "SYNTHETIC FAIL (%d)\n" : "SYNTHETIC OK\n", fails);
    return fails ? 1 : 0;
}

/* ------------------------------------------------------------------ */
/* plan print + verify                                                */
/* ------------------------------------------------------------------ */
static const char *dtype_name(int d)
{
    return d == QT_F32 ? "f32" : d == QT_Q8 ? "q8" : d == QT_Q4 ? "q4" :
           d == QT_Q8H ? "q8h" : d == QT_Q4H ? "q4h" :
           d == QT_F16 ? "f16" : d == QT_RAW ? "raw" : "?";
}

static void print_recipe(const recipe_t *rec)
{
    int g;
    printf("recipe (default table; flags override single rows):\n");
    for (g = 0; g < GRP_N; g++) {
        int ed = eff_dtype(rec->dtype[g]);
        double bpv = ed == QT_F32 ? 4.0 :
                     ed == QT_Q8 ? 36.0 / 32.0 : ed == QT_Q8H ? 34.0 / 32.0 :
                     ed == QT_Q4H ? 18.0 / 32.0 : 20.0 / 32.0;
        printf("  %-14s %-4s %.4f B/value\n", group_name(g),
               dtype_name(ed), bpv);
    }
}

static int print_plan(const recipe_t *rec, const char *meta, size_t meta_len)
{
    uint64_t total = 0;
    int i;
    print_recipe(rec);
    for (i = 0; i < g_no; i++) {
        uint64_t b = qw4out_tensor_bytes(g_o[i].dtype, g_o[i].cols, g_o[i].rows);
        total += b;
        printf("  %-40s %-4s cols=%-5u rows=%-10" PRIu64 " %8.2f MB (%d seg)\n",
               g_o[i].name, dtype_name(g_o[i].dtype), g_o[i].cols,
               g_o[i].rows, (double)b / 1e6, g_o[i].nseg);
    }
    printf("planned container data: %.2f GB (+ metadata/blobs)\n", (double)total / 1e9);
    printf("--- metadata ---\n%.*s---\n", (int)meta_len, meta);
    return 0;
}

static int verify_container(const char *path)
{
    FILE *f = fopen(path, "rb");
    qw4_disk_hdr dh;
    qw4out_tensor *qt;
    uint64_t *offs, data_off = 0, fsize, lay_size;
    int fails = 0, i;

    if (!f) { printf("VERIFY FAIL: cannot open %s\n", path); return 1; }
    if (fread(&dh, 1, sizeof(dh), f) != sizeof(dh)) { printf("VERIFY FAIL: short header\n"); fclose(f); return 1; }
    if (memcmp(dh.magic, "QW4C", 4) || (dh.version != QW4_VERSION && dh.version != QW4_VERSION_F16) || dh.hdr_bytes != 128) {
        printf("VERIFY FAIL: bad magic/version/hdr_bytes\n"); fclose(f); return 1;
    }
    if (dh.n_tensors != (uint32_t)(g_no + 2)) {
        printf("VERIFY FAIL: n_tensors %u, plan %d\n", dh.n_tensors, g_no + 2); fails++;
    }
    if (dh.meta_off != 48 || dh.tensor_hdr_off != 48 + dh.meta_len) {
        printf("VERIFY FAIL: meta/dir offsets\n"); fails++;
    }
    if (QSEEK(f, 0, SEEK_END) != 0) { fclose(f); return 1; }
    fsize = (uint64_t)QTELL(f);

    qt = (qw4out_tensor *)calloc((size_t)g_no, sizeof(*qt));
    offs = (uint64_t *)calloc((size_t)g_no + 2, sizeof(uint64_t));
    if (!qt || !offs) { free(qt); free(offs); fclose(f); return 1; }
    for (i = 0; i < g_no; i++) {
        qt[i].name = g_o[i].name;
        qt[i].dtype = g_o[i].dtype;
        qt[i].cols = g_o[i].cols;
        qt[i].rows = g_o[i].rows;
    }
    /* blob sizes come from the directory's last two entries */
    {
        qw4_tensor_hdr th;
        uint64_t vb = 0, mb = 0;
        if (QSEEK(f, (long long)(dh.tensor_hdr_off + (uint64_t)g_no * 128), SEEK_SET) == 0 &&
            fread(&th, 1, sizeof(th), f) == sizeof(th)) vb = th.nbytes;
        if (QSEEK(f, (long long)(dh.tensor_hdr_off + (uint64_t)(g_no + 1) * 128), SEEK_SET) == 0 &&
            fread(&th, 1, sizeof(th), f) == sizeof(th)) mb = th.nbytes;
        lay_size = qw4out_layout(qt, g_no, (size_t)dh.meta_len, vb, mb, offs, &data_off);
    }
    if (dh.data_off != data_off) { printf("VERIFY FAIL: data_off %" PRIu64 ", layout %" PRIu64 "\n", dh.data_off, data_off); fails++; }
    if (lay_size != fsize) { printf("VERIFY FAIL: file size %" PRIu64 ", layout %" PRIu64 "\n", fsize, lay_size); fails++; }

    for (i = 0; i < g_no + 2; i++) {
        qw4_tensor_hdr th;
        const char *want_name = i < g_no ? g_o[i].name : (i == g_no ? "__vocab" : "__merges");
        uint64_t want_bytes;
        if (QSEEK(f, (long long)(dh.tensor_hdr_off + (uint64_t)i * 128), SEEK_SET) != 0 ||
            fread(&th, 1, sizeof(th), f) != sizeof(th)) {
            printf("VERIFY FAIL: short directory at %d\n", i); fails++; continue;
        }
        if (strcmp(th.name, want_name)) { printf("VERIFY FAIL: entry %d name '%s', want '%s'\n", i, th.name, want_name); fails++; }
        if (th.offset != offs[i]) { printf("VERIFY FAIL: %s offset %" PRIu64 ", layout %" PRIu64 "\n", th.name, th.offset, offs[i]); fails++; }
        if (th.offset % 64) { printf("VERIFY FAIL: %s offset not 64-aligned\n", th.name); fails++; }
        want_bytes = i < g_no ? qw4out_tensor_bytes(g_o[i].dtype, g_o[i].cols, g_o[i].rows)
                              : th.nbytes;
        if (th.nbytes != want_bytes) { printf("VERIFY FAIL: %s nbytes %" PRIu64 ", want %" PRIu64 "\n", th.name, th.nbytes, want_bytes); fails++; }
        if (th.offset + th.nbytes > fsize) { printf("VERIFY FAIL: %s overruns file\n", th.name); fails++; }
        if (i < g_no) {
            if (th.dtype != (uint32_t)g_o[i].dtype || th.ndim != 2 ||
                th.shape[0] != g_o[i].cols || th.shape[1] != g_o[i].rows) {
                printf("VERIFY FAIL: %s dtype/shape mismatch\n", th.name); fails++;
            }
        }
    }
    free(qt);
    free(offs);
    fclose(f);
    printf(fails ? "VERIFY FAIL (%d)\n" : "VERIFY OK (%d tensors, %.2f GB)\n",
           fails ? fails : g_no + 2, (double)fsize / 1e9);
    return fails ? 1 : 0;
}

/* ------------------------------------------------------------------ */
/* main                                                               */
/* ------------------------------------------------------------------ */
static int apply_flag(recipe_t *rec, const char *a)
{
    if (!strcmp(a, "--hc-q8")) { rec->dtype[GRP_HC] = QT_Q8; rec->dtype[GRP_HC_HEAD] = QT_Q8; }
    else if (!strcmp(a, "--hc-q4")) { rec->dtype[GRP_HC] = QT_Q4; rec->dtype[GRP_HC_HEAD] = QT_Q4; }
    else if (!strcmp(a, "--hc-f32")) { rec->dtype[GRP_HC] = QT_F32; rec->dtype[GRP_HC_HEAD] = QT_F32; }
    else if (!strcmp(a, "--ple-q4")) rec->dtype[GRP_PLE_TABLE] = QT_Q4;
    else if (!strcmp(a, "--ple-q8")) rec->dtype[GRP_PLE_TABLE] = QT_Q8;
    else if (!strcmp(a, "--down-q4")) rec->dtype[GRP_EXP_DOWN] = QT_Q4;
    else if (!strcmp(a, "--down-q8")) rec->dtype[GRP_EXP_DOWN] = QT_Q8;
    else if (!strcmp(a, "--head-q4")) rec->dtype[GRP_OUT] = QT_Q4;
    else if (!strcmp(a, "--head-q8")) rec->dtype[GRP_OUT] = QT_Q8;
    else if (!strcmp(a, "--gdn-q4")) rec->dtype[GRP_GDN_QKVZ] = QT_Q4;
    else if (!strcmp(a, "--gdn-q8")) { rec->dtype[GRP_GDN_QKVZ] = QT_Q8; rec->dtype[GRP_GDN_OUT] = QT_Q8; }
    else if (!strcmp(a, "--exp-q8")) {
        rec->dtype[GRP_EXP_GATE] = QT_Q8;
        rec->dtype[GRP_EXP_UP] = QT_Q8;
        rec->dtype[GRP_EXP_DOWN] = QT_Q8;
    }
    else if (!strcmp(a, "--shared-down-q4")) rec->dtype[GRP_SHARED_DOWN] = QT_Q4;
    else return 0;
    return 1;
}

/* Assert the special-token ids written into metadata against the actual
 * vocabulary blob being embedded: entry[ims] must be "<|im_start|>",
 * entry[ime] "<|im_end|>", entry[eos] "<|endoftext|>", entry[bos]
 * non-empty. Frontier audit 1.2: searching tokenizer_config.json for an
 * "id" field silently fell back to constants because the file stores
 * the id as the KEY. The blob is definitive and already in hand. */
static int assert_specials_from_blob(const char *path, int64_t ims, int64_t ime,
                                     int64_t eos, int64_t bos)
{
    FILE *f = fopen(path, "rb");
    uint32_t count = 0, i;
    int64_t found_im = -1, found_ie = -1, found_eos = -1;
    uint32_t bos_len = 0;
    char buf[4096];

    if (!f) return failf("cannot open vocab blob %s", path);
    if (fread(&count, 4, 1, f) != 1) { fclose(f); return failf("vocab blob %s too short", path); }
    for (i = 0; i < count; i++) {
        uint32_t len = 0;
        if (fread(&len, 4, 1, f) != 1) { fclose(f); return failf("vocab blob truncated at entry %u", i); }
        if (len > sizeof(buf) - 1) {
            if (fseek(f, (long)len, SEEK_CUR) != 0) { fclose(f); return failf("vocab blob seek failed"); }
            continue;
        }
        if (len && fread(buf, 1, len, f) != len) { fclose(f); return failf("vocab blob truncated at entry %u", i); }
        buf[len] = 0;
        if (len == 12 && !memcmp(buf, "<|im_start|>", 12)) found_im = i;
        else if (len == 10 && !memcmp(buf, "<|im_end|>", 10)) found_ie = i;
        else if (len == 13 && !memcmp(buf, "<|endoftext|>", 13)) found_eos = i;
        if ((int64_t)i == bos) bos_len = len;
    }
    fclose(f);
    if (found_im != ims)
        return failf("vocab blob: <|im_start|> at %lld, metadata im_start %" PRId64, (long long)found_im, ims);
    if (found_ie != ime)
        return failf("vocab blob: <|im_end|> at %lld, metadata im_end %" PRId64, (long long)found_ie, ime);
    if (found_eos != eos)
        return failf("vocab blob: <|endoftext|> at %lld, metadata eos %" PRId64, (long long)found_eos, eos);
    if (bos < 0 || bos >= (int64_t)count || bos_len == 0)
        return failf("vocab blob: bos id %" PRId64 " missing/empty (count %u)", bos, count);
    printf("specials assert OK (im_start=%lld im_end=%lld eos=%lld bos=%lld in blob)\n",
           (long long)found_im, (long long)found_ie, (long long)found_eos, (long long)bos);
    return 0;
}

static void usage(void)
{
    printf("usage:\n"
           "  qw4-safetensors2qw4 --plan <srcdir> [flags]\n"
           "  qw4-safetensors2qw4 --check <srcdir> [flags]\n"
           "  qw4-safetensors2qw4 --verify <srcdir> <container>  (rebuilds the plan\n"
           "                                                     from the source tree)\n"
           "  qw4-safetensors2qw4 --synthetic-test\n"
           "  qw4-safetensors2qw4 <srcdir> <out.qw4> --vocab-blob F --merges-blob F [flags]\n"
           "flags: --hc-q8|--hc-q4|--hc-f32 --ple-q4|--ple-q8 --down-q4|--down-q8\n"
           "       --head-q4|--head-q8 --gdn-q4|--gdn-q8 --exp-q8 --shared-down-q4\n"
           "       --f16-scales  emit container v2 with fp16 block scales (4.5/8.5 bpw)\n"
           "       --max-mbps N  cap source read rate at N MB/s (AGENTS R8: 250 while\n"
           "                     converting on a machine in use; 0/unset = unlimited)\n"
           "(defaults are the slim-hcq8 recipe table; --plan prints it)\n");
}

int main(int argc, char **argv)
{
    enum { MODE_CONVERT, MODE_PLAN, MODE_CHECK, MODE_VERIFY, MODE_SYNTH };
    int mode = MODE_CONVERT, i;
    const char *pos[2] = {NULL, NULL};
    int npos = 0;
    const char *vocabf = NULL, *mergesf = NULL;
    recipe_t rec;
    hf_cfg cfg;
    char metabuf[16384];
    size_t meta_len = 0;

    recipe_default(&rec);
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--plan")) mode = MODE_PLAN;
        else if (!strcmp(a, "--check")) mode = MODE_CHECK;
        else if (!strcmp(a, "--verify")) mode = MODE_VERIFY;
        else if (!strcmp(a, "--synthetic-test")) mode = MODE_SYNTH;
        else if (!strcmp(a, "--vocab-blob") && i + 1 < argc) vocabf = argv[++i];
        else if (!strcmp(a, "--merges-blob") && i + 1 < argc) mergesf = argv[++i];
        else if (!strcmp(a, "--f16-scales")) conv_f16scales = 1;
        else if (!strcmp(a, "--max-mbps") && i + 1 < argc) {
            double mb = atof(argv[++i]);
            if (mb <= 0) { printf("--max-mbps needs a positive number\n"); return 2; }
            conv_rate_bps = (uint64_t)(mb * 1000000.0);
        }
        else if (apply_flag(&rec, a)) { /* consumed */ }
        else if (a[0] == '-') { printf("unknown option %s\n", a); usage(); return 2; }
        else {
            if (npos >= 2) { printf("too many arguments\n"); usage(); return 2; }
            pos[npos++] = a;
        }
    }

    if (mode == MODE_SYNTH) return synthetic_test();
    if (npos < 1) { usage(); return 2; }
    if (mode == MODE_CONVERT && npos < 2) { usage(); return 2; }
    if (mode == MODE_VERIFY && npos < 2) { usage(); return 2; }
    if (mode == MODE_CONVERT && (!vocabf || !mergesf)) {
        printf("convert mode needs --vocab-blob and --merges-blob (tools/qw4tok output)\n");
        return 2;
    }

    snprintf(g_dir, sizeof(g_dir), "%s", pos[0]);
    if (load_shards(pos[0]) < 0) return 1;
    if (load_config(pos[0], &cfg) < 0) return 1;
    {
        int dummy_nm = 0;
        if (build_plan(&cfg, &rec, &dummy_nm) < 0) return 1;
    }
    if (build_meta(&cfg, metabuf, sizeof(metabuf), &meta_len) < 0) return 1;

    if (mode == MODE_PLAN) return print_plan(&rec, metabuf, meta_len);
    if (mode == MODE_VERIFY) return verify_container(pos[1]);

    if (mode == MODE_CHECK) {
        printf("check OK: %d output tensors, coverage clean, joins asserted during plan\n", g_no);
        return 0;
    }

    /* convert */
    {
        FILE *fv = fopen(vocabf, "rb"), *fm = fopen(mergesf, "rb");
        file_reader fr;
        int rc;
        if (!fv || !fm) {
            printf("cannot open tokenizer blobs %s / %s\n", vocabf, mergesf);
            if (fv) fclose(fv);
            if (fm) fclose(fm);
            return 1;
        }
        if (!blob_size(fv) || !blob_size(fm)) {
            printf("tokenizer blob is empty\n");
            fclose(fv); fclose(fm);
            return 1;
        }
        if (assert_specials_from_blob(vocabf, 248045, 248046, cfg.eos32, cfg.bos32) < 0) {
            fclose(fv); fclose(fm);
            return 1;
        }
        memset(&fr, 0, sizeof(fr));
        fr.rate_bps = conv_rate_bps;
        rc = convert_plan(g_o, g_no, read_rows_file, &fr, pos[1],
                          metabuf, meta_len, fv, fm);
        file_reader_close(&fr);
        fclose(fv);
        fclose(fm);
        return rc ? 1 : 0;
    }
}

