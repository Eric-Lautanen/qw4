/* Build a tiny Qwen4-shaped model in the .qw4 container so the whole engine
 * can be exercised end to end without downloading 57B of weights.
 *
 * Every tensor name, shape and dtype matches what the engine expects for the
 * real model; only the dimensions are small. */
#define QW4_MATH_IMPL 1
#include "qw4.h"

#include <stdlib.h>
#include <string.h>
#include <stdint.h>

typedef struct {
    char     name[QW4_NAME_MAX];
    uint32_t dtype;
    uint32_t ndim;
    uint64_t shape[QW4_MAX_DIMS];
    uint8_t *data;
    size_t   nbytes;
} mtensor;

typedef struct {
    mtensor *t;
    int n, cap;
    qw4_config cfg;
} builder;

static uint64_t rng_state = 0x243F6A8885A308D3ULL;

static float frnd(void)
{
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return ((float)((rng_state >> 33) & 0xFFFFFF) / 8388608.0f - 1.0f);
}

static mtensor *add(builder *b, const char *name)
{
    mtensor *t;
    if (b->n == b->cap) {
        b->cap = b->cap ? b->cap * 2 : 64;
        b->t = (mtensor *)realloc(b->t, (size_t)b->cap * sizeof(mtensor));
    }
    t = &b->t[b->n++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    return t;
}

static float *make_f32(int rows, int cols, float scale)
{
    int i, n = rows * cols;
    float *w = (float *)malloc((size_t)n * 4);
    for (i = 0; i < n; i++) w[i] = frnd() * scale;
    return w;
}

static uint16_t f32_to_f16(float f)
{
    uint32_t x;
    uint32_t sign, exp, mant;
    memcpy(&x, &f, 4);
    sign = (x >> 16) & 0x8000u;
    exp = (x >> 23) & 0xFFu;
    mant = x & 0x7FFFFFu;
    if (exp == 0xFF) return (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0));
    if (exp > 112) return (uint16_t)(sign | 0x7C00u);
    if (exp < 103) return (uint16_t)sign;
    return (uint16_t)(sign | ((exp - 112) << 10) | (mant >> 13));
}

static void quantize(mtensor *t, const float *w, int rows, int cols, int dtype)
{
    if (dtype == QT_F32) {
        t->dtype = QT_F32;
        t->nbytes = (size_t)rows * cols * 4;
        t->data = (uint8_t *)malloc(t->nbytes);
        memcpy(t->data, w, t->nbytes);
    } else if (dtype == QT_Q8) {
        int r, b, j;
        t->dtype = QT_Q8;
        t->nbytes = (size_t)rows * (cols / 32) * QT_Q8_BYTES;
        t->data = (uint8_t *)calloc(t->nbytes, 1);
        for (r = 0; r < rows; r++) {
            const float *row = w + (size_t)r * cols;
            uint8_t *out = t->data + (size_t)r * (cols / 32) * QT_Q8_BYTES;
            for (b = 0; b < cols / 32; b++) {
                float amax = 0.0f, d;
                for (j = 0; j < 32; j++) {
                    float v = row[b * 32 + j];
                    if (v < 0) v = -v;
                    if (v > amax) amax = v;
                }
                d = amax / 127.0f;
                if (d == 0.0f) d = 1e-8f;
                memcpy(out + (size_t)b * QT_Q8_BYTES, &d, 4);
                for (j = 0; j < 32; j++) {
                    float v = row[b * 32 + j] / d;
                    int q = (int)(v + (v >= 0 ? 0.5f : -0.5f));
                    if (q > 127) q = 127;
                    if (q < -127) q = -127;
                    ((int8_t *)(out + (size_t)b * QT_Q8_BYTES + 4))[j] = (int8_t)q;
                }
            }
        }
    } else {
        int r, b, j;
        t->dtype = QT_Q4;
        t->nbytes = (size_t)rows * (cols / 32) * QT_Q4_BYTES;
        t->data = (uint8_t *)calloc(t->nbytes, 1);
        for (r = 0; r < rows; r++) {
            const float *row = w + (size_t)r * cols;
            uint8_t *out = t->data + (size_t)r * (cols / 32) * QT_Q4_BYTES;
            for (b = 0; b < cols / 32; b++) {
                float amax = 0.0f, d;
                for (j = 0; j < 32; j++) {
                    float v = row[b * 32 + j];
                    if (v < 0) v = -v;
                    if (v > amax) amax = v;
                }
                d = amax / 7.0f;
                if (d == 0.0f) d = 1e-8f;
                memcpy(out + (size_t)b * QT_Q4_BYTES, &d, 4);
                for (j = 0; j < 16; j++) {
                    float v0 = row[b * 32 + j] / d;
                    float v1 = row[b * 32 + j + 16] / d;
                    int lo = (int)(v0 + (v0 >= 0 ? 0.5f : -0.5f));
                    int hi = (int)(v1 + (v1 >= 0 ? 0.5f : -0.5f));
                    if (lo > 7) lo = 7;
                    if (lo < -8) lo = -8;
                    if (hi > 7) hi = 7;
                    if (hi < -8) hi = -8;
                    (out + (size_t)b * QT_Q4_BYTES + 4)[j] =
                        (uint8_t)((lo + 8) | ((hi + 8) << 4));
                }
            }
        }
    }
}

static void add_mat(builder *b, const char *name, int rows, int cols, float scale, int dtype)
{
    mtensor *t = add(b, name);
    float *w = make_f32(rows, cols, scale);
    quantize(t, w, rows, cols, dtype);
    t->ndim = 2;
    t->shape[0] = (uint64_t)cols;
    t->shape[1] = (uint64_t)rows;
    free(w);
}

static void add_vec(builder *b, const char *name, int n, float base, float jitter)
{
    mtensor *t = add(b, name);
    int i;
    t->dtype = QT_F32;
    t->ndim = 1;
    t->shape[0] = (uint64_t)n;
    t->nbytes = (size_t)n * 4;
    t->data = (uint8_t *)malloc(t->nbytes);
    for (i = 0; i < n; i++) ((float *)t->data)[i] = base + frnd() * jitter;
}

static void add_conv(builder *b, const char *name, int ch, int k)
{
    mtensor *t = add(b, name);
    int i;
    t->dtype = QT_F32;
    t->ndim = 2;
    t->shape[0] = (uint64_t)ch;
    t->shape[1] = (uint64_t)k;
    t->nbytes = (size_t)ch * k * 4;
    t->data = (uint8_t *)malloc(t->nbytes);
    for (i = 0; i < ch * k; i++) ((float *)t->data)[i] = 0.15f + frnd() * 0.1f;
}

static void add_ngram(builder *b, int rows, int cols)
{
    mtensor *t = add(b, "ngram.table");
    int i, n = rows * cols;
    t->dtype = QT_F16;
    t->ndim = 2;
    t->shape[0] = (uint64_t)cols;
    t->shape[1] = (uint64_t)rows;
    t->nbytes = (size_t)n * 2;
    t->data = (uint8_t *)malloc(t->nbytes);
    for (i = 0; i < n; i++) ((uint16_t *)t->data)[i] = f32_to_f16(frnd() * 0.02f);
}

/* ---- tokenizer blobs ---- */
typedef struct { uint8_t *p; size_t n, cap; } blob;

static void bpush(blob *b, const void *d, size_t n)
{
    if (b->n + n > b->cap) {
        b->cap = (b->cap ? b->cap * 2 : 4096) + n;
        b->p = (uint8_t *)realloc(b->p, b->cap);
    }
    memcpy(b->p + b->n, d, n);
    b->n += n;
}
static void bstr(blob *b, const char *s)
{
    uint32_t len = (uint32_t)strlen(s);
    bpush(b, &len, 4);
    bpush(b, s, len);
}

/* a merge is a pair of pieces, not one space separated string: the tokenizer
 * format cannot carry a piece that contains a space */
static void bpair(blob *b, const char *s)
{
    const char *sp = strchr(s, ' ');
    uint32_t ll = sp ? (uint32_t)(sp - s) : (uint32_t)strlen(s);
    uint32_t rl = sp ? (uint32_t)strlen(sp + 1) : 0;
    bpush(b, &ll, 4);
    bpush(b, s, ll);
    bpush(b, &rl, 4);
    if (rl) bpush(b, sp + 1, rl);
}

static void add_tokenizer(builder *b, int *vocab_size)
{
    blob vb = {0}, mb = {0};
    uint32_t n;
    int i;
    const char *extra[] = { "he", "hel", "hell", "hello", " world", "the", "a" };
    const char *merges[] = { "h e", "he l", "hel l", "hell o", "t h", "th e" };
    mtensor *t;

    n = 256 + (uint32_t)(sizeof(extra) / sizeof(extra[0]));
    bpush(&vb, &n, 4);
    for (i = 0; i < 256; i++) {
        uint32_t len = 1;
        uint8_t c = (uint8_t)i;
        bpush(&vb, &len, 4);
        bpush(&vb, &c, 1);
    }
    for (i = 0; i < (int)(sizeof(extra) / sizeof(extra[0])); i++) bstr(&vb, extra[i]);

    n = (uint32_t)(sizeof(merges) / sizeof(merges[0]));
    bpush(&mb, &n, 4);
    for (i = 0; i < (int)n; i++) bpair(&mb, merges[i]);

    t = add(b, "__vocab");
    t->dtype = QT_RAW;
    t->ndim = 1;
    t->shape[0] = (uint64_t)vb.n;
    t->nbytes = vb.n;
    t->data = vb.p;

    t = add(b, "__merges");
    t->dtype = QT_RAW;
    t->ndim = 1;
    t->shape[0] = (uint64_t)mb.n;
    t->nbytes = mb.n;
    t->data = mb.p;

    *vocab_size = 256 + (int)(sizeof(extra) / sizeof(extra[0]));
}

/* ---- write ---- */
static int write_container(const char *path, builder *b, const char *meta)
{
    size_t meta_len = strlen(meta);
    size_t hdr_end = 48 + meta_len + (size_t)b->n * sizeof(qw4_tensor_hdr);
    size_t data_off = (hdr_end + 63) & ~(size_t)63;
    qw4_disk_hdr h;
    size_t off = data_off;
    FILE *f = fopen(path, "wb");
    int i;
    if (!f) return -1;

    memset(&h, 0, sizeof(h));
    memcpy(h.magic, "QW4C", 4);
    h.version = QW4_VERSION;
    h.n_tensors = (uint32_t)b->n;
    h.hdr_bytes = (uint32_t)sizeof(qw4_tensor_hdr);
    h.meta_len = (uint64_t)meta_len;
    h.meta_off = 48;
    h.tensor_hdr_off = 48 + (uint64_t)meta_len;
    h.data_off = (uint64_t)data_off;

    fwrite(&h, sizeof(h), 1, f);
    fwrite(meta, 1, meta_len, f);

    for (i = 0; i < b->n; i++) {
        qw4_tensor_hdr th;
        memset(&th, 0, sizeof(th));
        snprintf(th.name, sizeof(th.name), "%s", b->t[i].name);
        th.dtype = b->t[i].dtype;
        th.ndim = b->t[i].ndim;
        memcpy(th.shape, b->t[i].shape, sizeof(th.shape));
        th.offset = (uint64_t)off;
        th.nbytes = (uint64_t)b->t[i].nbytes;
        off += (b->t[i].nbytes + 63) & ~(size_t)63;
        fwrite(&th, sizeof(th), 1, f);
    }
    {
        size_t pos = 48 + meta_len + (size_t)b->n * sizeof(qw4_tensor_hdr);
        uint8_t zero[64] = {0};
        if (pos < data_off) fwrite(zero, 1, data_off - pos, f);
    }
    for (i = 0; i < b->n; i++) {
        fwrite(b->t[i].data, 1, b->t[i].nbytes, f);
        {
            size_t pad = ((b->t[i].nbytes + 63) & ~(size_t)63) - b->t[i].nbytes;
            uint8_t zero[64] = {0};
            if (pad) fwrite(zero, 1, pad, f);
        }
    }
    fclose(f);
    return 0;
}

int main(int argc, char **argv)
{
    builder b;
    int vocab, l, dtype = QT_F32;
    /* No argument means build/fixture.qw4, not ./fixture.qw4: this tool is
     * easy to run bare while testing something else, and the default used to
     * drop a container into the source tree, which R1 forbids and nobody
     * notices until `git status`. */
    const char *path = argc > 1 ? argv[1] : "build/fixture.qw4";
    const char *preset = argc > 2 ? argv[2] : "tiny";
    const char *dt = argc > 3 ? argv[3] : "f32";
    char meta[2048];
    int *dims;

    /* tiny architecture, same layout as Qwen4-35B-A3B */
    int n_layer = 4, n_embd = 64;
    int gqk = 2, gv = 4, ghd = 16, gconv = 4;
    int qh = 4, kvh = 2, hd = 32, rope = 8, idxh = 1, idxd = 8;
    int ne = 8, top = 2, ff = 32;
    int ngram_rows_total = 4096, ngram_rows = 16;
    /* qwen4exp residual plumbing; 0 keeps the single-stream layout */
    /* widths must stay multiples of 32: the container refuses a q8/q4 row
     * that is not block aligned (the real model has rank 256, head dim 128). */
    int hc = 0, hc_rank = 32, ple_layer = -1, ple_ngram = 3, ple_heads = 4, ple_head_dim = 32;

    if (!strcmp(preset, "small")) {
        n_layer = 8; n_embd = 256;
        gqk = 4; gv = 8; ghd = 32;
        qh = 8; kvh = 2; hd = 64; rope = 16; idxh = 2; idxd = 16;
        ne = 32; top = 4; ff = 64;
        ngram_rows_total = 8192;
    }
    /* preset "hc" is the released architecture in miniature: 4 residual
     * streams, hyper-connection mixers, a shared-expert gate and the PLE
     * branch on one layer. "tiny" stays single-stream so both layouts are
     * exercised from the same fixture writer. */
    int qq_gate = 0, idx_kpool = 0;
    if (!strcmp(preset, "hc")) {
        hc = 4;
        hc_rank = 32;
        ple_layer = 1;
        qq_gate = 1;      /* wq holds [q | gate] per head */
        idx_kpool = 4;    /* indexer keys pooled over 4 cells */
    }
    if (!strcmp(dt, "q8")) dtype = QT_Q8;
    else if (!strcmp(dt, "q4")) dtype = QT_Q4;

    memset(&b, 0, sizeof(b));
    add_tokenizer(&b, &vocab);

    add_mat(&b, "token_embd.weight", vocab, n_embd, 0.08f, dtype);
    add_vec(&b, "output_norm.weight", n_embd, 1.0f, 0.02f);
    add_mat(&b, "output.weight", vocab, n_embd, 0.08f, dtype);
    add_ngram(&b, ngram_rows_total, n_embd);

    if (hc > 0) {
        int hc_dim = hc * n_embd;
        /* the final mixer replaces the output norm */
        add_vec(&b, "hc_head_norm.weight", hc_dim, 1.0f, 0.02f);
        add_mat(&b, "hc_head_up.weight", hc_dim, hc_rank, 0.06f, dtype);
        add_mat(&b, "hc_head_down.weight", hc_rank, hc_dim, 0.06f, dtype);
    }
    if (ple_heads > 0) {
        /* rows = one small range per head, so the hash gather never runs off */
        add_mat(&b, "per_layer_token_embd.weight", ple_heads * ple_head_dim, ple_head_dim,
                0.05f, dtype);
    }

    for (l = 0; l < n_layer; l++) {
        char nm[QW4_NAME_MAX];
        int is_gdn = (l % 4) != 3;
        snprintf(nm, sizeof(nm), "blk.%d.attn_norm.weight", l);
        add_vec(&b, nm, n_embd, 1.0f, 0.02f);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_norm.weight", l);
        add_vec(&b, nm, n_embd, 1.0f, 0.02f);

        if (is_gdn) {
            int qk_dim = 2 * gqk * ghd, v_dim = gv * ghd;
            snprintf(nm, sizeof(nm), "blk.%d.gdn.qk.weight", l);
            add_mat(&b, nm, qk_dim, n_embd, 0.06f, dtype);
            snprintf(nm, sizeof(nm), "blk.%d.gdn.v.weight", l);
            add_mat(&b, nm, v_dim, n_embd, 0.06f, dtype);
            snprintf(nm, sizeof(nm), "blk.%d.gdn.a.weight", l);
            add_mat(&b, nm, gv, n_embd, 0.5f, dtype);
            snprintf(nm, sizeof(nm), "blk.%d.gdn.b.weight", l);
            add_mat(&b, nm, gv, n_embd, 1.0f, dtype);
            snprintf(nm, sizeof(nm), "blk.%d.gdn.z.weight", l);
            add_mat(&b, nm, v_dim, n_embd, 0.06f, dtype);
            snprintf(nm, sizeof(nm), "blk.%d.gdn.out.weight", l);
            add_mat(&b, nm, n_embd, v_dim, 0.06f, dtype);
            snprintf(nm, sizeof(nm), "blk.%d.gdn.conv.weight", l);
            add_conv(&b, nm, qk_dim + v_dim, gconv);
            snprintf(nm, sizeof(nm), "blk.%d.gdn.dt.bias", l);
            add_vec(&b, nm, gv, 0.0f, 0.1f);
            snprintf(nm, sizeof(nm), "blk.%d.gdn.a_log", l);
            add_vec(&b, nm, gv, 1.0f, 0.2f);
            if (hc > 0) {
                snprintf(nm, sizeof(nm), "blk.%d.gdn.norm.weight", l);
                add_vec(&b, nm, ghd, 1.0f, 0.02f);
            }
        } else {
            snprintf(nm, sizeof(nm), "blk.%d.sa.q.weight", l);
            add_mat(&b, nm, qq_gate ? 2 * qh * hd : qh * hd, n_embd, 0.06f, dtype);
            if (hc > 0) {
                snprintf(nm, sizeof(nm), "blk.%d.sa.q_norm.weight", l);
                add_vec(&b, nm, hd, 1.0f, 0.02f);
                snprintf(nm, sizeof(nm), "blk.%d.sa.k_norm.weight", l);
                add_vec(&b, nm, hd, 1.0f, 0.02f);
            }
            snprintf(nm, sizeof(nm), "blk.%d.sa.kv.weight", l);
            add_mat(&b, nm, 2 * kvh * hd, n_embd, 0.06f, dtype);
            snprintf(nm, sizeof(nm), "blk.%d.sa.o.weight", l);
            add_mat(&b, nm, n_embd, qh * hd, 0.06f, dtype);
            snprintf(nm, sizeof(nm), "blk.%d.sa.idx.q.weight", l);
            add_mat(&b, nm, idxh * idxd, n_embd, 0.06f, dtype);
            snprintf(nm, sizeof(nm), "blk.%d.sa.idx.k.weight", l);
            add_mat(&b, nm, idxd, n_embd, 0.06f, dtype);
        }

        snprintf(nm, sizeof(nm), "blk.%d.moe.router.weight", l);
        add_mat(&b, nm, ne, n_embd, 0.2f, dtype);
        snprintf(nm, sizeof(nm), "blk.%d.moe.shared.gate", l);
        add_mat(&b, nm, ff, n_embd, 0.06f, dtype);
        snprintf(nm, sizeof(nm), "blk.%d.moe.shared.up", l);
        add_mat(&b, nm, ff, n_embd, 0.06f, dtype);
        snprintf(nm, sizeof(nm), "blk.%d.moe.shared.down", l);
        add_mat(&b, nm, n_embd, ff, 0.06f, dtype);
        snprintf(nm, sizeof(nm), "blk.%d.moe.exp.gate", l);
        add_mat(&b, nm, ne * ff, n_embd, 0.06f, dtype);
        snprintf(nm, sizeof(nm), "blk.%d.moe.exp.up", l);
        add_mat(&b, nm, ne * ff, n_embd, 0.06f, dtype);
        snprintf(nm, sizeof(nm), "blk.%d.moe.exp.down", l);
        add_mat(&b, nm, ne * n_embd, ff, 0.06f, dtype);

        if (hc > 0) {
            int hc_dim = hc * n_embd;
            /* two mixers per block: before the token mixer, before the MoE */
            snprintf(nm, sizeof(nm), "blk.%d.hc_attn_norm.weight", l);
            add_vec(&b, nm, hc_dim, 1.0f, 0.02f);
            snprintf(nm, sizeof(nm), "blk.%d.hc_attn_up.weight", l);
            add_mat(&b, nm, hc_dim, hc_rank, 0.06f, dtype);
            snprintf(nm, sizeof(nm), "blk.%d.hc_attn_down_inject.weight", l);
            add_mat(&b, nm, hc_rank + hc, hc_dim, 0.06f, dtype);
            snprintf(nm, sizeof(nm), "blk.%d.hc_ffn_norm.weight", l);
            add_vec(&b, nm, hc_dim, 1.0f, 0.02f);
            snprintf(nm, sizeof(nm), "blk.%d.hc_ffn_up.weight", l);
            add_mat(&b, nm, hc_dim, hc_rank, 0.06f, dtype);
            snprintf(nm, sizeof(nm), "blk.%d.hc_ffn_down_inject.weight", l);
            add_mat(&b, nm, hc_rank + hc, hc_dim, 0.06f, dtype);
            snprintf(nm, sizeof(nm), "blk.%d.moe.shexp_gate.weight", l);
            add_vec(&b, nm, n_embd, 0.10f, 0.05f);
        }

        if (l == ple_layer) {
            int hc_dim = hc * n_embd, emb = ple_heads * ple_head_dim;
            snprintf(nm, sizeof(nm), "blk.%d.ple.key.weight", l);
            add_mat(&b, nm, hc_dim, emb, 0.06f, dtype);
            snprintf(nm, sizeof(nm), "blk.%d.ple.value.weight", l);
            add_mat(&b, nm, n_embd, emb, 0.06f, dtype);
            snprintf(nm, sizeof(nm), "blk.%d.ple.norm_key.weight", l);
            add_vec(&b, nm, hc_dim, 1.0f, 0.02f);
            snprintf(nm, sizeof(nm), "blk.%d.ple.norm_query.weight", l);
            add_vec(&b, nm, hc_dim, 1.0f, 0.02f);
            snprintf(nm, sizeof(nm), "blk.%d.ple.norm_conv.weight", l);
            add_vec(&b, nm, hc_dim, 1.0f, 0.02f);
            snprintf(nm, sizeof(nm), "blk.%d.ple.conv1d.weight", l);
            add_conv(&b, nm, hc_dim, 4);
        }
    }

    dims = (int[]){ n_layer, n_embd, vocab, gqk, gv, ghd, gconv, qh, kvh, hd, rope,
                    idxh, idxd, ne, top, ff, ngram_rows_total / ngram_rows, ngram_rows };
    snprintf(meta, sizeof(meta),
             "arch = qwen4_moe\n"
             "n_layer = %d\n"
             "n_embd = %d\n"
             "vocab = %d\n"
             "gdn_qk_heads = %d\n"
             "gdn_v_heads = %d\n"
             "gdn_head_dim = %d\n"
             "gdn_conv = %d\n"
             "q_heads = %d\n"
             "kv_heads = %d\n"
             "head_dim = %d\n"
             "rope_dim = %d\n"
             "rope_theta = 1000000\n"
             "idx_heads = %d\n"
             "idx_head_dim = %d\n"
             "sparse_block = 4\n"
             "sparse_budget = 2048\n"
             "n_expert = %d\n"
             "n_expert_used = %d\n"
             "n_shared_expert = 1\n"
             "moe_ff = %d\n"
             "ngram_layer = 2\n"
             "ngram_rows = %d\n"
             "gr_branches = 0\n"
             "gr_rank = 256\n"
             "rms_eps = 0.000001\n"
             "ctx_max = 8192\n"
             "eos = 0\n"
             "bos = 1\n",
             dims[0], dims[1], dims[2], dims[3], dims[4], dims[5], dims[6],
             dims[7], dims[8], dims[9], dims[10], dims[11], dims[12],
             dims[13], dims[14], dims[15], dims[17]);

    if (hc > 0) {
        size_t have = strlen(meta);
        int h;
        const int room = (int)sizeof(meta) - (int)have - 1;
        have += (size_t)snprintf(meta + have, (size_t)room > 0 ? (size_t)room : 0,
                                 "hc = %d\nhc_rank = %d\nple_layer = %d\nple_ngram = %d\n"
                                 "ple_heads = %d\nple_head_dim = %d\nqq_gate = %d\nidx_kpool = %d\n"
                                 "ple_head_ranges = ",
                                 hc, hc_rank, ple_layer, ple_ngram, ple_heads, ple_head_dim,
                                 qq_gate, idx_kpool);
        for (h = 0; h < ple_heads; h++)
            have += (size_t)snprintf(meta + have, ((int)sizeof(meta) - (int)have) > 0
                                     ? (size_t)((int)sizeof(meta) - (int)have) : 0,
                                     "%s%d:%d", h ? "," : "", h * ple_head_dim, ple_head_dim);
        snprintf(meta + have, ((int)sizeof(meta) - (int)have) > 0
                 ? (size_t)((int)sizeof(meta) - (int)have) : 0,
                 "\nple_layer_multipliers = 1000003,2654435761,40503\n");
    }

    if (write_container(path, &b, meta) != 0) {
        fprintf(stderr, "mkfixture: cannot write %s\n", path);
        return 1;
    }
    printf("wrote %s: %d tensors, preset %s, dtype %s\n", path, b.n, preset, dt);
    return 0;
}
