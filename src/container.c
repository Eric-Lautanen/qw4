/* Container (.qw4) loader, tensor resolution and matvec entry points. */
#define QW4_MATH_IMPL 1
#include "qw4.h"

#include <stdlib.h>
#include <string.h>
#include <ctype.h>

/* ------------------------------------------------------------------ */
/* helpers                                                             */
/* ------------------------------------------------------------------ */
static void set_err(char *err, size_t len, const char *msg)
{
    if (err && len) snprintf(err, len, "%s", msg);
}

const qw4_tensor_hdr *qw4_tensor_find(const qw4_model *m, const char *name)
{
    int i;
    for (i = 0; i < m->n_tensors; i++)
        if (!strcmp(m->tensors[i].name, name)) return &m->tensors[i];
    return NULL;
}

static const qw4_tensor_hdr *need(const qw4_model *m, const char *name, char *err, size_t errlen)
{
    const qw4_tensor_hdr *t = qw4_tensor_find(m, name);
    if (!t && err && errlen) snprintf(err, errlen, "missing tensor '%s'", name);
    return t;
}

/* fill a qw4_mat from a tensor; rows/cols may be 0 when the tensor is 1-D */
static void as_mat(qw4_mat *mat, const qw4_model *m, const qw4_tensor_hdr *t)
{
    mat->p = m->map + t->offset;
    mat->dtype = t->dtype;
    mat->cols = (int)t->shape[0];
    mat->rows = t->ndim >= 2 ? (int)t->shape[1] : 1;
    mat->off = t->offset;
}

static float *as_vec(const qw4_model *m, const qw4_tensor_hdr *t)
{
    return (float *)(m->map + t->offset);
}

/* metadata: "key = value" lines */

/* A key matches only when it ends at the line's separator. A bare strncmp
 * lets the line "n_expert_used = 8" satisfy a lookup for "n_expert" and
 * parse "_used = 8" as 0, so a wrong value silently replaces the default
 * instead of missing it. The writer's key order must not be load-bearing. */
static int meta_key_is(const char *p, const char *eol, const char *key)
{
    size_t klen = strlen(key);
    if ((size_t)(eol - p) <= klen || strncmp(p, key, klen) != 0) return 0;
    return p[klen] == ' ' || p[klen] == '\t' || p[klen] == '=';
}

static int meta_get_int(const char *meta, size_t len, const char *key, int def)
{
    const char *p = meta;
    size_t klen = strlen(key);
    while (p && (size_t)(p - meta) < len) {
        const char *eol = memchr(p, '\n', len - (size_t)(p - meta));
        if (!eol) eol = meta + len;
        if (meta_key_is(p, eol, key)) {
            const char *c = p + klen;
            while (c < eol && (*c == ' ' || *c == '=' || *c == '\t')) c++;
            return atoi(c);
        }
        p = eol + 1;
    }
    return def;
}

static float meta_get_float(const char *meta, size_t len, const char *key, float def)
{
    const char *p = meta;
    size_t klen = strlen(key);
    while (p && (size_t)(p - meta) < len) {
        const char *eol = memchr(p, '\n', len - (size_t)(p - meta));
        if (!eol) eol = meta + len;
        if (meta_key_is(p, eol, key)) {
            const char *c = p + klen;
            while (c < eol && (*c == ' ' || *c == '=' || *c == '\t')) c++;
            return (float)atof(c);
        }
        p = eol + 1;
    }
    return def;
}

/* "name = off:size,off:size,..." -- the PLE head ranges are per-head pairs,
 * which would be a 16-element array in the container metadata. A packed line
 * keeps the metadata human readable and the loader a few lines long. */
static int meta_line(const char *meta, size_t len, const char *key,
                     const char **val_out, const char **end_out)
{
    const char *p = meta;
    size_t klen = strlen(key);
    while (p && (size_t)(p - meta) < len) {
        const char *eol = (const char *)memchr(p, '\n', len - (size_t)(p - meta));
        if (!eol) eol = meta + len;
        if (meta_key_is(p, eol, key)) {
            const char *c = p + klen;
            while (c < eol && (*c == ' ' || *c == '=' || *c == '\t')) c++;
            *val_out = c;
            *end_out = eol;
            return 1;
        }
        p = eol + 1;
    }
    return 0;
}

static void meta_get_ple(const char *meta, size_t len, const char *key,
                         uint64_t *off, uint64_t *size, int n)
{
    const char *c, *eol;
    int i;
    if (!meta_line(meta, len, key, &c, &eol)) return;
    for (i = 0; i < n && c < eol; i++) {
        char *end = NULL;
        off[i] = (uint64_t)strtoull(c, &end, 10);
        if (!end || end == c) return;
        c = end;
        while (c < eol && (*c == ':' || *c == ' ')) c++;
        size[i] = (uint64_t)strtoull(c, &end, 10);
        if (!end || end == c) return;
        c = end;
        while (c < eol && (*c == ',' || *c == ' ')) c++;
    }
}

static void meta_get_u64_list(const char *meta, size_t len, const char *key,
                              uint64_t *out, int n)
{
    const char *c, *eol;
    int i;
    if (!meta_line(meta, len, key, &c, &eol)) return;
    for (i = 0; i < n && c < eol; i++) {
        char *end = NULL;
        out[i] = (uint64_t)strtoull(c, &end, 10);
        if (!end || end == c) return;
        c = end;
        while (c < eol && (*c == ',' || *c == ' ')) c++;
    }
}

/* ------------------------------------------------------------------ */
/* dequantisation                                                      */
/* ------------------------------------------------------------------ */
static float half_to_f32_c(uint16_t h)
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

void qw4_dequant_row(float *dst, const qw4_mat *m, int row)
{
    int j;
    switch (m->dtype) {
    case QT_F32: {
        const float *src = (const float *)m->p + (size_t)row * m->cols;
        memcpy(dst, src, (size_t)m->cols * sizeof(float));
        break;
    }
    case QT_Q8: {
        const uint8_t *src = m->p + (size_t)row * (size_t)(m->cols / QT_Q8_BLOCK) * QT_Q8_BYTES;
        int nb = m->cols / QT_Q8_BLOCK, b;
        for (b = 0; b < nb; b++) {
            float d;
            memcpy(&d, src + (size_t)b * QT_Q8_BYTES, 4);
            for (j = 0; j < QT_Q8_BLOCK; j++)
                dst[b * QT_Q8_BLOCK + j] =
                    d * (float)((const int8_t *)(src + (size_t)b * QT_Q8_BYTES + 4))[j];
        }
        break;
    }
    case QT_Q4: {
        const uint8_t *src = m->p + (size_t)row * (size_t)(m->cols / QT_Q4_BLOCK) * QT_Q4_BYTES;
        int nb = m->cols / QT_Q4_BLOCK, b;
        for (b = 0; b < nb; b++) {
            const uint8_t *q = src + (size_t)b * QT_Q4_BYTES;
            float d;
            memcpy(&d, q, 4);
            for (j = 0; j < 16; j++) {
                dst[b * QT_Q4_BLOCK + j] = d * (float)((int)(q[4 + j] & 0x0F) - 8);
                dst[b * QT_Q4_BLOCK + j + 16] = d * (float)((int)(q[4 + j] >> 4) - 8);
            }
        }
        break;
    }
    case QT_Q8H: {
        const uint8_t *src = m->p + (size_t)row * (size_t)(m->cols / QT_Q8_BLOCK) * QT_Q8H_BYTES;
        int nb = m->cols / QT_Q8_BLOCK, b;
        for (b = 0; b < nb; b++) {
            uint16_t sh;
            float d;
            memcpy(&sh, src + (size_t)b * QT_Q8H_BYTES, 2);
            d = half_to_f32_c(sh);
            for (j = 0; j < QT_Q8_BLOCK; j++)
                dst[b * QT_Q8_BLOCK + j] =
                    d * (float)((const int8_t *)(src + (size_t)b * QT_Q8H_BYTES + 2))[j];
        }
        break;
    }
    case QT_Q4H: {
        const uint8_t *src = m->p + (size_t)row * (size_t)(m->cols / QT_Q4_BLOCK) * QT_Q4H_BYTES;
        int nb = m->cols / QT_Q4_BLOCK, b;
        for (b = 0; b < nb; b++) {
            const uint8_t *q = src + (size_t)b * QT_Q4H_BYTES;
            uint16_t sh;
            float d;
            memcpy(&sh, q, 2);
            d = half_to_f32_c(sh);
            for (j = 0; j < 16; j++) {
                dst[b * QT_Q4_BLOCK + j] = d * (float)((int)(q[2 + j] & 0x0F) - 8);
                dst[b * QT_Q4_BLOCK + j + 16] = d * (float)((int)(q[2 + j] >> 4) - 8);
            }
        }
        break;
    }
    case QT_F16: {
        const uint16_t *src = (const uint16_t *)m->p + (size_t)row * m->cols;
        for (j = 0; j < m->cols; j++) {
            uint32_t h = src[j];
            uint32_t sign = (h & 0x8000u) << 16;
            int32_t exp = (h >> 10) & 0x1F;
            uint32_t mant = h & 0x3FFu;
            uint32_t bits;
            if (exp == 0) {
                if (mant == 0) { bits = sign; }
                else {
                    exp = 1;
                    while (!(mant & 0x400u)) { mant <<= 1; exp--; }
                    mant &= 0x3FFu;
                    bits = sign | ((uint32_t)(exp + 112) << 23) | (mant << 13);
                }
            } else if (exp == 31) {
                bits = sign | 0x7F800000u | (mant << 13);
            } else {
                bits = sign | ((uint32_t)(exp + 112) << 23) | (mant << 13);
            }
            memcpy(&dst[j], &bits, 4);
        }
        break;
    }
    default:
        memset(dst, 0, (size_t)m->cols * sizeof(float));
        break;
    }
}

float qw4_row_dot(const float *x, const qw4_mat *m, int row)
{
    switch (m->dtype) {
    case QT_F32:
        return g_kern.dot_f32(x, (const float *)m->p + (size_t)row * m->cols, m->cols);
    case QT_Q8:
        return g_kern.dot_q8(x, m->p + (size_t)row * (size_t)(m->cols / 32) * QT_Q8_BYTES, m->cols);
    case QT_Q4:
        return g_kern.dot_q4(x, m->p + (size_t)row * (size_t)(m->cols / 32) * QT_Q4_BYTES, m->cols);
    case QT_Q8H:
        return g_kern.dot_q8h(x, m->p + (size_t)row * (size_t)(m->cols / 32) * QT_Q8H_BYTES, m->cols);
    case QT_Q4H:
        return g_kern.dot_q4h(x, m->p + (size_t)row * (size_t)(m->cols / 32) * QT_Q4H_BYTES, m->cols);
    case QT_F16: {
        float acc = 0.0f;
        const uint16_t *src = (const uint16_t *)m->p + (size_t)row * m->cols;
        int j;
        for (j = 0; j < m->cols; j++) {
            uint32_t h = src[j], sign = (h & 0x8000u) << 16;
            int32_t e2 = (h >> 10) & 0x1F;
            uint32_t mant = h & 0x3FFu, bits;
            if (e2 == 0) {
                if (mant == 0) bits = sign;
                else { e2 = 1; while (!(mant & 0x400u)) { mant <<= 1; e2--; }
                       mant &= 0x3FFu; bits = sign | ((uint32_t)(e2 + 112) << 23) | (mant << 13); }
            } else if (e2 == 31) bits = sign | 0x7F800000u | (mant << 13);
            else bits = sign | ((uint32_t)(e2 + 112) << 23) | (mant << 13);
            {
                float f;
                memcpy(&f, &bits, 4);
                acc += x[j] * f;
            }
        }
        return acc;
    }
    default:
        return 0.0f;
    }
}

/* ------------------------------------------------------------------ */
/* parallel matvec                                                     */
/* ------------------------------------------------------------------ */
/* Row partitioning: blocked by default, QW4_PART=strided keeps the old
 * assignment for A/B. Strided gives every thread every nt-th row, so on a
 * cold expert slab all eight threads touch the same pages interleaved and
 * each core's address stream jumps by nt rows (~9 KB at 2048 cols) between
 * rows. Blocked gives each thread one contiguous run: sequential addresses
 * a hardware streamer can lock onto, and disjoint pages per thread. Rows
 * cost the same, so contiguous blocks balance as well as striding does.
 * Measured (slim, France prompt): bench --rows 65536 q4 29.4 -> 37.3 GB/s,
 * warm decode 5.50 -> 7.7 tok/s with every phase faster (moe 83 -> 51 ms),
 * cold-evicted decode 1.54 -> 2.75 tok/s. Scheduling only -- the same row
 * dots in a different assignment, no arithmetic changes. */
static int part_blocked(void)
{
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("QW4_PART");
        v = !(e && !strcmp(e, "strided"));
    }
    return v;
}

static void blocked_range(int row0, int rows, int nt, int t, int *r0, int *r1)
{
    int chunk = nt > 0 ? (rows + nt - 1) / nt : rows;
    int a = row0 + t * chunk;
    int b = a + chunk < row0 + rows ? a + chunk : row0 + rows;
    if (a > row0 + rows) a = row0 + rows;
    *r0 = a;
    *r1 = b > a ? b : a;
}

typedef struct {
    float *out;
    const qw4_mat *m;
    const float *x;
    int row0, rows;
} mv_task;

static void mv_worker(void *ctx, int t)
{
    mv_task *mv = (mv_task *)ctx;
    int r, nt = qw4_pool_threads();
    if (part_blocked()) {
        int r0, r1;
        blocked_range(mv->row0, mv->rows, nt, t, &r0, &r1);
        for (r = r0; r < r1; r++)
            mv->out[r - mv->row0] = qw4_row_dot(mv->x, mv->m, r);
        return;
    }
    for (r = mv->row0 + t; r < mv->row0 + mv->rows; r += nt)
        mv->out[r - mv->row0] = qw4_row_dot(mv->x, mv->m, r);
}

void qw4_matvec(float *out, const qw4_mat *mat, const float *x)
{
    qw4_matvec_ex(out, mat, x, 0, mat->rows);
}

qw4_accel_mv_fn qw4_accel_mv = NULL;

void qw4_matvec_ex(float *out, const qw4_mat *mat, const float *x, int row0, int row1)
{
    int rows = row1 - row0, nt = qw4_pool_threads();
    if (qw4_accel_mv && qw4_accel_mv(out, mat, x, row0, row1)) return;
    long long work = (long long)rows * mat->cols;
    mv_task mv;
    if (rows <= 0) return;
    mv.out = out;
    mv.m = mat;
    mv.x = x;
    mv.row0 = row0;
    mv.rows = rows;
    if (work >= 262144 && nt > 1) {
        qw4_parallel_for(nt, mv_worker, &mv);
    } else {
        int r;
        for (r = row0; r < row1; r++) out[r - row0] = qw4_row_dot(x, mat, r);
    }
}

/* One weight row, several activations.
 *
 * Prefill gives the same expert slab to every prompt token that routed to it.
 * Calling the single-token matvec once per token re-reads that row from L2 or
 * DRAM each time and re-enters the pool for every call; walking the rows once
 * with the token loop inside keeps the row in L1 across tokens and takes the
 * pool dispatch once per tensor. The arithmetic is the same asm dot kernel,
 * called in a different order -- no new maths, no new C on the hot path.
 *
 * No GPU path: the accel uploads per matrix and is built around one activation
 * vector, so routing a chunk through it would serialise the tokens and copy the
 * slab more often than the CPU reads it. */
typedef struct {
    float *out;
    const qw4_mat *m;
    const float *x;
    size_t out_stride, x_stride;
    int row0, rows, n;
} mmv_task;

static void mmv_worker(void *ctx, int t)
{
    mmv_task *mv = (mmv_task *)ctx;
    int r, i, nt = qw4_pool_threads();
    if (part_blocked()) {
        int r0, r1;
        blocked_range(mv->row0, mv->rows, nt, t, &r0, &r1);
        for (r = r0; r < r1; r++)
            for (i = 0; i < mv->n; i++)
                mv->out[(size_t)i * mv->out_stride + (size_t)(r - mv->row0)] =
                    qw4_row_dot(mv->x + (size_t)i * mv->x_stride, mv->m, r);
        return;
    }
    for (r = mv->row0 + t; r < mv->row0 + mv->rows; r += nt)
        for (i = 0; i < mv->n; i++)
            mv->out[(size_t)i * mv->out_stride + (size_t)(r - mv->row0)] =
                qw4_row_dot(mv->x + (size_t)i * mv->x_stride, mv->m, r);
}

void qw4_matvec_multi(float *out, size_t out_stride, const qw4_mat *mat,
                      const float *x, size_t x_stride, int n, int row0, int row1)
{
    int rows = row1 - row0, nt = qw4_pool_threads(), i, r;
    mmv_task mv;
    if (n <= 0 || rows <= 0) return;
    if (n == 1) { qw4_matvec_ex(out, mat, x, row0, row1); return; }
    mv.out = out; mv.m = mat; mv.x = x;
    mv.out_stride = out_stride; mv.x_stride = x_stride;
    mv.row0 = row0; mv.rows = rows; mv.n = n;
    if ((long long)rows * mat->cols * n >= 262144 && nt > 1) {
        qw4_parallel_for(nt, mmv_worker, &mv);
    } else {
        for (r = row0; r < row1; r++)
            for (i = 0; i < n; i++)
                out[(size_t)i * out_stride + (size_t)(r - row0)] =
                    qw4_row_dot(x + (size_t)i * x_stride, mat, r);
    }
}

/* Start the read for rows [row0,row1) before the matvec needs them.
 *
 * On a model that does not fit in RAM each expert slab is 640 KB that would
 * otherwise be faulted in inside the dot product, one page at a time, with the
 * drive idle whenever the page in flight has not landed yet. Handing the range
 * to the OS ahead of the dot turns those serial faults into reads already in
 * progress; the bytes read are identical, only the overlap is new. Best effort:
 * a refused madvise changes nothing. */
size_t qw4_row_bytes(const qw4_mat *m)
{
    if (!m) return 0;
    switch (m->dtype) {
    case QT_Q8:  return (size_t)(m->cols / QT_Q8_BLOCK) * QT_Q8_BYTES;
    case QT_Q4:  return (size_t)(m->cols / QT_Q4_BLOCK) * QT_Q4_BYTES;
    case QT_Q8H: return (size_t)(m->cols / QT_Q8_BLOCK) * QT_Q8H_BYTES;
    case QT_Q4H: return (size_t)(m->cols / QT_Q4_BLOCK) * QT_Q4H_BYTES;
    case QT_F32: return (size_t)m->cols * 4;
    case QT_F16: return (size_t)m->cols * 2;
    default: return 0;
    }
}

void qw4_prefetch_rows(const qw4_mat *m, int row0, int row1)
{
    size_t rb;
    if (!m || !m->p || row0 < 0 || row1 <= row0 || row1 > m->rows) return;
    rb = qw4_row_bytes(m);
    if (!rb) return;
    qw4_prefetch_mem(m->p + (size_t)row0 * rb, (size_t)(row1 - row0) * rb);
}

/* ------------------------------------------------------------------ */
/* model load                                                          */
/* ------------------------------------------------------------------ */
static int load_layers(qw4_model *m, char *err, size_t errlen)
{
    qw4_config *c = &m->cfg;
    int l;
    m->layers = (qw4_layer *)calloc((size_t)c->n_layer, sizeof(qw4_layer));
    if (!m->layers) { set_err(err, errlen, "out of memory"); return -1; }

    for (l = 0; l < c->n_layer; l++) {
        qw4_layer *L = &m->layers[l];
        const qw4_tensor_hdr *t;
        char nm[QW4_NAME_MAX];

        if (c->hc > 0) {
            /* qwen4exp: the grouped hyper-connection norm replaces both layer
             * norms, and the mixer is mandatory -- there is nothing to fall
             * back to, so its absence is a load error rather than a NULL. */
            snprintf(nm, sizeof(nm), "blk.%d.hc_attn_norm.weight", l);
            if (!(t = need(m, nm, err, errlen))) return -1;
            L->hc_attn.norm = as_vec(m, t);
            snprintf(nm, sizeof(nm), "blk.%d.hc_attn_up.weight", l);
            if (!(t = need(m, nm, err, errlen))) return -1;
            as_mat(&L->hc_attn.up, m, t);
            snprintf(nm, sizeof(nm), "blk.%d.hc_attn_down_inject.weight", l);
            if (!(t = need(m, nm, err, errlen))) return -1;
            as_mat(&L->hc_attn.down_inject, m, t);

            snprintf(nm, sizeof(nm), "blk.%d.hc_ffn_norm.weight", l);
            if (!(t = need(m, nm, err, errlen))) return -1;
            L->hc_ffn.norm = as_vec(m, t);
            snprintf(nm, sizeof(nm), "blk.%d.hc_ffn_up.weight", l);
            if (!(t = need(m, nm, err, errlen))) return -1;
            as_mat(&L->hc_ffn.up, m, t);
            snprintf(nm, sizeof(nm), "blk.%d.hc_ffn_down_inject.weight", l);
            if (!(t = need(m, nm, err, errlen))) return -1;
            as_mat(&L->hc_ffn.down_inject, m, t);
        } else {
            snprintf(nm, sizeof(nm), "blk.%d.attn_norm.weight", l);
            if (!(t = need(m, nm, err, errlen))) return -1;
            L->attn_norm = as_vec(m, t);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_norm.weight", l);
            if (!(t = need(m, nm, err, errlen))) return -1;
            L->ffn_norm = as_vec(m, t);
        }

        L->is_linear = ((l % 4) != 3);

#define OPT(mat_, e1, e2) do { \
            snprintf(nm, sizeof(nm), e1, l, e2); \
            t = qw4_tensor_find(m, nm); \
            if (t) as_mat(&mat_, m, t); else { mat_.p = NULL; mat_.rows = 0; mat_.cols = 0; } \
        } while (0)
#define REQ(mat_, e1, e2) do { \
            snprintf(nm, sizeof(nm), e1, l, e2); \
            if (!(t = need(m, nm, err, errlen))) return -1; \
            as_mat(&mat_, m, t); \
        } while (0)

        if (L->is_linear) {
            REQ(L->qk, "blk.%d.gdn.%s.weight", "qk");
            REQ(L->v, "blk.%d.gdn.%s.weight", "v");
            REQ(L->a, "blk.%d.gdn.%s.weight", "a");
            REQ(L->b, "blk.%d.gdn.%s.weight", "b");
            REQ(L->z, "blk.%d.gdn.%s.weight", "z");
            REQ(L->out, "blk.%d.gdn.%s.weight", "out");
            snprintf(nm, sizeof(nm), "blk.%d.gdn.conv.weight", l);
            if (!(t = need(m, nm, err, errlen))) return -1;
            L->conv_w = as_vec(m, t);
            L->conv_ch = (int)t->shape[0];
            L->conv_len = (int)t->shape[1];
            snprintf(nm, sizeof(nm), "blk.%d.gdn.dt.bias", l);
            if ((t = qw4_tensor_find(m, nm))) L->dt_bias = as_vec(m, t);
            snprintf(nm, sizeof(nm), "blk.%d.gdn.a_log", l);
            if ((t = qw4_tensor_find(m, nm))) L->alog = as_vec(m, t);
            snprintf(nm, sizeof(nm), "blk.%d.gdn.norm.weight", l);
            if ((t = qw4_tensor_find(m, nm))) L->gdn_norm = as_vec(m, t);
        } else {
            REQ(L->wq, "blk.%d.sa.%s.weight", "q");
            REQ(L->wkv, "blk.%d.sa.%s.weight", "kv");
            REQ(L->wo, "blk.%d.sa.%s.weight", "o");
            REQ(L->wq_idx, "blk.%d.sa.idx.%s.weight", "q");
            REQ(L->wk_idx, "blk.%d.sa.idx.%s.weight", "k");
            snprintf(nm, sizeof(nm), "blk.%d.sa.q_norm.weight", l);
            if ((t = qw4_tensor_find(m, nm))) L->sa_qnorm = as_vec(m, t);
            snprintf(nm, sizeof(nm), "blk.%d.sa.k_norm.weight", l);
            if ((t = qw4_tensor_find(m, nm))) L->sa_knorm = as_vec(m, t);
        }

        REQ(L->router, "blk.%d.moe.%s.weight", "router");
        REQ(L->sh_gate, "blk.%d.moe.shared.%s", "gate");
        REQ(L->sh_up, "blk.%d.moe.shared.%s", "up");
        REQ(L->sh_down, "blk.%d.moe.shared.%s", "down");
        REQ(L->e_gate, "blk.%d.moe.exp.%s", "gate");
        REQ(L->e_up, "blk.%d.moe.exp.%s", "up");
        REQ(L->e_down, "blk.%d.moe.exp.%s", "down");

        OPT(L->gr_u, "blk.%d.gr.%s", "u");
        OPT(L->gr_v, "blk.%d.gr.%s", "v");
        OPT(L->gr_g, "blk.%d.gr.%s", "g");

        /* optional in the toy fixture, mandatory for the released model */
        snprintf(nm, sizeof(nm), "blk.%d.moe.shexp_gate.weight", l);
        L->sh_gate_inp = (t = qw4_tensor_find(m, nm)) ? as_vec(m, t) : NULL;

        if (c->ple_layer == l) {
            snprintf(nm, sizeof(nm), "blk.%d.ple.key.weight", l);
            if (!(t = need(m, nm, err, errlen))) return -1;
            as_mat(&L->ple_key, m, t);
            snprintf(nm, sizeof(nm), "blk.%d.ple.value.weight", l);
            if (!(t = need(m, nm, err, errlen))) return -1;
            as_mat(&L->ple_value, m, t);
            snprintf(nm, sizeof(nm), "blk.%d.ple.norm_key.weight", l);
            if (!(t = need(m, nm, err, errlen))) return -1;
            L->ple_norm_key = as_vec(m, t);
            snprintf(nm, sizeof(nm), "blk.%d.ple.norm_query.weight", l);
            if (!(t = need(m, nm, err, errlen))) return -1;
            L->ple_norm_query = as_vec(m, t);
            snprintf(nm, sizeof(nm), "blk.%d.ple.norm_conv.weight", l);
            if (!(t = need(m, nm, err, errlen))) return -1;
            L->ple_norm_conv = as_vec(m, t);
            snprintf(nm, sizeof(nm), "blk.%d.ple.conv1d.weight", l);
            if (!(t = need(m, nm, err, errlen))) return -1;
            L->ple_conv1d = as_vec(m, t);
        }
#undef OPT
#undef REQ
    }
    return 0;
}

int qw4_model_load(const char *path, qw4_model *m, char *err, size_t errlen)
{
    const qw4_disk_hdr *h;
    int i;

    memset(m, 0, sizeof(*m));
    snprintf(m->path, sizeof(m->path), "%s", path);
    m->map = (uint8_t *)qw4_map_file(path, &m->map_size, &m->owns_map);
    if (!m->map) {
        char why[192];
        snprintf(why, sizeof why, "cannot map model file: %s", qw4_map_error());
        set_err(err, errlen, why);
        return -1;
    }
    if (m->map_size < sizeof(qw4_disk_hdr)) { set_err(err, errlen, "file too small"); goto fail; }

    h = (const qw4_disk_hdr *)m->map;
    if (memcmp(h->magic, "QW4C", 4) != 0) { set_err(err, errlen, "bad magic (expected QW4C)"); goto fail; }
    if (h->version != QW4_VERSION && h->version != QW4_VERSION_F16) { set_err(err, errlen, "unsupported container version"); goto fail; }
    if (h->hdr_bytes != sizeof(qw4_tensor_hdr)) { set_err(err, errlen, "tensor header size mismatch"); goto fail; }
    if (h->tensor_hdr_off + (uint64_t)h->n_tensors * h->hdr_bytes > m->map_size) {
        set_err(err, errlen, "tensor directory out of range"); goto fail;
    }
    if (!h->n_tensors || h->n_tensors > 100000) { set_err(err, errlen, "bad tensor count"); goto fail; }

    m->n_tensors = (int)h->n_tensors;
    m->tensors = (qw4_tensor_hdr *)calloc((size_t)m->n_tensors, sizeof(qw4_tensor_hdr));
    if (!m->tensors) { set_err(err, errlen, "out of memory"); goto fail; }
    memcpy(m->tensors, m->map + h->tensor_hdr_off,
           (size_t)m->n_tensors * sizeof(qw4_tensor_hdr));

    for (i = 0; i < m->n_tensors; i++) {
        qw4_tensor_hdr *t = &m->tensors[i];
        t->name[QW4_NAME_MAX - 1] = 0;
        /* written as a subtraction so offset+nbytes cannot wrap and pass */
        if (t->offset > m->map_size || t->nbytes > m->map_size - t->offset) {
            set_err(err, errlen, "tensor out of range"); goto fail;
        }
        /* The q4/q8 kernels shift the block count (n >> 5), so a ragged width
         * would drop a remainder and return a wrong dot instead of failing.
         * Refuse it here, and name the tensor: a 1000-tensor file otherwise
         * gives no clue which one is broken. */
        if ((t->dtype == QT_Q8 || t->dtype == QT_Q4 || t->dtype == QT_Q8H || t->dtype == QT_Q4H) && (t->shape[0] % 32) != 0) {
            if (err && errlen)
                snprintf(err, errlen, "tensor '%.*s': %s width %llu is not a multiple of 32",
                         QW4_NAME_MAX - 1, t->name,
                         t->dtype == QT_Q8 ? "q8" : t->dtype == QT_Q8H ? "q8h" :
                         t->dtype == QT_Q4H ? "q4h" : "q4",
                         (unsigned long long)t->shape[0]);
            goto fail;
        }
    }

    /* meta_off/meta_len come off disk. Every tensor is range-checked below;
     * the metadata blob was not, and every meta_get_* scans it, so a truncated
     * or hand-edited file read past the mapping before the first sanity check. */
    if (h->meta_off > m->map_size || h->meta_len > m->map_size - h->meta_off) {
        set_err(err, errlen, "metadata out of range"); goto fail;
    }
    m->meta = (char *)(m->map + h->meta_off);
    m->meta_len = (size_t)h->meta_len;

    {
        qw4_config *c = &m->cfg;
        memset(c, 0, sizeof(*c));
        c->n_layer        = meta_get_int(m->meta, m->meta_len, "n_layer", 40);
        c->n_embd         = meta_get_int(m->meta, m->meta_len, "n_embd", 2048);
        c->vocab          = meta_get_int(m->meta, m->meta_len, "vocab", 248320);
        c->n_gdn_qk_heads = meta_get_int(m->meta, m->meta_len, "gdn_qk_heads", 16);
        c->n_gdn_v_heads  = meta_get_int(m->meta, m->meta_len, "gdn_v_heads", 32);
        c->gdn_head_dim   = meta_get_int(m->meta, m->meta_len, "gdn_head_dim", 128);
        c->gdn_conv       = meta_get_int(m->meta, m->meta_len, "gdn_conv", 4);
        c->n_q_heads      = meta_get_int(m->meta, m->meta_len, "q_heads", 16);
        c->n_kv_heads     = meta_get_int(m->meta, m->meta_len, "kv_heads", 2);
        c->head_dim       = meta_get_int(m->meta, m->meta_len, "head_dim", 256);
        c->rope_dim       = meta_get_int(m->meta, m->meta_len, "rope_dim", 64);
        c->idx_heads      = meta_get_int(m->meta, m->meta_len, "idx_heads", 4);
        c->idx_head_dim   = meta_get_int(m->meta, m->meta_len, "idx_head_dim", 128);
        c->rope_theta     = meta_get_float(m->meta, m->meta_len, "rope_theta", 1000000.0f);
        c->sparse_block   = meta_get_int(m->meta, m->meta_len, "sparse_block", 4);
        c->sparse_budget  = meta_get_int(m->meta, m->meta_len, "sparse_budget", 2048);
        c->n_expert       = meta_get_int(m->meta, m->meta_len, "n_expert", 256);
        c->n_expert_used  = meta_get_int(m->meta, m->meta_len, "n_expert_used", 8);
        {   /* QW4_EXPERTS_USED: sweep knob for expert-count A/Bs (CI flag
             * --experts-used sets it pre-load in main.c). Capped at 32
             * because every route buffer is sized 32 wide, and at
             * n_expert; out-of-range values are ignored. */
            const char *eu = getenv("QW4_EXPERTS_USED");
            if (eu) {
                int v = atoi(eu);
                if (v >= 1 && v <= 32 && v <= c->n_expert) c->n_expert_used = v;
            }
        }
        c->n_shared_expert= meta_get_int(m->meta, m->meta_len, "n_shared_expert", 1);
        c->moe_ff         = meta_get_int(m->meta, m->meta_len, "moe_ff", 512);
        c->ngram_layer    = meta_get_int(m->meta, m->meta_len, "ngram_layer", 2);
        c->ngram_rows     = meta_get_int(m->meta, m->meta_len, "ngram_rows", 16);
        c->gr_branches    = meta_get_int(m->meta, m->meta_len, "gr_branches", 0);
        c->gr_rank        = meta_get_int(m->meta, m->meta_len, "gr_rank", 256);
        c->rms_eps        = meta_get_float(m->meta, m->meta_len, "rms_eps", 1e-6f);
        c->ctx_max        = meta_get_int(m->meta, m->meta_len, "ctx_max", 1048576);
        c->hc             = meta_get_int(m->meta, m->meta_len, "hc", 0);
        c->hc_rank        = meta_get_int(m->meta, m->meta_len, "hc_rank", 256);
        c->ple_layer      = meta_get_int(m->meta, m->meta_len, "ple_layer", -1);
        c->ple_ngram      = meta_get_int(m->meta, m->meta_len, "ple_ngram", 3);
        c->ple_heads      = meta_get_int(m->meta, m->meta_len, "ple_heads", 0);
        c->ple_head_dim   = meta_get_int(m->meta, m->meta_len, "ple_head_dim", 128);
        c->qq_gate        = meta_get_int(m->meta, m->meta_len, "qq_gate", 0);
        c->idx_kpool      = meta_get_int(m->meta, m->meta_len, "idx_kpool", 0);
        m->token_eos      = (uint32_t)meta_get_int(m->meta, m->meta_len, "eos", 0);
        m->token_bos      = (uint32_t)meta_get_int(m->meta, m->meta_len, "bos", 1);
        m->token_im_start = (uint32_t)meta_get_int(m->meta, m->meta_len, "im_start", 0);
        m->token_im_end   = (uint32_t)meta_get_int(m->meta, m->meta_len, "im_end", 0);
    }

    {
        const qw4_tensor_hdr *t;
        t = need(m, "token_embd.weight", err, errlen);
        if (!t) goto fail;
        as_mat(&m->tok_embd, m, t);

        m->cfg.vocab = m->tok_embd.rows;

        if (m->cfg.hc > 0) {
            /* there is no output norm in this architecture: the final
             * hyper-connection mixer is the norm, and it ends at n_embd. */
            m->out_norm.p = NULL;
            t = need(m, "hc_head_norm.weight", err, errlen);
            if (!t) goto fail;
            m->hc_head.norm = as_vec(m, t);
            t = need(m, "hc_head_up.weight", err, errlen);
            if (!t) goto fail;
            as_mat(&m->hc_head.up, m, t);
            t = need(m, "hc_head_down.weight", err, errlen);
            if (!t) goto fail;
            as_mat(&m->hc_head.down_inject, m, t);
        } else {
            t = need(m, "output_norm.weight", err, errlen);
            if (!t) goto fail;
            as_mat(&m->out_norm, m, t);
        }

        t = qw4_tensor_find(m, "output.weight");
        if (!t) t = qw4_tensor_find(m, "token_embd.weight"); /* tied embeddings */
        if (!t) { set_err(err, errlen, "missing output projection"); goto fail; }
        as_mat(&m->lm_head, m, t);

        t = qw4_tensor_find(m, "ngram.table");
        if (t) {
            as_mat(&m->ngram, m, t);
            m->ngram_vocab = t->ndim >= 2 ? t->shape[1] : 0;
        } else {
            m->ngram.p = NULL;
            m->ngram.rows = 0;
        }

        if (m->cfg.ple_heads > 0) {
            int h;
            t = need(m, "per_layer_token_embd.weight", err, errlen);
            if (!t) goto fail;
            as_mat(&m->ple_table, m, t);
            m->ple_n_heads = m->cfg.ple_heads;
            m->ple_off = (uint64_t *)calloc((size_t)m->ple_n_heads, sizeof(uint64_t));
            m->ple_size = (uint64_t *)calloc((size_t)m->ple_n_heads, sizeof(uint64_t));
            if (!m->ple_off || !m->ple_size) { set_err(err, errlen, "out of memory"); goto fail; }
            meta_get_ple(m->meta, m->meta_len, "ple_head_ranges", m->ple_off, m->ple_size,
                         m->ple_n_heads);
            meta_get_u64_list(m->meta, m->meta_len, "ple_layer_multipliers", m->ple_mult, 8);
            for (h = 0; h < m->ple_n_heads; h++)
                if (!m->ple_size[h]) {
                    /* a file converted without the ranges is still runnable: PLE
                     * is an injection, so switching it off costs quality, not
                     * usability */
                    m->cfg.ple_layer = -1;
                    break;
                }
        }

        t = qw4_tensor_find(m, "__vocab");
        if (t) { m->vocab_blob = m->map + t->offset; m->vocab_blob_len = (size_t)t->nbytes; }
        t = qw4_tensor_find(m, "__merges");
        if (t) { m->merge_blob = m->map + t->offset; m->merge_blob_len = (size_t)t->nbytes; }
    }

    if (load_layers(m, err, errlen) != 0) goto fail;

    /* Put the weights every token reads into RAM once, so the expert stream
     * cannot evict them. Off by default: unset QW4_PIN is mode 0, nothing
     * pinned. QW4_PIN=1 copies the LM head only (the measured arm), QW4_PIN=2
     * copies every non-expert weight (measured, 1.63-1.76 tok/s - do not ship). */
    {
        {   /* mode 0/1/2 is decided inside qw4_model_pin_hot */
            int mb = qw4_model_pin_hot(m);
            if (mb > 0) m->pinned_mb = mb;
        }
    }
    return 0;

fail:
    qw4_model_free(m);
    return -1;
}

void qw4_model_free(qw4_model *m)
{
    if (!m) return;
    free(m->layers);
    m->layers = NULL;
    free(m->tensors);
    m->tensors = NULL;
    free(m->ple_off);
    m->ple_off = NULL;
    free(m->ple_size);
    m->ple_size = NULL;
    if (m->map) qw4_unmap_file(m->map, m->map_size, m->owns_map);
    m->map = NULL;
}
