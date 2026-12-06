/* GGUF reader, mapping auditor and converter for QW4.
 *
 * Why the audit mode exists: the released Qwen4 GGUF is 36 GB, and a converter
 * that discovers a missing tensor after rewriting 36 GB is a wasted hour. The
 * parser reads only the header, so it can validate an in-progress download and
 * refuse -- by name -- anything the engine cannot represent.
 *
 * Modes (the binary is build/qw4-gguf2qw4):
 *   qw4-gguf2qw4 --list  <file.gguf>  inventory + destination of every tensor
 *   qw4-gguf2qw4 --check <file.gguf>  exit 1 unless every tensor maps
 *   qw4-gguf2qw4 <in.gguf> <out.qw4>  convert
 *
 * Conversion rules, all of them forced by the container:
 *   - Q4_K -> QT_Q4, Q6_K -> QT_Q8, BF16/F16/F32 -> QT_F32. Our kernels read
 *     Q4 (20 B / 32) and Q8 (36 B / 32), so a K-quant has to be unpacked once
 *     and re-quantised. One-off cost; the engine then uses its own kernels.
 *   - the fused tensors are cut by ROWS: attn_qkv_gate is [q|k|v|z] and
 *     ssm_beta_alpha is [beta|alpha], both contiguous along the row axis.
 *   - attn_k and attn_v are concatenated into one sa.kv, because the engine
 *     reads k and v out of one matrix.
 *   - the PLE table (14 GB of Q5_0) is skipped unless --ple is given. The
 *     forward pass does not consume it yet, so converting it would double the
 *     file for nothing.
 *
 * Rows stream: one tensor is read in chunks, unpacked, re-quantised and
 * appended. Nothing larger than the chunk is ever resident.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdarg.h>
#include <sys/types.h>

/* 64-bit file offsets. Windows' fseek takes a 32-bit long, so on a 36 GB
 * source it would wrap silently -- the wrapper is not optional here. */
#ifdef _WIN32
#define QSEEK _fseeki64
#define QTELL _ftelli64
#else
#define QSEEK fseeko
#define QTELL ftello
#endif

#define MAX_T 1100
#define MAX_NAME 96
#define MAX_OT 2400

enum { M_MAP = 0, M_SPLIT, M_CONCAT, M_REFUSE, M_SKIP };

typedef struct {
    char     name[MAX_NAME];
    uint32_t ndim;
    uint64_t ne[4];
    uint32_t type;
    uint64_t off;
} ginfo;

typedef struct {
    char     name[80];
    int      dtype;          /* QT_* */
    int      cols;
    int      nseg;
    int      is_kv;          /* sa.kv: the engine reads k then v out of one mat */
    int      src[3];
    int      row0[3];
    int      nrows[3];
    uint64_t nbytes;
    uint64_t outoff;
} otensor;

static ginfo g_t[MAX_T];
static int   g_nt;
static otensor g_o[MAX_OT];
static int   g_no;

/* tokenizer blobs */
static char  **g_tok;
static uint32_t *g_toklen;
static uint32_t g_ntok;
static char  **g_mrg;
static uint32_t *g_mrg_len;
static uint32_t g_nmrg;

/* ---------------------------------------------------------------- */
/* readers                                                          */
/* ---------------------------------------------------------------- */
typedef struct { FILE *f; int bad; } rd;

static uint32_t r_u32(rd *r)
{
    uint8_t b[4] = {0, 0, 0, 0};
    if (fread(b, 1, 4, r->f) != 4) { r->bad = 1; return 0; }
    return (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
}

static uint64_t r_u64(rd *r)
{
    uint64_t lo = r_u32(r), hi = r_u32(r);
    return lo | (hi << 32);
}

/* read a gguf string, keep at most cap-1 bytes, always consume all n */
static void r_str_raw(rd *r, char *dst, size_t cap, uint64_t *len_out)
{
    uint64_t n = r_u64(r);
    size_t keep = 0;
    if (r->bad) return;
    if (len_out) *len_out = n;
    if (dst && cap > 1) keep = n < cap - 1 ? (size_t)n : cap - 1;
    if (keep) {
        if (fread(dst, 1, keep, r->f) != keep) r->bad = 1;
        if (dst) dst[keep] = 0;
    }
    /* QSEEK, not fseek: `long` is 32 bits on Windows, so a skipped string or
     * array past 2 GB wraps the offset and rewinds into the tensor table */
    if (n > keep && QSEEK(r->f, (long long)(n - keep), SEEK_CUR) != 0) r->bad = 1;
}

static void skip_val(rd *r, uint32_t type);

static void skip_array(rd *r)
{
    uint32_t at = r_u32(r);
    uint64_t n = r_u64(r), i;
    if (r->bad) return;
    if (at == 8) { for (i = 0; i < n && !r->bad; i++) r_str_raw(r, NULL, 0, NULL); return; }
    {
        size_t esz;
        switch (at) {
        case 0: case 1: case 7: esz = 1; break;
        case 2: case 3: esz = 2; break;
        case 10: case 11: case 12: esz = 8; break;
        default: esz = 4; break;
        }
        /* the element count is a u64 from the file: refuse the product before
         * the cast, so a corrupt length cannot seek backwards */
        if (n > (uint64_t)INT64_MAX / (uint64_t)esz ||
            QSEEK(r->f, (long long)(n * esz), SEEK_CUR) != 0) r->bad = 1;
    }
}

static void skip_val(rd *r, uint32_t type)
{
    switch (type) {
    case 0: case 1: case 7: if (QSEEK(r->f, 1, SEEK_CUR)) r->bad = 1; break;
    case 2: case 3: if (QSEEK(r->f, 2, SEEK_CUR)) r->bad = 1; break;
    case 4: case 5: case 6: if (QSEEK(r->f, 4, SEEK_CUR)) r->bad = 1; break;
    case 10: case 11: case 12: if (QSEEK(r->f, 8, SEEK_CUR)) r->bad = 1; break;
    case 8: r_str_raw(r, NULL, 0, NULL); break;
    case 9: skip_array(r); break;
    default: r->bad = 1; break;
    }
}

/* ---------------------------------------------------------------- */
/* ggml storage types                                               */
/* ---------------------------------------------------------------- */
enum { GT_F32 = 0, GT_F16 = 1, GT_Q4_0 = 2, GT_Q4_1 = 3, GT_Q5_0 = 6, GT_Q5_1 = 7,
       GT_Q8_0 = 8, GT_Q8_1 = 9, GT_Q2_K = 10, GT_Q3_K = 11, GT_Q4_K = 12,
       GT_Q5_K = 13, GT_Q6_K = 14, GT_Q8_K = 15, GT_IQ4_NL = 28, GT_BF16 = 30,
       GT_IQ2_XXS = 18 };

static const char *type_name(uint32_t t)
{
    switch (t) {
    case GT_F32: return "F32";    case GT_F16: return "F16";
    case GT_Q4_0: return "Q4_0";  case GT_Q4_1: return "Q4_1";
    case GT_Q5_0: return "Q5_0";  case GT_Q5_1: return "Q5_1";
    case GT_Q8_0: return "Q8_0";  case GT_Q4_K: return "Q4_K";
    case GT_Q5_K: return "Q5_K";  case GT_Q6_K: return "Q6_K";
    case GT_BF16: return "BF16";  case GT_IQ4_NL: return "IQ4_NL";
    default: return "?";
    }
}

static int block_size(uint32_t t)
{
    switch (t) {
    case GT_Q4_0: case GT_Q4_1: case GT_Q5_0: case GT_Q5_1: case GT_Q8_0:
    case GT_Q8_1: case GT_IQ4_NL: return 32;
    case GT_Q2_K: case GT_Q3_K: case GT_Q4_K: case GT_Q5_K: case GT_Q6_K: return 256;
    default: return 1;
    }
}

static int block_bytes(uint32_t t)
{
    switch (t) {
    case GT_F32: return 4;   case GT_F16: case GT_BF16: return 2;
    case GT_Q4_0: return 18; case GT_Q4_1: return 20;
    case GT_Q5_0: return 22; case GT_Q5_1: return 24;
    case GT_Q8_0: return 34; case GT_Q8_1: return 36;
    case GT_Q2_K: return 84; case GT_Q3_K: return 110;
    case GT_Q4_K: return 144; case GT_Q5_K: return 176;
    case GT_Q6_K: return 210; case GT_IQ4_NL: return 18;
    default: return 0;
    }
}

static int rows_of(const ginfo *t)
{
    uint64_t r = t->ne[1];
    if (t->ndim >= 3) r *= t->ne[2];
    if (t->ndim >= 4) r *= t->ne[3];
    return (int)r;
}

static uint64_t tensor_bytes(const ginfo *t)
{
    uint64_t n = 1, i;
    int bs = block_size(t->type), bb = block_bytes(t->type);
    if (!bb) return 0;
    for (i = 0; i < t->ndim; i++) n *= t->ne[i];
    return (n / (uint64_t)bs) * (uint64_t)bb;
}

/* ---------------------------------------------------------------- */
/* dequantisation (scalar: this runs once per model, not per token)  */
/* ---------------------------------------------------------------- */
static float half_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    int32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FFu, bits;
    if (exp == 0) {
        if (!mant) return 0.0f;
        exp = 1;
        while (!(mant & 0x400u)) { mant <<= 1; exp--; }
        mant &= 0x3FFu;
        bits = sign | ((uint32_t)(exp + 112) << 23) | (mant << 13);
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((uint32_t)(exp + 112) << 23) | (mant << 13);
    }
    { float f; memcpy(&f, &bits, 4); return f; }
}

static float bf16_to_f32(uint16_t h)
{
    uint32_t bits = (uint32_t)h << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static void k_scale_min(int j, const uint8_t *q, uint8_t *d, uint8_t *m)
{
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

/* unpack `cols` values starting at src into f32 */
static void dequant_row(float *dst, const uint8_t *src, int cols, uint32_t type)
{
    int i, j;
    switch (type) {
    case GT_F32:
        memcpy(dst, src, (size_t)cols * 4);
        break;
    case GT_F16:
        for (i = 0; i < cols; i++) dst[i] = half_to_f32(((const uint16_t *)src)[i]);
        break;
    case GT_BF16:
        for (i = 0; i < cols; i++) dst[i] = bf16_to_f32(((const uint16_t *)src)[i]);
        break;
    case GT_Q4_K: {
        int nb = cols / 256, b;
        for (b = 0; b < nb; b++) {
            const uint8_t *blk = src + (size_t)b * 144;
            float d = half_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
            float min = half_to_f32((uint16_t)(blk[2] | (blk[3] << 8)));
            const uint8_t *sc = blk + 4, *q = blk + 16;
            int is = 0, base = b * 256;
            for (j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2;
                float d1, m1f, d2, m2f;
                k_scale_min(is + 0, sc, &s1, &m1);
                k_scale_min(is + 1, sc, &s2, &m2);
                d1 = d * (float)s1; m1f = min * (float)m1;
                d2 = d * (float)s2; m2f = min * (float)m2;
                for (i = 0; i < 32; i++) dst[base + j + i] = d1 * (float)(q[i] & 0xF) - m1f;
                for (i = 0; i < 32; i++) dst[base + j + 32 + i] = d2 * (float)(q[i] >> 4) - m2f;
                q += 32; is += 2;
            }
        }
        break;
    }
    case GT_Q6_K: {
        int nb = cols / 256, b;
        for (b = 0; b < nb; b++) {
            const uint8_t *blk = src + (size_t)b * 210;
            const uint8_t *ql = blk, *qh = blk + 128;
            const int8_t *sc = (const int8_t *)(blk + 192);
            float d = half_to_f32((uint16_t)(blk[208] | (blk[209] << 8)));
            int base = b * 256, n;
            for (n = 0; n < 256; n += 128) {
                for (i = 0; i < 32; i++) {
                    int is = i / 16;
                    int q1 = (int)((ql[i] & 0xF) | (((qh[i] >> 0) & 3) << 4)) - 32;
                    int q2 = (int)((ql[i + 32] & 0xF) | (((qh[i] >> 2) & 3) << 4)) - 32;
                    int q3 = (int)((ql[i] >> 4) | (((qh[i] >> 4) & 3) << 4)) - 32;
                    int q4 = (int)((ql[i + 32] >> 4) | (((qh[i] >> 6) & 3) << 4)) - 32;
                    dst[base + n + i]      = d * (float)sc[is + 0] * (float)q1;
                    dst[base + n + i + 32] = d * (float)sc[is + 2] * (float)q2;
                    dst[base + n + i + 64] = d * (float)sc[is + 4] * (float)q3;
                    dst[base + n + i + 96] = d * (float)sc[is + 6] * (float)q4;
                }
                ql += 64; qh += 32; sc += 8;
            }
        }
        break;
    }
    case GT_Q5_0: {
        int nb = cols / 32, b;
        for (b = 0; b < nb; b++) {
            const uint8_t *blk = src + (size_t)b * 22;
            float d = half_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
            uint32_t qh = (uint32_t)blk[2] | ((uint32_t)blk[3] << 8) |
                          ((uint32_t)blk[4] << 16) | ((uint32_t)blk[5] << 24);
            const uint8_t *qs = blk + 6;
            int base = b * 32;
            for (j = 0; j < 16; j++) {
                int xh0 = (int)(((qh >> j) << 4) & 0x10);
                int xh1 = (int)((qh >> (j + 12)) & 0x10);
                dst[base + j]      = (float)(((int)(qs[j] & 0x0F) | xh0) - 16) * d;
                dst[base + j + 16] = (float)(((int)(qs[j] >> 4) | xh1) - 16) * d;
            }
        }
        break;
    }
    case GT_Q8_0: {
        int nb = cols / 32, b;
        for (b = 0; b < nb; b++) {
            const uint8_t *blk = src + (size_t)b * 34;
            float d = half_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
            for (j = 0; j < 32; j++) dst[b * 32 + j] = d * (float)((const int8_t *)(blk + 2))[j];
        }
        break;
    }
    default:
        memset(dst, 0, (size_t)cols * 4);
        break;
    }
}

/* ---------------------------------------------------------------- */
/* requantisation to the container dtypes                          */
/* ---------------------------------------------------------------- */
enum { QT_F32 = 0, QT_Q8 = 1, QT_Q4 = 2, QT_F16 = 3, QT_RAW = 4 };

static size_t out_row_bytes(int dtype, int cols)
{
    if (dtype == QT_F32) return (size_t)cols * 4;
    if (dtype == QT_Q8)  return (size_t)(cols / 32) * 36;
    return (size_t)(cols / 32) * 20;
}

static void requant_row(uint8_t *dst, const float *src, int cols, int dtype)
{
    int b, j;
    if (dtype == QT_F32) { memcpy(dst, src, (size_t)cols * 4); return; }
    if (cols % 32) { memset(dst, 0, out_row_bytes(dtype, cols)); return; }
    for (b = 0; b < cols / 32; b++) {
        const float *row = src + (size_t)b * 32;
        float amax = 0.0f, d;
        for (j = 0; j < 32; j++) {
            float v = row[j] < 0 ? -row[j] : row[j];
            if (v > amax) amax = v;
        }
        if (dtype == QT_Q8) {
            uint8_t *o = dst + (size_t)b * 36;
            d = amax / 127.0f;
            if (d == 0.0f) d = 1e-8f;
            memcpy(o, &d, 4);
            for (j = 0; j < 32; j++) {
                float v = row[j] / d;
                int q = (int)(v + (v >= 0 ? 0.5f : -0.5f));
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                ((int8_t *)(o + 4))[j] = (int8_t)q;
            }
        } else {
            uint8_t *o = dst + (size_t)b * 20;
            d = amax / 7.0f;
            if (d == 0.0f) d = 1e-8f;
            memcpy(o, &d, 4);
            for (j = 0; j < 16; j++) {
                float v0 = row[j] / d, v1 = row[j + 16] / d;
                int lo = (int)(v0 + (v0 >= 0 ? 0.5f : -0.5f));
                int hi = (int)(v1 + (v1 >= 0 ? 0.5f : -0.5f));
                if (lo > 7) lo = 7;
                if (lo < -8) lo = -8;
                if (hi > 7) hi = 7;
                if (hi < -8) hi = -8;
                o[4 + j] = (uint8_t)((lo + 8) | ((hi + 8) << 4));
            }
        }
    }
}

/* ---------------------------------------------------------------- */
/* metadata                                                        */
/* ---------------------------------------------------------------- */
typedef struct {
    char arch[32];
    int64_t n_layer, n_embd, n_expert, n_expert_used, moe_ff, hc, hc_rank;
    int64_t vocab, ctx, ple_layer, ple_ngram, ple_heads, ple_head_dim, compress;
    int64_t q_heads, kv_heads, head_dim, rope_dim, idx_heads, idx_head_dim,
            idx_top_k, gdn_qk, gdn_v, gdn_dim, gdn_conv, ssm_state;
    int64_t ff_shexp, align;
    double rope_base, eps;
    uint32_t eos;
    /* PLE hashing: one row range per n-gram head, plus a multiplier per
     * n-gram position. The loader needs both, so carry them verbatim. */
    int64_t ple_off[64], ple_size[64], ple_mult[8];
    int ple_n, ple_nmult;
} meta;

/* ---------------------------------------------------------------- */
/* mapping                                                         */
/* ---------------------------------------------------------------- */
#define DSTBUF 160

static int map_name(const char *nm, char *dst, size_t dstlen, const char **why)
{
    int layer = -1;
    const char *suf = nm;

    if (!strncmp(nm, "blk.", 4)) {
        layer = atoi(nm + 4);
        suf = strchr(nm + 4, '.');
        if (!suf) { *why = "unparsable block name"; return M_REFUSE; }
        suf++;
    } else if (!strcmp(nm, "token_embd.weight")) {
        snprintf(dst, dstlen, "token_embd.weight"); return M_MAP;
    } else if (!strcmp(nm, "output.weight")) {
        snprintf(dst, dstlen, "output.weight"); return M_MAP;
    } else if (!strcmp(nm, "per_layer_token_embd.weight")) {
        snprintf(dst, dstlen, "per_layer_token_embd.weight"); return M_MAP;
    } else if (!strcmp(nm, "output_hc_norm.weight")) {
        snprintf(dst, dstlen, "hc_head_norm.weight"); return M_MAP;
    } else if (!strcmp(nm, "output_hc_up.weight")) {
        snprintf(dst, dstlen, "hc_head_up.weight"); return M_MAP;
    } else if (!strcmp(nm, "output_hc_down.weight")) {
        snprintf(dst, dstlen, "hc_head_down.weight"); return M_MAP;
    } else {
        *why = "unknown top-level tensor";
        return M_REFUSE;
    }

    if (!strcmp(suf, "ffn_gate_inp.weight")) {
        snprintf(dst, dstlen, "blk.%d.moe.router.weight", layer); return M_MAP;
    }
    if (!strcmp(suf, "ffn_gate_inp_shexp.weight")) {
        snprintf(dst, dstlen, "blk.%d.moe.shexp_gate.weight", layer); return M_MAP;
    }
    if (!strcmp(suf, "ffn_gate_exps.weight")) {
        snprintf(dst, dstlen, "blk.%d.moe.exp.gate", layer); return M_MAP;
    }
    if (!strcmp(suf, "ffn_up_exps.weight")) {
        snprintf(dst, dstlen, "blk.%d.moe.exp.up", layer); return M_MAP;
    }
    if (!strcmp(suf, "ffn_down_exps.weight")) {
        snprintf(dst, dstlen, "blk.%d.moe.exp.down", layer); return M_MAP;
    }
    if (!strcmp(suf, "ffn_gate_shexp.weight")) {
        snprintf(dst, dstlen, "blk.%d.moe.shared.gate", layer); return M_MAP;
    }
    if (!strcmp(suf, "ffn_up_shexp.weight")) {
        snprintf(dst, dstlen, "blk.%d.moe.shared.up", layer); return M_MAP;
    }
    if (!strcmp(suf, "ffn_down_shexp.weight")) {
        snprintf(dst, dstlen, "blk.%d.moe.shared.down", layer); return M_MAP;
    }
    if (!strcmp(suf, "hc_attn_norm.weight")) {
        snprintf(dst, dstlen, "blk.%d.hc_attn_norm.weight", layer); return M_MAP;
    }
    if (!strcmp(suf, "hc_attn_up.weight")) {
        snprintf(dst, dstlen, "blk.%d.hc_attn_up.weight", layer); return M_MAP;
    }
    if (!strcmp(suf, "hc_attn_down_inject.weight")) {
        snprintf(dst, dstlen, "blk.%d.hc_attn_down_inject.weight", layer); return M_MAP;
    }
    if (!strcmp(suf, "hc_ffn_norm.weight")) {
        snprintf(dst, dstlen, "blk.%d.hc_ffn_norm.weight", layer); return M_MAP;
    }
    if (!strcmp(suf, "hc_ffn_up.weight")) {
        snprintf(dst, dstlen, "blk.%d.hc_ffn_up.weight", layer); return M_MAP;
    }
    if (!strcmp(suf, "hc_ffn_down_inject.weight")) {
        snprintf(dst, dstlen, "blk.%d.hc_ffn_down_inject.weight", layer); return M_MAP;
    }
    if (!strcmp(suf, "ssm_out.weight")) {
        snprintf(dst, dstlen, "blk.%d.gdn.out.weight", layer); return M_MAP;
    }
    if (!strcmp(suf, "ssm_conv1d.weight")) {
        snprintf(dst, dstlen, "blk.%d.gdn.conv.weight", layer); return M_MAP;
    }
    if (!strcmp(suf, "ssm_a")) {
        snprintf(dst, dstlen, "blk.%d.gdn.a_log", layer); return M_MAP;
    }
    if (!strcmp(suf, "ssm_dt.bias")) {
        snprintf(dst, dstlen, "blk.%d.gdn.dt.bias", layer); return M_MAP;
    }
    if (!strcmp(suf, "ssm_norm.weight")) {
        snprintf(dst, dstlen, "blk.%d.gdn.norm.weight", layer); return M_MAP;
    }
    if (!strcmp(suf, "ssm_beta_alpha.weight")) {
        snprintf(dst, dstlen, "blk.%d.gdn.a.weight + blk.%d.gdn.b.weight", layer, layer);
        return M_SPLIT;
    }
    if (!strcmp(suf, "attn_qkv_gate.weight")) {
        snprintf(dst, dstlen, "blk.%d.gdn.qk.weight + .v + .z", layer);
        return M_SPLIT;
    }
    if (!strcmp(suf, "attn_q.weight")) {
        snprintf(dst, dstlen, "blk.%d.sa.q.weight", layer); return M_MAP;
    }
    if (!strcmp(suf, "attn_k.weight") || !strcmp(suf, "attn_v.weight")) {
        snprintf(dst, dstlen, "blk.%d.sa.kv.weight", layer); return M_CONCAT;
    }
    if (!strcmp(suf, "attn_output.weight")) {
        snprintf(dst, dstlen, "blk.%d.sa.o.weight", layer); return M_MAP;
    }
    if (!strcmp(suf, "attn_q_norm.weight")) {
        snprintf(dst, dstlen, "blk.%d.sa.q_norm.weight", layer); return M_MAP;
    }
    if (!strcmp(suf, "attn_k_norm.weight")) {
        snprintf(dst, dstlen, "blk.%d.sa.k_norm.weight", layer); return M_MAP;
    }
    if (!strcmp(suf, "indexer.q_proj.weight")) {
        snprintf(dst, dstlen, "blk.%d.sa.idx.q.weight", layer); return M_MAP;
    }
    if (!strcmp(suf, "indexer.k_proj.weight")) {
        snprintf(dst, dstlen, "blk.%d.sa.idx.k.weight", layer); return M_MAP;
    }
    if (!strcmp(suf, "indexer.q_norm.weight")) {
        snprintf(dst, dstlen, "blk.%d.sa.idx_q_norm.weight", layer); return M_MAP;
    }
    if (!strcmp(suf, "indexer.k_norm.weight")) {
        snprintf(dst, dstlen, "blk.%d.sa.idx_k_norm.weight", layer); return M_MAP;
    }
    if (!strcmp(suf, "ple_key.weight")) {
        snprintf(dst, dstlen, "blk.%d.ple.key.weight", layer); return M_MAP;
    }
    if (!strcmp(suf, "ple_value.weight")) {
        snprintf(dst, dstlen, "blk.%d.ple.value.weight", layer); return M_MAP;
    }
    if (!strcmp(suf, "ple_norm_key.weight")) {
        snprintf(dst, dstlen, "blk.%d.ple.norm_key.weight", layer); return M_MAP;
    }
    if (!strcmp(suf, "ple_norm_query.weight")) {
        snprintf(dst, dstlen, "blk.%d.ple.norm_query.weight", layer); return M_MAP;
    }
    if (!strcmp(suf, "ple_norm_conv.weight")) {
        snprintf(dst, dstlen, "blk.%d.ple.norm_conv.weight", layer); return M_MAP;
    }
    if (!strcmp(suf, "ple_conv1d.weight")) {
        snprintf(dst, dstlen, "blk.%d.ple.conv1d.weight", layer); return M_MAP;
    }
    *why = "unmapped tensor";
    return M_REFUSE;
}

/* ---------------------------------------------------------------- */
/* parse                                                           */
/* ---------------------------------------------------------------- */
static void read_header(rd *r, meta *mt, int want_tok)
{
    uint32_t ver = r_u32(r);
    uint64_t nt = r_u64(r), nkv = r_u64(r), i;
    char key[128];

    memset(mt, 0, sizeof(*mt));
    if (ver < 2 || ver > 3) { printf("unsupported gguf version %u\n", ver); r->bad = 1; }

    for (i = 0; i < nkv && !r->bad; i++) {
        uint32_t vt;
        r_str_raw(r, key, sizeof(key), NULL);
        vt = r_u32(r);
        if (vt == 8 && !strcmp(key, "general.architecture")) {
            r_str_raw(r, mt->arch, sizeof(mt->arch), NULL);
        } else if ((vt >= 4 && vt <= 6) || vt == 10 || vt == 11 || vt == 12) {
            /* 10/11 are uint64/int64 and 12 is float64. Skipping them meant a
             * checkpoint that stores rope_theta or the layer-norm epsilon as an
             * 8-byte value left them at 0, which silently disables every rotary
             * layer instead of failing. */
            double dval = 0.0;
            int64_t v;
            if (vt == 6) {
                uint8_t b[4];
                float f;
                if (fread(b, 1, 4, r->f) != 4) { r->bad = 1; break; }
                memcpy(&f, b, 4);
                dval = (double)f;
            } else if (vt == 12) {
                uint8_t b[8];
                if (fread(b, 1, 8, r->f) != 8) { r->bad = 1; break; }
                memcpy(&dval, b, 8);
            }
            if (vt == 6 || vt == 12) v = (int64_t)dval;
            else if (vt == 4) v = (int64_t)r_u32(r);
            else if (vt == 5) v = (int64_t)(int32_t)r_u32(r);
            else v = (int64_t)r_u64(r);
            /* the floats live in this branch too: reading them only in a later
             * vt == 6 arm left rope_theta and eps at 0, which silently disables
             * every rotary layer */
            if (vt == 6 || vt == 12) {
                if (!strcmp(key, "qwen4exp.rope.freq_base")) mt->rope_base = dval;
                else if (!strcmp(key, "qwen4exp.attention.layer_norm_rms_epsilon")) mt->eps = dval;
            }
            if (!strcmp(key, "qwen4exp.block_count")) mt->n_layer = v;
            else if (!strcmp(key, "qwen4exp.embedding_length")) mt->n_embd = v;
            else if (!strcmp(key, "qwen4exp.expert_count")) mt->n_expert = v;
            else if (!strcmp(key, "qwen4exp.expert_used_count")) mt->n_expert_used = v;
            else if (!strcmp(key, "qwen4exp.expert_feed_forward_length")) mt->moe_ff = v;
            else if (!strcmp(key, "qwen4exp.expert_shared_feed_forward_length")) mt->ff_shexp = v;
            else if (!strcmp(key, "qwen4exp.hyper_connection.count")) mt->hc = v;
            else if (!strcmp(key, "qwen4exp.hyper_connection.low_rank")) mt->hc_rank = v;
            else if (!strcmp(key, "qwen4exp.context_length")) mt->ctx = v;
            else if (!strcmp(key, "qwen4exp.attention.full_attention_interval")) mt->compress = v;
            else if (!strcmp(key, "qwen4exp.attention.head_count")) mt->q_heads = v;
            else if (!strcmp(key, "qwen4exp.attention.head_count_kv")) mt->kv_heads = v;
            else if (!strcmp(key, "qwen4exp.attention.key_length")) mt->head_dim = v;
            else if (!strcmp(key, "qwen4exp.attention.value_length")) mt->head_dim = v;
            else if (!strcmp(key, "qwen4exp.rope.dimension_count")) mt->rope_dim = v;
            else if (!strcmp(key, "qwen4exp.attention.indexer.head_count")) mt->idx_heads = v;
            else if (!strcmp(key, "qwen4exp.attention.indexer.key_length")) mt->idx_head_dim = v;
            else if (!strcmp(key, "qwen4exp.attention.indexer.top_k")) mt->idx_top_k = v;
            else if (!strcmp(key, "qwen4exp.ssm.group_count")) mt->gdn_qk = v;
            else if (!strcmp(key, "qwen4exp.ssm.inner_size")) mt->gdn_v = v;
            else if (!strcmp(key, "qwen4exp.ssm.state_size")) mt->ssm_state = v;
            else if (!strcmp(key, "qwen4exp.ssm.conv_kernel")) mt->gdn_conv = v;
            else if (!strcmp(key, "qwen4exp.ple.ngram_size")) mt->ple_ngram = v;
            else if (!strcmp(key, "qwen4exp.ple.heads_per_ngram")) mt->ple_heads = v;
            else if (!strcmp(key, "qwen4exp.ple.head_dim") ||
                     !strcmp(key, "qwen4exp.embedding_length_per_layer_input")) mt->ple_head_dim = v;
            else if (!strcmp(key, "general.alignment")) mt->align = v;
            else if (!strcmp(key, "tokenizer.ggml.eos_token_id")) mt->eos = (uint32_t)v;
            else if (!strcmp(key, "qwen4exp.vocab_size")) mt->vocab = v;
        } else if (vt == 9) {
            /* only the PLE arrays matter: head offsets, head vocab sizes and
             * the per-position hashing multipliers */
            int64_t *dst = NULL;
            int cap = 0, k;
            uint32_t et = r_u32(r);
            uint64_t n = r_u64(r), j;
            if (!strcmp(key, "qwen4exp.ple.head_offsets")) { dst = mt->ple_off; cap = 64; }
            else if (!strcmp(key, "qwen4exp.ple.head_vocab_sizes")) { dst = mt->ple_size; cap = 64; }
            else if (!strcmp(key, "qwen4exp.ple.layer_multipliers")) { dst = mt->ple_mult; cap = 8; }
            for (j = 0; j < n; j++) {
                int64_t v = 0;
                if (!dst) { skip_val(r, et); continue; }
                if (et == 10 || et == 11) v = (int64_t)r_u64(r);
                else if (et == 4 || et == 5) v = (int64_t)r_u32(r);
                else skip_val(r, et);
                if (j < (uint64_t)cap) dst[j] = v;
            }
            if (dst) {
                k = (int)(n < (uint64_t)cap ? n : (uint64_t)cap);
                if (dst == mt->ple_mult) mt->ple_nmult = k; else mt->ple_n = k;
            }
        } else if (vt == 10 || vt == 11 || vt == 12) {
            skip_val(r, vt);
        } else if (vt == 8) {
            r_str_raw(r, NULL, 0, NULL);
        } else {
            skip_val(r, vt);
        }
    }
    g_nt = 0;
    for (i = 0; i < nt && !r->bad && g_nt < MAX_T; i++) {
        ginfo *t = &g_t[g_nt++];
        uint32_t d;
        r_str_raw(r, t->name, sizeof(t->name), NULL);
        t->ndim = r_u32(r);
        if (t->ndim > 4) { r->bad = 1; break; }
        for (d = 0; d < t->ndim; d++) t->ne[d] = r_u64(r);
        for (d = t->ndim; d < 4; d++) t->ne[d] = 1;
        t->type = r_u32(r);
        t->off = r_u64(r);
    }
    /* the loop above stops at the table cap without saying so, and every later
     * stage then plans a container that is missing tensors the header declared */
    if (!r->bad && i < nt) {
        printf("gguf declares %" PRIu64 " tensors, the table holds %d\n", nt, MAX_T);
        r->bad = 1;
    }
    (void)want_tok;
}

/* ---------------------------------------------------------------- */
/* tokenizer blobs: gguf arrays of strings -> the container's format  */
/* ---------------------------------------------------------------- */
static int read_tokenizer_arrays(rd *r, long kv_start)
{
    uint32_t ver;
    uint64_t nt, nkv, i;
    char key[128];

    if (fseek(r->f, kv_start, SEEK_SET)) return -1;
    ver = r_u32(r); (void)ver;
    nt = r_u64(r); nkv = r_u64(r); (void)nt;
    for (i = 0; i < nkv && !r->bad; i++) {
        uint32_t vt;
        r_str_raw(r, key, sizeof(key), NULL);
        vt = r_u32(r);
        if (vt == 9 && (!strcmp(key, "tokenizer.ggml.tokens") ||
                        !strcmp(key, "tokenizer.ggml.merges"))) {
            uint32_t at = r_u32(r);
            uint64_t n = r_u64(r), j;
            char ***arr = !strcmp(key, "tokenizer.ggml.tokens") ? &g_tok : &g_mrg;
            uint32_t **lens = !strcmp(key, "tokenizer.ggml.tokens") ? &g_toklen : &g_mrg_len;
            uint32_t *cnt = !strcmp(key, "tokenizer.ggml.tokens") ? &g_ntok : &g_nmrg;
            if (at != 8) { skip_array(r); continue; }
            /* the count is a u64 from the file and the counter is u32: anything
             * past this cap is a corrupt header, not a large vocabulary, and the
             * allocation below would otherwise be the first thing to notice */
            if (n > 0x1000000u) {
                printf("tokenizer array too large (%" PRIu64 " entries)\n", n);
                r->bad = 1;
                break;
            }
            *arr = (char **)calloc((size_t)(n ? n : 1), sizeof(char *));
            *lens = (uint32_t *)calloc((size_t)(n ? n : 1), sizeof(uint32_t));
            if (!*arr || !*lens) { r->bad = 1; break; }
            for (j = 0; j < n && !r->bad; j++) {
                uint64_t len = 0;
                size_t ncopy;
                char tmp[256];
                r_str_raw(r, tmp, sizeof(tmp), &len);
                /* Record the length actually kept, not the declared one: a token
                 * or merge string longer than the scratch buffer is truncated, and
                 * writing the declared length back out made the blob writer read
                 * past the allocation. */
                ncopy = (size_t)len < sizeof(tmp) - 1 ? (size_t)len : sizeof(tmp) - 1;
                (*lens)[j] = (uint32_t)ncopy;
                (*arr)[j] = (char *)malloc(ncopy + 1);
                if (!(*arr)[j]) { r->bad = 1; break; }
                memcpy((*arr)[j], tmp, ncopy);
                (*arr)[j][ncopy] = 0;
            }
            /* count what was stored, not what was declared: a truncated read
             * leaves the tail NULL, and the blob writer walked the declared
             * count straight into those holes */
            *cnt = (uint32_t)j;
        } else if (vt == 9) {
            skip_array(r);
        } else {
            skip_val(r, vt);
        }
    }
    return r->bad ? -1 : 0;
}

static void put_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }

/* a missing entry counts as zero bytes here and is written as a zero length in
 * the blob, so the two passes can never disagree about the blob size */
static uint32_t tok_len(uint32_t i) { return g_tok && g_tok[i] ? g_toklen[i] : 0; }
static uint32_t mrg_len(uint32_t i) { return g_mrg && g_mrg[i] ? g_mrg_len[i] : 0; }

/* a GGUF merge is one "left right" string; the container stores the pair, so
 * split at the first space (a piece that itself contains a space cannot be
 * expressed by the GGUF form either) */
static void mrg_split(uint32_t i, uint32_t *ll, uint32_t *rl)
{
    uint32_t n = mrg_len(i), k = 0;
    while (k < n && g_mrg[i][k] != ' ') k++;
    *ll = k;
    *rl = k < n ? n - k - 1 : 0;
}

static uint64_t blob_vocab_bytes(void)
{
    uint64_t n = 4;
    uint32_t i;
    for (i = 0; i < g_ntok; i++) n += 4 + tok_len(i);
    return n;
}

static uint64_t blob_merges_bytes(void)
{
    uint64_t n = 4;
    uint32_t i;
    for (i = 0; i < g_nmrg; i++) {
        uint32_t ll, rl;
        mrg_split(i, &ll, &rl);
        n += 8 + ll + rl;
    }
    return n;
}

/* ---------------------------------------------------------------- */
/* audit                                                           */
/* ---------------------------------------------------------------- */
static void print_meta(const meta *mt)
{
    printf("arch %s: layers %" PRId64 ", hidden %" PRId64 ", experts %" PRId64
           " (top %" PRId64 "), moe_ff %" PRId64 ", shexp ff %" PRId64 "\n",
           mt->arch[0] ? mt->arch : "?", mt->n_layer, mt->n_embd, mt->n_expert,
           mt->n_expert_used, mt->moe_ff, mt->ff_shexp);
    printf("           hyper-connections %" PRId64 " x rank %" PRId64
           ", rope base %.0f, rms eps %.3g\n", mt->hc, mt->hc_rank, mt->rope_base, mt->eps);
    printf("           q/kv heads %" PRId64 "/%" PRId64 " x %" PRId64
           ", rope dim %" PRId64 ", indexer %" PRId64 " x %" PRId64 " top %" PRId64
           ", kpool %" PRId64 "\n", mt->q_heads, mt->kv_heads, mt->head_dim,
           mt->rope_dim, mt->idx_heads, mt->idx_head_dim, mt->idx_top_k, mt->compress);
}

/* ---------------------------------------------------------------- */
/* plan + write                                                    */
/* ---------------------------------------------------------------- */
static int find_tensor(const char *name)
{
    int i;
    for (i = 0; i < g_nt; i++) if (!strcmp(g_t[i].name, name)) return i;
    return -1;
}

/* --ple-q4 / --down-q4 / --head-q4 / --gdn-q4 / --hc-q8 / --hc-q4 trade
 * accuracy for bytes; all are off by default so the reference conversion
 * stays byte-for-byte what it always was. The last three target tensors
 * read on every token, so they move decode rather than file size:
 * output.weight is 545 MB of q8, the 30 GDN layers add 276 MB of qk/v/z,
 * and the hyper-connection matrices are 1.31 GB of f32 per token (measured
 * with QW4_PHASE=1: 39% of all bytes a token moves). */
static int g_ple_q4;
static int g_down_q4;
static int g_head_q4;
static int g_gdn_q4;
static int g_hc_q8;
static int g_hc_q4;

static int dst_dtype(uint32_t src, int ple_table, const char *name)
{
    int is_down = name && strstr(name, "ffn_down_exps") != NULL;
    int is_head = name && strstr(name, "output.weight") != NULL;
    int is_gdn  = name && strstr(name, ".gdn.") != NULL;
    /* hyper-connection projections only: the *_norm vectors beside them are
     * read back as float* by the engine and must stay f32 */
    int is_hc   = name && (strstr(name, "hc_attn_up") != NULL ||
                           strstr(name, "hc_attn_down_inject") != NULL ||
                           strstr(name, "hc_ffn_up") != NULL ||
                           strstr(name, "hc_ffn_down_inject") != NULL ||
                           strstr(name, "output_hc_up") != NULL ||
                           strstr(name, "output_hc_down") != NULL);
    switch (src) {
    case GT_Q4_K: case GT_Q5_K: case GT_Q4_0: case GT_IQ4_NL:
        return QT_Q4;
    case GT_Q6_K: case GT_Q8_0:
        /* The source is ~6.5 bits; q8 (8.5) grows it, q4 (4.5) shrinks it. The
         * expert sets are 8 of 256 per layer, so this is the tensor group that
         * decides how many bytes a token has to move. */
        if (is_down && g_down_q4) return QT_Q4;
        if (is_head && g_head_q4) return QT_Q4;
        if (is_gdn && g_gdn_q4) return QT_Q4;
        return QT_Q8;
    default:
        /* The PLE table is BF16 and read a few rows per token: f32 would add
         * 28 GB to the file, q8 is 1.125 bytes per value, q4 is 0.625. */
        if (ple_table) return g_ple_q4 ? QT_Q4 : QT_Q8;
        if (is_head && g_head_q4) return QT_Q4;
        if (is_hc && g_hc_q4) return QT_Q4;
        if (is_hc && g_hc_q8) return QT_Q8;
        /* Not f16: the container carries it, but qw4_row_dot has no asm kernel
         * for it and falls back to a scalar per-element loop, which is slower
         * than reading twice as many bytes of q4 or f32. */
        return QT_F32;
    }
}

static otensor *add_out(const char *name, int dtype, int cols)
{
    otensor *o = &g_o[g_no++];
    memset(o, 0, sizeof(*o));
    snprintf(o->name, sizeof(o->name), "%s", name);
    o->dtype = dtype;
    o->cols = cols;
    return o;
}

static otensor *find_out(const char *name)
{
    int i;
    for (i = 0; i < g_no; i++) if (!strcmp(g_o[i].name, name)) return &g_o[i];
    return NULL;
}

static void add_seg(otensor *o, int src, int row0, int nrows)
{
    o->src[o->nseg] = src;
    o->row0[o->nseg] = row0;
    o->nrows[o->nseg] = nrows;
    o->nseg++;
}

/* returns number of output tensors planned */
static int plan(int ple, int verbose)
{
    int i, k, refused = 0, skipped = 0;
    uint64_t bytes = 0, bref = 0;
    g_no = 0;
    /* one source tensor yields at most three outputs (the qk|v|z split), plus
     * the two raw tokenizer blobs; refuse before g_o can be overflowed */
    if ((uint64_t)g_nt * 3 + 2 > MAX_OT) {
        printf("%d source tensors exceed the %d-entry output directory\n", g_nt, MAX_OT);
        return -1;
    }

    for (i = 0; i < g_nt; i++) {
        const ginfo *t = &g_t[i];
        char dst[DSTBUF] = "";
        const char *why = "";
        int st = map_name(t->name, dst, sizeof(dst), &why);
        int cols = (int)t->ne[0];
        int rows = rows_of(t);

        if (st == M_REFUSE) {
            refused++;
            bref += tensor_bytes(t);
            if (verbose) printf("  REFUSE %-40s %s\n", t->name, why);
            continue;
        }
        if (!strcmp(t->name, "per_layer_token_embd.weight") && !ple) { skipped++; continue; }
        if (block_size(t->type) > 1 && cols % block_size(t->type)) {
            printf("  REFUSE %-40s cols %% %d != 0\n", t->name, block_size(t->type));
            refused++;
            continue;
        }
        if (!block_bytes(t->type)) {
            printf("  REFUSE %-40s unsupported dtype %s\n", t->name, type_name(t->type));
            refused++;
            continue;
        }

        if (st == M_SPLIT) {
            int layer = atoi(t->name + 4);
            char nm[80];
            if (!strstr(t->name, "qkv_gate")) {
                /* ssm_beta_alpha is [beta | alpha] along rows, and that is the
                 * reverse of the engine's names: gdn_recur reads gdn.a as the
                 * alpha/dt input and sigmoid(gdn.b) as the beta gate. Feeding
                 * the first half to a swaps the two on every GDN layer, which
                 * is silently plausible output rather than a parse failure. */
                otensor *o;
                if (rows % 2) {
                    printf("  REFUSE %-40s %d rows, not divisible by 2\n", t->name, rows);
                    refused++;
                    continue;
                }
                snprintf(nm, sizeof(nm), "blk.%d.gdn.b.weight", layer);
                o = add_out(nm, dst_dtype(t->type, 0, nm), cols);
                add_seg(o, i, 0, rows / 2);          /* beta half */
                snprintf(nm, sizeof(nm), "blk.%d.gdn.a.weight", layer);
                o = add_out(nm, dst_dtype(t->type, 0, nm), cols);
                add_seg(o, i, rows / 2, rows / 2);   /* alpha half */
            } else {
                /* [q|k|v|z] by rows. The first third is q then k, which is how
                 * gdn_recur indexes gqk (q at 0, k at qk_dim/2); q and k are
                 * both n_qk_heads*head_dim rows, so the third is their sum. */
                int per;
                otensor *o;
                if (rows % 3) {
                    printf("  REFUSE %-40s %d rows, not divisible by 3\n", t->name, rows);
                    refused++;
                    continue;
                }
                per = rows / 3;
                snprintf(nm, sizeof(nm), "blk.%d.gdn.qk.weight", layer);
                o = add_out(nm, dst_dtype(t->type, 0, nm), cols); add_seg(o, i, 0, per);
                snprintf(nm, sizeof(nm), "blk.%d.gdn.v.weight", layer);
                o = add_out(nm, dst_dtype(t->type, 0, nm), cols); add_seg(o, i, per, per);
                snprintf(nm, sizeof(nm), "blk.%d.gdn.z.weight", layer);
                o = add_out(nm, dst_dtype(t->type, 0, nm), cols); add_seg(o, i, 2 * per, per);
            }
        } else if (st == M_CONCAT) {
            otensor *o = find_out(dst);
            /* the engine reads k from rows [0, kvd) and v from [kvd, 2*kvd)
             * of sa.kv, so the order is fixed here instead of being inherited
             * from whichever half the gguf table happens to list first */
            if (!o) {
                o = add_out(dst, dst_dtype(t->type, 0, t->name), cols);
                o->is_kv = 1;
            } else if (o->cols != cols) {
                printf("  REFUSE %-40s %d cols, its k/v partner has %d\n", t->name, cols, o->cols);
                refused++;
                continue;
            }
            if (strstr(t->name, "attn_v")) {
                add_seg(o, i, 0, rows);
            } else {
                if (o->nseg >= 2) {
                    printf("  REFUSE %-40s duplicate k half\n", t->name);
                    refused++;
                    continue;
                }
                for (k = o->nseg; k > 0; k--) {
                    o->src[k] = o->src[k - 1];
                    o->row0[k] = o->row0[k - 1];
                    o->nrows[k] = o->nrows[k - 1];
                }
                o->src[0] = i; o->row0[0] = 0; o->nrows[0] = rows;
                o->nseg++;
            }
        } else {
            otensor *o = add_out(dst, dst_dtype(t->type, !strcmp(t->name, "per_layer_token_embd.weight"), t->name), cols);
            add_seg(o, i, 0, rows);
        }
    }
    /* a sa.kv with one half is worse than a refusal: the engine would read v
     * out of rows nothing ever wrote */
    for (i = 0; i < g_no; i++) {
        if (g_o[i].is_kv && g_o[i].nseg != 2) {
            printf("  REFUSE %-40s is missing its k or v half\n", g_o[i].name);
            return -1;
        }
    }
    printf("planned %d output tensors (%d refused, %d skipped)\n", g_no, refused, skipped);
    (void)bytes; (void)bref;
    return g_no;
}

static uint64_t g_data_start;

/* append one formatted piece to the metadata text and report truncation.
 * A clipped metadata line is a silently wrong config -- `ple_head_ranges` cut
 * in half makes the loader gather from the wrong rows -- so the caller refuses
 * instead of writing the file. Returns 0, or -1 when the text no longer fits. */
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

/* pad the output stream up to `want`.
 * QTELL, not ftell: a long is 32 bits on Windows, so on a 36 GB container
 * ftell returns -1 past the 2 GB mark, the cast to unsigned turns that into
 * 2^64-1, and the loop that aligns every subsequent tensor stops padding. */
static int pad_to(FILE *f, uint64_t want)
{
    uint8_t zero[64] = {0};
    long long pos = (long long)QTELL(f);

    if (pos < 0) return -1;
    while ((uint64_t)pos < want) {
        size_t n = (size_t)(want - (uint64_t)pos);
        if (n > sizeof(zero)) n = sizeof(zero);
        if (fwrite(zero, 1, n, f) != n) return -1;
        pos += (long long)n;
    }
    return 0;
}

static int convert_file(const char *in, const char *out, int ple, uint64_t data_start)
{
    FILE *fi = fopen(in, "rb"), *fo;
    float *fbuf;
    uint8_t *obuf;
    int i, j;
    uint64_t off = 0;
    char metabuf[8192];
    size_t used;
    int meta_fail;
    uint64_t meta_len, hdr_off, data_off;
    uint64_t vocab_bytes = 0, merge_bytes = 0, voff = 0, moff = 0;
    uint64_t file_size = 0;
    meta mt;

    if (!fi) { printf("cannot open %s\n", in); return 1; }

    /* re-read the header for the metadata numbers */
    memset(&mt, 0, sizeof(mt));
    {
        rd r;
        memset(&r, 0, sizeof(r));
        r.f = fi;
        if (QSEEK(fi, 4, SEEK_SET) != 0) { printf("cannot seek %s\n", in); fclose(fi); return 1; }
        read_header(&r, &mt, 0);
        if (r.bad) { printf("parse failed (truncated header?)\n"); fclose(fi); return 1; }
    }

    if (!mt.vocab) {
        /* the tensor is token_embd.weight; looking up "token_embd" always
         * missed and left vocab = 0 in the metadata */
        int te = find_tensor("token_embd.weight");
        if (te >= 0 && g_t[te].ndim >= 2) mt.vocab = (int64_t)g_t[te].ne[1];
    }
    if (mt.ple_heads && !mt.ple_head_dim) mt.ple_head_dim = 128;
    if (ple) { printf("--ple: converting the PLE table\n"); }

    /* metadata text */
    used = 0;
    meta_fail = meta_app(metabuf, sizeof(metabuf), &used,
             "arch = qwen4exp\n"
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
             "eos = %" PRIu32 "\n"
             "bos = 1\n",
             mt.n_layer, mt.n_embd, mt.vocab,
             mt.gdn_qk, mt.ssm_state ? mt.gdn_v / mt.ssm_state : 32,
             mt.ssm_state, mt.gdn_conv, mt.q_heads, mt.kv_heads, mt.head_dim,
             mt.rope_dim, mt.rope_base, mt.idx_heads, mt.idx_head_dim,
             /* one token block per compress ratio: the QSA indexer pools keys 4:1
              * and selects whole blocks, so both numbers are the ratio */
             mt.compress > 0 ? mt.compress : 4, mt.compress > 0 ? mt.compress : 4,
             mt.idx_top_k, mt.n_expert, mt.n_expert_used,
             mt.moe_ff, mt.hc, mt.hc_rank, mt.eps, mt.ctx, mt.eos);

    if (!meta_fail && mt.ple_heads && ple) {
        meta_fail = meta_app(metabuf, sizeof(metabuf), &used,
                 "ple_layer = 1\nple_ngram = %" PRId64 "\nple_heads = %" PRId64
                 "\nple_head_dim = %" PRId64 "\n", mt.ple_ngram, mt.ple_heads * (mt.ple_ngram - 1),
                 mt.ple_head_dim);
        /* the ranges and multipliers are what make the gather reproducible; the
         * loader cannot derive them without the same prime search the reference
         * does, so they travel with the file */
        if (!meta_fail && mt.ple_n > 0) {
            meta_fail = meta_app(metabuf, sizeof(metabuf), &used, "ple_head_ranges = ");
            for (i = 0; i < mt.ple_n && !meta_fail; i++)
                meta_fail = meta_app(metabuf, sizeof(metabuf), &used, "%s%" PRId64 ":%" PRId64,
                         i ? "," : "", mt.ple_off[i], mt.ple_size[i]);
            if (!meta_fail) meta_fail = meta_app(metabuf, sizeof(metabuf), &used, "\n");
        }
        if (!meta_fail && mt.ple_nmult > 0) {
            meta_fail = meta_app(metabuf, sizeof(metabuf), &used, "ple_layer_multipliers = ");
            for (i = 0; i < mt.ple_nmult && !meta_fail; i++)
                meta_fail = meta_app(metabuf, sizeof(metabuf), &used, "%s%" PRId64,
                         i ? "," : "", mt.ple_mult[i]);
            if (!meta_fail) meta_fail = meta_app(metabuf, sizeof(metabuf), &used, "\n");
        }
    }
    if (meta_fail) {
        printf("metadata text exceeds %zu bytes\n", sizeof(metabuf));
        fclose(fi);
        return 1;
    }
    meta_len = used;
    hdr_off = 48 + meta_len;
    {
        uint64_t dir_end = hdr_off + (uint64_t)g_no * 128 + 2 * 128;
        data_off = (dir_end + 63) & ~(uint64_t)63;
    }

    /* offsets */
    for (i = 0; i < g_no; i++) {
        uint64_t rows = 0;
        for (j = 0; j < g_o[i].nseg; j++) rows += (uint64_t)g_o[i].nrows[j];
        g_o[i].nbytes = rows * (uint64_t)out_row_bytes(g_o[i].dtype, g_o[i].cols);
        g_o[i].outoff = data_off + off;
        off += (g_o[i].nbytes + 63) & ~(uint64_t)63;
    }
    vocab_bytes = blob_vocab_bytes();
    merge_bytes = blob_merges_bytes();
    voff = data_off + off;
    off += (vocab_bytes + 63) & ~(uint64_t)63;
    moff = data_off + off;
    off += (merge_bytes + 63) & ~(uint64_t)63;

    fo = fopen(out, "wb");
    if (!fo) { printf("cannot write %s\n", out); fclose(fi); return 1; }

    /* header */
    {
        uint8_t h[48];
        uint32_t ver = 1, nt2 = (uint32_t)(g_no + 2), hb = 128;
        file_size = data_off + off;
        memcpy(h, "QW4C", 4);
        memcpy(h + 4, &ver, 4);
        memcpy(h + 8, &nt2, 4);
        memcpy(h + 12, &hb, 4);
        memcpy(h + 16, &meta_len, 8);
        memcpy(h + 24, (uint64_t[]){48}, 8);
        memcpy(h + 32, &hdr_off, 8);
        memcpy(h + 40, &data_off, 8);
        fwrite(h, 1, 48, fo);
    }
    fwrite(metabuf, 1, meta_len, fo);

    /* tensor directory: 128 bytes each */
    for (i = 0; i < g_no + 2; i++) {
        uint8_t th[128];
        memset(th, 0, sizeof(th));
        if (i < g_no) {
            uint64_t rows = 0;
            for (j = 0; j < g_o[i].nseg; j++) rows += (uint64_t)g_o[i].nrows[j];
            {   /* copy into the fixed 72-byte directory field with a bound */
                size_t nl = strlen(g_o[i].name);
                if (nl > 71) nl = 71;
                memcpy(th, g_o[i].name, nl);
                th[nl] = 0;
            }
            memcpy(th + 72, &g_o[i].dtype, 4);
            {
                uint32_t nd = 2;
                uint64_t sh[4] = { (uint64_t)g_o[i].cols, rows, 1, 1 };
                memcpy(th + 76, &nd, 4);
                memcpy(th + 80, sh, 32);
            }
            memcpy(th + 112, &g_o[i].outoff, 8);
            memcpy(th + 120, &g_o[i].nbytes, 8);
        } else if (i == g_no) {
            uint32_t nd = 1, dt = QT_RAW;
            uint64_t sh[4] = { vocab_bytes, 1, 1, 1 };
            snprintf((char *)th, 72, "__vocab");
            memcpy(th + 72, &dt, 4);
            memcpy(th + 76, &nd, 4);
            memcpy(th + 80, sh, 32);
            memcpy(th + 112, &voff, 8);
            memcpy(th + 120, &vocab_bytes, 8);
        } else {
            uint32_t nd = 1, dt = QT_RAW;
            uint64_t sh[4] = { merge_bytes, 1, 1, 1 };
            snprintf((char *)th, 72, "__merges");
            memcpy(th + 72, &dt, 4);
            memcpy(th + 76, &nd, 4);
            memcpy(th + 80, sh, 32);
            memcpy(th + 112, &moff, 8);
            memcpy(th + 120, &merge_bytes, 8);
        }
        fwrite(th, 1, 128, fo);
    }
    if (pad_to(fo, data_off)) { printf("write failed\n"); fclose(fi); fclose(fo); return 1; }

    /* data: per tensor, per segment, per row */
    {
        int max_cols = 0;
        for (i = 0; i < g_no; i++) if (g_o[i].cols > max_cols) max_cols = g_o[i].cols;
        fbuf = (float *)malloc((size_t)max_cols * 4);
        obuf = (uint8_t *)malloc((size_t)max_cols * 4 + 64);
        if (!fbuf || !obuf) { printf("out of memory\n"); fclose(fi); fclose(fo); return 1; }
    }
    for (i = 0; i < g_no; i++) {
        otensor *o = &g_o[i];
        printf("  %-40s %7.2f MB\n", o->name, (double)o->nbytes / 1e6);
        for (j = 0; j < o->nseg; j++) {
            const ginfo *t = &g_t[o->src[j]];
            int bs = block_size(t->type), bb = block_bytes(t->type);
            size_t src_row = (size_t)(o->cols / bs) * (size_t)bb;
            size_t out_row = out_row_bytes(o->dtype, o->cols);
            uint8_t *sbuf = (uint8_t *)malloc(src_row * 64);
            int r, done = 0;
            if (!sbuf) { printf("out of memory\n"); fclose(fi); fclose(fo); return 1; }
            /* segment start is a row offset inside the source tensor; the
             * tensor offsets are relative to the start of the data section */
            uint64_t seg_off = t->off + (uint64_t)o->row0[j] * (uint64_t)src_row;
            while (done < o->nrows[j]) {
                int chunk = o->nrows[j] - done;
                if (chunk > 64) chunk = 64;
                if (QSEEK(fi, (long long)(data_start + seg_off + (uint64_t)done * (uint64_t)src_row), SEEK_SET)) {
                    printf("seek failed in %s\n", t->name); fclose(fi); fclose(fo); return 1;
                }
                if (fread(sbuf, src_row, (size_t)chunk, fi) != (size_t)chunk) {
                    printf("short read in %s\n", t->name); fclose(fi); fclose(fo); return 1;
                }
                for (r = 0; r < chunk; r++) {
                    dequant_row(fbuf, sbuf + (size_t)r * src_row, o->cols, t->type);
                    requant_row(obuf, fbuf, o->cols, o->dtype);
                    fwrite(obuf, 1, out_row, fo);
                }
                done += chunk;
            }
            free(sbuf);
        }
        if (pad_to(fo, o->outoff + o->nbytes)) {
            printf("write failed in %s\n", o->name);
            fclose(fi); fclose(fo);
            return 1;
        }
    }

    /* tokenizer blobs */
    {
        uint32_t i2;
        put_u32(fo, g_ntok);
        for (i2 = 0; i2 < g_ntok; i2++) {
            uint32_t l = tok_len(i2);
            put_u32(fo, l);
            if (l) fwrite(g_tok[i2], 1, l, fo);
        }
        if (pad_to(fo, moff)) { printf("write failed\n"); fclose(fi); fclose(fo); return 1; }
        put_u32(fo, g_nmrg);
        for (i2 = 0; i2 < g_nmrg; i2++) {
            uint32_t ll, rl;
            mrg_split(i2, &ll, &rl);
            put_u32(fo, ll);
            if (ll) fwrite(g_mrg[i2], 1, ll, fo);
            put_u32(fo, rl);
            if (rl) fwrite(g_mrg[i2] + ll + 1, 1, rl, fo);
        }
    }

    fclose(fi);
    if (fclose(fo) != 0) { printf("cannot finish %s\n", out); return 1; }
    printf("wrote %s (%.2f GB)\n", out, (double)file_size / 1e9);
    return 0;
}

int main(int argc, char **argv)
{
    rd r;
    meta mt;
    int list = 0, check = 0, i, refused = 0, mapped = 0, special = 0, ple = 0;
    uint64_t bytes = 0, b_ref = 0;
    const char *path, *outpath = NULL;
    long kv_start;

    if (argc < 2) {
        printf("usage: qw4-gguf2qw4 --list|--check <file.gguf>\n"
               "       qw4-gguf2qw4 <in.gguf> <out.qw4> [--ple] [--ple-q4] [--down-q4]\n"
               "                                    [--head-q4] [--gdn-q4] [--hc-q8|--hc-q4]\n"
               "\n"
               "  --ple       carry the PLE table (without it the model runs, minus the branch)\n"
               "  --ple-q4    PLE table at q4 (0.625 B/value) instead of q8 (1.125)\n"
               "  --down-q4   expert down projections at q4 instead of q8 (~25%% fewer expert bytes)\n"
               "  --head-q4   output projection at q4 (545 MB -> 273 MB, read every token)\n"
               "  --gdn-q4    GDN qk/v/z at q4: the Q6_K-sourced 44%% of the 648 MB\n"
               "              this group reads every token goes to 220 MB from 396\n"
               "  --hc-q8     hyper-connection matrices at q8 (1.31 GB -> 0.37 GB read per token)\n"
               "  --hc-q4     hyper-connection matrices at q4 (1.31 GB -> 0.20 GB read per token)\n");
        return 2;
    }
    for (i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--ple")) ple = 1;
        else if (!strcmp(argv[i], "--ple-q4")) g_ple_q4 = 1;
        else if (!strcmp(argv[i], "--down-q4")) g_down_q4 = 1;
        else if (!strcmp(argv[i], "--head-q4")) g_head_q4 = 1;
        else if (!strcmp(argv[i], "--gdn-q4")) g_gdn_q4 = 1;
        else if (!strcmp(argv[i], "--hc-q8")) g_hc_q8 = 1;
        else if (!strcmp(argv[i], "--hc-q4")) g_hc_q4 = 1;
    }

    if (!strcmp(argv[1], "--list")) list = 1;
    else if (!strcmp(argv[1], "--check")) check = 1;
    if (list || check) {
        if (argc < 3) { printf("missing file argument\n"); return 2; }
        path = argv[2];
    } else {
        path = argv[1];
        if (argc < 3) { printf("missing output path\n"); return 2; }
        outpath = argv[2];
    }

    memset(&r, 0, sizeof(r));
    r.f = fopen(path, "rb");
    if (!r.f) { printf("cannot open %s\n", path); return 1; }
    {
        char magic[4];
        if (fread(magic, 1, 4, r.f) != 4 || memcmp(magic, "GGUF", 4) != 0) {
            printf("%s: not a gguf file\n", path);
            fclose(r.f);
            return 1;
        }
    }
    kv_start = 4;

    read_header(&r, &mt, 0);
    if (r.bad) { printf("parse failed (truncated header?)\n"); fclose(r.f); return 1; }

    /* data section start: after the tensor table, aligned to general.alignment
     * (32 when the file does not declare one). Getting this wrong shifts every
     * tensor by a few bytes and every dequant reads garbage. */
    {
        uint64_t align = mt.align == 64 ? 64 : 32;
        uint64_t pos = ((uint64_t)QTELL(r.f) + align - 1) & ~(align - 1);
        if (outpath) {
            /* A container whose vocabulary array is half-read is 36 GB of weights
             * nothing can tokenize, so a truncated token/merge array stops the
             * conversion instead of producing one that only looks finished. */
            if (read_tokenizer_arrays(&r, kv_start) != 0) {
                printf("tokenizer arrays unreadable: refusing to convert\n");
                fclose(r.f);
                return 1;
            }
            print_meta(&mt);
            if (!g_ntok) printf("warning: no tokenizer.ggml.tokens in the source\n");
            if (plan(ple, 0) <= 0) {
                printf("nothing planned: refusing to convert\n");
                fclose(r.f);
                return 1;
            }
            {
                int rc;
                g_data_start = pos;
                rc = convert_file(path, outpath, ple, g_data_start);
                fclose(r.f);
                return rc;
            }
        }
    }

    print_meta(&mt);
    printf("\n%-44s %-22s %-6s %s\n", "gguf tensor", "dims", "type", "destination / refusal");
    for (i = 0; i < g_nt; i++) {
        char dst[DSTBUF] = "";
        char dims[64];
        const char *why = "";
        int st = map_name(g_t[i].name, dst, sizeof(dst), &why);
        uint64_t nb = tensor_bytes(&g_t[i]);

        if (g_t[i].ndim == 3)
            snprintf(dims, sizeof(dims), "%" PRIu64 "x%" PRIu64 "x%" PRIu64,
                     g_t[i].ne[0], g_t[i].ne[1], g_t[i].ne[2]);
        else if (g_t[i].ndim == 2)
            snprintf(dims, sizeof(dims), "%" PRIu64 "x%" PRIu64, g_t[i].ne[0], g_t[i].ne[1]);
        else
            snprintf(dims, sizeof(dims), "%" PRIu64, g_t[i].ne[0]);

        bytes += nb;
        if (st == M_REFUSE) { refused++; b_ref += nb; } else mapped++;
        if (st == M_SPLIT || st == M_CONCAT) special++;
        if (list)
            printf("%-44s %-22s %-6s %s\n", g_t[i].name, dims, type_name(g_t[i].type),
                   st == M_REFUSE ? why : dst);
    }
    printf("\ntensors %d: %d map 1:1, %d need splitting or concatenation, %d refused\n",
           g_nt, mapped - special, special, refused);
    printf("tensor bytes %.3f GB; refused %.3f GB (%.1f%%)\n",
           (double)bytes / 1e9, (double)b_ref / 1e9,
           bytes ? 100.0 * (double)b_ref / (double)bytes : 0.0);
    fclose(r.f);
    if (check && refused) return 1;
    return 0;
}
