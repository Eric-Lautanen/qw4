/* GGUF Q4_K / Q6_K dequantisation, scalar reference.
 *
 * The block layouts and arithmetic follow ggml-quants.c exactly; a converter
 * that "approximately" dequantises produces weights that load and run and are
 * quietly wrong, which is the one failure this project cannot afford. Kept in
 * C so it is trivially checkable; the SIMD path (when it lands) must match
 * these bit-for-bit enough that a selftest reports zero visible difference.
 */
#define QW4_GGUF_DEQUANT_IMPL 1
#include "gguf_dequant.h"

static float gguf_half_to_f32(uint16_t h)
{
    int e = (int)((h >> 10) & 0x1Fu), s = (int)(h >> 15);
    uint32_t m = (uint32_t)(h & 0x3FFu), u;
    if (e == 31) {
        u = ((uint32_t)s << 31) | 0x7F800000u | (m << 13);
    } else if (e == 0) {
        if (!m) u = (uint32_t)s << 31;
        else {
            while (!(m & 0x400u)) { m <<= 1; e--; }
            m &= 0x3FFu;
            u = ((uint32_t)s << 31) | (uint32_t)(e + 127) << 23 | (m << 13);
        }
    } else {
        u = ((uint32_t)s << 31) | (uint32_t)(e + 112) << 23 | (m << 13);
    }
    { union { uint32_t u; float f; } v; v.u = u; return v.f; }
}

static uint16_t gguf_ld16(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

/* ggml get_scale_min_k4: 8 six-bit scale/min pairs in 12 bytes. */
static void gguf_get_smm(int j, const uint8_t *q, uint8_t *d, uint8_t *m)
{
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

void qw4_gguf_dequant_q4_k_scalar(float *dst, const uint8_t *src, int nblocks)
{
    int b;
    for (b = 0; b < nblocks; b++) {
        const uint8_t *blk = src + (size_t)b * QW4_GGUF_Q4_K_BYTES;
        const uint8_t *q = blk + 16; /* d, dmin, scales[12], qs[128] */
        const float d = gguf_half_to_f32(gguf_ld16(blk));
        const float mn = gguf_half_to_f32(gguf_ld16(blk + 2));
        int is = 0, j;
        for (j = 0; j < QW4_GGUF_K_BLOCK; j += 64) {
            uint8_t sc, m;
            float d1, m1, d2, m2;
            int l;
            gguf_get_smm(is + 0, blk + 4, &sc, &m);
            d1 = d * (float)sc; m1 = mn * (float)m;
            gguf_get_smm(is + 1, blk + 4, &sc, &m);
            d2 = d * (float)sc; m2 = mn * (float)m;
            for (l = 0; l < 32; l++) *dst++ = d1 * (float)(q[l] & 0x0Fu) - m1;
            for (l = 0; l < 32; l++) *dst++ = d2 * (float)(q[l] >> 4) - m2;
            q += 32; is += 2;
        }
    }
}

void qw4_gguf_dequant_q6_k_scalar(float *dst, const uint8_t *src, int nblocks)
{
    int b;
    for (b = 0; b < nblocks; b++) {
        const uint8_t *blk = src + (size_t)b * QW4_GGUF_Q6_K_BYTES;
        const uint8_t *ql = blk, *qh = blk + 128;
        const int8_t *sc = (const int8_t *)(blk + 192);
        const float d = gguf_half_to_f32(gguf_ld16(blk + 208));
        int n;
        for (n = 0; n < QW4_GGUF_K_BLOCK; n += 128) {
            int l;
            for (l = 0; l < 32; l++) {
                int is = l / 16;
                int q1 = (int)((ql[l + 0] & 0x0Fu) | ((uint32_t)((qh[l] >> 0) & 3u) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0x0Fu) | ((uint32_t)((qh[l] >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((ql[l + 0] >> 4) | ((uint32_t)((qh[l] >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >> 4) | ((uint32_t)((qh[l] >> 6) & 3u) << 4)) - 32;
                dst[l +   0] = d * (float)sc[is + 0] * (float)q1;
                dst[l +  32] = d * (float)sc[is + 2] * (float)q2;
                dst[l +  64] = d * (float)sc[is + 4] * (float)q3;
                dst[l +  96] = d * (float)sc[is + 6] * (float)q4;
            }
            dst += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}

/* Public entry points. The SIMD file, when linked, replaces these. */
void qw4_gguf_dequant_q4_k(float *dst, const uint8_t *src, int nblocks)
{
    qw4_gguf_dequant_q4_k_scalar(dst, src, nblocks);
}

void qw4_gguf_dequant_q6_k(float *dst, const uint8_t *src, int nblocks)
{
    qw4_gguf_dequant_q6_k_scalar(dst, src, nblocks);
}
