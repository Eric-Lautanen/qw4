/* Portable scalar kernels. Also the correctness oracle for the assembly. */
#define QW4_MATH_IMPL 1
#include "qw4.h"
#include <string.h>

float qw4_dot_f32_scalar(const float *a, const float *b, int n)
{
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    for (; i < n; i++) s0 += a[i] * b[i];
    return (s0 + s1) + (s2 + s3);
}

float qw4_dot_q8_scalar(const float *a, const void *blk, int n)
{
    const uint8_t *p = (const uint8_t *)blk;
    float sum = 0.0f;
    int nb = n / QT_Q8_BLOCK, b, j;
    for (b = 0; b < nb; b++) {
        float d;
        const int8_t *q = (const int8_t *)(p + b * QT_Q8_BYTES + 4);
        memcpy(&d, p + b * QT_Q8_BYTES, 4);
        for (j = 0; j < QT_Q8_BLOCK; j++)
            sum += a[b * QT_Q8_BLOCK + j] * d * (float)q[j];
    }
    return sum;
}

float qw4_dot_q4_scalar(const float *a, const void *blk, int n)
{
    const uint8_t *p = (const uint8_t *)blk;
    float sum = 0.0f;
    int nb = n / QT_Q4_BLOCK, b, j;
    for (b = 0; b < nb; b++) {
        const uint8_t *q = p + b * QT_Q4_BYTES;
        float d;
        memcpy(&d, q, 4);
        for (j = 0; j < 16; j++) {
            int lo = (int)(q[4 + j] & 0x0F) - 8;
            int hi = (int)(q[4 + j] >> 4) - 8;
            sum += a[b * QT_Q4_BLOCK + j] * d * (float)lo;
            sum += a[b * QT_Q4_BLOCK + j + 16] * d * (float)hi;
        }
    }
    return sum;
}

/* fp16 -> fp32, the same bit widening container.c uses for QT_F16 values.
 * Scales in f16 blocks are always finite normals produced by the converter,
 * but subnormal/zero decode is kept identical to the QT_F16 path. */
static float half_to_f32(uint16_t h)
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

float qw4_dot_q8h_scalar(const float *a, const void *blk, int n)
{
    const uint8_t *p = (const uint8_t *)blk;
    float sum = 0.0f;
    int nb = n / QT_Q8_BLOCK, b, j;
    for (b = 0; b < nb; b++) {
        uint16_t sh;
        const int8_t *q = (const int8_t *)(p + b * QT_Q8H_BYTES + 2);
        float d;
        memcpy(&sh, p + b * QT_Q8H_BYTES, 2);
        d = half_to_f32(sh);
        for (j = 0; j < QT_Q8_BLOCK; j++)
            sum += a[b * QT_Q8_BLOCK + j] * d * (float)q[j];
    }
    return sum;
}

float qw4_dot_q4h_scalar(const float *a, const void *blk, int n)
{
    const uint8_t *p = (const uint8_t *)blk;
    float sum = 0.0f;
    int nb = n / QT_Q4_BLOCK, b, j;
    for (b = 0; b < nb; b++) {
        const uint8_t *q = p + b * QT_Q4H_BYTES;
        uint16_t sh;
        float d;
        memcpy(&sh, q, 2);
        d = half_to_f32(sh);
        for (j = 0; j < 16; j++) {
            int lo = (int)(q[2 + j] & 0x0F) - 8;
            int hi = (int)(q[2 + j] >> 4) - 8;
            sum += a[b * QT_Q4_BLOCK + j] * d * (float)lo;
            sum += a[b * QT_Q4_BLOCK + j + 16] * d * (float)hi;
        }
    }
    return sum;
}

void qw4_rmsnorm_scalar(float *out, const float *in, const float *w, int n, float eps)
{
    float s = 0.0f, scale;
    int i;
    for (i = 0; i < n; i++) s += in[i] * in[i];
    s = s / (float)n + eps;
    scale = 1.0f / qw4_sqrtf(s);
    for (i = 0; i < n; i++) out[i] = in[i] * scale * w[i];
}

void qw4_vec_add_scalar(float *dst, const float *src, int n)
{
    int i;
    for (i = 0; i < n; i++) dst[i] += src[i];
}

void qw4_vec_scale_scalar(float *x, float s, int n)
{
    int i;
    for (i = 0; i < n; i++) x[i] *= s;
}

/* The two elementwise functions the per-token path used to inline as a loop
 * around qw4_expf. Written as kernels for the same reason the dots are: they
 * run over 655k (sigmoid) and 328k (silu) elements a token, and a vector exp
 * is the difference between a serial dependency chain and eight independent
 * ones. These are the oracle the assembly tiers are checked against. */
void qw4_vec_sigmoid_scalar(float *x, int n)
{
    int i;
    for (i = 0; i < n; i++) x[i] = 1.0f / (1.0f + qw4_expf(-x[i]));
}

void qw4_vec_silu_scalar(float *x, int n)
{
    int i;
    for (i = 0; i < n; i++) x[i] = x[i] / (1.0f + qw4_expf(-x[i]));
}

void qw4_vec_axpy_scalar(float *dst, float s, const float *src, int n)
{
    int i;
    for (i = 0; i < n; i++) dst[i] += s * src[i];
}
