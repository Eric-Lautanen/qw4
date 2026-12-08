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
        d = qw4_half_to_f32(sh);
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
        d = qw4_half_to_f32(sh);
        for (j = 0; j < 16; j++) {
            int lo = (int)(q[2 + j] & 0x0F) - 8;
            int hi = (int)(q[2 + j] >> 4) - 8;
            sum += a[b * QT_Q4_BLOCK + j] * d * (float)lo;
            sum += a[b * QT_Q4_BLOCK + j + 16] * d * (float)hi;
        }
    }
    return sum;
}

/* fp16 row dot (KV cache storage under QW4_KVF16): sum a[j] * half(b[j]).
 * The scalar oracle for the asm tiers; handles any n. */
float qw4_dot_f16_scalar(const float *a, const uint16_t *b, int n)
{
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * qw4_half_to_f32(b[i]);
        s1 += a[i + 1] * qw4_half_to_f32(b[i + 1]);
        s2 += a[i + 2] * qw4_half_to_f32(b[i + 2]);
        s3 += a[i + 3] * qw4_half_to_f32(b[i + 3]);
    }
    for (; i < n; i++) s0 += a[i] * qw4_half_to_f32(b[i]);
    return (s0 + s1) + (s2 + s3);
}

/* out[j] += w * half(v[j]) - the V-gather accumulation for f16 KV. */
void qw4_vaxpy_f16_scalar(float *out, float w, const uint16_t *v, int n)
{
    int j;
    for (j = 0; j < n; j++) out[j] += w * qw4_half_to_f32(v[j]);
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
