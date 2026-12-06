/* Hyper-connections: the qwen4exp residual stream.
 *
 * Why this is a module and not inline in the forward pass: the released model
 * keeps `hc` parallel copies of the hidden state (4 x 2048) instead of one, and
 * carries no layer norms at all. The two mixers per block are the entire
 * normalisation and routing of the residual, so getting them wrong is not a
 * small numeric error, it is a different model. Isolated here because it is the
 * one part of the forward pass that can be tested against a hand-computed
 * reference with no attention or expert state involved.
 *
 * The math, from llama.cpp src/models/qwen4exp.cpp (build_hc_mix/hc_combine):
 *   xn   = rmsnorm per stream, scaled by the [n_embd, hc] gamma
 *   lo   = silu( (down @ xn) / hc )            the 1/hc is applied before silu
 *   gate = up @ lo
 *   mixed = mean over streams of xn * sigmoid(gate)
 *   inject[s] = 2 * sigmoid( (inject_row @ xn) / hc )
 *   res[s] += inject[s] * block_out
 *
 * The down and inject rows share one matrix in the container (rows 0..rank-1,
 * then rows rank..rank+hc-1), which is how the file stores them, so the split
 * costs an index rather than a copy.
 *
 * No new assembly: every heavy operation here is a matvec or an rmsnorm that
 * already routes through g_kern. What is left is per-stream glue.
 */
#define QW4_MATH_IMPL 1
#include "qw4.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>

static float hc_sigmoid(float x) { return 1.0f / (1.0f + qw4_expf(-x)); }

static float hc_silu(float x) { return x / (1.0f + qw4_expf(-x)); }

/* scratch layout, in floats: xn[hc_dim] | lo[rank + hc] | gate[hc_dim] */
size_t qw4_hc_scratch_floats(int n_embd, int n_stream, int rank)
{
    return (size_t)2 * (size_t)(n_embd * n_stream) + (size_t)rank + (size_t)n_stream;
}

void qw4_hc_mix(float *mixed, float *inject, const float *res, const qw4_hc *h,
                int n_embd, int n_stream, float eps, float *scratch)
{
    const int hc_dim = n_embd * n_stream;
    const int rank = h->up.cols;
    const float inv = 1.0f / (float)n_stream;
    float *xn = scratch;
    float *lo = xn + hc_dim;
    float *gate = lo + rank + n_stream;
    int s, i;

    /* grouped norm: one reduction per stream, gamma read per (stream, channel) */
    for (s = 0; s < n_stream; s++)
        g_kern.rmsnorm(xn + (size_t)s * n_embd, res + (size_t)s * n_embd,
                       h->norm + (size_t)s * n_embd, n_embd, eps);

    qw4_matvec(lo, &h->down_inject, xn);      /* rank + n_stream rows */

    if (rank > 0) {
        g_kern.vec_scale(lo, inv, rank);
        g_kern.vec_silu(lo, rank);
    }
    if (inject)
        for (s = 0; s < n_stream; s++)
            inject[s] = 2.0f * hc_sigmoid(lo[rank + s] * inv);

    qw4_matvec(gate, &h->up, lo);             /* hc_dim rows */

    /* sigmoid the whole gate block as one kernel call rather than 8192 calls
     * inside the accumulation loop: same values, one pass over the cache-hot
     * block instead of a serial exp chain per stream. */
    g_kern.vec_sigmoid(gate, hc_dim);
    memset(mixed, 0, (size_t)n_embd * sizeof(float));
    for (s = 0; s < n_stream; s++) {
        const float *g = gate + (size_t)s * n_embd;
        const float *x = xn + (size_t)s * n_embd;
        for (i = 0; i < n_embd; i++) mixed[i] += x[i] * g[i];
    }
    for (i = 0; i < n_embd; i++) mixed[i] *= inv;
}

void qw4_hc_combine(float *res, const float *delta, const float *inject,
                    int n_embd, int n_stream)
{
    int s, i;
    for (s = 0; s < n_stream; s++) {
        const float w = inject ? inject[s] : 1.0f;
        float *r = res + (size_t)s * n_embd;
        for (i = 0; i < n_embd; i++) r[i] += w * delta[i];
    }
}

/* ------------------------------------------------------------------ */
/* Reference implementation and selftest.                              */
/*                                                                     */
/* The fast path above is a handful of kernel calls, so a mistake in */
/* it - a scale in the wrong place, a branch-major mistake, a missing */
/* sigmoid - would not fail loudly, it would quietly produce a model  */
/* that does not match the reference. The reference below repeats the  */
/* formulas with plain loops and no kernels at all, so the two can    */
/* only agree if the formulas are right. It reads f32 matrices only, */
/* which is all the test needs.                                       */
/* ------------------------------------------------------------------ */

static void hc_ref_matvec(float *dst, const qw4_mat *m, const float *x)
{
    int r;
    for (r = 0; r < m->rows; r++) {
        const float *row = (const float *)m->p + (size_t)r * m->cols;
        float acc = 0.0f;
        int k;
        for (k = 0; k < m->cols; k++) acc += row[k] * x[k];
        dst[r] = acc;
    }
}

void qw4_hc_mix_ref(float *mixed, float *inject, const float *res, const qw4_hc *h,
                    int n_embd, int n_stream, float eps, float *scratch)
{
    const int hc_dim = n_embd * n_stream;
    const int rank = h->up.cols;
    const float inv = 1.0f / (float)n_stream;
    float *xn = scratch;
    float *lo = xn + hc_dim;
    float *gate = lo + rank + n_stream;
    int s, i;

    for (s = 0; s < n_stream; s++) {
        float ss = 0.0f, scale;
        for (i = 0; i < n_embd; i++) ss += res[(size_t)s * n_embd + i] * res[(size_t)s * n_embd + i];
        scale = 1.0f / qw4_sqrtf(ss / (float)n_embd + eps);
        for (i = 0; i < n_embd; i++)
            xn[(size_t)s * n_embd + i] = res[(size_t)s * n_embd + i] * scale * h->norm[(size_t)s * n_embd + i];
    }

    hc_ref_matvec(lo, &h->down_inject, xn);
    for (i = 0; i < rank; i++) lo[i] = hc_silu(lo[i] * inv);
    if (inject)
        for (s = 0; s < n_stream; s++)
            inject[s] = 2.0f * hc_sigmoid(lo[rank + s] * inv);

    hc_ref_matvec(gate, &h->up, lo);

    memset(mixed, 0, (size_t)n_embd * sizeof(float));
    for (s = 0; s < n_stream; s++) {
        const float *g = gate + (size_t)s * n_embd;
        const float *x = xn + (size_t)s * n_embd;
        for (i = 0; i < n_embd; i++) mixed[i] += x[i] * hc_sigmoid(g[i]);
    }
    for (i = 0; i < n_embd; i++) mixed[i] *= inv;
}

void qw4_hc_combine_ref(float *res, const float *delta, const float *inject,
                        int n_embd, int n_stream)
{
    int s, i;
    for (s = 0; s < n_stream; s++) {
        const float w = inject ? inject[s] : 1.0f;
        for (i = 0; i < n_embd; i++) res[(size_t)s * n_embd + i] += w * delta[i];
    }
}

static uint64_t hc_rs = 0x243F6A8885A308D3ULL;

static float hc_rnd(void)
{
    hc_rs = hc_rs * 6364136223846793005ULL + 1442695040888963407ULL;
    return (float)((hc_rs >> 33) & 0xFFFFFF) / 8388608.0f - 1.0f;
}

int qw4_hc_selftest(void)
{
    /* small but not trivial: two streams, eight wide, rank four */
    const int n_stream = 2, n_embd = 8, rank = 4;
    const int hc_dim = n_embd * n_stream;
    const float eps = 1e-6f;
    qw4_hc h;
    float *norm, *res, *delta, *mixed, *mixed_ref, *inj, *inj_ref;
    float *scratch, *scratch_ref, *up, *down;
    int i, s, fails = 0;

    norm = (float *)malloc((size_t)hc_dim * sizeof(float));
    res = (float *)malloc((size_t)hc_dim * sizeof(float));
    delta = (float *)malloc((size_t)n_embd * sizeof(float));
    mixed = (float *)malloc((size_t)n_embd * sizeof(float));
    mixed_ref = (float *)malloc((size_t)n_embd * sizeof(float));
    inj = (float *)malloc((size_t)n_stream * sizeof(float));
    inj_ref = (float *)malloc((size_t)n_stream * sizeof(float));
    scratch = (float *)malloc(qw4_hc_scratch_floats(n_embd, n_stream, rank) * sizeof(float));
    scratch_ref = (float *)malloc(qw4_hc_scratch_floats(n_embd, n_stream, rank) * sizeof(float));
    up = (float *)malloc((size_t)hc_dim * rank * sizeof(float));
    down = (float *)malloc((size_t)(rank + n_stream) * hc_dim * sizeof(float));
    if (!norm || !res || !delta || !mixed || !mixed_ref || !inj || !inj_ref ||
        !scratch || !scratch_ref || !up || !down) {
        printf("  FAIL hyper selftest: out of memory\n");
        free(norm); free(res); free(delta); free(mixed); free(mixed_ref);
        free(inj); free(inj_ref); free(scratch); free(scratch_ref); free(up); free(down);
        return 1;
    }
    for (i = 0; i < hc_dim; i++) { norm[i] = 0.5f + 0.5f * hc_rnd(); res[i] = hc_rnd(); }
    for (i = 0; i < n_embd; i++) delta[i] = hc_rnd();
    for (i = 0; i < hc_dim * rank; i++) up[i] = hc_rnd();
    for (i = 0; i < (rank + n_stream) * hc_dim; i++) down[i] = hc_rnd();

    h.norm = norm;
    h.up.p = (const uint8_t *)up; h.up.dtype = QT_F32; h.up.rows = hc_dim; h.up.cols = rank; h.up.off = 0;
    h.down_inject.p = (const uint8_t *)down; h.down_inject.dtype = QT_F32;
    h.down_inject.rows = rank + n_stream; h.down_inject.cols = hc_dim; h.down_inject.off = 0;

    qw4_hc_mix(mixed, inj, res, &h, n_embd, n_stream, eps, scratch);
    qw4_hc_mix_ref(mixed_ref, inj_ref, res, &h, n_embd, n_stream, eps, scratch_ref);

    for (i = 0; i < n_embd; i++) {
        float d = mixed[i] - mixed_ref[i];
        if (d < 0) d = -d;
        if (d > 1e-5f) {
            printf("  FAIL hyper mix at %d: %.7g vs %.7g\n", i, mixed[i], mixed_ref[i]);
            fails++;
            break;
        }
    }
    for (s = 0; s < n_stream; s++) {
        float d = inj[s] - inj_ref[s];
        if (d < 0) d = -d;
        if (d > 1e-5f) {
            printf("  FAIL hyper inject at %d: %.7g vs %.7g\n", s, inj[s], inj_ref[s]);
            fails++;
            break;
        }
    }

    {
        float *a = (float *)malloc((size_t)hc_dim * sizeof(float));
        float *b = (float *)malloc((size_t)hc_dim * sizeof(float));
        if (a && b) {
            memcpy(a, res, (size_t)hc_dim * sizeof(float));
            memcpy(b, res, (size_t)hc_dim * sizeof(float));
            qw4_hc_combine(a, delta, inj, n_embd, n_stream);
            qw4_hc_combine_ref(b, delta, inj_ref, n_embd, n_stream);
            for (i = 0; i < hc_dim; i++) {
                float d = a[i] - b[i];
                if (d < 0) d = -d;
                if (d > 1e-5f) {
                    printf("  FAIL hyper combine at %d: %.7g vs %.7g\n", i, a[i], b[i]);
                    fails++;
                    break;
                }
            }
        } else {
            fails++;
        }
        free(a);
        free(b);
    }

    free(norm); free(res); free(delta); free(mixed); free(mixed_ref);
    free(inj); free(inj_ref); free(scratch); free(scratch_ref); free(up); free(down);
    if (fails == 0) printf("  hyper      ok (mix and combine match the reference)\n");
    return fails;
}

