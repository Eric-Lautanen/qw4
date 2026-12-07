/* GEMM-ceiling probe (worktree bench, not for shipping): compares
 * qw4_matvec_multi (asm dots per token-row pair) against a C tiled
 * prototype that dequantises each weight row once into an f32 buffer
 * and dots it against a block of tokens, on real per-layer projection
 * shapes from a container. Times are interleaved reps; the tiled
 * variant is baseline-ISA C (SSE2, no FMA), so it prices the loop-order
 * win only - an asm version would add vector width on top.
 *
 *   qw4-gemmbench <container.qw4> [threads] [reps]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "qw4.h"

#define NTOK 64

static void fill_lcg(float *x, int n, uint32_t *s)
{
    int i;
    for (i = 0; i < n; i++) {
        *s = *s * 1664525u + 1013904223u;
        x[i] = ((float)(*s >> 8) / 16777216.0f - 0.5f) * 0.1f;
    }
}

/* variants B2/B run on the same thread pool as matvec_multi so the
 * comparison isolates loop order + dequant sharing, not threading.
 * dot8: 8 partial sums break the float reduction dependency chain the
 * compiler cannot reassociate at -O2 without fast-math. */
static inline float dot8(const float *__restrict__ wv,
                         const float *__restrict__ xv, int cols)
{
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    int j;
    for (j = 0; j < cols; j += 8) {
        a0 += wv[j] * xv[j];
        a1 += wv[j + 1] * xv[j + 1];
        a2 += wv[j + 2] * xv[j + 2];
        a3 += wv[j + 3] * xv[j + 3];
        a4 += wv[j + 4] * xv[j + 4];
        a5 += wv[j + 5] * xv[j + 5];
        a6 += wv[j + 6] * xv[j + 6];
        a7 += wv[j + 7] * xv[j + 7];
    }
    return ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
}
typedef struct {
    const qw4_mat *m;
    const float *x;
    size_t xs;
    float *out;
    size_t os;
    int n;
} btask;

static void deq1_worker(void *ctx, int t)
{
    btask *b = (btask *)ctx;
    int nt = qw4_pool_threads(), r, i, j;
    float *rowbuf = (float *)malloc((size_t)b->m->cols * sizeof(float));
    if (!rowbuf) return;
    for (r = t; r < b->m->rows; r += nt) {
        qw4_dequant_row(rowbuf, b->m, r);
        for (i = 0; i < b->n; i++) {
            const float *xv = b->x + (size_t)i * b->xs;
            b->out[(size_t)i * b->os + (size_t)r] = dot8(rowbuf, xv, b->m->cols);
        }
        (void)j;
    }
    free(rowbuf);
}

static void run_deq_once(float *out, size_t ostride, const qw4_mat *m,
                         const float *x, size_t xstride, int n)
{
    btask b;
    b.m = m; b.x = x; b.xs = xstride; b.out = out; b.os = ostride; b.n = n;
    qw4_parallel_for(qw4_pool_threads(), deq1_worker, &b);
}

static void tiled_worker(void *ctx, int t)
{
    btask *b = (btask *)ctx;
    int nt = qw4_pool_threads(), nb = b->m->rows / 8, blk, i, rr, j;
    float *blkbuf = (float *)malloc((size_t)8 * (size_t)b->m->cols * sizeof(float));
    if (!blkbuf) return;
    for (blk = t; blk < nb; blk += nt) {
        int r0 = blk * 8, tb;
        for (rr = 0; rr < 8; rr++)
            qw4_dequant_row(blkbuf + (size_t)rr * (size_t)b->m->cols, b->m, r0 + rr);
        for (tb = 0; tb < b->n; tb += 8) {
            int t2 = tb + 8 < b->n ? tb + 8 : b->n;
            for (rr = 0; rr < 8; rr++) {
                const float *wv = blkbuf + (size_t)rr * (size_t)b->m->cols;
                for (i = tb; i < t2; i++) {
                    const float *xv = b->x + (size_t)i * b->xs;
                    b->out[(size_t)i * b->os + (size_t)(r0 + rr)] =
                        dot8(wv, xv, b->m->cols);
                }
                (void)j;
            }
        }
    }
    free(blkbuf);
}

static void run_tiled(float *out, size_t ostride, const qw4_mat *m,
                      const float *x, size_t xstride, int n)
{
    btask b;
    b.m = m; b.x = x; b.xs = xstride; b.out = out; b.os = ostride; b.n = n;
    qw4_parallel_for(qw4_pool_threads(), tiled_worker, &b);
}

static double bench_one(const char *name, const qw4_mat *m, int nthreads, int reps)
{
    int n = NTOK, r;
    float *x = (float *)malloc((size_t)n * (size_t)m->cols * sizeof(float));
    float *oa = (float *)malloc((size_t)n * (size_t)m->rows * sizeof(float));
    float *ob = (float *)malloc((size_t)n * (size_t)m->rows * sizeof(float));
    float *oc = (float *)malloc((size_t)n * (size_t)m->rows * sizeof(float));
    uint32_t seed = 12345;
    double ta = 0, tb = 0, tc = 0, md = 0, scale = 0;
    int i;
    if (!x || !oa || !ob || !oc) return -1;
    fill_lcg(x, n * m->cols, &seed);
    /* rows must be a multiple of 8 for the tiled variant; all proj
     * shapes in this model are (checked by the caller printout) */
    for (r = 0; r < reps; r++) {
        double t0, t1;
        t0 = qw4_time_ms();
        qw4_matvec_multi(oa, (size_t)m->rows, m, x, (size_t)m->cols, n, 0, m->rows);
        t1 = qw4_time_ms(); ta += t1 - t0;
        t0 = qw4_time_ms();
        run_deq_once(ob, (size_t)m->rows, m, x, (size_t)m->cols, n);
        t1 = qw4_time_ms(); tb += t1 - t0;
        t0 = qw4_time_ms();
        run_tiled(oc, (size_t)m->rows, m, x, (size_t)m->cols, n);
        t1 = qw4_time_ms(); tc += t1 - t0;
    }
    for (i = 0; i < n * m->rows; i++) {
        double d1 = fabs((double)oa[i] - (double)ob[i]);
        double d2 = fabs((double)oa[i] - (double)oc[i]);
        if (d1 > md) md = d1;
        if (d2 > md) md = d2;
        if (fabs((double)oa[i]) > scale) scale = fabs((double)oa[i]);
    }
    printf("%-28s rows=%5d cols=%5d dt=%d  multi %.3f ms  deq1 %.3f ms (x%.2f)  tiled %.3f ms (x%.2f)  maxdiff %.2e (scales %.1f)\n",
           name, m->rows, m->cols, m->dtype,
           ta / reps, tb / reps, ta / tb, tc / reps, ta / tc, md, scale);
    free(x); free(oa); free(ob); free(oc);
    return ta / tc;
}

int main(int argc, char **argv)
{
    qw4_model m;
    char err[256];
    const char *path;
    int nthreads = 12, reps = 5, l;
    const qw4_layer *L = NULL, *SA = NULL;
    if (argc < 2) {
        fprintf(stderr, "usage: qw4-gemmbench <container.qw4> [threads] [reps]\n");
        return 2;
    }
    path = argv[1];
    if (argc > 2) nthreads = atoi(argv[2]);
    if (argc > 3) reps = atoi(argv[3]);
    qw4_kernels_init();
    memset(&m, 0, sizeof(m));
    if (qw4_model_load(path, &m, err, sizeof(err)) != 0) {
        fprintf(stderr, "qw4-gemmbench: %s\n", err);
        return 1;
    }
    qw4_pool_init(nthreads);
    for (l = 0; l < m.cfg.n_layer; l++) {
        if (m.layers[l].is_linear && !L) L = &m.layers[l];
        if (!m.layers[l].is_linear && !SA) SA = &m.layers[l];
    }
    printf("qw4-gemmbench | %s | %d threads | %d reps interleaved | isa %s\n",
           path, nthreads, reps, g_kern.isa);
    if (L) {
        bench_one("gdn.qk", &L->qk, nthreads, reps);
        bench_one("gdn.v", &L->v, nthreads, reps);
        bench_one("gdn.z", &L->z, nthreads, reps);
        bench_one("gdn.out", &L->out, nthreads, reps);
        bench_one("shared.gate", &L->sh_gate, nthreads, reps);
    }
    if (SA) {
        bench_one("sa.wq", &SA->wq, nthreads, reps);
        bench_one("sa.wkv", &SA->wkv, nthreads, reps);
        bench_one("sa.wo", &SA->wo, nthreads, reps);
    }
    bench_one("lm_head (prefill last tok only)", &m.lm_head, nthreads, reps);
    qw4_pool_shutdown();
    qw4_model_free(&m);
    return 0;
}
