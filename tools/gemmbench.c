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

/* variant B2: dequantise each row once, dot all tokens */
static void run_deq_once(float *out, size_t ostride, const qw4_mat *m,
                         const float *x, size_t xstride, int n,
                         float *rowbuf)
{
    int r, i, j;
    for (r = 0; r < m->rows; r++) {
        qw4_dequant_row(rowbuf, m, r);
        for (i = 0; i < n; i++) {
            const float *xv = x + (size_t)i * xstride;
            float acc = 0.0f;
            for (j = 0; j < m->cols; j++) acc += rowbuf[j] * xv[j];
            out[(size_t)i * ostride + (size_t)r] = acc;
        }
    }
}

/* variant B: tiled 8 rows x 8 tokens over the dequantised block */
static void run_tiled(float *out, size_t ostride, const qw4_mat *m,
                      const float *x, size_t xstride, int n, float *blk)
{
    int r0, i, rr, j;
    const int RB = 8, TB = 8;
    for (r0 = 0; r0 + RB <= m->rows; r0 += RB) {
        int tb;
        for (rr = 0; rr < RB; rr++)
            qw4_dequant_row(blk + (size_t)rr * (size_t)m->cols, m, r0 + rr);
        for (tb = 0; tb < n; tb += TB) {
            int t2 = tb + TB < n ? tb + TB : n;
            for (rr = 0; rr < RB; rr++) {
                const float *wv = blk + (size_t)rr * (size_t)m->cols;
                for (i = tb; i < t2; i++) {
                    const float *xv = x + (size_t)i * xstride;
                    float acc = 0.0f;
                    for (j = 0; j < m->cols; j++) acc += wv[j] * xv[j];
                    out[(size_t)i * ostride + (size_t)(r0 + rr)] = acc;
                }
            }
        }
    }
}

static double bench_one(const char *name, const qw4_mat *m, int nthreads, int reps)
{
    int n = NTOK, r;
    float *x = (float *)malloc((size_t)n * (size_t)m->cols * sizeof(float));
    float *oa = (float *)malloc((size_t)n * (size_t)m->rows * sizeof(float));
    float *ob = (float *)malloc((size_t)n * (size_t)m->rows * sizeof(float));
    float *oc = (float *)malloc((size_t)n * (size_t)m->rows * sizeof(float));
    float *rowbuf = (float *)malloc((size_t)m->cols * sizeof(float));
    float *blk = (float *)malloc((size_t)8 * (size_t)m->cols * sizeof(float));
    uint32_t seed = 12345;
    double ta = 0, tb = 0, tc = 0, md = 0, scale = 0;
    int i;
    if (!x || !oa || !ob || !oc || !rowbuf || !blk) return -1;
    fill_lcg(x, n * m->cols, &seed);
    /* rows must be a multiple of 8 for the tiled variant; all proj
     * shapes in this model are (checked by the caller printout) */
    for (r = 0; r < reps; r++) {
        double t0, t1;
        t0 = qw4_time_ms();
        qw4_matvec_multi(oa, (size_t)m->rows, m, x, (size_t)m->cols, n, 0, m->rows);
        t1 = qw4_time_ms(); ta += t1 - t0;
        t0 = qw4_time_ms();
        run_deq_once(ob, (size_t)m->rows, m, x, (size_t)m->cols, n, rowbuf);
        t1 = qw4_time_ms(); tb += t1 - t0;
        t0 = qw4_time_ms();
        run_tiled(oc, (size_t)m->rows, m, x, (size_t)m->cols, n, blk);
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
    free(x); free(oa); free(ob); free(oc); free(rowbuf); free(blk);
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
