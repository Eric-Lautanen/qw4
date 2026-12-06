/* Residency and thread-scaling probe for the MoE expert walk. It answers what
 * the phase clock leaves open: moe spends ~61 ms/token on expert traffic while
 * bench measures 34-37 GB/s on the same q4 kernel over a contiguous matrix, so
 * is the loss the fill, the residency, or the thread count?
 *
 * It preads one layer's three expert tensors into RAM, then checks by
 * measurement that the engine's flat row index e*ff addresses the same bytes it
 * just read - that is the check that killed the "expert slab is a column
 * stripe" claim, so it runs before every timing and aborts on a mismatch. Then
 * it walks the experts a token would route to through the engine's own kernels:
 *
 *   A  single thread, resident, qw4_row_dot per row        (the engine's op)
 *   B  n threads, resident, qw4_matvec_ex per expert       (the engine's path)
 *   C  as B, but each slab is pread into the buffer first   (the cache fill)
 *   D  the fill alone: one expert's three slabs, and the layer
 *
 * B/A is the thread-scaling number and C-B is the price of a cache miss. If B
 * is near the bench rate the lever is residency and I/O; if it is far below it
 * the lever is compute. On layer 0 of the slim --hc-q8 container (Zen 4, 12
 * threads, quiet box under tools/benchlock.sh) B is 31.9 GB/s at 8 experts and
 * 28.1 GB/s at 32, past L3, against a 6.7 GB/s fill - see docs/perf-gaps.md,
 * "Measured: moe's gap is residency and the fill, not compute".
 *
 *   qw4-expertwalk <container.qw4> [--layer N] [--experts N] [--threads N]
 *                  [--reps N] [--dry-run] [--force]
 *
 * --dry-run resolves the geometry and stops before allocating or timing, which
 * is the cheap way to check a container before a machine window.
 * --force bypasses the free-RAM guard (twice the resident copy plus 1 GB), for
 * the tiny fixture only; do not use it on the real container on a busy box.
 * Reads the container, writes nothing, edits nothing, starts nothing.
 *
 * Byte accounting: one expert is THREE slabs (gate, up, down), so a walk of N
 * experts moves N*(g+u+d) bytes, not N*3*(g+u+d). An earlier version of this
 * file got that wrong and printed every rate 3x high.
 */
#include "qw4.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#endif

typedef struct {
    const char *what;   /* "gate", "up", "down" */
    qw4_mat     mat;    /* the whole per-layer tensor, as the engine sees it */
    int         erows;  /* rows belonging to one expert */
    size_t      rb;     /* bytes in a row */
    size_t      bytes;  /* n_expert * erows * rb */
    uint8_t    *buf;
} tensor_t;

/* moe_cache.c has this as a static helper and does not export it. Repeated
 * here rather than editing src/ for a probe; the formulas are from qw4.h. */
static size_t row_bytes_of(const qw4_mat *m)
{
    switch (m->dtype) {
    case QT_F32: return (size_t)m->cols * 4u;
    case QT_F16: return (size_t)m->cols * 2u;
    case QT_Q8:  return (size_t)(m->cols / QT_Q8_BLOCK) * QT_Q8_BYTES;
    case QT_Q4:  return (size_t)(m->cols / QT_Q4_BLOCK) * QT_Q4_BYTES;
    default:     return 0;
    }
}

static double avail_ram_gb(void)
{
#ifdef _WIN32
    MEMORYSTATUSEX ms;
    memset(&ms, 0, sizeof ms);
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) return (double)ms.ullAvailPhys / 1073741824.0;
#endif
    return -1.0;
}

/* GB/s from MiB moved and milliseconds taken. Kept as one function so the
 * divisor cannot drift out of sync with the byte count again. */
static double gbs(double mib, double ms)
{
    return ms > 0.0 ? mib / 1024.0 / (ms / 1000.0) : 0.0;
}

static int cmp_d(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median(double *v, int n)
{
    qsort(v, (size_t)n, sizeof v[0], cmp_d);
    return n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/* A view of one expert's slab inside the resident buffer: the view
 * qw4_ecache_get hands back, and the row range the engine uses without a cache
 * after col = e * ff. */
static qw4_mat slab_view(const tensor_t *t, int e)
{
    qw4_mat v = t->mat;
    v.p = t->buf + (size_t)e * t->erows * t->rb;
    v.rows = t->erows;
    v.off = t->mat.off + (uint64_t)e * (uint64_t)t->erows * (uint64_t)t->rb;
    return v;
}

/* A: one thread, the row dot the moe path calls, in row order. */
static float walk_single(const tensor_t *t, int e, const float *x)
{
    qw4_mat v = slab_view(t, e);
    float acc = 0.0f;
    int r;
    for (r = 0; r < v.rows; r++) acc += qw4_row_dot(x, &v, r);
    return acc;
}

/* B: the engine's parallel path over that slab - what moe_expert calls when
 * the cache holds the expert. */
static void walk_multi(const tensor_t *t, int e, const float *x, float *out)
{
    qw4_mat v = slab_view(t, e);
    qw4_matvec_ex(out, &v, x, 0, v.rows);
}

/* Both pread helpers return 1 on success and 0 on failure (sys.c), not 0/-1. */
static int fill_slab(intptr_t fd, const tensor_t *t, int e)
{
    qw4_mat v = slab_view(t, e);
    size_t n = (size_t)t->erows * t->rb;
    return qw4_pread_parallel(fd, v.off, (void *)(t->buf + (size_t)e * n), n) == 1;
}

static int fill_tensor(intptr_t fd, const tensor_t *t)
{
    return qw4_pread_at(fd, t->mat.off, t->buf, t->bytes) == 1;
}

int main(int argc, char **argv)
{
    const char *path = NULL;
    int layer = 0, nexperts = 8, threads = 12, reps = 7, dry = 0, force = 0, i, r, k;
    qw4_model m;
    char err[256] = {0};
    tensor_t t[3];
    int nt = 3;
    intptr_t fd;
    double have;
    int nex;
    float *x, *out, *gout;
    double ta[16], tb[16], tc[16], td1[16], tdall[16];
    uint64_t sink = 0;
    int fill_fail = 0;

    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--dry-run")) dry = 1;
        else if (!strcmp(argv[i], "--force")) force = 1;
        else if (!strcmp(argv[i], "--container") && i + 1 < argc) path = argv[++i];
        else if (!strcmp(argv[i], "--layer") && i + 1 < argc) layer = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--experts") && i + 1 < argc) nexperts = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (argv[i][0] != '-') path = argv[i];
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    if (!path) {
        fprintf(stderr, "usage: qw4-expertwalk <container.qw4> [--layer N] [--experts N]"
                        " [--threads N] [--reps N] [--dry-run] [--force]\n");
        return 2;
    }
    if (reps < 1) reps = 1;
    if (reps > 16) reps = 16;

    /* Without this g_kern is all null pointers and the first dot segfaults. */
    qw4_kernels_init();

    memset(&m, 0, sizeof m);
    if (qw4_model_load(path, &m, err, sizeof err) != 0) {
        fprintf(stderr, "cannot load %s: %s\n", path, err);
        return 1;
    }
    if (layer < 0 || layer >= m.cfg.n_layer) {
        fprintf(stderr, "no layer %d (model has %d)\n", layer, m.cfg.n_layer);
        return 1;
    }
    nex = m.cfg.n_expert;
    if (nexperts > nex) nexperts = nex;
    if (nexperts < 1) nexperts = 1;

    t[0].what = "gate"; t[0].mat = m.layers[layer].e_gate;
    t[1].what = "up";   t[1].mat = m.layers[layer].e_up;
    t[2].what = "down"; t[2].mat = m.layers[layer].e_down;
    for (k = 0; k < nt; k++) {
        const qw4_mat *mm = &t[k].mat;
        t[k].rb = row_bytes_of(mm);
        t[k].erows = mm->rows / nex;
        t[k].bytes = (size_t)nex * (size_t)t[k].erows * t[k].rb;
        t[k].buf = NULL;
        if (t[k].rb == 0 || t[k].erows <= 0 || t[k].bytes == 0) {
            fprintf(stderr, "%s: unusable tensor (dtype %u, %d x %d)\n",
                    t[k].what, mm->dtype, mm->rows, mm->cols);
            return 1;
        }
    }
    have = avail_ram_gb();

    printf("qw4-expertwalk: %s layer %d\n", path, layer);
    printf("  kernel %s | threads %d | experts walked %d | free RAM %.2f GB\n",
           g_kern.isa, threads, nexperts, have);
    for (k = 0; k < nt; k++)
        printf("  %-4s dt=%u %d x %d -> %d rows/expert, %zu B/row, slab %.1f KiB,"
               " layer %.1f MiB\n",
               t[k].what, t[k].mat.dtype, t[k].mat.rows, t[k].mat.cols,
               t[k].erows, t[k].rb,
               (double)t[k].erows * (double)t[k].rb / 1024.0,
               (double)t[k].bytes / 1048576.0);

    if (dry) {
        printf("--dry-run: geometry resolved, nothing allocated, nothing timed.\n");
        qw4_model_free(&m);
        return 0;
    }

    {
        double buf_mib = 0.0;
        for (k = 0; k < nt; k++) buf_mib += (double)t[k].bytes / 1048576.0;
        double need = 1.0 + 2.0 * buf_mib / 1024.0;   /* GB */
        printf("  resident copy %.0f MiB, need %.2f GB free\n", buf_mib, need);
        if (have >= 0.0 && have < need) {
            if (!force) {
                fprintf(stderr, "refusing: %.2f GB free, want %.2f (--force overrides)\n",
                        have, need);
                qw4_model_free(&m);
                return 3;
            }
            fprintf(stderr, "!! --force: RAM guard bypassed at %.2f GB free (want %.2f)\n",
                    have, need);
        }
    }

    for (k = 0; k < nt; k++) {
        t[k].buf = (uint8_t *)malloc(t[k].bytes);
        if (!t[k].buf) {
            fprintf(stderr, "%s: malloc %zu failed\n", t[k].what, t[k].bytes);
            return 1;
        }
    }
    x = (float *)malloc(sizeof(float) * 4096);
    out = (float *)malloc(sizeof(float) * 4096);
    gout = (float *)malloc(sizeof(float) * 4096);
    if (!x || !out || !gout) { fprintf(stderr, "malloc activations failed\n"); return 1; }
    for (i = 0; i < 4096; i++) {
        x[i] = (float)((i % 17) - 8) / 17.0f;
        gout[i] = x[i] * 0.5f;   /* the down matvec's input: non-zero, stable */
    }

    if (qw4_pool_init(threads) <= 0) {
        fprintf(stderr, "cannot start a %d-thread pool\n", threads);
        return 1;
    }
    printf("  pool reports %d threads\n", qw4_pool_threads());

    fd = qw4_fd_open(path);
    if (fd == (intptr_t)-1) { fprintf(stderr, "cannot open %s\n", path); return 1; }
    for (k = 0; k < nt; k++) {
        if (!fill_tensor(fd, &t[k])) {
            fprintf(stderr, "%s: pread %zu bytes at %llu failed\n", t[k].what, t[k].bytes,
                    (unsigned long long)t[k].mat.off);
            return 1;
        }
    }

    /* Confirm the layout this harness assumes: the engine's flat row index
     * e*erows must address the same bytes our slab copy holds. If experts were
     * stripes, this diverges and every number below is void. */
    {
        int bad = 0;
        for (k = 0; k < nt; k++) {
            int probe_e = nexperts - 1;
            qw4_mat v = slab_view(&t[k], probe_e);
            float a = qw4_row_dot(x, &t[k].mat, probe_e * t[k].erows);
            float b = qw4_row_dot(x, &v, 0);
            float d = a - b;
            if (d < 0) d = -d;
            if (d > 1e-3f) bad++;
        }
        printf("  layout check: %s\n", bad ? "MISMATCH - numbers below are void"
                                          : "row range e*ff matches the slab copy");
        if (bad) return 1;
    }

    for (r = 0; r < reps; r++) {
        double t0;
        float acc = 0.0f;

        t0 = qw4_time_ms();
        for (i = 0; i < nexperts; i++) {
            int ex = (r * nexperts + i) % nex;
            acc += walk_single(&t[0], ex, x);
            acc += walk_single(&t[1], ex, x);
            acc += walk_single(&t[2], ex, gout);
        }
        ta[r] = qw4_time_ms() - t0;
        sink += (uint64_t)acc;

        t0 = qw4_time_ms();
        for (i = 0; i < nexperts; i++) {
            int ex = (r * nexperts + i) % nex;
            walk_multi(&t[0], ex, x, out);
            walk_multi(&t[1], ex, x, out);
            walk_multi(&t[2], ex, gout, out);
            sink += (uint64_t)out[0];
        }
        tb[r] = qw4_time_ms() - t0;

        t0 = qw4_time_ms();
        for (i = 0; i < nexperts; i++) {
            int ex = (r * nexperts + i) % nex;
            for (k = 0; k < nt; k++) if (!fill_slab(fd, &t[k], ex)) fill_fail++;
            walk_multi(&t[0], ex, x, out);
            walk_multi(&t[1], ex, x, out);
            walk_multi(&t[2], ex, gout, out);
            sink += (uint64_t)out[0];
        }
        tc[r] = qw4_time_ms() - t0;

        t0 = qw4_time_ms();
        for (k = 0; k < nt; k++) if (!fill_slab(fd, &t[k], (r * 7) % nex)) fill_fail++;
        td1[r] = qw4_time_ms() - t0;

        t0 = qw4_time_ms();
        for (k = 0; k < nt; k++) if (!fill_tensor(fd, &t[k])) fill_fail++;
        tdall[r] = qw4_time_ms() - t0;
    }

    {
        double ma = median(ta, reps), mb = median(tb, reps), mc = median(tc, reps);
        double md = median(td1, reps), mall = median(tdall, reps);
        double expert_mib = 0.0, walk_mib, layer_mib = 0.0;
        for (k = 0; k < nt; k++) {
            expert_mib += (double)t[k].bytes / (double)nex / 1048576.0;
            layer_mib += (double)t[k].bytes / 1048576.0;
        }
        walk_mib = (double)nexperts * expert_mib;

        printf("\nper layer: %d experts x 3 matrices = %.0f MiB walked,"
               " layer copy %.0f MiB\n", nexperts, walk_mib, layer_mib);
        printf("  A  single thread, resident        %8.3f ms  %6.2f GB/s\n",
               ma, gbs(walk_mib, ma));
        printf("  B  %2d threads, resident          %8.3f ms  %6.2f GB/s\n",
               threads, mb, gbs(walk_mib, mb));
        printf("  C  %2d threads, slab pread first  %8.3f ms  %6.2f GB/s\n",
               threads, mc, gbs(walk_mib, mc));
        printf("  D  one expert fill (3 x %.0f KiB)  %8.3f ms  %6.2f GB/s\n",
               expert_mib * 1024.0 / 3.0, md, gbs(expert_mib, md));
        printf("  D  whole layer, pread in series   %8.3f ms  %6.2f GB/s\n",
               mall, gbs(layer_mib, mall));
        printf("\n  thread scaling B/A:   %.2fx (measured, was arithmetic)\n", ma / mb);
        printf("  cache miss C-B:       %.3f ms per layer\n", mc - mb);
        printf("  fill per layer:       %.3f ms (C-B), %.3f ms projected from D at"
               " %d experts\n", mc - mb, md * (double)nexperts, nexperts);
        printf("  token, 40 layers:     A %.1f ms, B %.1f ms, C %.1f ms\n",
               ma * 40, mb * 40, mc * 40);
        printf("  decision: B near bench rate -> residency and I/O are the lever;"
               " B far below -> compute is\n");
    }
    if (fill_fail) printf("  !! %d reads failed; C and D are not valid numbers\n", fill_fail);
    if (sink == 0x1234567890abcdefull) printf("(sink)\n");

    qw4_fd_close(fd);
    qw4_pool_shutdown();
    for (k = 0; k < nt; k++) free(t[k].buf);
    free(x); free(out); free(gout);
    qw4_model_free(&m);
    return 0;
}
