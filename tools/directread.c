/* What does the drive actually deliver to this engine, with the page cache out
 * of the picture? The two numbers in the tree disagreed by 5x and neither was
 * taken on the engine's own read path:
 *
 *   docs/perf-roofline.md     1.38 GB/s, through PrefetchVirtualMemory and
 *                             page faults over a cold 512 MB region
 *   docs/perf-gaps.md         5.6-7.8 GB/s, through qw4_pread_at on expert
 *                             slabs - but page-cache assisted, so it measures
 *                             the OS as much as the disk
 *
 * The same bytes are read twice, once each way. Only the handle differs: the
 * unbuffered one is opened with FILE_FLAG_NO_BUFFERING (Windows) or O_DIRECT
 * (POSIX), and everything after that is the engine's own qw4_pread_at and
 * qw4_parallel_for, so this measures the drive under the engine's read idiom
 * rather than a probe's idea of one. The two buffers are compared byte for byte
 * before any rate is printed - an unbuffered read that returns the wrong bytes
 * is not a slow read, and a rate from it would be a fiction.
 *
 * Both handles see one layer's three expert tensors, the 480 MiB a token's
 * routing walks, plus one expert slab (1.88 MiB) because that is the size the
 * cache fills. Unbuffered reads need sector alignment, so the span is expanded
 * to 4 KiB boundaries and the expansion is counted, not dropped.
 *
 * The slab is timed unbuffered only. A buffered slab number moves between cache
 * states - 1.86 and 3.98 GB/s across two windows on the same bytes - so it
 * measures what else has been read recently, not the drive. Its buffered read
 * still happens, as the reference the unbuffered bytes are compared against.
 * What the slab timing is for: a 1.88 MiB fill at 0.94-0.97 GB/s against the
 * 484 MiB sweep at 0.96-0.98 says the fill size is not what costs the cold
 * path. If it ever separates from the sweep, the cache's fill is the problem.
 *
 *   qw4-directread <container.qw4> [--layer N] [--threads N] [--reps N]
 *                  [--dry-run]
 *
 * Reads the container, writes nothing, starts nothing. Take the bench lock:
 * a 480 MiB sweep evicts whatever another agent had warm.
 */
#include "qw4.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define SECTOR 4096u

typedef struct {
    intptr_t fd;
    uint8_t *base;      /* aligned start of the region */
    uint64_t off;       /* aligned file offset of base */
    size_t   total;     /* aligned byte count */
    int      nt;
    int      err;
} dread_t;

/* ---------------- platform: the handle, and nothing else ---------------- */
#ifdef _WIN32
#include <windows.h>

static void *align_alloc(size_t n)
{
    return VirtualAlloc(NULL, n, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
}
static void align_free(void *p)
{
    if (p) VirtualFree(p, 0, MEM_RELEASE);
}
static intptr_t direct_open(const char *path)
{
    HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                           OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, NULL);
    return h == INVALID_HANDLE_VALUE ? (intptr_t)-1 : (intptr_t)h;
}
#else
#include <fcntl.h>
#include <unistd.h>

static void *align_alloc(size_t n)
{
    void *p = NULL;
    return posix_memalign(&p, SECTOR, n) ? NULL : p;
}
static void align_free(void *p) { free(p); }
static intptr_t direct_open(const char *path)
{
    return open(path, O_RDONLY | O_DIRECT);
}
#endif

/* Each task reads one sector-aligned slice through qw4_pread_at, the same call
 * the expert cache fills with. The slicing is this tool's because a slice has
 * to stay sector aligned for an unbuffered handle. */
static void dread_worker(void *ctx, int t)
{
    dread_t *d = (dread_t *)ctx;
    size_t chunk = (d->total / (size_t)d->nt) & ~(size_t)(SECTOR - 1);
    size_t beg = (size_t)t * chunk;
    size_t len = (t == d->nt - 1) ? d->total - beg : chunk;
    if (beg >= d->total) return;
    if (!qw4_pread_at(d->fd, d->off + beg, d->base + beg, len)) d->err = 1;
}

static int dread_run(dread_t *d)
{
    d->err = 0;
    if (d->nt <= 1) {
        dread_worker(d, 0);
    } else {
        qw4_parallel_for(d->nt, dread_worker, d);
    }
    return !d->err;
}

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

int main(int argc, char **argv)
{
    const char *path = NULL;
    int layer = 0, threads = 8, reps = 5, dry = 0, i, r;
    qw4_model m;
    char err[256] = {0};
    intptr_t bfd, dfd;
    uint64_t off, aoff, slab_off, slab_aoff;
    size_t span, aspan, slab_len, slab_span;
    uint8_t *bvia, *dvia;
    dread_t d;
    double tb[16], td[16], sd[16];

    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--dry-run")) dry = 1;
        else if (!strcmp(argv[i], "--layer") && i + 1 < argc) layer = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (argv[i][0] != '-') path = argv[i];
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    if (!path) {
        fprintf(stderr, "usage: qw4-directread <container.qw4> [--layer N]"
                        " [--threads N] [--reps N] [--dry-run]\n");
        return 2;
    }
    if (reps < 1) reps = 1;
    if (reps > 16) reps = 16;
    if (threads < 1) threads = 1;
    if (threads > 32) {
        fprintf(stderr, "clamping threads to 32 (the pool is the limit, not the drive)\n");
        threads = 32;
    }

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

    /* The three expert tensors of one layer are read back to back by a token,
     * so treat them as one span; a slab is one expert's slice of all three. */
    {
        const qw4_mat *g = &m.layers[layer].e_gate;
        const qw4_mat *u = &m.layers[layer].e_up;
        const qw4_mat *dn = &m.layers[layer].e_down;
        size_t gb = qw4_row_bytes(g), ub = qw4_row_bytes(u), db = qw4_row_bytes(dn);
        uint64_t end;
        if (!gb || !ub || !db) {
            fprintf(stderr, "unsupported expert dtype (%u/%u/%u)\n",
                    g->dtype, u->dtype, dn->dtype);
            return 1;
        }
        slab_len = (size_t)(g->rows / m.cfg.n_expert) * gb
                 + (size_t)(u->rows / m.cfg.n_expert) * ub
                 + (size_t)(dn->rows / m.cfg.n_expert) * db;
        slab_off = g->off;
        off = g->off < u->off ? g->off : u->off;
        if (dn->off < off) off = dn->off;
        end = g->off + (uint64_t)g->rows * gb;
        if (u->off + (uint64_t)u->rows * ub > end) end = u->off + (uint64_t)u->rows * ub;
        if (dn->off + (uint64_t)dn->rows * db > end) end = dn->off + (uint64_t)dn->rows * db;
        span = (size_t)(end - off);
        printf("qw4-directread: %s layer %d\n", path, layer);
        printf("  span %.1f MiB from offset %llu | slab %.2f MiB at %llu\n",
               (double)span / 1048576.0, (unsigned long long)off,
               (double)slab_len / 1048576.0, (unsigned long long)slab_off);
        printf("  threads %d | reps %d\n", threads, reps);
    }

    aoff = off & ~(uint64_t)(SECTOR - 1);
    aspan = ((size_t)(off - aoff) + span + SECTOR - 1) / SECTOR * SECTOR;
    slab_aoff = slab_off & ~(uint64_t)(SECTOR - 1);
    slab_span = ((size_t)(slab_off - slab_aoff) + slab_len + SECTOR - 1) / SECTOR * SECTOR;

    if (dry) {
        printf("--dry-run: %.1f MiB aligned span, nothing read, nothing timed\n",
               (double)aspan / 1048576.0);
        qw4_model_free(&m);
        return 0;
    }
    if (qw4_pool_init(threads) <= 0) {
        fprintf(stderr, "cannot start a %d-thread pool\n", threads);
        return 1;
    }

    bfd = qw4_fd_open(path);
    dfd = direct_open(path);
    if (bfd == (intptr_t)-1) { fprintf(stderr, "cannot open %s\n", path); return 1; }
    if (dfd == (intptr_t)-1) {
        fprintf(stderr, "cannot open %s unbuffered (NO_BUFFERING/O_DIRECT refused by this"
                        " filesystem); the device rate is not measurable here\n", path);
        return 1;
    }
    bvia = (uint8_t *)malloc(aspan);
    dvia = (uint8_t *)align_alloc(aspan);
    if (!bvia || !dvia) { fprintf(stderr, "cannot allocate %.1f MiB twice\n",
                                  (double)aspan / 1048576.0); return 1; }

    memset(&d, 0, sizeof d);
    d.fd = dfd; d.base = dvia; d.off = aoff; d.total = aspan; d.nt = threads;

    /* Reference pass: buffered bytes first, then unbuffered, compared. */
    if (qw4_pread_parallel(bfd, aoff, bvia, aspan) != 1) {
        fprintf(stderr, "buffered read of the span failed\n");
        return 1;
    }
    if (!dread_run(&d)) { fprintf(stderr, "unbuffered read of the span failed\n"); return 1; }
    if (memcmp(bvia, dvia, aspan) != 0) {
        fprintf(stderr, "MISMATCH: unbuffered bytes differ from the buffered read;"
                        " no rate from this run is usable\n");
        return 1;
    }
    if (qw4_pread_at(bfd, slab_aoff, bvia, slab_span) != 1) {
        fprintf(stderr, "buffered read of the slab failed\n");
        return 1;
    }
    {
        size_t head = (size_t)(slab_off - slab_aoff);
        d.off = slab_aoff; d.total = slab_span; d.nt = 1;
        if (!dread_run(&d)) { fprintf(stderr, "unbuffered read of the slab failed\n"); return 1; }
        if (memcmp(bvia + head, dvia + head, slab_len) != 0) {
            fprintf(stderr, "MISMATCH: slab bytes differ between the two paths\n");
            return 1;
        }
        d.nt = threads;
    }
    printf("  verify: unbuffered bytes identical to the buffered read (span and slab)\n");

    for (r = 0; r < reps; r++) {
        double t0 = qw4_time_ms();
        if (qw4_pread_parallel(bfd, aoff, bvia, aspan) != 1) return 1;
        tb[r] = qw4_time_ms() - t0;

        t0 = qw4_time_ms();
        d.off = aoff; d.total = aspan;
        if (!dread_run(&d)) return 1;
        td[r] = qw4_time_ms() - t0;

        t0 = qw4_time_ms();
        d.off = slab_aoff; d.total = slab_span; d.nt = 1;
        if (!dread_run(&d)) return 1;
        sd[r] = qw4_time_ms() - t0;
        d.nt = threads;
    }

    {
        double mb = (double)aspan / 1048576.0;
        double b = median(tb, reps), dd = median(td, reps), d1 = median(sd, reps);
        double rate = gbs(mb, dd);
        printf("\n  span, buffered qw4_pread_parallel   %7.1f MiB %9.1f ms  %.2f GB/s\n", mb, b, gbs(mb, b));
        printf("  span, unbuffered %d threads        %7.1f MiB %9.1f ms  %.2f GB/s\n", threads, mb, dd, rate);
        printf("  slab, unbuffered serial            %7.2f MiB %9.3f ms  %.2f GB/s\n",
               (double)slab_span / 1048576.0, d1, gbs((double)slab_span / 1048576.0, d1));
        printf("\n  buffered/device ratio on the span: %.2fx  (%.2f GB/s against %.2f)\n",
               rate > 0.0 ? gbs(mb, b) / rate : 0.0, gbs(mb, b), rate);
        printf("  one token's fill at the device rate: %.0f ms of moe (480 MiB)\n",
               480.0 / (rate > 0.0 ? rate : 1.0) * 1000.0 / 1024.0);
    }

    align_free(dvia);
    free(bvia);
    qw4_fd_close(bfd);
    qw4_fd_close(dfd);
    qw4_model_free(&m);
    return 0;
}
