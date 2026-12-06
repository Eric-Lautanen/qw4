/* What does the drive actually deliver to this engine, with the page cache out
 * of the picture? The two numbers in the tree disagree by 5x and neither was
 * taken on the engine's own read path:
 *
 *   docs/perf-roofline.md     1.38 GB/s, through PrefetchVirtualMemory and
 *                             page faults over a cold 512 MB region
 *   docs/perf-gaps.md         5.6-7.8 GB/s, through qw4_pread_at on expert
 *                             slabs - but page-cache assisted, so it bounds
 *                             the device from above and measures the OS as much
 *                             as the disk
 *
 * This reads the same bytes twice, once each way. The direct handle is opened
 * with FILE_FLAG_NO_BUFFERING (Windows) or O_DIRECT (POSIX), so every read has
 * to reach the drive: the rate it reports is the device's, and the buffered
 * rate next to it is what the engine gets today. The two buffers are compared
 * byte for byte before anything is printed - an unbuffered read that returns
 * the wrong bytes is not a slow read, and a rate from it would be a fiction.
 *
 * Both handles see the same region: one layer's three expert tensors, the 480
 * MiB a token's routing walks, plus one expert slab (1.875 MiB) because that
 * is the size the cache fills. Unbuffered reads need sector alignment, so the
 * region is expanded to 4 KiB boundaries and the expansion is counted in the
 * byte total rather than silently dropped.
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
#ifdef _WIN32
    void   **ev;        /* one event per thread, as sys.c does */
#endif
} dread_t;

/* ---------------- platform: unbuffered positioned reads ---------------- */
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
static int direct_read_at(intptr_t fd, uint64_t off, void *dst, size_t n, void *ev)
{
    OVERLAPPED ov;
    DWORD got = 0;
    memset(&ov, 0, sizeof ov);
    ov.Offset = (DWORD)(off & 0xffffffffu);
    ov.OffsetHigh = (DWORD)(off >> 32);
    ov.hEvent = (HANDLE)ev;
    if (!ReadFile((HANDLE)fd, dst, (DWORD)n, NULL, &ov) &&
        GetLastError() != ERROR_IO_PENDING)
        return 0;
    /* Asks for the result even when ReadFile returned TRUE: an OVERLAPPED read
     * that completes inline still reports its byte count here, and the count is
     * the only evidence the whole slice arrived. */
    if (!GetOverlappedResult((HANDLE)fd, &ov, &got, TRUE)) return 0;
    return got == (DWORD)n;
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
static int direct_read_at(intptr_t fd, uint64_t off, void *dst, size_t n, void *ev)
{
    uint8_t *p = (uint8_t *)dst;
    (void)ev;
    while (n) {
        ssize_t r = pread((int)fd, p, n, (off_t)off);
        if (r <= 0) return 0;
        p += r; off += (uint64_t)r; n -= (size_t)r;
    }
    return 1;
}
#endif

/* Each task takes one sector-aligned slice of the region. qw4_task_fn passes
 * the context first and the task index second. */
static void dread_worker(void *ctx, int t)
{
    dread_t *d = (dread_t *)ctx;
    size_t chunk = (d->total / (size_t)d->nt) & ~(size_t)(SECTOR - 1);
    size_t beg = (size_t)t * chunk;
    size_t len = (t == d->nt - 1) ? d->total - beg : chunk;
    if (beg >= d->total) return;
#ifdef _WIN32
    if (!direct_read_at(d->fd, d->off + beg, d->base + beg, len, d->ev[t])) d->err = 1;
#else
    if (!direct_read_at(d->fd, d->off + beg, d->base + beg, len, NULL)) d->err = 1;
#endif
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

/* Same formula as moe_cache.c's static helper, which is not exported. */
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

int main(int argc, char **argv)
{
    const char *path = NULL;
    int layer = 0, threads = 8, reps = 5, dry = 0, i, r;
    qw4_model m;
    char err[256] = {0};
    intptr_t bfd, dfd;
    uint64_t off, aoff;
    size_t span, aspan, head;
    uint8_t *bvia, *dvia;
    dread_t d;
    double tb[16], td[16], sb[16], sd[16];
    uint64_t slab_off, slab_len;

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
    if (threads > 16) threads = 16;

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
        size_t rb, erows;
        uint64_t end;
        if (row_bytes_of(g) == 0) {
            fprintf(stderr, "gate tensor dtype %u unsupported\n", g->dtype);
            return 1;
        }
        rb = row_bytes_of(g);
        erows = (size_t)g->rows / (size_t)m.cfg.n_expert;
        slab_len = 0;
        slab_len += (size_t)erows * rb;
        slab_len += (size_t)erows * row_bytes_of(u);
        slab_len += (size_t)(dn->rows / m.cfg.n_expert) * row_bytes_of(dn);
        slab_off = g->off;
        off = g->off < u->off ? g->off : u->off;
        if (dn->off < off) off = dn->off;
        end = g->off + (uint64_t)g->rows * rb;
        if (u->off + (uint64_t)u->rows * row_bytes_of(u) > end)
            end = u->off + (uint64_t)u->rows * row_bytes_of(u);
        if (dn->off + (uint64_t)dn->rows * row_bytes_of(dn) > end)
            end = dn->off + (uint64_t)dn->rows * row_bytes_of(dn);
        span = (size_t)(end - off);
        printf("qw4-directread: %s layer %d\n", path, layer);
        printf("  span %.1f MiB from offset %llu | slab %.2f MiB at %llu\n",
               (double)span / 1048576.0, (unsigned long long)off,
               (double)slab_len / 1048576.0, (unsigned long long)slab_off);
        printf("  threads %d | reps %d\n", threads, reps);
    }

    aoff = off & ~(uint64_t)(SECTOR - 1);
    head = (size_t)(off - aoff);
    aspan = ((head + span + SECTOR - 1) / SECTOR) * SECTOR;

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
#ifdef _WIN32
    {
        void **ev = (void **)calloc((size_t)threads, sizeof *ev);
        int k;
        if (!ev) return 1;
        for (k = 0; k < threads; k++)
            ev[k] = CreateEventA(NULL, TRUE, FALSE, NULL);
        d.ev = ev;
    }
#endif

    /* One buffered and one direct pass over the same bytes, compared. */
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
    printf("  verify: unbuffered bytes identical to the buffered read\n");

    for (r = 0; r < reps; r++) {
        double t0 = qw4_time_ms();
        if (qw4_pread_parallel(bfd, aoff, bvia, aspan) != 1) return 1;
        tb[r] = qw4_time_ms() - t0;
        t0 = qw4_time_ms();
        d.off = aoff; d.total = aspan;
        if (!dread_run(&d)) return 1;
        td[r] = qw4_time_ms() - t0;

        t0 = qw4_time_ms();
        if (qw4_pread_at(bfd, slab_off, bvia, slab_len) != 1) return 1;
        sb[r] = qw4_time_ms() - t0;
        t0 = qw4_time_ms();
        d.off = slab_off & ~(uint64_t)(SECTOR - 1);
        d.total = ((size_t)(slab_off - d.off) + slab_len + SECTOR - 1) / SECTOR * SECTOR;
        d.nt = 1;                       /* one slab is one serial fill, as the cache does */
        if (!dread_run(&d)) return 1;
        sd[r] = qw4_time_ms() - t0;
        d.nt = threads;
        if (memcmp(bvia, dvia + (size_t)(slab_off - (slab_off & ~(uint64_t)(SECTOR - 1))),
                   slab_len) != 0) {
            fprintf(stderr, "MISMATCH: slab bytes differ between the two paths\n");
            return 1;
        }
    }

    {
        double mb = (double)aspan / 1048576.0;
        double mb1 = (double)slab_len / 1048576.0;
        double b = median(tb, reps), dd = median(td, reps);
        double b1 = median(sb, reps), d1 = median(sd, reps);
        printf("\n  span, buffered qw4_pread_parallel   %7.1f MiB %9.1f ms  %.2f GB/s\n", mb, b, gbs(mb, b));
        printf("  span, unbuffered %d threads        %7.1f MiB %9.1f ms  %.2f GB/s\n", threads, mb, dd, gbs(mb, dd));
        printf("  slab, buffered qw4_pread_at        %7.2f MiB %9.3f ms  %.2f GB/s\n", mb1, b1, gbs(mb1, b1));
        printf("  slab, unbuffered serial            %7.2f MiB %9.3f ms  %.2f GB/s\n", mb1, d1, gbs(mb1, d1));
        printf("\n  device/engine ratio on the span: %.2fx  (%.2f GB/s against %.2f)\n",
               gbs(mb, b) > 0.0 ? gbs(mb, dd) / gbs(mb, b) : 0.0, gbs(mb, dd), gbs(mb, b));
        printf("  one token's fill at the device rate: %.0f ms of moe (480 MiB)\n",
               480.0 / (gbs(mb, dd) > 0.0 ? gbs(mb, dd) : 1.0) * 1000.0 / 1024.0);
    }

    align_free(dvia);
    free(bvia);
    qw4_fd_close(bfd);
#ifdef _WIN32
    CloseHandle((HANDLE)dfd);
#else
    close((int)dfd);
#endif
    qw4_model_free(&m);
    return 0;
}
