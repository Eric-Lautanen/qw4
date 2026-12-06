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
 * What the slab timing is for: it prices one fill against the sweep at the same
 * thread count, and the slab is timed at both counts for that reason - an
 * earlier version compared a serial slab against the 8-thread sweep and read a
 * 30% "fill size" penalty that was mostly one thread against eight. Held
 * constant, at one thread the slab runs 0.99-1.22 GB/s against the sweep's
 * 1.32-1.45, so a single fill is ~20% below it; spread over 8 threads the same
 * slab collapses to 0.31, which prices request size rather than fill size and
 * says a slab should be filled whole, with parallelism spent on other experts.
 *
 *   qw4-directread <container.qw4> [--layer N] [--threads N] [--reps N]
 *                  [--large] [--route N] [--dry-run]
 *
 * --route N reads a routed set instead of one layer: N experts per layer, on
 * every layer, each expert's three slabs - the pattern a token (or a 64-token
 * prefill chunk, with N=64) actually asks the drive for, scattered rather than
 * contiguous, and one request per slab so the queue is as deep as the pool.
 * It exists because prefill's moe phase has been measured at 2-2.6 GB/s on
 * expert bytes while this probe's contiguous sweep tops out near 1.5, and one of
 * those two numbers is measuring something other than the drive.
 *
 * --large adds a second unbuffered read of the same span, one request per
 * thread instead of qw4_pread_at's 1 MiB chunks. The two shapes differ by
 * 1.06-1.11x on a quiet box (1.45-1.52 chunked against 1.57-1.65), and an
 * earlier window showed a 40% gap that turned out to be another agent reading
 * the same container - which is why both shapes are timed in one window rather
 * than compared across runs, and why this tool prints the measured ratio
 * instead of a remembered one. qw4_pread_at cannot express the large shape, so
 * the flag carries its own single-shot read, tool-local on purpose: src/ does
 * not need an export for a probe's read shape.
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
    int      big;       /* 1: one request per task, not qw4_pread_at's chunks */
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

/* One request for the whole slice. The event is per thread for the reason
 * sys.c documents: a shared handle event cannot tell two threads' operations
 * apart. */
static int big_read(intptr_t fd, uint64_t off, void *dst, size_t n)
{
    static __thread HANDLE ev;
    OVERLAPPED ov;
    DWORD got = 0;
    if (!ev) ev = CreateEventA(NULL, TRUE, FALSE, NULL);
    if (!ev) return 0;
    memset(&ov, 0, sizeof ov);
    ov.Offset = (DWORD)(off & 0xffffffffu);
    ov.OffsetHigh = (DWORD)(off >> 32);
    ov.hEvent = ev;
    ResetEvent(ev);
    if (!ReadFile((HANDLE)fd, dst, (DWORD)n, NULL, &ov) &&
        GetLastError() != ERROR_IO_PENDING)
        return 0;
    return GetOverlappedResult((HANDLE)fd, &ov, &got, TRUE) && got == (DWORD)n;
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

/* One pread for the whole slice; a short return is legal, and at these sizes it
 * comes back whole, which is the point of the shape. */
static int big_read(intptr_t fd, uint64_t off, void *dst, size_t n)
{
    uint8_t *p = (uint8_t *)dst;
    while (n) {
        ssize_t r = pread((int)fd, p, n, (off_t)off);
        if (r <= 0) return 0;
        p += r; off += (uint64_t)r; n -= (size_t)r;
    }
    return 1;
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
    if (d->big) {
        if (!big_read(d->fd, d->off + beg, d->base + beg, len)) d->err = 1;
    } else if (!qw4_pread_at(d->fd, d->off + beg, d->base + beg, len)) {
        d->err = 1;
    }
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

/* ---------------- a routed set: scattered slabs, many in flight ---------------- */

typedef struct {
    intptr_t  fd;
    int       njob;
    int       nt;
    int       err;
    uint64_t *off;      /* sector-aligned file offsets */
    size_t   *len;      /* sector-aligned lengths */
    size_t   *head;     /* payload offset inside each aligned read */
    size_t    maxlen;
    uint8_t  *bufs;     /* nt buffers of maxlen */
} route_t;

/* One slab per task, strided so all `nt` workers keep a request outstanding. */
static void route_worker(void *ctx, int t)
{
    route_t *r = (route_t *)ctx;
    uint8_t *buf = r->bufs + (size_t)t * r->maxlen;
    int j;
    for (j = t; j < r->njob; j += r->nt) {
        if (!qw4_pread_at(r->fd, r->off[j], buf, r->len[j])) { r->err = 1; return; }
    }
}

static int route_run(route_t *r)
{
    r->err = 0;
    if (r->nt <= 1) route_worker(r, 0);
    else qw4_parallel_for(r->nt, route_worker, r);
    return !r->err;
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
    int layer = 0, threads = 8, reps = 5, dry = 0, large = 0, route = 0, i, r;
    qw4_model m;
    char err[256] = {0};
    intptr_t bfd, dfd;
    uint64_t off, aoff, slab_off, slab_aoff;
    size_t span, aspan, slab_len, slab_span;
    uint8_t *bvia, *dvia;
    dread_t d;
    double tb[16], td[16], tld[16], sd[16], sdp[16];

    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--dry-run")) dry = 1;
        else if (!strcmp(argv[i], "--large")) large = 1;
        else if (!strcmp(argv[i], "--route") && i + 1 < argc) route = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--layer") && i + 1 < argc) layer = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (argv[i][0] != '-') path = argv[i];
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    if (!path) {
                    fprintf(stderr, "usage: qw4-directread <container.qw4> [--layer N]"
                        " [--threads N] [--reps N] [--large] [--route N] [--dry-run]\n");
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

    /* Reference pass: buffered bytes first, then each unbuffered shape, compared
     * before anything is timed. The slab check runs last because it refills the
     * head of bvia with slab bytes, and a span comparison after it would be
     * comparing two different regions - which is what the first version of this
     * ordering did. */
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
    printf("  verify: span, chunked unbuffered identical to the buffered read\n");
    if (large) {
        d.off = aoff; d.total = aspan; d.big = 1;
        if (!dread_run(&d)) { fprintf(stderr, "large-request read of the span failed\n"); return 1; }
        d.big = 0;
        if (memcmp(bvia, dvia, aspan) != 0) {
            fprintf(stderr, "MISMATCH: large-request bytes differ from the buffered read\n");
            return 1;
        }
        printf("  verify: span, one request per thread identical too\n");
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
    printf("  verify: slab identical between the two paths\n");

    for (r = 0; r < reps; r++) {
        double t0 = qw4_time_ms();
        if (qw4_pread_parallel(bfd, aoff, bvia, aspan) != 1) return 1;
        tb[r] = qw4_time_ms() - t0;

        t0 = qw4_time_ms();
        d.off = aoff; d.total = aspan;
        if (!dread_run(&d)) return 1;
        td[r] = qw4_time_ms() - t0;

        if (large) {
            t0 = qw4_time_ms();
            d.off = aoff; d.total = aspan; d.big = 1;
            if (!dread_run(&d)) return 1;
            tld[r] = qw4_time_ms() - t0;
            d.big = 0;
        }

        /* The slab at both thread counts. The cache fills one expert serially,
         * so that is the serial figure; the sweep runs at `threads`, so a like
         * for like comparison needs the slab at `threads` too. Comparing a
         * serial slab against a parallel sweep once produced a 30% "fill size"
         * penalty that was really one thread against eight. */
        t0 = qw4_time_ms();
        d.off = slab_aoff; d.total = slab_span; d.nt = 1;
        if (!dread_run(&d)) return 1;
        sd[r] = qw4_time_ms() - t0;

        t0 = qw4_time_ms();
        d.off = slab_aoff; d.total = slab_span; d.nt = threads;
        if (!dread_run(&d)) return 1;
        sdp[r] = qw4_time_ms() - t0;
    }

    {
        double mb = (double)aspan / 1048576.0;
        double mb1 = (double)slab_span / 1048576.0;
        double b = median(tb, reps), dd = median(td, reps), d1 = median(sd, reps);
        double dp = median(sdp, reps);
        double rate = gbs(mb, dd);
        printf("\n  span, buffered qw4_pread_parallel   %7.1f MiB %9.1f ms  %.2f GB/s\n", mb, b, gbs(mb, b));
        printf("  span, unbuffered %d threads        %7.1f MiB %9.1f ms  %.2f GB/s\n", threads, mb, dd, rate);
        printf("  slab, unbuffered 1 thread          %7.2f MiB %9.3f ms  %.2f GB/s\n",
               (double)slab_span / 1048576.0, d1, gbs((double)slab_span / 1048576.0, d1));
        if (threads > 1)
            printf("  slab, unbuffered %d threads         %7.2f MiB %9.3f ms  %.2f GB/s\n",
                   threads, (double)slab_span / 1048576.0, dp,
                   gbs((double)slab_span / 1048576.0, dp));
        printf("  like for like at %d thread%s: slab %.2f against sweep %.2f GB/s\n",
               threads, threads == 1 ? "" : "s",
               threads == 1 ? gbs(mb1, d1) : gbs(mb1, dp), rate);
        if (large) {
            double dl = median(tld, reps);
            printf("  span, unbuffered %d threads, 1 req each %7.1f MiB %9.1f ms  %.2f GB/s\n",
                   threads, mb, dl, gbs(mb, dl));
            printf("  large-request/engine ratio: %.2fx\n",
                   gbs(mb, dd) > 0.0 ? gbs(mb, dl) / gbs(mb, dd) : 0.0);
        }
        printf("\n  buffered/device ratio on the span: %.2fx  (%.2f GB/s against %.2f)\n",
               rate > 0.0 ? gbs(mb, b) / rate : 0.0, gbs(mb, b), rate);
        printf("  one token's fill at the device rate: %.0f ms of moe (480 MiB)\n",
               480.0 / (rate > 0.0 ? rate : 1.0) * 1000.0 / 1024.0);
    }

    if (route > 0) {
        int L = m.cfg.n_layer, l, k, j, K = route, nb, mtx;
        uint32_t seed = 12345u;
        route_t rt;
        double tr[16];
        size_t total = 0, maxlen = 0;

        if (K > m.cfg.n_expert) K = m.cfg.n_expert;
        nb = L * K * 3;
        memset(&rt, 0, sizeof rt);
        rt.fd = dfd; rt.nt = threads; rt.njob = nb;
        rt.off = (uint64_t *)calloc((size_t)nb, sizeof *rt.off);
        rt.len = (size_t *)calloc((size_t)nb, sizeof *rt.len);
        rt.head = (size_t *)calloc((size_t)nb, sizeof *rt.head);
        if (!rt.off || !rt.len || !rt.head) {
            fprintf(stderr, "route job list: out of memory\n");
            return 1;
        }
        /* An LCG, so a rerun reads the same set: reproducibility beats realism
         * here, and the experts a real token picks change every token anyway. */
        j = 0;
        for (l = 0; l < L; l++) {
            for (k = 0; k < K; k++) {
                int e;
                seed = seed * 1103515245u + 12345u;
                e = (int)((seed >> 16) % (uint32_t)m.cfg.n_expert);
                for (mtx = 0; mtx < 3; mtx++) {
                    const qw4_mat *mm = mtx == 0 ? &m.layers[l].e_gate
                                     : mtx == 1 ? &m.layers[l].e_up : &m.layers[l].e_down;
                    size_t rb = qw4_row_bytes(mm);
                    size_t erows = (size_t)mm->rows / (size_t)m.cfg.n_expert;
                    uint64_t o = mm->off + (uint64_t)e * (uint64_t)erows * (uint64_t)rb;
                    uint64_t a = o & ~(uint64_t)(SECTOR - 1);
                    size_t al = ((size_t)(o - a) + erows * rb + SECTOR - 1) / SECTOR * SECTOR;
                    rt.off[j] = a;
                    rt.len[j] = al;
                    rt.head[j] = (size_t)(o - a);
                    if (al > maxlen) maxlen = al;
                    total += al;
                    j++;
                }
            }
        }
        rt.maxlen = maxlen;
        rt.bufs = (uint8_t *)align_alloc(maxlen * (size_t)threads);
        if (!rt.bufs) { fprintf(stderr, "route buffers: out of memory\n"); return 1; }
        printf("\n  route: %d layers x %d experts x 3 slabs = %d slabs, %.0f MiB, %d in flight\n",
               L, K, nb, (double)total / 1048576.0, threads);

        /* Verify the first layer's set the same way as the span: the payload of
         * every job read buffered and unbuffered, compared. */
        {
            uint8_t *ref = (uint8_t *)malloc(maxlen);
            int bad = 0;
            if (!ref) { fprintf(stderr, "verify buffer: out of memory\n"); return 1; }
            for (j = 0; j < K * 3; j++) {
                if (qw4_pread_at(bfd, rt.off[j], ref, rt.len[j]) != 1) return 1;
                if (!qw4_pread_at(dfd, rt.off[j], rt.bufs, rt.len[j])) return 1;
                if (memcmp(ref + rt.head[j], rt.bufs + rt.head[j],
                           rt.len[j] - rt.head[j]) != 0)
                    bad++;
            }
            printf("  verify: first layer's %d slabs identical%s\n", K * 3,
                   bad ? " - MISMATCH, no rate below is usable" : "");
            free(ref);
            if (bad) return 1;
        }

        for (r = 0; r < reps; r++) {
            double t0 = qw4_time_ms();
            if (!route_run(&rt)) { fprintf(stderr, "route read failed\n"); return 1; }
            tr[r] = qw4_time_ms() - t0;
        }
        {
            double mb = (double)total / 1048576.0;
            double tm = median(tr, reps);
            printf("  route, unbuffered %d threads  %7.1f MiB %9.1f ms  %.2f GB/s  (%.0f us/slab)\n",
                   threads, mb, tm, gbs(mb, tm), tm * 1000.0 / (double)nb);
        }
        align_free(rt.bufs);
        free(rt.off);
        free(rt.len);
        free(rt.head);
    }

    align_free(dvia);
    free(bvia);
    qw4_fd_close(bfd);
    qw4_fd_close(dfd);
    qw4_model_free(&m);
    return 0;
}
