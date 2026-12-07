/* Platform layer. Only libc + OS primitives, no third party code. */
#define QW4_MATH_IMPL 1
#include "qw4.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdatomic.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#include <unistd.h>
#include <errno.h>
#include <time.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <sched.h>
#endif

/* ---------------- time ---------------- */
double qw4_time_ms(void)
{
#ifdef _WIN32
    static LARGE_INTEGER freq;
    static int init;
    LARGE_INTEGER c;
    if (!init) { QueryPerformanceFrequency(&freq); init = 1; }
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
#endif
}

/* ---------------- file mapping ---------------- */
#ifndef _WIN32
static char g_map_err[192] = "no mapping attempted";
const char *qw4_map_error(void) { return g_map_err; }

void *qw4_map_file(const char *path, size_t *size_out, int *owns)
{
    int fd = open(path, O_RDONLY);
    struct stat st;
    void *p;
    if (fd < 0) {
        snprintf(g_map_err, sizeof g_map_err, "open failed: %s", strerror(errno));
        return NULL;
    }
    if (fstat(fd, &st) != 0) {
        snprintf(g_map_err, sizeof g_map_err, "fstat failed: %s", strerror(errno));
        close(fd);
        return NULL;
    }
    if ((uint64_t)st.st_size < 16) {
        snprintf(g_map_err, sizeof g_map_err, "file is %lld bytes, too small",
                 (long long)st.st_size);
        close(fd);
        return NULL;
    }
    p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED)
        snprintf(g_map_err, sizeof g_map_err, "mmap of %lld bytes failed: %s",
                 (long long)st.st_size, strerror(errno));
    close(fd);
    if (p == MAP_FAILED) return NULL;
    *size_out = (size_t)st.st_size;
    *owns = 1;
    return p;
}

void qw4_unmap_file(void *p, size_t size, int owns)
{
    if (p && owns) munmap(p, size);
}

int qw4_file_read_at(int fd, uint64_t off, void *dst, size_t n)
{
    size_t done = 0;
    while (done < n) {
        ssize_t r = pread(fd, (char *)dst + done, n - done, (off_t)(off + done));
        if (r <= 0) return -1;
        done += (size_t)r;
    }
    return 0;
}
#else
static char g_map_err[256] = "no mapping attempted";
const char *qw4_map_error(void) { return g_map_err; }

/* The failing call plus the OS text, captured before any CloseHandle can
 * overwrite GetLastError. "cannot map model file" on its own cost a whole
 * evening of hog tests to tell a commit failure from a missing file. */
static void map_err_set(const char *what, DWORD e)
{
    char *msg = NULL;
    DWORD n = FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER |
                             FORMAT_MESSAGE_FROM_SYSTEM |
                             FORMAT_MESSAGE_IGNORE_INSERTS,
                             NULL, e, 0, (char *)&msg, 0, NULL);
    while (n > 0 && (msg[n - 1] == '\r' || msg[n - 1] == '\n' || msg[n - 1] == ' '))
        msg[--n] = 0;
    snprintf(g_map_err, sizeof g_map_err, "%s failed (win32 %lu): %s",
             what, (unsigned long)e, (n > 0 && msg) ? msg : "no text");
    if (msg) LocalFree(msg);
}

void *qw4_map_file(const char *path, size_t *size_out, int *owns)
{
    HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    HANDLE m;
    void *p;
    LARGE_INTEGER sz;
    DWORD e;
    if (h == INVALID_HANDLE_VALUE) { map_err_set("CreateFileA", GetLastError()); return NULL; }
    if (!GetFileSizeEx(h, &sz)) { e = GetLastError(); CloseHandle(h); map_err_set("GetFileSizeEx", e); return NULL; }
    if (sz.QuadPart < 16) {
        snprintf(g_map_err, sizeof g_map_err, "file is %lld bytes, too small",
                 (long long)sz.QuadPart);
        CloseHandle(h);
        return NULL;
    }
    m = CreateFileMappingA(h, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!m) { e = GetLastError(); CloseHandle(h); map_err_set("CreateFileMappingA", e); return NULL; }
    p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (!p) { e = GetLastError(); CloseHandle(m); CloseHandle(h); map_err_set("MapViewOfFile", e); return NULL; }
    CloseHandle(m);
    CloseHandle(h);
    *size_out = (size_t)sz.QuadPart;
    *owns = 1;
    return p;
}

void qw4_unmap_file(void *p, size_t size, int owns)
{
    (void)size;
    if (p && owns) UnmapViewOfFile(p);
}

int qw4_file_read_at(int fd, uint64_t off, void *dst, size_t n)
{
    HANDLE h = (HANDLE)(intptr_t)fd;
    OVERLAPPED ov;
    DWORD got = 0;
    memset(&ov, 0, sizeof(ov));
    ov.Offset = (DWORD)(off & 0xFFFFFFFFu);
    ov.OffsetHigh = (DWORD)(off >> 32);
    if (!ReadFile(h, dst, (DWORD)n, &got, &ov)) return -1;
    return got == n ? 0 : -1;
}
#endif

/* ---------------- thread pool ---------------- */
/* How long a worker waits for the next generation before it parks. Barriers
 * arrive roughly every 200 us during a token, so a worker that parks after each
 * one pays a kernel wake-up per matvec; a token has about 1500 of them. */
#define POOL_SPIN 8000

static void cpu_relax(void)
{
#ifdef __GNUC__
#if defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause");
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
#endif
}

typedef struct {
    qw4_task_fn fn;
    void *ctx;
    int ntasks;
    atomic_int gen;
    atomic_int done;
} qw4_job;

static struct {
    int nthreads;
    int started;
    qw4_job job;
    atomic_int stop;
    atomic_int sleepers;
#ifdef _WIN32
    CRITICAL_SECTION mu;
    CONDITION_VARIABLE cv;
    HANDLE *th;
#else
    pthread_mutex_t mu;
    pthread_cond_t cv;
    pthread_t *th;
#endif
} P;

static void pool_run(void *arg)
{
    int slot = (int)(intptr_t)arg;
    int seen = 0;
    for (;;) {
        qw4_task_fn fn;
        void *ctx;
        int ntasks, t, spins = 0;
        /* Spin before parking: the next matvec is usually microseconds away. */
        while (atomic_load_explicit(&P.job.gen, memory_order_acquire) == seen) {
            if (atomic_load_explicit(&P.stop, memory_order_relaxed)) return;
            if (++spins < POOL_SPIN) { cpu_relax(); continue; }
#ifdef _WIN32
            EnterCriticalSection(&P.mu);
            atomic_fetch_add_explicit(&P.sleepers, 1, memory_order_relaxed);
            while (atomic_load_explicit(&P.job.gen, memory_order_acquire) == seen &&
                   !atomic_load_explicit(&P.stop, memory_order_relaxed))
                SleepConditionVariableCS(&P.cv, &P.mu, INFINITE);
            atomic_fetch_sub_explicit(&P.sleepers, 1, memory_order_relaxed);
            LeaveCriticalSection(&P.mu);
#else
            pthread_mutex_lock(&P.mu);
            atomic_fetch_add_explicit(&P.sleepers, 1, memory_order_relaxed);
            while (atomic_load_explicit(&P.job.gen, memory_order_acquire) == seen &&
                   !atomic_load_explicit(&P.stop, memory_order_relaxed))
                pthread_cond_wait(&P.cv, &P.mu);
            atomic_fetch_sub_explicit(&P.sleepers, 1, memory_order_relaxed);
            pthread_mutex_unlock(&P.mu);
#endif
            break;
        }
        if (atomic_load_explicit(&P.stop, memory_order_relaxed)) return;
        seen = atomic_load_explicit(&P.job.gen, memory_order_acquire);
        fn = P.job.fn;
        ctx = P.job.ctx;
        ntasks = P.job.ntasks;
        if (fn) {
            for (t = slot; t < ntasks; t += P.nthreads) fn(ctx, t);
        }
        atomic_fetch_add_explicit(&P.job.done, 1, memory_order_acq_rel);
    }
}

/* FTZ/DAZ must be set per thread: Win32 starts new threads at the
 * default MXCSR, so the kernels_init setting reaches only the caller. */
#if (defined(__x86_64__) || defined(_M_X64)) && \
    (defined(__GNUC__) || defined(__clang__))
#include <xmmintrin.h>
static void ftz_set(void) { _mm_setcsr(_mm_getcsr() | 0x8040); }
#else
static void ftz_set(void) {}
#endif

#ifdef _WIN32
static DWORD WINAPI pool_thread(LPVOID p) { ftz_set(); pool_run(p); return 0; }
#else
static void *pool_thread(void *p) { ftz_set(); pool_run(p); return NULL; }
#endif

int qw4_pool_init(int nthreads)
{
    int i;
    if (nthreads < 1) nthreads = 1;
    if (P.started) return P.nthreads;
    if (nthreads > 256) nthreads = 256;
    P.nthreads = nthreads;
#ifdef _WIN32
    InitializeCriticalSection(&P.mu);
    InitializeConditionVariable(&P.cv);
    P.th = (HANDLE *)calloc((size_t)nthreads, sizeof(HANDLE));
    for (i = 1; i < nthreads; i++) {
        DWORD id;
        P.th[i] = CreateThread(NULL, 0, (LPTHREAD_START_ROUTINE)pool_thread, (LPVOID)(intptr_t)i, 0, &id);
    }
#else
    pthread_mutex_init(&P.mu, NULL);
    pthread_cond_init(&P.cv, NULL);
    P.th = (pthread_t *)calloc((size_t)nthreads, sizeof(pthread_t));
    for (i = 1; i < nthreads; i++)
        pthread_create(&P.th[i], NULL, pool_thread, (void *)(intptr_t)i);
#endif
    P.started = 1;
    return P.nthreads;
}

int qw4_pool_threads(void) { return P.started ? P.nthreads : 1; }

void qw4_pool_shutdown(void)
{
    int i;
    if (!P.started) return;
#ifdef _WIN32
    atomic_store_explicit(&P.stop, 1, memory_order_release);
    EnterCriticalSection(&P.mu);
    WakeAllConditionVariable(&P.cv);
    LeaveCriticalSection(&P.mu);
    for (i = 1; i < P.nthreads; i++) {
        WaitForSingleObject(P.th[i], INFINITE);
        CloseHandle(P.th[i]);
    }
    DeleteCriticalSection(&P.mu);
#else
    atomic_store_explicit(&P.stop, 1, memory_order_release);
    pthread_mutex_lock(&P.mu);
    pthread_cond_broadcast(&P.cv);
    pthread_mutex_unlock(&P.mu);
    for (i = 1; i < P.nthreads; i++) pthread_join(P.th[i], NULL);
    pthread_mutex_destroy(&P.mu);
    pthread_cond_destroy(&P.cv);
#endif
    free(P.th);
    P.th = NULL;
    P.started = 0;
}

void qw4_parallel_for(int ntasks, qw4_task_fn fn, void *ctx)
{
    int t;
    if (ntasks <= 0) return;
    if (!P.started || P.nthreads <= 1 || ntasks == 1) {
        int i;
        for (i = 0; i < ntasks; i++) fn(ctx, i);
        return;
    }
    /* Static shares: slot 0 is the caller, slots 1..nthreads-1 are workers.
     * A generation only ends once every worker has counted in, and a worker
     * only moves to the next generation after counting, so no wake-up can be
     * lost and the completion wait always terminates. */
    P.job.fn = fn; P.job.ctx = ctx; P.job.ntasks = ntasks;
    atomic_store_explicit(&P.job.done, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&P.job.gen, 1, memory_order_release);

    /* Only a parked worker needs waking; in steady state none are. */
    if (atomic_load_explicit(&P.sleepers, memory_order_relaxed) > 0) {
#ifdef _WIN32
        EnterCriticalSection(&P.mu);
        WakeAllConditionVariable(&P.cv);
        LeaveCriticalSection(&P.mu);
#else
        pthread_mutex_lock(&P.mu);
        pthread_cond_broadcast(&P.cv);
        pthread_mutex_unlock(&P.mu);
#endif
    }

    for (t = 0; t < ntasks; t += P.nthreads) fn(ctx, t);

    while (atomic_load_explicit(&P.job.done, memory_order_acquire) < P.nthreads - 1)
        cpu_relax();
}

/* ---------------- positioned reads + page prefetch ---------------- */
#ifdef _WIN32
intptr_t qw4_fd_open(const char *path)
{
    HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                           OPEN_EXISTING, FILE_FLAG_OVERLAPPED, NULL);
    return h == INVALID_HANDLE_VALUE ? (intptr_t)-1 : (intptr_t)h;
}

void qw4_fd_close(intptr_t fd)
{
    if (fd != (intptr_t)-1) CloseHandle((HANDLE)fd);
}

int qw4_pread_at(intptr_t fd, uint64_t off, void *dst, size_t n)
{
    HANDLE h = (HANDLE)fd;
    uint8_t *p = (uint8_t *)dst;
    /* One event per thread, reused. An OVERLAPPED with hEvent == NULL makes the
     * kernel signal the handle's own event, which several threads reading the
     * same handle cannot tell apart: GetOverlappedResult() then returns for the
     * wrong operation, the read is abandoned while still in flight and the
     * caller proceeds on a half-filled buffer. That is undefined behaviour and
     * it segfaulted as soon as expert slabs were read in parallel. */
    static __thread HANDLE ev;
    if (!ev) ev = CreateEventA(NULL, TRUE, FALSE, NULL);
    while (n) {
        /* 8 MiB request cap, measured (qw4-directread, same-window sweep
         * 2026-12-06): 1 MiB chunks ran 1.45-1.52 GB/s unbuffered against
         * 1.57-1.65 GB/s for one large request per thread (ratio 1.06-1.11
         * at 4/8/16/32 threads); buffered reads unchanged. An earlier
         * 0.97 GB/s baseline was drive-sharing with concurrent runs and
         * is superseded by the same-window figures. Sub-MiB slab fills
         * are unaffected either way. */
        DWORD len = (DWORD)(n > 0x800000u ? 0x800000u : n);
        OVERLAPPED ov;
        DWORD got = 0;
        memset(&ov, 0, sizeof(ov));
        ov.Offset = (DWORD)(off & 0xFFFFFFFFu);
        ov.OffsetHigh = (DWORD)(off >> 32);
        ov.hEvent = ev;
        if (ev) ResetEvent(ev);
        if (!ReadFile(h, p, len, NULL, &ov)) {
            if (GetLastError() != ERROR_IO_PENDING) return 0;
        }
        if (!GetOverlappedResult(h, &ov, &got, TRUE) || got != len) return 0;
        p += len; off += len; n -= len;
    }
    return 1;
}

typedef BOOL (WINAPI *pvm_fn)(HANDLE, ULONG_PTR, void *, ULONG);
static pvm_fn pvm_get(void)
{
    static pvm_fn pvm;
    static int looked;
    if (!looked) {
        HMODULE k = GetModuleHandleA("kernel32.dll");
        if (k) pvm = (pvm_fn)(void *)GetProcAddress(k, "PrefetchVirtualMemory");
        looked = 1;
    }
    return pvm;
}

void qw4_prefetch_mem(const void *p, size_t n)
{
    struct range { void *va; size_t bytes; } r;
    pvm_fn pvm = pvm_get();
    if (!p || !n) return;
    r.va = (void *)p;
    r.bytes = n;
    if (pvm) { pvm(GetCurrentProcess(), 1, &r, 0); return; }
    {   /* no API: let the fault handler do it, but wake the pages now */
        size_t i;
        volatile uint8_t sink = 0;
        for (i = 0; i < n; i += 4096) sink ^= ((const uint8_t *)p)[i];
        (void)sink;
    }
}

/* Every range in one call. PrefetchVirtualMemory takes an array, so the whole
 * routed union of a prefill chunk goes to the kernel in three syscalls instead
 * of one per expert -- the difference between a filled drive queue and a drive
 * that only ever sees the two ranges the old lookahead issued. */
void qw4_prefetch_many(const void *const *ptrs, const size_t *lens, int n)
{
    struct wrange { void *va; size_t bytes; } r[64];
    pvm_fn pvm = pvm_get();
    int i;
    if (!ptrs || !lens || n <= 0) return;
    if (!pvm) { for (i = 0; i < n; i++) qw4_prefetch_mem(ptrs[i], lens[i]); return; }
    for (i = 0; i < n; i += 64) {
        int k, m = n - i < 64 ? n - i : 64;
        for (k = 0; k < m; k++) { r[k].va = (void *)ptrs[i + k]; r[k].bytes = lens[i + k]; }
        pvm(GetCurrentProcess(), (ULONG_PTR)m, r, 0);
    }
}
#else
intptr_t qw4_fd_open(const char *path)
{
    int fd = open(path, O_RDONLY);
    return (intptr_t)fd;
}

void qw4_fd_close(intptr_t fd)
{
    if (fd >= 0) close((int)fd);
}

int qw4_pread_at(intptr_t fd, uint64_t off, void *dst, size_t n)
{
    uint8_t *p = (uint8_t *)dst;
    while (n) {
        ssize_t r = pread((int)fd, p, n, (off_t)off);
        if (r < 0) { if (errno == EINTR) continue; return 0; }
        if (r == 0) return 0;
        p += (size_t)r; off += (uint64_t)r; n -= (size_t)r;
    }
    return 1;
}

void qw4_prefetch_mem(const void *p, size_t n)
{
    long pg;
    if (!p || !n) return;
    pg = sysconf(_SC_PAGESIZE);
    if (pg <= 0) pg = 4096;
    {
        uintptr_t a = (uintptr_t)p & ~(uintptr_t)(pg - 1);
        size_t len = n + ((uintptr_t)p - a);
        if (madvise((void *)a, len, MADV_WILLNEED) != 0) {
            size_t i; volatile uint8_t sink = 0;
            for (i = 0; i < n; i += (size_t)pg) sink ^= ((const uint8_t *)p)[i];
            (void)sink;
        }
    }
}

/* madvise is already one async call per range, so the batch is just the loop.
 * Kept as an entry point so the caller has one shape on both platforms. */
void qw4_prefetch_many(const void *const *ptrs, const size_t *lens, int n)
{
    int i;
    if (!ptrs || !lens || n <= 0) return;
    for (i = 0; i < n; i++) qw4_prefetch_mem(ptrs[i], lens[i]);
}
#endif

typedef struct {
    intptr_t fd;
    uint64_t off;
    uint8_t *dst;
    size_t    n, chunk;
    int       nt, err;
} io_chunk_job;

static void io_chunk_worker(void *ctx, int t)
{
    io_chunk_job *j = (io_chunk_job *)ctx;
    size_t beg = (size_t)t * j->chunk;
    size_t len;
    if (beg >= j->n) return;
    len = j->n - beg;
    if (len > j->chunk) len = j->chunk;
    if (!qw4_pread_at(j->fd, j->off + beg, j->dst + beg, len)) j->err = 1;
}

int qw4_pread_parallel(intptr_t fd, uint64_t off, void *dst, size_t n)
{
    int nt = qw4_pool_threads();
    io_chunk_job j;
    if (n == 0) return 1;
    if (nt > 8) nt = 8;
    if (nt <= 1 || n < 524288u) return qw4_pread_at(fd, off, dst, n);
    while (nt > 1 && n / (size_t)nt < 262144u) nt--;
    j.fd = fd; j.off = off; j.dst = (uint8_t *)dst; j.n = n;
    j.chunk = (n + (size_t)nt - 1) / (size_t)nt;
    j.nt = nt; j.err = 0;
    qw4_parallel_for(nt, io_chunk_worker, &j);
    return !j.err;
}

/* ---------------- fast math ---------------- */
/* exp via 2^k * poly, accurate to ~2e-7 relative. No libm call. */
float qw4_expf(float x)
{
    union { float f; uint32_t i; } u;
    float t, r;
    int k;
    if (x != x) return x;
    if (x > 88.0f) return 3.4e38f;
    if (x < -88.0f) return 0.0f;
    k = (int)(x * 1.4426950408889634f + (x >= 0 ? 0.5f : -0.5f));
    t = x - (float)k * 0.6931471805599453f;
    /* 5th order Taylor on [-0.35,0.35] */
    r = 1.0f + t * (1.0f + t * (0.5f + t * (0.16666667f + t * (0.041666667f + t * 0.0083333338f))));
    u.f = 0;
    u.i = (uint32_t)(k + 127) << 23;
    return r * u.f;
}

float qw4_sqrtf(float x)
{
    return __builtin_sqrtf(x);
}
