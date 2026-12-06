/* qw4-benchrun -- run the engine N times and report the plateau, not a lucky rep.
 *
 * Why this exists. Decode throughput here is dominated by whether the page
 * cache still holds the hot set, and the cache is filled by the previous run.
 * Nine consecutive identical runs measured 0.36, 0.69, 2.53, 2.25, 3.21, 4.63,
 * 8.13, 7.68, 7.69 tok/s -- an engine that plateaus at 8 reports 2.3 under a
 * "second of two consecutive runs" protocol, and an A/B that compares run 2 of
 * one build against run 2 of another measures cache warm-up instead of the
 * change. So the protocol is mechanical, and this is the mechanism:
 *
 *   discard runs until two consecutive runs agree within --agree percent,
 *   then report the median of the next --tail runs, and print the run index.
 *
 * It spawns the engine as a child process on purpose. In-process repeats would
 * hold the mapping and report the steady state on rep 2, hiding the very
 * warm-up this tool exists to make visible. It also records free RAM before
 * each rep, which is the one number that says afterwards whether a rep was
 * allowed to be fast.
 *
 * It does not invent a second machine lock. It runs each rep through
 * tools/benchlock.sh (installed next to the engine by build.sh), so a bench
 * waits for the box instead of piling on, and there is one lock protocol in
 * this repo rather than two. --no-lock bypasses it for a deliberate solo run.
 *
 *   ./build/qw4-benchrun build/qwen4-q4-slim.qw4 --prompt "The capital of France is" \
 *       --tokens 16 --temp 0 --ctx 128 -t 12 --reps 9
 *
 * Exit 0 when the plateau was reached, 3 when --reps ran out first (the number
 * printed then is a floor, not a result), 1 on a failed rep, 2 on bad usage.
 */
#include "qw4.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/stat.h>

#if defined(_WIN32)
#  include <windows.h>
#  include <tlhelp32.h>
#  include <process.h>
#  define qw4_popen  _popen
#  define qw4_pclose _pclose
#  define qw4_getpid _getpid
#  define QW4_EXE ".exe"
#else
#  include <dirent.h>
#  include <ctype.h>
#  include <unistd.h>
#  define qw4_popen  popen
#  define qw4_pclose pclose
#  define qw4_getpid getpid
#  define QW4_EXE ""
#endif

typedef struct {
    double decode;      /* tok/s, the quantity being converged */
    double prefill;     /* tok/s, reported because it shares the first rep */
    double gb_read;     /* expert bytes read, 0 when the cache is off */
    double hit_pct;     /* expert cache hit rate, -1 when the cache is off */
    double free_gb;     /* RAM available before the rep started */
    double wall_ms;
} rep_t;

/* ---- child process -------------------------------------------------------- */
/* Double-quote an argument for the shell popen() hands it to. Paths in this
 * repo have no quotes or shell metacharacters; quoting spaces is the whole
 * requirement, and a wrong guess fails loudly (the engine does not start). */
static void shq(char *dst, size_t cap, const char *src)
{
    size_t n = 0;
    if (n + 1 < cap) dst[n++] = '"';
    for (; *src && n + 2 < cap; src++) {
        if (*src == '"' || *src == '\\') { if (n + 3 < cap) dst[n++] = '\\'; }
        dst[n++] = *src;
    }
    if (n + 1 < cap) dst[n++] = '"';
    dst[n] = '\0';
}

/* Is another engine already running? A killed wrapper releases its lock while
 * its child keeps streaming weights, so the lock cannot answer this and the
 * free-RAM gate only notices once the box is already gone. On Windows a killed
 * parent does not kill the child, and on POSIX the same orphan survives a
 * killed shell. Returns the first pid found, or 0. */
static long foreign_qw4(void)
{
#if defined(_WIN32)
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    PROCESSENTRY32 pe;
    long found = 0;
    if (snap == INVALID_HANDLE_VALUE) return 0;
    pe.dwSize = sizeof(pe);
    if (Process32First(snap, &pe)) {
        do {
            if (pe.th32ProcessID != (DWORD)qw4_getpid() &&
                !_stricmp(pe.szExeFile, "qw4.exe")) { found = (long)pe.th32ProcessID; break; }
        } while (Process32Next(snap, &pe));
    }
    CloseHandle(snap);
    return found;
#else
    DIR *d = opendir("/proc");
    struct dirent *e;
    long found = 0;
    if (!d) return 0;
    while ((e = readdir(d))) {
        char path[64], comm[32];
        FILE *f;
        size_t n;
        int i, numeric = 1;
        for (i = 0; e->d_name[i]; i++)
            if (!isdigit((unsigned char)e->d_name[i])) { numeric = 0; break; }
        if (!numeric || atol(e->d_name) == (long)qw4_getpid()) continue;
        snprintf(path, sizeof(path), "/proc/%s/comm", e->d_name);
        f = fopen(path, "r");
        if (!f) continue;
        n = fread(comm, 1, sizeof(comm) - 1, f);
        fclose(f);
        comm[n] = '\0';
        if (!strncmp(comm, "qw4", 3)) { found = atol(e->d_name); break; }
    }
    closedir(d);
    return found;
#endif
}

static int have_file(const char *p)
{
    struct stat sb;
    return stat(p, &sb) == 0;
}

/* The engine and the locker next to this tool: <dir of argv[0]>/qw4[.exe]. */
static void sibling(char *dst, size_t cap, const char *argv0, const char *name)
{
    const char *slash = strrchr(argv0, '/');
    const char *bslash = strrchr(argv0, '\\');
    size_t dirlen;
    if (!slash || (bslash && bslash > slash)) slash = bslash;
    dirlen = slash ? (size_t)(slash - argv0) + 1 : 0;
    if (dirlen + strlen(name) + 1 >= cap) dirlen = 0;
    memcpy(dst, argv0, dirlen);
    snprintf(dst + dirlen, cap - dirlen, "%s", name);
}

/* Pull one number out of the engine's "label: ... (N tok/s)" line. */
static int parse_tok_s(const char *line, const char *label, double *out)
{
    const char *p = strstr(line, label);
    const char *lp;
    if (!p) return 0;
    lp = strrchr(p, '(');
    if (!lp) return 0;
    *out = strtod(lp + 1, NULL);
    return 1;
}

static void run_one(const char *cmd, rep_t *r, char *note, size_t notecap)
{
    qw4_hw hw;
    char line[1024];
    FILE *f;
    double t0;

    note[0] = '\0';
    qw4_hw_probe(&hw, NULL);
    r->free_gb = (double)hw.ram_avail_mb / 1024.0;
    r->decode = r->prefill = r->gb_read = 0.0;
    r->hit_pct = -1.0;

    t0 = qw4_time_ms();
    f = qw4_popen(cmd, "r");
    if (!f) { fprintf(stderr, "benchrun: cannot spawn the engine\n"); exit(1); }
    while (fgets(line, sizeof(line), f)) {
        double v;
        /* The locker's chatter is folded into stdout so a long wait is visible,
         * but it is not a row: keep it out of the table and report it once. */
        if (!strncmp(line, "benchlock:", 10)) {
            if (strstr(line, "waiting") && !note[0])
                snprintf(note, notecap, "waited for the machine: %.120s", line + 11);
            continue;
        }
        if (parse_tok_s(line, "decode :", &v))  r->decode = v;
        if (parse_tok_s(line, "prefill:", &v))  r->prefill = v;
        if (strstr(line, "expert cache | hit")) {
            const char *h = strstr(line, "hit");
            const char *g = strstr(line, "GB read");
            if (h) r->hit_pct = strtod(h + 3, NULL);
            if (g) {
                const char *s = g;
                while (s > line && s[-1] != '|') s--;
                r->gb_read = strtod(s, NULL);
            }
        }
    }
    if (qw4_pclose(f) != 0) {
        fprintf(stderr, "benchrun: the engine exited nonzero; that rep is not a "
                        "measurement\n");
        exit(1);
    }
    r->wall_ms = qw4_time_ms() - t0;
}

static int cmp_d(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? -1 : (x > y);
}

static double med_d(const double *v, int from, int n)
{
    double t[64];
    int i, m = 0;
    for (i = from; i < from + n && m < 64; i++) t[m++] = v[i];
    if (m == 0) return 0.0;
    qsort(t, (size_t)m, sizeof(t[0]), cmp_d);
    return (m & 1) ? t[m / 2] : 0.5 * (t[m / 2 - 1] + t[m / 2]);
}

static double median(const rep_t *r, int from, int n)
{
    double v[64];
    int i, m = 0;
    for (i = from; i < from + n && m < 64; i++) v[m++] = r[i].decode;
    if (m == 0) return 0.0;
    qsort(v, (size_t)m, sizeof(v[0]), cmp_d);
    return (m & 1) ? v[m / 2] : 0.5 * (v[m / 2 - 1] + v[m / 2]);
}

static void usage(void)
{
    fprintf(stderr,
        "usage: qw4-benchrun <model.qw4> [engine args...] [options]\n"
        "  --reps N      maximum runs (default 9)\n"
        "  --agree PCT   consecutive runs must agree within this (default 5)\n"
        "  --tail K      median of this many runs after agreement (default 3)\n"
        "  --floor PCT   an agreeing pair must also be within this much of the\n"
        "                best run, so a thrashing box cannot look converged (90)\n"
        "  --engine P    engine binary (default: qw4 next to this tool)\n"
        "  --locker P    lock wrapper (default: benchlock.sh next to the engine)\n"
        "  --no-lock     run without the machine lock (deliberate solo run)\n"
        "  --min-free GB refuse to start, and void the series, below this much\n"
        "                free RAM (default 6). --force overrides the refusal\n"
        "  --ab ENGINE2  interleaved A/B: run ENGINE2 against --engine and report\n"
        "                the paired ratio, alternating order so drift cancels\n"
        "Everything else is passed through to `qw4 run` unchanged.\n"
        "Exit 0 when the plateau was reached, 3 when --reps ran out first.\n");
}

int main(int argc, char **argv)
{
    rep_t reps[64];
    double bdec[64];
    char cmd[8192], cmd2[8192], engine[512], engine2[512], model[512], locker[512], passthru[4096];
    int ab = 0;
    int nreps = 9, tail = 3, i, at = -1, nrun = 0, no_lock = 0, have_locker, best_rep = 0;
    int force = 0, starved = 0;
    double agree = 5.0, floor = 90.0, best = 0.0, min_free = 6.0;

    if (argc < 2 || !strcmp(argv[1], "-h") || !strcmp(argv[1], "--help")) {
        usage();
        return argc < 2 ? 2 : 0;
    }

    engine2[0] = '\0';
    sibling(engine, sizeof(engine), argv[0], "qw4" QW4_EXE);
    sibling(locker, sizeof(locker), argv[0], "benchlock.sh");
    snprintf(model, sizeof(model), "%s", argv[1]);
    passthru[0] = '\0';

    /* Split our options from the engine's: everything unrecognised is the
     * engine's, in order, so a new `qw4 run` flag works here without a change. */
    for (i = 2; i < argc; i++) {
        char q[2048];
        if (!strcmp(argv[i], "--reps") && i + 1 < argc) { nreps = atoi(argv[++i]); continue; }
        if (!strcmp(argv[i], "--tail") && i + 1 < argc) { tail = atoi(argv[++i]); continue; }
        if (!strcmp(argv[i], "--agree") && i + 1 < argc) { agree = atof(argv[++i]); continue; }
        if (!strcmp(argv[i], "--floor") && i + 1 < argc) { floor = atof(argv[++i]); continue; }
        if (!strcmp(argv[i], "--engine") && i + 1 < argc) { snprintf(engine, sizeof(engine), "%s", argv[++i]); continue; }
        if (!strcmp(argv[i], "--locker") && i + 1 < argc) { snprintf(locker, sizeof(locker), "%s", argv[++i]); continue; }
        if (!strcmp(argv[i], "--no-lock")) { no_lock = 1; continue; }
        if (!strcmp(argv[i], "--force")) { force = 1; continue; }
        if (!strcmp(argv[i], "--min-free") && i + 1 < argc) { min_free = atof(argv[++i]); continue; }
        if (!strcmp(argv[i], "--ab") && i + 1 < argc) {
            snprintf(engine2, sizeof(engine2), "%s", argv[++i]);
            ab = 1;
            continue;
        }
        shq(q, sizeof(q), argv[i]);
        if (strlen(passthru) + strlen(q) + 2 < sizeof(passthru)) {
            strcat(passthru, " ");
            strcat(passthru, q);
        }
    }
    if (nreps < 3) nreps = 3;
    if (nreps > 64) nreps = 64;
    if (tail < 2) tail = 2;
    if (tail > 8) tail = 8;

    have_locker = !no_lock && have_file(locker);
    {
        char qe[1024], qe2[1024], qm[1024], ql[1024];
        shq(qe, sizeof(qe), engine);
        shq(qm, sizeof(qm), model);
        shq(ql, sizeof(ql), locker);
        if (have_locker)
            snprintf(cmd, sizeof(cmd), "sh %s %s run %s%s 2>&1", ql, qe, qm, passthru);
        else
            snprintf(cmd, sizeof(cmd), "%s run %s%s 2>&1", qe, qm, passthru);
        if (ab) {
            shq(qe2, sizeof(qe2), engine2);
            if (have_locker)
                snprintf(cmd2, sizeof(cmd2), "sh %s %s run %s%s 2>&1", ql, qe2, qm, passthru);
            else
                snprintf(cmd2, sizeof(cmd2), "%s run %s%s 2>&1", qe2, qm, passthru);
        }
    }
    if (!have_locker && !no_lock)
        fprintf(stderr, "benchrun: no %s -- running unlocked; another agent's run "
                        "will be measured as a slowdown\n", locker);

    /* Pre-flight. A rep on a box with 0.1 GB free measures the page cache
     * fighting itself: the same binary reads 1.5 tok/s there and 8.2 on a quiet
     * box. Refusing is cheaper than producing a number someone quotes. */
    {
        long stray = foreign_qw4();
        if (stray && !force) {
            fprintf(stderr, "benchrun: another engine is running (pid %ld). A killed "
                            "wrapper leaves its child streaming weights, so this is "
                            "often an orphan.\n", stray);
            fprintf(stderr, "benchrun: kill it, or pass --force to measure a "
                            "contended box deliberately.\n");
            return 5;
        }
        if (stray) fprintf(stderr, "benchrun: --force: another engine (pid %ld) is "
                                   "live; every rep below is marked.\n", stray);
    }
    {
        qw4_hw hw;
        qw4_hw_probe(&hw, NULL);
        if ((double)hw.ram_avail_mb / 1024.0 < min_free) {
            fprintf(stderr, "benchrun: %.2f GB free, below the %.1f GB floor. Another "
                            "full-model process is almost certainly live.\n",
                    (double)hw.ram_avail_mb / 1024.0, min_free);
            if (!force) {
                fprintf(stderr, "benchrun: not starting. Wait, or pass --force to "
                                "measure a contended box deliberately.\n");
                return 4;
            }
            fprintf(stderr, "benchrun: --force given; every rep below is marked.\n");
        }
    }

    if (ab) {
        /* Paired A/B. Each pair runs both engines back to back, alternating
         * which goes first, so a warming cache and a drifting clock hit both
         * sides equally -- the one A/B shape that survives a shared box. The
         * reported number is the median of the last `tail` ratios; absolute
         * tok/s is printed alongside because a ratio alone cannot tell you
         * whether the box was quiet. */
        double ratio[64], med_a, med_b, med_r;
        int rat = -1, npair = 0, from;
        printf("qw4-benchrun A/B | A %s | B %s\n", engine, engine2);
        printf("up to %d pairs, order alternates, median of the last %d\n\n", nreps, tail);
        printf(" pair        A        B      B/A\n");
        for (i = 0; i < nreps; i++) {
            char note[256];
            rep_t rb;
            note[0] = '\0';
            if ((i % 2) == 0) {
                run_one(cmd,  &reps[i], note, sizeof(note));
                if (note[0]) printf("      %s\n", note);
                note[0] = '\0';
                run_one(cmd2, &rb, note, sizeof(note));
            } else {
                run_one(cmd2, &rb, note, sizeof(note));
                if (note[0]) printf("      %s\n", note);
                note[0] = '\0';
                run_one(cmd,  &reps[i], note, sizeof(note));
            }
            if (note[0]) printf("      %s\n", note);
            npair++;
            bdec[i] = rb.decode;
            if (reps[i].free_gb < min_free || rb.free_gb < min_free) starved = 1;
            ratio[i] = reps[i].decode > 0.01 ? rb.decode / reps[i].decode : 0.0;
            printf("%5d  %8.2f %8.2f   %6.3f\n", i + 1, reps[i].decode, rb.decode, ratio[i]);
            fflush(stdout);
            if (i >= 1 && rat < 0) {
                double a = ratio[i - 1], b = ratio[i];
                double base = a > b ? a : b;
                if (base > 0.0 && fabs(a - b) / base * 100.0 <= agree) rat = i;
            }
            if (rat >= 0 && i >= rat + tail - 1) break;
        }
        if (rat < 0 || npair < rat + tail) {
            printf("\nRATIO NOT SETTLED after %d pairs (last %.3f): raise --reps.\n", npair,
                   npair > 0 ? ratio[npair - 1] : 0.0);
            return 3;
        }
        from = rat - tail + 1;
        med_r = med_d(ratio, from, tail);
        med_a = median(reps, from, tail);
        med_b = med_d(bdec, from, tail);
        printf("\npaired ratio from pair %d: median of pairs %d-%d = %.3f "
               "(%+.1f%%)\n", from + 1, from + 1, rat + 1, med_r, 100.0 * (med_r - 1.0));
        printf("absolute in the same window: A %.2f, B %.2f tok/s, free RAM %.2f GB\n",
               med_a, med_b, reps[rat].free_gb);
        if (starved)
            printf("INVALID: a run dipped below %.1f GB free; this is a cache "
                   "measurement, not an engine measurement.\n", min_free);
        return starved ? 4 : 0;
    }

    printf("qw4-benchrun | %s\n", cmd);
    printf("rule: discard until two consecutive runs agree within %.1f%%, "
           "then median of the next %d\n\n", agree, tail);
    printf(" rep   decode   prefill   readGB   hit%%   freeGB   wall\n");

    for (i = 0; i < nreps; i++) {
        char note[256];
        run_one(cmd, &reps[i], note, sizeof(note));
        nrun++;
        if (note[0]) printf("      %s\n", note);
        if (reps[i].free_gb < min_free) starved = 1;
        printf("%4d  %7.2f   %7.2f  %7.2f  %5.1f   %6.2f  %6.0fms\n",
               i + 1, reps[i].decode, reps[i].prefill, reps[i].gb_read,
               reps[i].hit_pct, reps[i].free_gb, reps[i].wall_ms);
        fflush(stdout);
        if (reps[i].decode > best) { best = reps[i].decode; best_rep = i; }
        if (i >= 1 && at < 0) {
            double a = reps[i - 1].decode, b = reps[i].decode;
            double base = a > b ? a : b;
            /* Agreement alone is not convergence. Two runs on a machine that is
             * thrashing agree with each other at 2.5 tok/s while the engine can
             * do 8, so the pair must also sit near the best run seen. */
            if (base > 0.0 && fabs(a - b) / base * 100.0 <= agree &&
                a >= best * floor / 100.0 && b >= best * floor / 100.0)
                at = i;   /* window starts here; it needs tail runs, so keep going */
        }
        if (at >= 0 && i >= at + tail - 1) break;
    }

    /* A window that was announced but never filled is not a plateau either:
     * reps 7 and 8 can agree while rep 9 -- the third of the window -- was
     * never run, and reporting the median of two would hide that. */
    if (at >= 0 && nrun < at + tail) {
        printf("\nagreement at rep %d, but the window needs %d runs and only %d "
               "were taken.\n", at + 1, tail, nrun - at);
        at = -1;
    }

    if (at < 0) {
        /* Ran out of runs before the curve flattened. Report the last window,
         * but do not call it a plateau -- that is how a cold number gets
         * published as a warm one. */
        int from = nrun - tail;
        if (from < 0) from = 0;
        printf("\nNOT CONVERGED after %d runs (last %.2f tok/s): the page cache was "
               "still filling.\n", nrun, reps[nrun - 1].decode);
        printf("median of the last %d = %.2f tok/s -- a floor, not a result. "
               "Raise --reps.\n", nrun - from, median(reps, from, nrun - from));
        return 3;
    }

    {
        int from = at, j, hi = at, lo = at;
        double med = median(reps, from, tail);
        for (j = from; j < from + tail; j++) {
            if (reps[j].decode > reps[hi].decode) hi = j;
            if (reps[j].decode < reps[lo].decode) lo = j;
        }
        printf("\nplateau from rep %d: median of reps %d-%d = %.2f tok/s "
               "(spread %.2f-%.2f, free RAM %.2f GB)\n",
               from + 1, from + 1, from + tail, med,
               reps[lo].decode, reps[hi].decode, reps[from + tail - 1].free_gb);
        if (reps[from + tail - 1].hit_pct >= 0.0)
            printf("expert cache hit %.1f%%, %.2f GB read on the last rep\n",
                   reps[from + tail - 1].hit_pct, reps[from + tail - 1].gb_read);
        /* Only worth saying when the first rep was actually cold: on a working
         * set that fits, rep 1 is already at the plateau and there is no trap. */
        if (reps[0].decode > 0.01 && med > reps[0].decode * 1.15)
            printf("rep 1 was %.2f tok/s = %.1fx of the plateau: that is the number "
                   "a cold-cache quote would have published.\n",
                   reps[0].decode, med / reps[0].decode);
        if (starved)
            printf("INVALID: at least one rep ran below %.1f GB free. This series is "
                   "a cache measurement, not an engine measurement.\n", min_free);
        if (best > med * 1.10)
            printf("NOTE best run was %.2f on rep %d, %.0f%% above this window: the box "
                   "was contended. Re-run when it is quiet.\n",
                   best, best_rep + 1, 100.0 * (best / med - 1.0));
    }

    return starved ? 4 : 0;
}
