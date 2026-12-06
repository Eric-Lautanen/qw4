/* sysguard-launch: run a command under a hard process-memory ceiling.
 *
 * Why this exists (2026-12-06): a python quality-sim allocated 7.9 GB
 * resident in full-tensor float64 copies and locked a 15.6 GB laptop
 * solid. Cooperative chunk checks catch slow growth; this launcher is
 * the guarantee underneath them - the child cannot cross the ceiling
 * no matter what it allocates between two checks, on either platform:
 *
 *   Windows  a job object with JOB_OBJECT_LIMIT_PROCESS_MEMORY and
 *            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, child created
 *            suspended, assigned, then resumed (so the limit is in
 *            force before the first allocation).
 *   POSIX    setrlimit(RLIMIT_AS) and PR_SET_PDEATHSIG in the child
 *            before exec.
 *
 * Default ceiling is 0.5 * total RAM; --max-mem-gb N overrides.
 *
 * The tree dies with the launcher, on purpose. A wrapper that is killed
 * (a harness timeout, a Ctrl-C, a shell that exits) releases whatever
 * lock it held, and without KILL_ON_JOB_CLOSE / PDEATHSIG its child
 * keeps running while every other agent believes the machine is free -
 * that cost the room nine minutes of measurements against a box that
 * was already gone. Killing the child is the lesser failure: a dead run
 * is visible, an orphan is not.
 *
 * Two limits worth stating, because the names over-promise:
 *   - JOB_OBJECT_LIMIT_PROCESS_MEMORY is per PROCESS commit, not a cap
 *     on the tree. A child that forks N grandchildren gets N ceilings,
 *     so the tree can still total more than --max-mem-gb. It bounds the
 *     one big allocation, which is the case it was built for.
 *   - AssignProcessToJobObject fails on a process already inside a
 *     non-breakaway job. On Win8+ nested jobs make this rare, but under
 *     a scheduler or a service it is reachable, and the failure is loud
 *     on purpose rather than silently unguarded.
 * Exit status is the child's. On Windows a breach surfaces as failed
 * allocations in the child (malloc NULL / MemoryError), which is the
 * point: opaque-but-bounded beats an upright-locked laptop. Harnesses
 * that check free memory between chunks usually exit 75 cleanly long
 * before the ceiling speaks; the ceiling is for the one big
 * allocation between two checks.
 *
 * Usage: qw4-sysguard-launch [--max-mem-gb N] -- <command...>
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/prctl.h>
#endif
#endif

static double total_ram_gb(void)
{
#ifdef _WIN32
    MEMORYSTATUSEX ms;
    memset(&ms, 0, sizeof(ms));
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms) && ms.ullTotalPhys)
        return (double)ms.ullTotalPhys / 1073741824.0;
#else
    long pages = sysconf(_SC_PHYS_PAGES);
    long psz = sysconf(_SC_PAGESIZE);
    if (pages > 0 && psz > 0)
        return (double)pages * (double)psz / 1073741824.0;
#endif
    return 0.0;
}

#ifdef _WIN32
static char *join_quoted(int argc, char **argv)
{
    size_t cap = 64, len = 0;
    char *out = (char *)malloc(cap);
    int i;
    if (!out) return NULL;
    out[0] = 0;
    for (i = 0; i < argc; i++) {
        const char *a = argv[i];
        size_t need = strlen(a) + 3;
        if (len + need + 1 > cap) {
            char *ns;
            while (len + need + 1 > cap) cap *= 2;
            ns = (char *)realloc(out, cap);
            if (!ns) { free(out); return NULL; }
            out = ns;
        }
        if (i) out[len++] = ' ';
        if (strchr(a, ' ') || strchr(a, '"')) {
            const char *p;
            out[len++] = '"';
            for (p = a; *p; p++) {
                if (*p == '"') out[len++] = '\\';
                out[len++] = *p;
            }
            out[len++] = '"';
        } else {
            memcpy(out + len, a, strlen(a));
            len += strlen(a);
        }
        out[len] = 0;
    }
    return out;
}

int main(int argc, char **argv)
{
    double total = total_ram_gb();
    double cap_gb = total > 0 ? 0.5 * total : 4.0;
    uint64_t cap_bytes;
    STARTUPINFOA si;
    PROCESS_INFORMATION pi;
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION li;
    HANDLE job;
    char *cmdline;
    DWORD code = 1;
    int i = 1;

    if (i < argc && !strcmp(argv[i], "--max-mem-gb")) {
        if (i + 1 >= argc) { fprintf(stderr, "sysguard-launch: --max-mem-gb needs a value\n"); return 2; }
        cap_gb = atof(argv[i + 1]);
        i += 2;
    }
    if (i < argc && !strcmp(argv[i], "--")) i++;
    if (i >= argc) {
        fprintf(stderr, "usage: qw4-sysguard-launch [--max-mem-gb N] -- <command...>\n");
        return 2;
    }
    if (cap_gb <= 0) { fprintf(stderr, "sysguard-launch: ceiling must be positive\n"); return 2; }
    cap_bytes = (uint64_t)(cap_gb * 1073741824.0);

    job = CreateJobObjectA(NULL, NULL);
    if (!job) { fprintf(stderr, "sysguard-launch: CreateJobObject failed (%lu)\n", GetLastError()); return 2; }
    memset(&li, 0, sizeof(li));
    li.BasicLimitInformation.LimitFlags =
        JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    li.ProcessMemoryLimit = (SIZE_T)cap_bytes;
    if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &li, sizeof(li))) {
        fprintf(stderr, "sysguard-launch: SetInformationJobObject failed (%lu)\n", GetLastError());
        CloseHandle(job);
        return 2;
    }

    cmdline = join_quoted(argc - i, argv + i);
    if (!cmdline) { fprintf(stderr, "sysguard-launch: out of memory building command line\n"); CloseHandle(job); return 2; }

    memset(&si, 0, sizeof(si));
    si.cb = sizeof(si);
    memset(&pi, 0, sizeof(pi));
    fprintf(stderr, "sysguard-launch: ceiling %.2f GB (%.0f%% of %.2f GB RAM) for: %s\n",
            cap_gb, total > 0 ? 100.0 * cap_gb / total : 0.0, total, cmdline);
    if (!CreateProcessA(NULL, cmdline, NULL, NULL, FALSE, CREATE_SUSPENDED, NULL, NULL, &si, &pi)) {
        fprintf(stderr, "sysguard-launch: CreateProcess failed (%lu)\n", GetLastError());
        free(cmdline);
        CloseHandle(job);
        return 2;
    }
    free(cmdline);
    if (!AssignProcessToJobObject(job, pi.hProcess)) {
        fprintf(stderr, "sysguard-launch: AssignProcessToJobObject failed (%lu)\n", GetLastError());
        TerminateProcess(pi.hProcess, 2);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        CloseHandle(job);
        return 2;
    }
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    WaitForSingleObject(pi.hProcess, INFINITE);
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);
    CloseHandle(job);
    return (int)code;
}

#else /* POSIX */

int main(int argc, char **argv)
{
    double total = total_ram_gb();
    double cap_gb = total > 0 ? 0.5 * total : 4.0;
    rlim_t cap_bytes;
    pid_t pid;
    int i = 1, st;

    if (i < argc && !strcmp(argv[i], "--max-mem-gb")) {
        if (i + 1 >= argc) { fprintf(stderr, "sysguard-launch: --max-mem-gb needs a value\n"); return 2; }
        cap_gb = atof(argv[i + 1]);
        i += 2;
    }
    if (i < argc && !strcmp(argv[i], "--")) i++;
    if (i >= argc) {
        fprintf(stderr, "usage: qw4-sysguard-launch [--max-mem-gb N] -- <command...>\n");
        return 2;
    }
    if (cap_gb <= 0) { fprintf(stderr, "sysguard-launch: ceiling must be positive\n"); return 2; }
    cap_bytes = (rlim_t)(cap_gb * 1073741824.0);

    fprintf(stderr, "sysguard-launch: ceiling %.2f GB (%.0f%% of %.2f GB RAM) for: %s\n",
            cap_gb, total > 0 ? 100.0 * cap_gb / total : 0.0, total, argv[i]);
    pid = fork();
    if (pid < 0) { perror("sysguard-launch: fork"); return 2; }
    if (pid == 0) {
        struct rlimit rl;
#if defined(__linux__)
        /* The job-object flag's POSIX twin. Without it a killed launcher
         * leaves the child running and the machine looks free to everyone
         * else. The getppid() re-check closes the race where the parent was
         * already gone before prctl ran. */
        {
            pid_t parent = getppid();
            if (prctl(PR_SET_PDEATHSIG, SIGKILL) != 0)
                perror("sysguard-launch: prctl(PR_SET_PDEATHSIG)");
            if (getppid() != parent) _exit(2);
        }
#endif
        rl.rlim_cur = cap_bytes;
        rl.rlim_max = cap_bytes;
        if (setrlimit(RLIMIT_AS, &rl) != 0) {
            fprintf(stderr, "sysguard-launch: setrlimit failed\n");
            _exit(2);
        }
        execvp(argv[i], argv + i);
        perror("sysguard-launch: exec");
        _exit(2);
    }
    if (waitpid(pid, &st, 0) < 0) { perror("sysguard-launch: waitpid"); return 2; }
    if (WIFEXITED(st)) return WEXITSTATUS(st);
    if (WIFSIGNALED(st)) return 128 + WTERMSIG(st);
    return 2;
}

#endif
