/* Hardware probe: what is this machine actually made of. */
#include "qw4.h"
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <dirent.h>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#define QW4_X86 1
#include <cpuid.h>
#endif

#if defined(__aarch64__) || defined(__arm64__)
#define QW4_ARM 1
#if defined(__linux__)
#include <sys/auxv.h>
#endif
#endif

/* Deterministic cache parameters. Intel puts them in CPUID leaf 4; AMD uses
 * the identical layout at 0x8000001D, and some parts leave leaf 4 empty. Both
 * are tried -- see the call site.
 *
 * EAX bits 4:0 are the cache TYPE (1 data, 2 instruction, 3 unified) and bits
 * 7:5 are the LEVEL. These were originally read the other way round, so every
 * lookup missed, l1/l2/l3 stayed 0, and the planner's prefetch distance
 * silently fell back to its floor on every machine. */
static void hw_caches_x86(qw4_hw *hw, unsigned int leaf)
{
    unsigned int lvl;
    for (lvl = 0; lvl < 16; lvl++) {
        unsigned int eax, ebx, ecx, edx;
        unsigned int type, level, ways, parts, line, sets;
        uint64_t kb;
        __cpuid_count(leaf, lvl, eax, ebx, ecx, edx);
        type = eax & 0x1Fu;
        if (type == 0) break;                  /* no more caches */
        level = (eax >> 5) & 0x7u;
        ways  = ((ebx >> 22) & 0x3FFu) + 1;
        parts = ((ebx >> 12) & 0x3FFu) + 1;
        line  = (ebx & 0xFFFu) + 1;
        sets  = ecx + 1;
        kb = (uint64_t)ways * parts * line * sets / 1024u;
        if (level == 1 && type == 1)      hw->l1_kb = (int)kb;
        else if (level == 2)              hw->l2_kb = (int)kb;
        else if (level == 3)              hw->l3_kb = (int)kb;
    }
}

static void hw_cpu_x86(qw4_hw *hw)
{
#ifdef QW4_X86
    unsigned int a = 0, b = 0, c = 0, d = 0;
    unsigned int a1 = 0, b1 = 0, c1 = 0, d1 = 0;
    unsigned int eax, ebx, ecx, edx;
    char brand[64];
    int i;

    memset(brand, 0, sizeof(brand));
    for (i = 0; i < 3; i++) {
        __cpuid_count(0x80000002u + (unsigned)i, 0, eax, ebx, ecx, edx);
        memcpy(brand + i * 16 + 0, &eax, 4);
        memcpy(brand + i * 16 + 4, &ebx, 4);
        memcpy(brand + i * 16 + 8, &ecx, 4);
        memcpy(brand + i * 16 + 12, &edx, 4);
    }
    brand[63] = 0;
    {   /* trim */
        char *p = brand;
        while (*p == ' ') p++;
        snprintf(hw->cpu_brand, sizeof(hw->cpu_brand), "%s", p);
    }

    __cpuid_count(1, 0, a, b, c, d);
    hw->has_avx2 = (c & (1u << 27)) ? 1 : 0;      /* OSXSAVE+AVX gated below */
    hw->has_fma  = (c & (1u << 12)) ? 1 : 0;
    {
        /* XGETBV check that the OS saves YMM state */
        unsigned int lo = 0, hi = 0;
        int ok = 0;
#if defined(__GNUC__) || defined(__clang__)
        __asm__ volatile(".byte 0x0f,0x01,0xd0" : "=a"(lo), "=d"(hi) : "c"(0));
        ok = ((lo >> 1) & 3) == 3;
#endif
        if (!ok) { hw->has_avx2 = 0; hw->has_fma = 0; }
        __cpuid_count(7, 0, eax, ebx, ecx, edx);
        hw->has_avx2 = hw->has_avx2 && ((ebx >> 5) & 1u);
        hw->has_avx512f = (unsigned)((ebx >> 16) & 1u);
        hw->has_avx512bw = (unsigned)((ebx >> 30) & 1u);
        /* VNNI (ECX bit 11) does an 8-bit dot product per instruction. It is the
         * difference between a q8 kernel that widens bytes to dwords and then
         * converts to float, and one that accumulates in integers. Only valid
         * when AVX512F and the OS saves ZMM state. */
        hw->has_avx512_vnni = (unsigned)((ecx >> 11) & 1u);
        if ((lo & 0xE6) != 0xE6) hw->has_avx512f = 0;
        if (!hw->has_avx512f || !hw->has_avx512bw) hw->has_avx512_vnni = 0;
    }
    /* cache sizes: leaf 4 first, AMD's 0x8000001D as the fallback */
    hw_caches_x86(hw, 4);
    if (!hw->l1_kb && !hw->l2_kb && !hw->l3_kb) {
        __cpuid_count(0x80000000u, 0, eax, ebx, ecx, edx);
        if (eax >= 0x8000001Du) hw_caches_x86(hw, 0x8000001Du);
    }
    (void)a1; (void)b1; (void)c1; (void)d1;
#endif
}

static void hw_cpu_arm(qw4_hw *hw)
{
#ifdef QW4_ARM
    hw->has_neon = 1;
    snprintf(hw->cpu_brand, sizeof(hw->cpu_brand), "ARM64");
#if defined(__linux__)
    hw->has_sve = (getauxval(AT_HWCAP) & (1u << 22)) ? 1 : 0;
    {
        FILE *f = fopen("/proc/cpuinfo", "r");
        if (f) {
            char line[512];
            while (fgets(line, sizeof(line), f)) {
                if (!strncmp(line, "CPU implementer", 15)) continue;
                if (strstr(line, "CPU part") == NULL && strchr(line, ':')) {
                    const char *c = strchr(line, ':');
                    if (c && !strstr(line, "implementer") && !strstr(line, "part") &&
                        !strstr(line, "revision")) {
                        int i;
                        for (i = 0; i < (int)strlen(hw->cpu_brand); i++)
                            if (hw->cpu_brand[i] == ':') { hw->cpu_brand[i] = 0; break; }
                        if (!strcmp(hw->cpu_brand, "ARM64") && strlen(c + 2) > 2) {
                            snprintf(hw->cpu_brand, sizeof(hw->cpu_brand), "%s", c + 2);
                            hw->cpu_brand[strcspn(hw->cpu_brand, "\r\n")] = 0;
                        }
                    }
                }
            }
            fclose(f);
        }
    }
#endif
    /* Apple: use the marketing name */
#if defined(__APPLE__)
    {
        size_t len = sizeof(hw->cpu_brand);
        if (sysctlbyname("machdep.cpu.brand_string", hw->cpu_brand, &len, NULL, 0) != 0)
            snprintf(hw->cpu_brand, sizeof(hw->cpu_brand), "Apple Silicon");
    }
#endif
#else
    snprintf(hw->cpu_brand, sizeof(hw->cpu_brand), "generic");
#endif
}

static void hw_topo_ram(qw4_hw *hw)
{
#ifdef _WIN32
    MEMORYSTATUSEX ms;
    SYSTEM_INFO si;
    ms.dwLength = sizeof(ms);
    GlobalMemoryStatusEx(&ms);
    hw->ram_total_mb = (uint64_t)(ms.ullTotalPhys / (1024 * 1024));
    hw->ram_avail_mb = (uint64_t)(ms.ullAvailPhys / (1024 * 1024));
    GetSystemInfo(&si);
    hw->n_logical = (int)si.dwNumberOfProcessors;
    hw->n_physical = hw->n_logical;
    {
        DWORD len = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &len);
        if (len) {
            SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *buf = malloc(len);
            if (buf && GetLogicalProcessorInformationEx(RelationProcessorCore, buf, &len)) {
                int n = 0;
                DWORD off = 0;
                while (off < len) {
                    SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *e =
                        (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *)((char *)buf + off);
                    if (e->Relationship == RelationProcessorCore) n++;
                    off += e->Size;
                }
                if (n > 0) hw->n_physical = n;
            }
            free(buf);
        }
    }
#elif defined(__APPLE__)
    {
        uint64_t mem = 0;
        size_t len = sizeof(mem);
        if (sysctlbyname("hw.memsize", &mem, &len, NULL, 0) == 0)
            hw->ram_total_mb = mem / (1024 * 1024);
        hw->ram_avail_mb = hw->ram_total_mb * 3 / 4; /* conservative: no free-page sysctl */
        hw->n_logical = (int)sysconf(_SC_NPROCESSORS_ONLN);
        hw->n_physical = hw->n_logical;
    }
#else
    {
        long pages = sysconf(_SC_PHYS_PAGES);
        long avail = sysconf(_SC_AVPHYS_PAGES);
        long psz = sysconf(_SC_PAGESIZE);
        if (pages > 0) hw->ram_total_mb = (uint64_t)pages * (uint64_t)psz / (1024 * 1024);
        if (avail > 0) hw->ram_avail_mb = (uint64_t)avail * (uint64_t)psz / (1024 * 1024);
        hw->n_logical = (int)sysconf(_SC_NPROCESSORS_ONLN);
        hw->n_physical = hw->n_logical;
        {
            FILE *f = fopen("/proc/cpuinfo", "r");
            if (f) {
                char line[512];
                int cores = 0;
                while (fgets(line, sizeof(line), f))
                    if (!strncmp(line, "cpu cores", 9)) { cores = atoi(strchr(line, ':') + 1); break; }
                fclose(f);
                if (cores > 0) hw->n_physical = cores;
            }
        }
    }
#endif
}

static void hw_gpu(qw4_hw *hw)
{
    /* Detect an accelerator so the planner can decide whether the offload
     * (gpu_accel.c) is worth offering. Detection alone is not a decision: the
     * useful signal is how much memory the device has of its own. */
#ifdef _WIN32
    {
        /* Vulkan / D3D12 runtime presence is a decent signal of a real GPU. */
        const char *sys = getenv("SystemRoot");
        char path[512];
        snprintf(path, sizeof(path), "%s/System32/vulkan-1.dll", sys ? sys : "C:/Windows");
        FILE *f = fopen(path, "rb");
        if (f) { fclose(f); hw->gpu_present = 1; }
    }
    if (hw->gpu_present) {
        DISPLAY_DEVICEA dd;
        dd.cb = sizeof(dd);
        if (EnumDisplayDevicesA(NULL, 0, &dd, 0) && (dd.StateFlags & DISPLAY_DEVICE_ACTIVE)) {
            snprintf(hw->gpu_name, sizeof(hw->gpu_name), "%s", dd.DeviceString);
        }
        /* Device memory: Win32 has no plain query (DXGI and WMI both need COM,
         * and the probe runs before anything else), so read the display
         * driver's own 64-bit size from its device-class key. An integrated
         * part reports its small carve-out there -- 512 MB for the Radeon 780M
         * this was written on -- which is exactly the signal the planner needs
         * to tell an APU from a discrete card. Failure leaves 0 = unknown,
         * never "fits". */
        {
            HKEY k;
            if (RegOpenKeyExA(HKEY_LOCAL_MACHINE,
                    "SYSTEM\\CurrentControlSet\\Control\\Class\\"
                    "{4d36e968-e325-11ce-bfc1-08002be10318}\\0000",
                    0, KEY_QUERY_VALUE, &k) == ERROR_SUCCESS) {
                BYTE buf[8];
                DWORD type = 0, len = sizeof(buf);
                if (RegQueryValueExA(k, "HardwareInformation.qwMemorySize", NULL,
                                     &type, buf, &len) == ERROR_SUCCESS &&
                    type == REG_QWORD && len == 8) {
                    uint64_t v;
                    memcpy(&v, buf, sizeof(v));
                    hw->gpu_vram_mb = v / (1024u * 1024u);
                }
                RegCloseKey(k);
            }
        }
    }
#elif defined(__APPLE__)
    hw->gpu_present = 1;
    snprintf(hw->gpu_name, sizeof(hw->gpu_name), "Apple GPU (Metal)");
#else
    {
        DIR *d = opendir("/sys/class/drm");
        if (d) {
            struct dirent *e;
            while ((e = readdir(d))) {
                if (strncmp(e->d_name, "card", 4) == 0 && e->d_name[4] >= '0' && e->d_name[4] <= '9') {
                    char vendor[256];
                    char vpath[512];
                    FILE *f;
                    snprintf(vpath, sizeof(vpath), "/sys/class/drm/%s/device/vendor", e->d_name);
                    f = fopen(vpath, "r");
                    if (!f) continue;
                    if (!fgets(vendor, sizeof(vendor), f)) { fclose(f); continue; }
                    fclose(f);
                    hw->gpu_present = 1;
                    if (strstr(vendor, "0x10de")) snprintf(hw->gpu_name, sizeof(hw->gpu_name), "NVIDIA GPU");
                    else if (strstr(vendor, "0x1002")) snprintf(hw->gpu_name, sizeof(hw->gpu_name), "AMD GPU");
                    else if (strstr(vendor, "0x8086")) snprintf(hw->gpu_name, sizeof(hw->gpu_name), "Intel GPU");
                    break;
                }
            }
            closedir(d);
        }
        if (hw->gpu_present) {
            char bp[512];
            FILE *f;
            snprintf(bp, sizeof(bp), "/sys/class/drm/card0/device/mem_info_vram_total");
            f = fopen(bp, "r");
            if (f) {
                unsigned long long v = 0;
                if (fscanf(f, "%llu", &v) == 1) hw->gpu_vram_mb = (uint64_t)(v / (1024 * 1024));
                fclose(f);
            }
        }
    }
#endif
}

/* Is the GPU offload worth offering here?
 *
 * The backend (gpu_accel.c) uploads one dense matrix at a time and computes its
 * matvec on the device, falling back to the CPU when an upload or the driver
 * fails. That only pays on a device with memory of its own: the largest matrix
 * in this model is the 545 MB output head, and a device reporting a few hundred
 * MB is an integrated part sharing host RAM -- which the backend's header notes
 * is slower than AVX2. The 8 GB floor is a device-class line, not a measurement:
 * nothing in this tree has run on a discrete GPU. So it decides what to offer,
 * never what to claim. Override either way with QW4_GPU=1 / QW4_GPU=0. */
int qw4_hw_gpu_useful(const qw4_hw *hw)
{
    return hw->gpu_present && hw->gpu_vram_mb >= 8192 ? 1 : 0;
}

static uint64_t hw_disk_mbps(const char *path)
{
    /* Time a cold-ish sequential read of up to 32 MB of the model file.
     *
     * This measures the file, not the disk: on a 750 KB fixture the "throughput"
     * is just how fast 750 KB came back, which says nothing about how the drive
     * will behave streaming an 18 GB checkpoint. If the file is smaller than the
     * probe window the honest answer is "unknown", not a small number -- a bogus
     * number here silently steers the planner's residency decision. */
    const size_t chunk = 32u * 1024u * 1024u;
    double t0, t1;
    uint64_t read_bytes = 0;
    FILE *f;
    char *buf;
    size_t got;
    if (!path || !*path) return 0;
    f = fopen(path, "rb");
    if (!f) return 0;
    buf = (char *)malloc(chunk);
    if (!buf) { fclose(f); return 0; }
    t0 = qw4_time_ms();
    got = fread(buf, 1, chunk, f);
    t1 = qw4_time_ms();
    free(buf);
    fclose(f);
    read_bytes = (uint64_t)got;
    if (got < chunk) return 0;      /* too small to be representative */
    if (t1 <= t0) return 0;
    return (uint64_t)((double)read_bytes / 1024.0 / 1024.0 / ((t1 - t0) / 1000.0));
}

void qw4_hw_probe(qw4_hw *hw, const char *model_path)
{
    memset(hw, 0, sizeof(*hw));
#if defined(_WIN32)
    hw->os = "windows";
#elif defined(__APPLE__)
    hw->os = "macos";
#else
    hw->os = "linux";
#endif
#if defined(__x86_64__) || defined(_M_X64)
    hw->arch = "x86_64";
#elif defined(__aarch64__) || defined(__arm64__)
    hw->arch = "aarch64";
#else
    hw->arch = "unknown";
#endif
#if defined(QW4_X86)
    hw_cpu_x86(hw);
#else
    hw_cpu_arm(hw);
#endif
    hw_topo_ram(hw);
    hw_gpu(hw);
    if (!hw->n_logical) hw->n_logical = 1;
    if (!hw->n_physical) hw->n_physical = hw->n_logical;
    hw->disk_read_mbps = hw_disk_mbps(model_path);
}

void qw4_hw_print(const qw4_hw *hw, FILE *f)
{
    fprintf(f, "  os/arch      : %s / %s\n", hw->os, hw->arch);
    fprintf(f, "  cpu          : %s\n", hw->cpu_brand[0] ? hw->cpu_brand : "unknown");
    fprintf(f, "  cores        : %d physical / %d logical\n", hw->n_physical, hw->n_logical);
    fprintf(f, "  isa          : %s%s%s%s%s%s\n",
            hw->has_avx2 ? "avx2 " : "", hw->has_fma ? "fma " : "",
            hw->has_avx512f ? "avx512f " : "", hw->has_avx512bw ? "avx512bw " : "",
            hw->has_avx512_vnni ? "avx512_vnni " : "",
            hw->has_neon ? "neon " : "");
    if (hw->l1_kb || hw->l2_kb || hw->l3_kb)
        fprintf(f, "  cache        : L1 %dK  L2 %dK  L3 %dK\n", hw->l1_kb, hw->l2_kb, hw->l3_kb);
    fprintf(f, "  ram          : %llu MB total, %llu MB available\n",
            (unsigned long long)hw->ram_total_mb, (unsigned long long)hw->ram_avail_mb);
    if (hw->disk_read_mbps)
        fprintf(f, "  storage      : ~%llu MB/s sequential\n", (unsigned long long)hw->disk_read_mbps);
    fprintf(f, "  gpu          : %s%s%s", hw->gpu_present ? "yes" : "none",
            hw->gpu_name[0] ? " - " : "", hw->gpu_name);
    if (hw->gpu_present)
        fprintf(f, " (%s%llu MB device memory%s)",
                hw->gpu_vram_mb ? "" : "unknown, ",
                (unsigned long long)hw->gpu_vram_mb,
                !hw->gpu_vram_mb ? ", class unknown" :
                qw4_hw_gpu_useful(hw) ? ", discrete-class" : ", integrated");
    fprintf(f, "\n");
}
