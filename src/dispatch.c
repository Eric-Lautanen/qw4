/* Runtime ISA detection and kernel table selection.
 *
 * The ladder, fastest first:
 *   avx512      512-bit dots, 256-bit for the elementwise kernels
 *   avx2+fma    256-bit with fused multiply-add
 *   avx2        256-bit without FMA (vmulps + vaddps)
 *   sse2        128-bit; the x86-64 baseline, so every x86-64 has it
 *   scalar      portable C, always correct
 *
 * Two separate facts decide what may be used:
 *   1. what the CPU supports  (CPUID)
 *   2. what the OS has enabled (XCR0, read with XGETBV)
 * An AVX instruction faults with #UD when the OS does not save the register
 * state, so (2) gates (1): a CPU with AVX2 under an OS that never enabled
 * YMM state still has to get a working binary.
 *
 * The build defines QW4_HAVE_ASM_X86 when src/kernels_x86_64.S is part of the
 * link and QW4_HAVE_ASM_X86_FALLBACK when src/kernels_x86_fallback.S is.
 * Those are build facts, not host facts: an unknown-arch build assembles no
 * x86 kernel at all, and naming one here would break the link. The probe
 * below deliberately stays outside those guards so the planner can still
 * report what the CPU could have done.
 */
#define QW4_MATH_IMPL 1
#include "qw4.h"
#include <string.h>
#include <stdlib.h>

qw4_kernels g_kern;

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#define QW4_X86_HOST 1
#include <cpuid.h>
#if defined(__GNUC__) || defined(__clang__)
#include <xmmintrin.h>
#endif
#endif

#if defined(QW4_HAVE_ASM_X86) && defined(QW4_X86_HOST)
#define QW4_X86_KERNELS 1
#endif
#if defined(QW4_HAVE_ASM_X86_FALLBACK) && defined(QW4_X86_HOST)
#define QW4_X86_FALLBACK 1
#endif
#if defined(QW4_HAVE_ASM_ARM) && (defined(__aarch64__) || defined(__arm64__))
#define QW4_ARM_KERNELS 1
#endif

enum { T_SCALAR = 0, T_SSE2, T_AVX2, T_AVX2FMA, T_AVX512 };

/* Probed once, at init. */
static int cap_sse2, cap_avx2, cap_fma, cap_avx512f, cap_f16c;

#ifdef QW4_X86_HOST
/* XCR0 bits: 1 SSE, 2 AVX (YMM), 5 opmask, 6 ZMM_Hi256, 7 Hi16_ZMM. */
static unsigned int xcr0(void)
{
    unsigned int lo = 0, hi = 0;
#if defined(__GNUC__) || defined(__clang__)
    __asm__ volatile(".byte 0x0f,0x01,0xd0" : "=a"(lo), "=d"(hi) : "c"(0));
    return lo;
#else
    /* Without an assembler escape there is no portable way to read XCR0, so
     * claim nothing: the scalar path is correct, just slow. */
    (void)lo; (void)hi;
    return 0u;
#endif
}

static void probe_x86(void)
{
    unsigned int a = 0, b = 0, c = 0, d = 0;
    unsigned int max_leaf, xcr;
    int osxsave, ymm, zmm;
    int l1_sse2, l1_fma, l1_avx;

    __cpuid_count(1, 0, a, b, c, d);
    l1_sse2  = (d & (1u << 26)) ? 1 : 0;   /* SSE2 */
    l1_fma   = (c & (1u << 12)) ? 1 : 0;   /* FMA3 */
    cap_f16c = (c & (1u << 29)) ? 1 : 0;   /* F16C (leaf 1 ECX), gated on AVX below */
    osxsave  = (c & (1u << 27)) ? 1 : 0;   /* OSXSAVE: XGETBV is legal */
    l1_avx   = (c & (1u << 28)) ? 1 : 0;   /* AVX */
    cap_sse2 = l1_sse2;
    cap_fma  = l1_fma;

    /* XGETBV traps unless OSXSAVE is set, so it must come after. */
    xcr = osxsave ? xcr0() : 0u;
    ymm = osxsave && ((xcr & 0x6u) == 0x6u);        /* XCR0[2:1] */
    zmm = ymm && (((xcr >> 5) & 0x7u) == 0x7u);    /* XCR0[7:5] */

    max_leaf = __get_cpuid_max(0, NULL);
    if (max_leaf >= 7) {
        __cpuid_count(7, 0, a, b, c, d);
        cap_avx2    = (b & (1u << 5))  ? 1 : 0;   /* AVX2 */
        cap_avx512f = (b & (1u << 16)) ? 1 : 0;   /* AVX512F */
    }

    if (!l1_avx) { cap_avx2 = 0; cap_avx512f = 0; cap_f16c = 0; }
    if (!ymm)    { cap_avx2 = 0; cap_avx512f = 0; }              /* no YMM state */
    /* The 512-bit kernels use vfmadd231ps, so they need FMA too. */
    if (!cap_fma) cap_avx512f = 0;
    if (!zmm)     cap_avx512f = 0;
}
#endif

/* Is this rung usable here: the assembly is in the link and the CPU can run it. */
static int tier_ok(int tier)
{
    switch (tier) {
    case T_SCALAR: return 1;
    case T_SSE2:
#ifdef QW4_X86_FALLBACK
        return cap_sse2;
#else
        return 0;
#endif
    case T_AVX2:
#ifdef QW4_X86_FALLBACK
        return cap_avx2;
#else
        return 0;
#endif
    case T_AVX2FMA:
#ifdef QW4_X86_KERNELS
        return cap_avx2 && cap_fma;
#else
        return 0;
#endif
    case T_AVX512:
#ifdef QW4_X86_KERNELS
        return cap_avx512f;
#else
        return 0;
#endif
    default: return 0;
    }
}

static void select_tier(int tier)
{
    switch (tier) {
#ifdef QW4_X86_KERNELS
    case T_AVX512:
        g_kern.dot_f32 = qw4_dot_f32_avx512;
        g_kern.dot_q8  = qw4_dot_q8_avx512;
        g_kern.dot_q4  = qw4_dot_q4_avx512;
        g_kern.dot_q8h = cap_f16c ? qw4_dot_q8h_avx512 : qw4_dot_q8h_scalar;
        g_kern.dot_q4h = cap_f16c ? qw4_dot_q4h_avx512 : qw4_dot_q4h_scalar;
        g_kern.dot_f16 = cap_f16c ? qw4_dot_f16_avx512 : qw4_dot_f16_scalar;
        g_kern.vaxpy_f16 = cap_f16c ? qw4_vaxpy_f16_avx512 : qw4_vaxpy_f16_scalar;
        /* No 512-bit twin for the elementwise kernels; the 256-bit ones are
         * already the wide path and the AVX-to-AVX transition is free. */
        g_kern.rmsnorm   = qw4_rmsnorm_avx2;
        g_kern.vec_add   = qw4_vec_add_avx2;
        g_kern.vec_scale = qw4_vec_scale_avx2;
        g_kern.vec_sigmoid = qw4_vec_sigmoid_avx2;
        g_kern.vec_silu    = qw4_vec_silu_avx2;
        g_kern.vec_axpy    = qw4_vec_axpy_avx2;
        g_kern.isa = "avx512";
        break;
    case T_AVX2FMA:
        g_kern.dot_f32   = qw4_dot_f32_avx2;
        g_kern.dot_q8    = qw4_dot_q8_avx2;
        g_kern.dot_q4    = qw4_dot_q4_avx2;
        g_kern.dot_q8h   = cap_f16c ? qw4_dot_q8h_avx2 : qw4_dot_q8h_scalar;
        g_kern.dot_q4h   = cap_f16c ? qw4_dot_q4h_avx2 : qw4_dot_q4h_scalar;
        g_kern.dot_f16   = cap_f16c ? qw4_dot_f16_avx2 : qw4_dot_f16_scalar;
        g_kern.vaxpy_f16 = cap_f16c ? qw4_vaxpy_f16_avx2 : qw4_vaxpy_f16_scalar;
        g_kern.rmsnorm   = qw4_rmsnorm_avx2;
        g_kern.vec_add   = qw4_vec_add_avx2;
        g_kern.vec_scale = qw4_vec_scale_avx2;
        g_kern.vec_sigmoid = qw4_vec_sigmoid_avx2;
        g_kern.vec_silu    = qw4_vec_silu_avx2;
        g_kern.vec_axpy    = qw4_vec_axpy_avx2;
        g_kern.isa = "avx2+fma";
        break;
#endif
#ifdef QW4_X86_FALLBACK
    case T_AVX2:
        g_kern.dot_f32   = qw4_dot_f32_avx2_nofma;
        g_kern.dot_q8    = qw4_dot_q8_avx2_nofma;
        g_kern.dot_q4    = qw4_dot_q4_avx2_nofma;
        g_kern.dot_q8h   = cap_f16c ? qw4_dot_q8h_avx2_nofma : qw4_dot_q8h_scalar;
        g_kern.dot_q4h   = cap_f16c ? qw4_dot_q4h_avx2_nofma : qw4_dot_q4h_scalar;
        g_kern.dot_f16   = cap_f16c ? qw4_dot_f16_avx2_nofma : qw4_dot_f16_scalar;
        g_kern.vaxpy_f16 = cap_f16c ? qw4_vaxpy_f16_avx2_nofma : qw4_vaxpy_f16_scalar;
        g_kern.rmsnorm   = qw4_rmsnorm_avx2_nofma;
        /* These two never used a fused multiply-add, so the FMA build of
         * them is the same code. */
        g_kern.vec_add   = qw4_vec_add_avx2;
        g_kern.vec_scale = qw4_vec_scale_avx2;
        g_kern.isa = "avx2";
        break;
    case T_SSE2:
        g_kern.dot_f32   = qw4_dot_f32_sse2;
        g_kern.dot_q8    = qw4_dot_q8_sse2;
        g_kern.dot_q4    = qw4_dot_q4_sse2;
        /* No SSE2 f16 asm (vcvtph2ps needs AVX+F16C): scalar twins (R3 degrade). */
        g_kern.dot_q8h   = qw4_dot_q8h_scalar;
        g_kern.dot_q4h   = qw4_dot_q4h_scalar;
        g_kern.dot_f16   = qw4_dot_f16_scalar;
        g_kern.vaxpy_f16 = qw4_vaxpy_f16_scalar;
        g_kern.rmsnorm   = qw4_rmsnorm_sse2;
        g_kern.vec_add   = qw4_vec_add_sse2;
        g_kern.vec_scale = qw4_vec_scale_sse2;
        g_kern.vec_sigmoid = qw4_vec_sigmoid_sse2;
        g_kern.vec_silu    = qw4_vec_silu_sse2;
        g_kern.vec_axpy    = qw4_vec_axpy_sse2;
        g_kern.isa = "sse2";
        break;
#endif
    default:
        g_kern.dot_f32   = qw4_dot_f32_scalar;
        g_kern.dot_q8    = qw4_dot_q8_scalar;
        g_kern.dot_q4    = qw4_dot_q4_scalar;
        g_kern.dot_q8h   = qw4_dot_q8h_scalar;
        g_kern.dot_q4h   = qw4_dot_q4h_scalar;
        g_kern.dot_f16   = qw4_dot_f16_scalar;
        g_kern.vaxpy_f16 = qw4_vaxpy_f16_scalar;
        g_kern.rmsnorm   = qw4_rmsnorm_scalar;
        g_kern.vec_add   = qw4_vec_add_scalar;
        g_kern.vec_scale = qw4_vec_scale_scalar;
        g_kern.vec_sigmoid = qw4_vec_sigmoid_scalar;
        g_kern.vec_silu    = qw4_vec_silu_scalar;
        g_kern.vec_axpy    = qw4_vec_axpy_scalar;
        g_kern.isa = "scalar";
        break;
    }
}

/* ---- pick the rung that is actually fastest here -------------------------
 * AVX-512 is not automatically the best thing available, and CPUID cannot
 * tell you. Zen 4 executes 512-bit instructions on a double-pumped 256-bit
 * unit and drops the core clock while it does, so on paper the wider
 * registers cost more than they save. Measured, the opposite: the quantised
 * dot kernels are load bound, not arithmetic bound, and the 512-bit form
 * pulls 16 bytes per load where the 256-bit one pulls 8, so it issues half
 * the memory operations for the same bytes and comes out ahead by ~20% on
 * q4. Zen 5 and the Intel server parts have real 512-bit units and win
 * further. A vendor table goes stale with every microarchitecture, so
 * measure instead of believing either the table or the folklore.
 *
 * The measurement has to look like the real workload or it answers the wrong
 * question. The engine streams expert weights out of RAM once per token
 * while the activation vector stays in L1, so the benchmark does the same:
 * a small activation reused against a weight buffer several times the size
 * of the last level cache. Timing a dot that fits in L2 would measure the
 * wrong bottleneck entirely.
 *
 * The two candidates are measured in the same time window, alternating. One
 * after the other does not work: a 512-bit instruction can leave the core
 * clock reduced for a while, so whichever candidate runs first looks faster
 * than it is. That bias is not theoretical, it is what made two of us
 * measure opposite answers from the same binary.
 *
 * AVX-512 has to be clearly faster to be chosen. A tie keeps the older path,
 * which is the better exercised one and the one the baseline was measured on.
 */
#define QW4_TUNE_ACT   2048              /* activations: 8 KB, stays in L1 */
#define QW4_TUNE_MIN   (32u << 20)       /* weights: at least this much */
#define QW4_TUNE_MAX   (128u << 20)      /* and never more than this */

static float qw4_tune_x[QW4_TUNE_ACT];

/* The weight stream has to be bigger than the last level cache, otherwise the
 * measurement lands in the cache and answers the wrong question: the engine
 * streams expert weights out of RAM once per token, so the tier has to be
 * chosen in that regime. */
static size_t tune_bytes(void)
{
    qw4_hw hw;
    size_t want = QW4_TUNE_MIN;
    memset(&hw, 0, sizeof(hw));
    qw4_hw_probe(&hw, NULL);
    if (hw.l3_kb > 0) {
        want = (size_t)hw.l3_kb * 1024u * 2u;
        if (want < QW4_TUNE_MIN) want = QW4_TUNE_MIN;
        if (want > QW4_TUNE_MAX) want = QW4_TUNE_MAX;
    }
    return want;
}

static void tune_fill(uint8_t *w, size_t nbytes, int use_q4)
{
    size_t blk = use_q4 ? QT_Q4_BYTES : QT_Q8_BYTES;
    size_t nb = nbytes / blk, b, i;
    uint64_t s = 0x9E3779B97F4A7C15ULL;
    float d = 0.01f;                     /* a sane scale: no denormals */
    for (b = 0; b < nb; b++) {
        uint8_t *p = w + b * blk;
        memcpy(p, &d, 4);
        for (i = 4; i < blk; i++) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            p[i] = (uint8_t)(s >> 33);
        }
    }
}

/* Milliseconds for one pass over the whole weight buffer. */
static double tune_once(const uint8_t *w, size_t nbytes, int use_q4)
{
    size_t blk = use_q4 ? QT_Q4_BYTES : QT_Q8_BYTES;
    size_t step = (size_t)(QW4_TUNE_ACT / 32) * blk;
    size_t ncalls = nbytes / step, i;
    double t0 = qw4_time_ms(), t1;
    for (i = 0; i < ncalls; i++) {
        if (use_q4) g_kern.dot_q4(qw4_tune_x, w + i * step, QW4_TUNE_ACT);
        else        g_kern.dot_q8(qw4_tune_x, w + i * step, QW4_TUNE_ACT);
    }
    t1 = qw4_time_ms();
    return t1 - t0;
}

/* The two candidates are measured in the same time window, alternating, and
 * the order flips every round. Measuring them one after the other does not
 * work: a 512-bit instruction can leave the core clock reduced for a while,
 * so whichever candidate runs first looks faster than it is. */
static int pick_by_measurement(void)
{
    size_t nbytes = tune_bytes();
    uint8_t *w = (uint8_t *)malloc(nbytes);
    double sum512 = 0.0, sum2 = 0.0;
    int use_q4, round;
    if (!w) return T_AVX512;             /* cannot measure: take the widest rung */
    for (use_q4 = 1; use_q4 >= 0; use_q4--) {
        tune_fill(w, nbytes, use_q4);
        for (round = 0; round < 4; round++) {
            double a, b;
            if (round & 1) {
                select_tier(T_AVX2FMA); b = tune_once(w, nbytes, use_q4);
                select_tier(T_AVX512);  a = tune_once(w, nbytes, use_q4);
            } else {
                select_tier(T_AVX512);  a = tune_once(w, nbytes, use_q4);
                select_tier(T_AVX2FMA); b = tune_once(w, nbytes, use_q4);
            }
            sum512 += a;
            sum2 += b;
        }
    }
    free(w);
    /* 5% margin: below that the two are the same and the older path wins. */
    return (sum512 * 0.95 < sum2) ? T_AVX512 : T_AVX2FMA;
}

void qw4_kernels_init(void)
{
    int tier = T_SCALAR;

#if defined(QW4_X86_HOST) && (defined(__GNUC__) || defined(__clang__))
    /* FTZ (bit 15) + DAZ (bit 6): the residual path accumulates f32 values that
     * can underflow to denormals, and every one of those costs a microcode trap
     * on this class of core. Set once here, before any kernel runs. */
    _mm_setcsr(_mm_getcsr() | 0x8040);
#endif

    g_kern.dot_f32   = qw4_dot_f32_scalar;
    g_kern.dot_q8    = qw4_dot_q8_scalar;
    g_kern.dot_q4    = qw4_dot_q4_scalar;
    /* f16-scale defaults are the scalar twins; select_tier replaces them
     * with the asm variants on F16C tiers (stage 2). */
    g_kern.dot_q8h   = qw4_dot_q8h_scalar;
    g_kern.dot_q4h   = qw4_dot_q4h_scalar;
    g_kern.dot_f16   = qw4_dot_f16_scalar;
    g_kern.vaxpy_f16 = qw4_vaxpy_f16_scalar;
    g_kern.rmsnorm   = qw4_rmsnorm_scalar;
    g_kern.vec_add   = qw4_vec_add_scalar;
    g_kern.vec_scale = qw4_vec_scale_scalar;
    g_kern.vec_sigmoid = qw4_vec_sigmoid_scalar;
    g_kern.vec_silu    = qw4_vec_silu_scalar;
    g_kern.vec_axpy    = qw4_vec_axpy_scalar;
    g_kern.isa       = "scalar";

#ifdef QW4_X86_HOST
    probe_x86();
    if (tier_ok(T_AVX512) && tier_ok(T_AVX2FMA)) tier = pick_by_measurement();
    else if (tier_ok(T_AVX512)) tier = T_AVX512;
    else if (tier_ok(T_AVX2FMA)) tier = T_AVX2FMA;
    else if (tier_ok(T_AVX2)) tier = T_AVX2;
    else if (tier_ok(T_SSE2)) tier = T_SSE2;
#endif

    select_tier(tier);

#ifdef QW4_ARM_KERNELS
    /* NEON is part of the AArch64 baseline, so there is nothing to probe. */
    g_kern.dot_f32   = qw4_dot_f32_neon;
    g_kern.dot_q8    = qw4_dot_q8_neon;
    g_kern.dot_q4    = qw4_dot_q4_neon;
    g_kern.rmsnorm   = qw4_rmsnorm_neon;
    g_kern.vec_add   = qw4_vec_add_neon;
    g_kern.vec_scale = qw4_vec_scale_neon;
    g_kern.vec_sigmoid = qw4_vec_sigmoid_neon;
    g_kern.vec_silu    = qw4_vec_silu_neon;
    g_kern.vec_axpy    = qw4_vec_axpy_neon;
    g_kern.isa = "neon";
#endif
}

/* Force a rung. Used by the selftest to compare every tier against the
 * scalar reference, and by `bench --isa=` to time one rung on purpose.
 * Returns 0 on success, -1 when that rung is not available here. */
int qw4_kernels_select(const char *isa)
{
    int tier;
    if (!isa || !isa[0]) return -1;
    if (!strcmp(isa, "scalar")) tier = T_SCALAR;
    else if (!strcmp(isa, "sse2")) tier = T_SSE2;
    else if (!strcmp(isa, "avx2")) tier = T_AVX2;
    else if (!strcmp(isa, "avx2+fma")) tier = T_AVX2FMA;
    else if (!strcmp(isa, "avx512")) tier = T_AVX512;
    else return -1;
    if (!tier_ok(tier)) return -1;
    select_tier(tier);
    return 0;
}
