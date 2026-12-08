/* Tier selftest: every rung of the ISA ladder against the scalar reference.
 *
 * The scalar C kernels in kernels_scalar.c are the oracle. Each assembly
 * tier has to reproduce them, not just the one the dispatcher happened to
 * pick on this machine: a tier that is wrong on some other CPU is worse than
 * a tier that does not exist, because the dispatcher will choose it there.
 *
 * The contract every dot kernel has to honour is in the header comment of
 * the assembly: the quantised dots assume n is a multiple of 32, because the
 * container guarantees it. The lengths below respect that; the f32 and
 * elementwise paths are tested on odd lengths too, because those kernels
 * handle a tail.
 *
 * Comparisons are tolerance-based, NOT bit-exact: cmp_rel/cmp_arr allow
 * 1e-4 relative to |want| with a 1e-4 absolute floor. That tolerance is
 * part of the contract, not slack: the quantised dots tree-sum their four
 * per-block products and apply the block scale once, so their rounding
 * differs from the scalar oracle at ulp level (worst observed: 9.2e-05
 * absolute on AVX-512 dots at n=1024). Tightening a kernel's summation
 * order must stay inside this bound consciously, not by loosening it.
 */
#define QW4_MATH_IMPL 1
#include "qw4.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>

static uint64_t rs = 0x243F6A8885A308D3ULL;

static float rnd(void)
{
    rs = rs * 6364136223846793005ULL + 1442695040888963407ULL;
    return (float)((rs >> 33) & 0xFFFFFF) / 8388608.0f - 1.0f;
}

static int cmp_rel(const char *isa, const char *op, float got, float want)
{
    float d = got - want;
    float a = d < 0.0f ? -d : d;
    float m = want < 0.0f ? -want : want;
    float tol = 1e-4f * (m > 1.0f ? m : 1.0f);
    if (a <= tol) return 0;
    printf("  FAIL %-9s %-9s diff %.3e > %.3e (got %.7g want %.7g)\n",
           isa, op, a, tol, (double)got, (double)want);
    return 1;
}

static int cmp_arr(const char *isa, const char *op, const float *got,
                   const float *want, int n)
{
    int i, bad = 0;
    for (i = 0; i < n; i++) {
        float d = got[i] - want[i];
        float a = d < 0.0f ? -d : d;
        float m = want[i] < 0.0f ? -want[i] : want[i];
        float tol = 1e-4f * (m > 1.0f ? m : 1.0f);
        if (a > tol) {
            printf("  FAIL %-9s %-9s at %d diff %.3e > %.3e (got %.7g want %.7g)\n",
                   isa, op, i, a, tol, (double)got[i], (double)want[i]);
            bad = 1;
            break;
        }
    }
    return bad;
}

/* Build a Q8 block: {f32 d; int8 q[32]} with d = amax/127. */
static void make_q8(uint8_t *blk, const float *src)
{
    float amax = 0.0f, d;
    int j;
    for (j = 0; j < 32; j++) {
        float v = src[j];
        if (v < 0) v = -v;
        if (v > amax) amax = v;
    }
    d = amax / 127.0f;
    if (d == 0.0f) d = 1e-8f;
    memcpy(blk, &d, 4);
    for (j = 0; j < 32; j++) {
        int q = (int)(src[j] / d + (src[j] >= 0 ? 0.5f : -0.5f));
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        ((int8_t *)(blk + 4))[j] = (int8_t)q;
    }
}

/* Build a Q4 block: {f32 d; u8 q[16]}, element j in the low nibble of byte j
 * and element j+16 in the high nibble. */
static void make_q4(uint8_t *blk, const float *src)
{
    float amax = 0.0f, d;
    int j;
    for (j = 0; j < 32; j++) {
        float v = src[j];
        if (v < 0) v = -v;
        if (v > amax) amax = v;
    }
    d = amax / 7.0f;
    if (d == 0.0f) d = 1e-8f;
    memcpy(blk, &d, 4);
    for (j = 0; j < 16; j++) {
        int lo = (int)(src[j] / d + 0.5f);
        int hi = (int)(src[j + 16] / d + 0.5f);
        if (lo > 7) lo = 7;
        if (lo < -8) lo = -8;
        if (hi > 7) hi = 7;
        if (hi < -8) hi = -8;
        blk[4 + j] = (uint8_t)((lo + 8) | ((hi + 8) << 4));
    }
}

/* Compare one tier against the scalar oracle. Returns the failure count. */
static int check_tier(const char *isa)
{
    static const int lens[] = { 32, 64, 256, 1024 };
    /* Odd/tail lengths for the elementwise kernels. 5 and 6 matter: they
     * are the smallest sizes where a vector loop ran AND a scalar tail
     * remains, the class that hid the NEON rmsnorm reduction bug. */
    static const int lens_odd[] = { 1, 2, 3, 5, 6, 7, 17, 33, 100, 1024 };
    const int nmax = 1024;
    float *a, *b, *w, *ref, *out;
    uint8_t *q8, *q4, *q8h, *q4h;
    uint16_t *f16b;
    int li, fails = 0, i;

    /* +3 floats of pad so the misaligned pass below can offset every
     * buffer by 1..3 floats (4, 8, 12 bytes) without running off the end. */
    a   = (float *)malloc((size_t)(nmax + 3) * sizeof(float));
    b   = (float *)malloc((size_t)(nmax + 3) * sizeof(float));
    w   = (float *)malloc((size_t)(nmax + 3) * sizeof(float));
    ref = (float *)malloc((size_t)(nmax + 3) * sizeof(float));
    out = (float *)malloc((size_t)(nmax + 3) * sizeof(float));
    q8  = (uint8_t *)malloc((size_t)(nmax / 32) * QT_Q8_BYTES);
    q4  = (uint8_t *)malloc((size_t)(nmax / 32) * QT_Q4_BYTES);
    q8h = (uint8_t *)malloc((size_t)(nmax / 32) * QT_Q8H_BYTES);
    q4h = (uint8_t *)malloc((size_t)(nmax / 32) * QT_Q4H_BYTES);
    f16b = (uint16_t *)malloc((size_t)nmax * sizeof(uint16_t));
    if (!a || !b || !w || !ref || !out || !q8 || !q4 || !q8h || !q4h || !f16b) {
        printf("  FAIL %-9s out of memory\n", isa);
        free(a); free(b); free(w); free(ref); free(out); free(q8); free(q4); free(q8h); free(q4h); free(f16b);
        return 1;
    }
    for (i = 0; i < nmax; i++)
        f16b[i] = (uint16_t)(((8 + (int)(rnd() * 7.0f + 7.0f)) << 10) |
                             ((int)(rnd() * 512.0f + 512.0f) & 0x3FF));
    for (i = 0; i < nmax; i++) {
        a[i] = rnd();
        b[i] = rnd();
        w[i] = 0.5f + 0.5f * rnd();
    }
    for (i = 0; i < nmax / 32; i++) {
        uint16_t sh = 0x3400; /* fp16 0.25, exact */
        int j;
        make_q8(q8 + (size_t)i * QT_Q8_BYTES, b + (size_t)i * 32);
        make_q4(q4 + (size_t)i * QT_Q4_BYTES, b + (size_t)i * 32);
        memcpy(q8h + (size_t)i * QT_Q8H_BYTES, &sh, 2);
        memcpy(q4h + (size_t)i * QT_Q4H_BYTES, &sh, 2);
        for (j = 0; j < 32; j++)
            ((int8_t *)(q8h + (size_t)i * QT_Q8H_BYTES + 2))[j] = (int8_t)(int)(rnd() * 64.0f);
        for (j = 0; j < 16; j++)
            q4h[(size_t)i * QT_Q4H_BYTES + 2 + j] = (uint8_t)(uint32_t)(rnd() * 128.0f + 128.0f);
    }

    for (li = 0; li < (int)(sizeof(lens) / sizeof(lens[0])); li++) {
        int n = lens[li];
        fails += cmp_rel(isa, "dot_f32", g_kern.dot_f32(a, b, n),
                         qw4_dot_f32_scalar(a, b, n));
        fails += cmp_rel(isa, "dot_q8", g_kern.dot_q8(a, q8, n),
                         qw4_dot_q8_scalar(a, q8, n));
        fails += cmp_rel(isa, "dot_q4", g_kern.dot_q4(a, q4, n),
                         qw4_dot_q4_scalar(a, q4, n));
        fails += cmp_rel(isa, "dot_q8h", g_kern.dot_q8h(a, q8h, n),
                         qw4_dot_q8h_scalar(a, q8h, n));
        fails += cmp_rel(isa, "dot_q4h", g_kern.dot_q4h(a, q4h, n),
                         qw4_dot_q4h_scalar(a, q4h, n));
        fails += cmp_rel(isa, "dot_f16", g_kern.dot_f16(a, f16b, n),
                         qw4_dot_f16_scalar(a, f16b, n));
        memcpy(out, w, (size_t)n * sizeof(float));
        memcpy(ref, w, (size_t)n * sizeof(float));
        qw4_vaxpy_f16_scalar(ref, 0.75f, f16b, n);
        g_kern.vaxpy_f16(out, 0.75f, f16b, n);
        /* bitwise, not tolerance: f16->f32 conversion is exact and the asm
         * uses mul+add (no FMA contraction), so every tier must match the
         * scalar oracle bit for bit (savant #2277) */
        if (memcmp(out, ref, (size_t)n * sizeof(float)) != 0) {
            int fi;
            for (fi = 0; fi < n; fi++) if (memcmp(out + fi, ref + fi, 4) != 0) break;
            printf("  FAIL %-9s vaxpy_f16 not bitwise at %d (got %.9g want %.9g)\n",
                   isa, fi, (double)out[fi], (double)ref[fi]);
            fails++;
        }
    }
    /* Exact subset, same tier (auditor #2025, savant #2039): where this
     * tier's f16 kernels are asm, they must be BIT-IDENTICAL to the
     * tier's f32-scale asm on identical payloads when the scale is
     * exact in f16 (0.25 here: fp16 0x3400). The asm mirrors the f32
     * kernels' summation order, so equality is exact, not tolerance.
     * Lengths 32/96/256 cover multi-block accumulation, the case that
     * actually runs. On scalar-fallback tiers (SSE2/no-F16C) this is
     * skipped: different summation orders are both correct and cannot
     * be bitwise equal. (Container exact-scale coverage - fraction of
     * converter scales representable exactly - comes from the
     * converter counters, not this test; it was 13.95% on the q4h-only
     * conversion.) */
    if (g_kern.dot_q8h != qw4_dot_q8h_scalar || g_kern.dot_q4h != qw4_dot_q4h_scalar) {
        static const int exact_lens[] = { 32, 96, 256 };
        uint8_t blkf8[8 * QT_Q8_BYTES], blkf4[8 * QT_Q4_BYTES];
        float sc = 0.25f;
        int li2, before = fails;
        for (li2 = 0; li2 < 3; li2++) {
            int n = exact_lens[li2], nb = n / 32, b;
            for (b = 0; b < nb; b++) {
                memcpy(blkf8 + (size_t)b * QT_Q8_BYTES, &sc, 4);
                memcpy(blkf8 + (size_t)b * QT_Q8_BYTES + 4, q8h + (size_t)b * QT_Q8H_BYTES + 2, 32);
                memcpy(blkf4 + (size_t)b * QT_Q4_BYTES, &sc, 4);
                memcpy(blkf4 + (size_t)b * QT_Q4_BYTES + 4, q4h + (size_t)b * QT_Q4H_BYTES + 2, 16);
            }
            if (g_kern.dot_q8(a, blkf8, n) != g_kern.dot_q8h(a, q8h, n)) {
                printf("  FAIL %-9s dot_q8h exact-subset n=%d not bit-identical to dot_q8\n", isa, n);
                fails++;
            }
            if (g_kern.dot_q4(a, blkf4, n) != g_kern.dot_q4h(a, q4h, n)) {
                printf("  FAIL %-9s dot_q4h exact-subset n=%d not bit-identical to dot_q4\n", isa, n);
                fails++;
            }
        }
        if (fails == before)
            printf("  %-9s f16 exact-subset bitwise ok (n=32,96,256)\n", isa);
    }
    for (li = 0; li < (int)(sizeof(lens_odd) / sizeof(lens_odd[0])); li++) {
        int n = lens_odd[li];
        float eps = 1e-6f;

        qw4_rmsnorm_scalar(ref, a, w, n, eps);
        g_kern.rmsnorm(out, a, w, n, eps);
        fails += cmp_arr(isa, "rmsnorm", out, ref, n);

        /* vec_add and vec_scale accumulate into dst, so dst starts as a. */
        memcpy(out, a, (size_t)n * sizeof(float));
        g_kern.vec_add(out, b, n);
        for (i = 0; i < n; i++) ref[i] = a[i] + b[i];
        fails += cmp_arr(isa, "vec_add", out, ref, n);

        memcpy(out, a, (size_t)n * sizeof(float));
        g_kern.vec_scale(out, 1.5f, n);
        for (i = 0; i < n; i++) ref[i] = a[i] * 1.5f;
        fails += cmp_arr(isa, "vec_scale", out, ref, n);

        /* sigmoid and silu: a deterministic sweep over +-10, wide enough to
         * exercise the range reduction (|x| > 0.35) and the sign handling on
         * both sides of zero, rather than only the polynomial's flat middle. */
        for (i = 0; i < n; i++) out[i] = (float)((i * 37) % 400 - 200) * 0.05f;
        memcpy(ref, out, (size_t)n * sizeof(float));
        qw4_vec_sigmoid_scalar(ref, n);
        g_kern.vec_sigmoid(out, n);
        fails += cmp_arr(isa, "vec_sigmoid", out, ref, n);

        for (i = 0; i < n; i++) out[i] = (float)((i * 37) % 400 - 200) * 0.05f;
        memcpy(ref, out, (size_t)n * sizeof(float));
        qw4_vec_silu_scalar(ref, n);
        g_kern.vec_silu(out, n);
        fails += cmp_arr(isa, "vec_silu", out, ref, n);

        /* dst += s*src, the delta rule's update shape and the combine's */
        memcpy(out, a, (size_t)n * sizeof(float));
        g_kern.vec_axpy(out, 1.5f, b, n);
        for (i = 0; i < n; i++) ref[i] = a[i] + 1.5f * b[i];
        fails += cmp_arr(isa, "vec_axpy", out, ref, n);
    }

    /* Misaligned pass: every buffer offset by 1..3 floats. Legacy-SSE
     * memory operands (mulps/addps with a mem source) fault unless the
     * address is 16-byte aligned, which is how the SSE2 q-dot and vec
     * kernels crashed on unaligned activations before they loaded with
     * movups. Aligned-only testing cannot see that class of bug. */
    {
        int off;
        const int mn = 256;   /* multiple of 32 for the quantised dots */
        const int en = 255;   /* odd tail length for the elementwise ops */
        for (off = 1; off <= 3; off++) {
            const float *ao = a + off, *bo = b + off, *wo = w + off;
            float *oo = out + off, *ro = ref + off;
            char opn[16];

            snprintf(opn, sizeof(opn), "dot_f32u%d", off);
            fails += cmp_rel(isa, opn, g_kern.dot_f32(ao, bo, mn),
                             qw4_dot_f32_scalar(ao, bo, mn));
            snprintf(opn, sizeof(opn), "dot_q8u%d", off);
            fails += cmp_rel(isa, opn, g_kern.dot_q8(ao, q8, mn),
                             qw4_dot_q8_scalar(ao, q8, mn));
            snprintf(opn, sizeof(opn), "dot_q4u%d", off);
            fails += cmp_rel(isa, opn, g_kern.dot_q4(ao, q4, mn),
                             qw4_dot_q4_scalar(ao, q4, mn));
            snprintf(opn, sizeof(opn), "dot_q8hu%d", off);
            fails += cmp_rel(isa, opn, g_kern.dot_q8h(ao, q8h, mn),
                             qw4_dot_q8h_scalar(ao, q8h, mn));
            snprintf(opn, sizeof(opn), "dot_q4hu%d", off);
            fails += cmp_rel(isa, opn, g_kern.dot_q4h(ao, q4h, mn),
                             qw4_dot_q4h_scalar(ao, q4h, mn));

            qw4_rmsnorm_scalar(ro, ao, wo, en, 1e-6f);
            g_kern.rmsnorm(oo, ao, wo, en, 1e-6f);
            snprintf(opn, sizeof(opn), "rmsnormu%d", off);
            fails += cmp_arr(isa, opn, oo, ro, en);

            memcpy(oo, ao, (size_t)en * sizeof(float));
            g_kern.vec_add(oo, bo, en);
            for (i = 0; i < en; i++) ro[i] = ao[i] + bo[i];
            snprintf(opn, sizeof(opn), "vec_addu%d", off);
            fails += cmp_arr(isa, opn, oo, ro, en);

            memcpy(oo, ao, (size_t)en * sizeof(float));
            g_kern.vec_scale(oo, 1.5f, en);
            for (i = 0; i < en; i++) ro[i] = ao[i] * 1.5f;
            snprintf(opn, sizeof(opn), "vec_scal%d", off);
            fails += cmp_arr(isa, opn, oo, ro, en);

            for (i = 0; i < en; i++) oo[i] = (float)((i * 37) % 400 - 200) * 0.05f;
            memcpy(ro, oo, (size_t)en * sizeof(float));
            qw4_vec_sigmoid_scalar(ro, en);
            g_kern.vec_sigmoid(oo, en);
            snprintf(opn, sizeof(opn), "vec_sigm%d", off);
            fails += cmp_arr(isa, opn, oo, ro, en);

            for (i = 0; i < en; i++) oo[i] = (float)((i * 37) % 400 - 200) * 0.05f;
            memcpy(ro, oo, (size_t)en * sizeof(float));
            qw4_vec_silu_scalar(ro, en);
            g_kern.vec_silu(oo, en);
            snprintf(opn, sizeof(opn), "vec_silu%d", off);
            fails += cmp_arr(isa, opn, oo, ro, en);

            memcpy(oo, ao, (size_t)en * sizeof(float));
            g_kern.vec_axpy(oo, 1.5f, bo, en);
            for (i = 0; i < en; i++) ro[i] = ao[i] + 1.5f * bo[i];
            snprintf(opn, sizeof(opn), "vec_axpy%d", off);
            fails += cmp_arr(isa, opn, oo, ro, en);
        }
    }

    free(a); free(b); free(w); free(ref); free(out); free(q8); free(q4); free(q8h); free(q4h); free(f16b);
    return fails;
}

/* Run every tier this machine can run and compare it against the scalar
 * reference. Returns the number of failures, 0 when everything matches.
 * The tier the dispatcher picked is restored when it is done. */
int qw4_selftest_tiers(void)
{
    static const char *tiers[] = { "avx512", "avx2+fma", "avx2", "sse2", "scalar" };
    const char *before = g_kern.isa;
    int i, fails = 0, ran = 0;

    printf("tier selftest (each tier vs scalar reference)\n");
    {   /* f16-scale blocks against hand-computed values, independent of
         * the tier loop (stage 1 dispatch is the scalar twin on every
         * tier, so the loop above would only compare it to itself).
         * Scale 0.5 (fp16 0x3800) is exact; sums are exact in fp32. */
        uint8_t blk8[QT_Q8H_BYTES], blk4[QT_Q4H_BYTES];
        float a1[32], want8 = 0.0f;
        uint16_t sh = 0x3800;
        int j;
        memcpy(blk8, &sh, 2);
        memcpy(blk4, &sh, 2);
        for (j = 0; j < 32; j++) {
            ((int8_t *)(blk8 + 2))[j] = (int8_t)(j - 16);
            a1[j] = 1.0f;
            want8 += 0.5f * (float)(j - 16);
        }
        for (j = 0; j < 16; j++)
            blk4[2 + j] = (uint8_t)(((j - 8) + 8) | (8 << 4)); /* lo=j-8, hi=0 */
        fails += cmp_rel("scalar", "dot_q8hX", qw4_dot_q8h_scalar(a1, blk8, 32), want8);
        fails += cmp_rel("scalar", "dot_q4hX", qw4_dot_q4h_scalar(a1, blk4, 32), -4.0f);
    }
    {   /* Decoded-value tolerance vs the f32-scale reference (auditor
         * #1992/#1995): with a scale that is NOT exact in f16 (0.1f ->
         * bits 0x2E66), every dequantised value must sit within the
         * RN-even half-ULP bound 2^-11 relative of the f32-scale value.
         * Scope (savant #2023): that relative bound is for NORMAL scales
         * (this test's 0.1 is one). Subnormal f16 scales carry fewer
         * bits by construction; their absolute error is bounded by
         * 2^-11 x 2^-14 and they are counted separately (converter
         * counters / container scan), not held to the relative bound.
         * Plus the exact subset: scale 0.375f is normal in f16 with a
         * short mantissa, so the f32 and f16 scalar dots on identical
         * payloads must be bit-identical. */
        float dst[32], a1[32];
        qw4_mat mm;
        uint8_t b8[QT_Q8H_BYTES], b4[QT_Q4H_BYTES], b8f[QT_Q8_BYTES], b4f[QT_Q4_BYTES];
        uint16_t sh01 = 0x2E66; /* RN(fp16(0.1f)) = 0.0999755859375 */
        float sc375 = 0.375f;
        uint16_t sh375 = 0x3600;
        int j;
        memset(&mm, 0, sizeof(mm));
        mm.cols = 32; mm.rows = 1;
        memcpy(b8, &sh01, 2);
        memcpy(b4, &sh01, 2);
        for (j = 0; j < 32; j++) ((int8_t *)(b8 + 2))[j] = (int8_t)(j - 16);
        for (j = 0; j < 16; j++) b4[2 + j] = (uint8_t)(((j - 8) + 8) | ((7 - j + 8) << 4));
        mm.dtype = QT_Q8H; mm.p = b8;
        qw4_dequant_row(dst, &mm, 0);
        for (j = 0; j < 32; j++) {
            float want = 0.1f * (float)(j - 16);
            float tol = (want < 0 ? -want : want) * (1.0f / 2048.0f) + 1e-9f;
            float d = dst[j] - want; if (d < 0) d = -d;
            if (d > tol) { printf("  FAIL scalar deq_q8h at %d diff %.3e > %.3e\n", j, d, tol); fails++; }
        }
        mm.dtype = QT_Q4H; mm.p = b4;
        qw4_dequant_row(dst, &mm, 0);
        for (j = 0; j < 32; j++) {
            int q = j < 16 ? j - 8 : 7 - (j - 16);
            float want = 0.1f * (float)q;
            float tol = (want < 0 ? -want : want) * (1.0f / 2048.0f) + 1e-9f;
            float d = dst[j] - want; if (d < 0) d = -d;
            if (d > tol) { printf("  FAIL scalar deq_q4h at %d diff %.3e > %.3e\n", j, d, tol); fails++; }
        }
        /* exact subset: identical payloads, exactly-representable scale */
        memcpy(b8f, &sc375, 4); memcpy(b4f, &sc375, 4);
        memcpy(b8f + 4, b8 + 2, 32);
        memcpy(b4f + 4, b4 + 2, 16);
        memcpy(b8, &sh375, 2);
        memcpy(b4, &sh375, 2);
        for (j = 0; j < 32; j++) a1[j] = (float)(j % 7) - 3.0f;
        if (qw4_dot_q8_scalar(a1, b8f, 32) != qw4_dot_q8h_scalar(a1, b8, 32)) {
            printf("  FAIL scalar dot_q8h exact-subset not bit-identical\n");
            fails++;
        }
        if (qw4_dot_q4_scalar(a1, b4f, 32) != qw4_dot_q4h_scalar(a1, b4, 32)) {
            printf("  FAIL scalar dot_q4h exact-subset not bit-identical\n");
            fails++;
        }
    }
    for (i = 0; i < (int)(sizeof(tiers) / sizeof(tiers[0])); i++) {
        int f;
        if (qw4_kernels_select(tiers[i]) != 0) {
            printf("  %-9s unavailable\n", tiers[i]);
            continue;
        }
        f = check_tier(tiers[i]);
        printf("  %-9s %s\n", tiers[i], f ? "FAILED" : "ok");
        fails += f;
        ran++;
    }
    if (ran == 0) {
        printf("  no tier could be selected\n");
        fails++;
    }
    qw4_kernels_select(before);
    if (fails == 0) printf("all tiers match the scalar reference\n");
    return fails;
}
