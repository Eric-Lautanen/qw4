/*
 * QW4 x86-64 fallback kernels: the SSE2 rung and the AVX2-without-FMA rung.
 *
 * These two sets sit below the AVX2+FMA tier of kernels_x86_64.S:
 *
 *   sse2  : the x86-64 baseline. SSE1/SSE2 instructions only, so it runs on a
 *           pre-2013 CPU, a VM without AVX2, or anything else with the
 *           mandatory SSE2 subset. No SSE4.1 (pmovsxbd/pmovzxbd are out), no
 *           AVX, and deliberately no vzeroupper: that instruction does not
 *           exist on an SSE2-only CPU.
 *   avx2  : 256-bit VEX AVX2 but no FMA, for a CPU that has AVX2 and not FMA3.
 *           Every fused multiply-add is written out as vmulps + vaddps.
 *
 * Two ABIs from one source:
 *   SysV  (Linux, macOS, BSD) : integer args rdi, rsi, rdx, rcx, r8, r9 and
 *                                float args xmm0-7, each in its own sequence.
 *   Win64 (mingw, clang-cl)   : arguments are POSITIONAL. Argument i lives in
 *                                rcx/xmm0, rdx/xmm1, r8/xmm2, r9/xmm3, and the
 *                                5th onwards on the stack. So a float at
 *                                position 1 arrives in xmm1 (not xmm0) and a
 *                                float at position 4 arrives at [rsp+40].
 * Each entry point moves its arguments into the SysV registers on Windows, so
 * the bodies below are shared.
 *
 * IMPORTANT: only xmm0-5 / ymm0-5 are used. xmm6-15 are callee-saved on Win64,
 * so touching them would corrupt the caller. r10 and r11 are scratch on both
 * ABIs (all other GPRs used here are argument registers or caller-saved).
 */
#ifdef __APPLE__
#  define SYM(x) _##x
#else
#  define SYM(x) x
#endif

.intel_syntax noprefix
.text

#if defined(__ELF__)
#  define FUNC(n, sz) .globl SYM(n); .type SYM(n), @function; SYM(n):
#else
#  define FUNC(n, sz) .globl SYM(n); SYM(n):
#endif

/* rdi and rsi are callee-saved on Win64, caller-saved on SysV. */
#ifdef _WIN32
#  define ENTER_CALLEE  push rdi; push rsi
#  define EXIT_CALLEE   pop rsi; pop rdi; ret
#else
#  define ENTER_CALLEE
#  define EXIT_CALLEE   ret
#endif

/* ------------------------------------------------------------------ */
/* Eight int8 codes at [rsi+r10+off] -> x at [rdi+r9+xoff].            */
/* xmm2 ends up with the first four floats, xmm3 with the next four.  */
/* Accumulates into xmm0/xmm1, scales by d in xmm4.                   */
/* ------------------------------------------------------------------ */
.macro Q8_GROUP off, xoff
    movq      xmm2, qword ptr [rsi + r10 + \off]
    punpcklbw xmm2, xmm2            /* words 0..7 = byte * 0x0101 */
    psraw     xmm2, 8               /* words 0..7 = sign extended byte */
    movdqa    xmm3, xmm2
    punpcklwd xmm2, xmm2            /* dwords 0..3 = word | word << 16 */
    pshufd    xmm3, xmm3, 0x0E      /* words 0..3 = codes 4..7 */
    punpcklwd xmm3, xmm3
    psrad     xmm2, 16              /* dwords 0..3 = int32 code */
    psrad     xmm3, 16
    cvtdq2ps  xmm2, xmm2
    cvtdq2ps  xmm3, xmm3
    mulps     xmm2, xmm4            /* * d */
    mulps     xmm3, xmm4
    movups    xmm5, [rdi + r9 + \xoff]          /* movups: x need not be 16B aligned */
    mulps     xmm2, xmm5
    movups    xmm5, [rdi + r9 + \xoff + 16]
    mulps     xmm3, xmm5
    addps     xmm0, xmm2
    addps     xmm1, xmm3
.endm

/* ------------------------------------------------------------------ */
/* Low nibbles of the eight packed bytes at [rsi+r10+off] -> x at      */
/* [rdi+r9+xoff]. xmm2 gets the first four floats, xmm3 the next four.*/
/* ------------------------------------------------------------------ */
.macro Q4_LOW off, xoff
    movq      xmm2, qword ptr [rsi + r10 + \off]
    punpcklbw xmm2, xmm5            /* words 0..7 = byte, zero extended */
    pand      xmm2, XMMWORD PTR [rip + .Lmask0f]
    movdqa    xmm3, xmm2
    punpcklwd xmm2, xmm5            /* dwords 0..3 = codes 0..3 */
    pshufd    xmm3, xmm3, 0x0E      /* words 0..3 = codes 4..7 */
    punpcklwd xmm3, xmm5
    psubd     xmm2, XMMWORD PTR [rip + .Leight]   /* bias -8 */
    psubd     xmm3, XMMWORD PTR [rip + .Leight]
    cvtdq2ps  xmm2, xmm2
    cvtdq2ps  xmm3, xmm3
    mulps     xmm2, xmm4            /* * d */
    mulps     xmm3, xmm4
    movups    xmm5, [rdi + r9 + \xoff]          /* movups: x need not be 16B aligned */
    mulps     xmm2, xmm5
    movups    xmm5, [rdi + r9 + \xoff + 16]
    mulps     xmm3, xmm5
    pxor      xmm5, xmm5            /* restore the zero register */
    addps     xmm0, xmm2
    addps     xmm1, xmm3
.endm

/* ------------------------------------------------------------------ */
/* High nibbles of the same eight packed bytes -> x at [rdi+r9+xoff].  */
/* ------------------------------------------------------------------ */
.macro Q4_HIGH off, xoff
    movq      xmm2, qword ptr [rsi + r10 + \off]
    punpcklbw xmm2, xmm5            /* words 0..7 = byte, zero extended */
    psrlw     xmm2, 4               /* high nibble of every byte */
    movdqa    xmm3, xmm2
    punpcklwd xmm2, xmm5            /* dwords 0..3 = codes 0..3 */
    pshufd    xmm3, xmm3, 0x0E      /* words 0..3 = codes 4..7 */
    punpcklwd xmm3, xmm5
    psubd     xmm2, XMMWORD PTR [rip + .Leight]   /* bias -8 */
    psubd     xmm3, XMMWORD PTR [rip + .Leight]
    cvtdq2ps  xmm2, xmm2
    cvtdq2ps  xmm3, xmm3
    mulps     xmm2, xmm4            /* * d */
    mulps     xmm3, xmm4
    movups    xmm5, [rdi + r9 + \xoff]          /* movups: x need not be 16B aligned */
    mulps     xmm2, xmm5
    movups    xmm5, [rdi + r9 + \xoff + 16]
    mulps     xmm3, xmm5
    pxor      xmm5, xmm5            /* restore the zero register */
    addps     xmm0, xmm2
    addps     xmm1, xmm3
.endm

/* ================================================================== */
/* SSE2 tier. Baseline x86-64: SSE1/SSE2 only.                       */
/* ================================================================== */

/* ------------------------------------------------------------------ */
/* float qw4_dot_f32_sse2(const float *a, const float *b, int n)      */
/* Four lanes per accumulator, four accumulators, scalar tail.       */
/* ------------------------------------------------------------------ */
FUNC(qw4_dot_f32_sse2, .-qw4_dot_f32_sse2)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx
    mov     r10, r8
    mov     rsi, rdx
    mov     edx, r10d
#endif
    pxor    xmm0, xmm0
    pxor    xmm1, xmm1
    pxor    xmm2, xmm2
    pxor    xmm3, xmm3
    xor     eax, eax
    mov     r9d, edx
    and     r9d, -16
    jz      .Ldf2_tail

.Ldf2_loop:
    movups  xmm4, [rdi + rax*4]
    movups  xmm5, [rsi + rax*4]
    mulps   xmm4, xmm5
    addps   xmm0, xmm4
    movups  xmm4, [rdi + rax*4 + 16]
    movups  xmm5, [rsi + rax*4 + 16]
    mulps   xmm4, xmm5
    addps   xmm1, xmm4
    movups  xmm4, [rdi + rax*4 + 32]
    movups  xmm5, [rsi + rax*4 + 32]
    mulps   xmm4, xmm5
    addps   xmm2, xmm4
    movups  xmm4, [rdi + rax*4 + 48]
    movups  xmm5, [rsi + rax*4 + 48]
    mulps   xmm4, xmm5
    addps   xmm3, xmm4
    add     eax, 16
    cmp     eax, r9d
    jb      .Ldf2_loop

    addps   xmm0, xmm1
    addps   xmm2, xmm3
    addps   xmm0, xmm2
    /* fold the four lanes into lane 0 */
    pshufd  xmm1, xmm0, 0x4E
    addps   xmm0, xmm1
    pshufd  xmm1, xmm0, 0xB1
    addps   xmm0, xmm1

.Ldf2_tail:
    cmp     eax, edx
    jge     .Ldf2_done
.Ldf2_tail_loop:
    movss   xmm1, [rdi + rax*4]
    mulss   xmm1, [rsi + rax*4]
    addss   xmm0, xmm1
    inc     eax
    cmp     eax, edx
    jl      .Ldf2_tail_loop
.Ldf2_done:
    EXIT_CALLEE

/* ------------------------------------------------------------------ */
/* float qw4_dot_q8_sse2(const float *x, const void *blk, int n)      */
/* block = { f32 d; int8 qs[32]; }  (36 bytes)                        */
/* PRECONDITION: n is a multiple of 32. The scalar reference takes     */
/* nb = n / 32 and ignores any remainder, so this does the same: it   */
/* never rounds up and never reads a partial block.                    */
/*                                                                     */
/* SSE2 has no byte->float widen, so every int8 code is expanded by    */
/* hand: punpcklbw duplicates the bytes into words, psraw 8 sign      */
/* extends them to 16 bits, punpcklwd + psrad 16 widen to int32, and  */
/* cvtdq2ps makes the float.                                           */
/* ------------------------------------------------------------------ */
FUNC(qw4_dot_q8_sse2, .-qw4_dot_q8_sse2)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx
    mov     r10, r8
    mov     rsi, rdx
    mov     edx, r10d
#endif
    pxor    xmm0, xmm0
    pxor    xmm1, xmm1
    shr     edx, 5                   /* nb = n / 32 */
    jz      .Lq8_done
    xor     eax, eax
    mov     r11d, edx

.Lq8_loop:
    imul    r10, rax, 36
    mov     r9, rax
    shl     r9, 7                   /* x byte offset = block * 128 */
    movss   xmm4, dword ptr [rsi + r10]
    shufps  xmm4, xmm4, 0           /* broadcast d */

    Q8_GROUP 4, 0
    Q8_GROUP 12, 32
    Q8_GROUP 20, 64
    Q8_GROUP 28, 96

    inc     eax
    cmp     eax, r11d
    jb      .Lq8_loop

    addps   xmm0, xmm1
    pshufd  xmm1, xmm0, 0x4E
    addps   xmm0, xmm1
    pshufd  xmm1, xmm0, 0xB1
    addps   xmm0, xmm1
.Lq8_done:
    EXIT_CALLEE

/* ------------------------------------------------------------------ */
/* float qw4_dot_q4_sse2(const float *x, const void *blk, int n)      */
/* block = { f32 d; uint8 qs[16]; } (20 bytes)                        */
/* elem j    = (qs[j] & 0x0F) - 8      elements 0..15                  */
/* elem j+16 = (qs[j] >> 4)  - 8      elements 16..31                 */
/* PRECONDITION: n is a multiple of 32, same as the scalar reference. */
/*                                                                     */
/* The nibbles are taken before the widen: pand keeps the low nibble  */
/* of every byte, psrlw 4 keeps the high one. Both run on the zero    */
/* extended byte, so the codes land in 0..15 and the -8 bias is        */
/* applied once with psubd.                                            */
/* ------------------------------------------------------------------ */
FUNC(qw4_dot_q4_sse2, .-qw4_dot_q4_sse2)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx
    mov     r10, r8
    mov     rsi, rdx
    mov     edx, r10d
#endif
    pxor    xmm0, xmm0
    pxor    xmm1, xmm1
    pxor    xmm5, xmm5              /* zero, for the byte widen */
    shr     edx, 5                   /* nb = n / 32 */
    jz      .Lq4_done
    xor     eax, eax
    mov     r11d, edx

.Lq4_loop:
    imul    r10, rax, 20
    mov     r9, rax
    shl     r9, 7                   /* x byte offset = block * 128 */
    movss   xmm4, dword ptr [rsi + r10]
    shufps  xmm4, xmm4, 0           /* broadcast d */

    Q4_LOW  4, 0                    /* elements 0..7  */
    Q4_HIGH 4, 64                   /* elements 16..23 */
    Q4_LOW  12, 32                   /* elements 8..15 */
    Q4_HIGH 12, 96                   /* elements 24..31 */

    inc     eax
    cmp     eax, r11d
    jb      .Lq4_loop

    addps   xmm0, xmm1
    pshufd  xmm1, xmm0, 0x4E
    addps   xmm0, xmm1
    pshufd  xmm1, xmm0, 0xB1
    addps   xmm0, xmm1
.Lq4_done:
    EXIT_CALLEE

/* ------------------------------------------------------------------ */
/* void qw4_rmsnorm_sse2(float *out, const float *in, const float *w, */
/*                       int n, float eps)                            */
/* out = in * (1/sqrt(mean(in^2)+eps)) * w                            */
/*                                                                     */
/* The scale is 1.0f/sqrtf(s), not the engine's fast qw4_sqrtf, and   */
/* the reciprocal is a real division by 1.0f: rsqrt would drift from  */
/* the scalar oracle by ~1e-4 relative.                               */
/* ------------------------------------------------------------------ */
FUNC(qw4_rmsnorm_sse2, .-qw4_rmsnorm_sse2)
#ifdef _WIN32
    /* eps is the 5th argument, so on Win64 it is on the stack. Read it
       before ENTER_CALLEE pushes change rsp. */
    movss   xmm0, dword ptr [rsp + 40]
    ENTER_CALLEE
    mov     rdi, rcx
    mov     rsi, rdx
    mov     r10, r8
    mov     ecx, r9d
    mov     rdx, r10
#else
    ENTER_CALLEE
#endif
    xor     eax, eax
    pxor    xmm1, xmm1
    mov     r8d, ecx
    and     r8d, -4
    jz      .Lrn2_tail_start

.Lrn2_sum:
    movups  xmm3, [rsi + rax*4]
    mulps   xmm3, xmm3
    addps   xmm1, xmm3
    add     eax, 4
    cmp     eax, r8d
    jb      .Lrn2_sum

    pshufd  xmm4, xmm1, 0x4E
    addps   xmm1, xmm4
    pshufd  xmm4, xmm1, 0xB1
    addps   xmm1, xmm4

.Lrn2_tail_start:
.Lrn2_tail:
    cmp     eax, ecx
    jge     .Lrn2_have_sum
    movss   xmm3, [rsi + rax*4]
    mulss   xmm3, xmm3
    addss   xmm1, xmm3
    inc     eax
    jmp     .Lrn2_tail

.Lrn2_have_sum:
    cvtsi2ss xmm3, ecx
    divss   xmm1, xmm3              /* sum / n */
    addss   xmm1, xmm0              /* + eps */
    sqrtss  xmm1, xmm1
    movss   xmm3, dword ptr [rip + .Lone]
    divss   xmm3, xmm1              /* 1.0f / sqrtf(s) */
    pshufd  xmm2, xmm3, 0           /* broadcast the scale */

    xor     eax, eax
    mov     r9d, ecx
    and     r9d, -4
    jz      .Lrn2_tail_out

.Lrn2_scale:
    movups  xmm4, [rsi + rax*4]
    movups  xmm5, [rdx + rax*4]
    mulps   xmm4, xmm2
    mulps   xmm4, xmm5
    movups  [rdi + rax*4], xmm4
    add     eax, 4
    cmp     eax, r9d
    jb      .Lrn2_scale

.Lrn2_tail_out:
    cmp     eax, ecx
    jge     .Lrn2_done
    movss   xmm4, [rsi + rax*4]
    movss   xmm5, [rdx + rax*4]
    mulss   xmm4, xmm2
    mulss   xmm4, xmm5
    movss   [rdi + rax*4], xmm4
    inc     eax
    jmp     .Lrn2_tail_out
.Lrn2_done:
    EXIT_CALLEE

/* ------------------------------------------------------------------ */
/* void qw4_vec_add_sse2(float *dst, const float *src, int n)          */
/* ------------------------------------------------------------------ */
FUNC(qw4_vec_add_sse2, .-qw4_vec_add_sse2)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx
    mov     r10, r8
    mov     rsi, rdx
    mov     edx, r10d
#endif
    xor     eax, eax
    mov     r9d, edx
    and     r9d, -4
    jz      .Lva2_tail
.Lva2_loop:
    movups  xmm0, [rdi + rax*4]
    movups  xmm1, [rsi + rax*4]     /* movups: src need not be 16B aligned */
    addps   xmm0, xmm1
    movups  [rdi + rax*4], xmm0
    add     eax, 4
    cmp     eax, r9d
    jb      .Lva2_loop
.Lva2_tail:
    cmp     eax, edx
    jge     .Lva2_done
    movss   xmm0, [rdi + rax*4]
    addss   xmm0, [rsi + rax*4]
    movss   [rdi + rax*4], xmm0
    inc     eax
    jmp     .Lva2_tail
.Lva2_done:
    EXIT_CALLEE

/* ------------------------------------------------------------------ */
/* void qw4_vec_scale_sse2(float *x, float s, int n)                   */
/* s is the 2nd argument, so it arrives in xmm1 on Win64 and in xmm0  */
/* on SysV; the body uses the SysV slot.                              */
/* ------------------------------------------------------------------ */
FUNC(qw4_vec_scale_sse2, .-qw4_vec_scale_sse2)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx                /* x */
    mov     rsi, r8                 /* n */
    movaps  xmm0, xmm1              /* s */
#endif
    shufps  xmm0, xmm0, 0           /* broadcast s */
    xor     eax, eax
    mov     r9d, esi
    and     r9d, -4
    jz      .Lvs2_tail
.Lvs2_loop:
    movups  xmm1, [rdi + rax*4]
    mulps   xmm1, xmm0
    movups  [rdi + rax*4], xmm1
    add     eax, 4
    cmp     eax, r9d
    jb      .Lvs2_loop
.Lvs2_tail:
    cmp     eax, esi
    jge     .Lvs2_done
    movss   xmm1, [rdi + rax*4]
    mulss   xmm1, xmm0
    movss  [rdi + rax*4], xmm1
    inc     eax
    jmp     .Lvs2_tail
.Lvs2_done:
    EXIT_CALLEE

/* ------------------------------------------------------------------ */
/* void qw4_vec_sigmoid_sse2(float *x, int n)                          */
/* void qw4_vec_silu_sse2(float *x, int n)                             */
/* The SSE2 rung of the pair in kernels_x86_64.S: four lanes, one       */
/* vector exp per iteration, same reduction, coefficients and rounding. */
/* See that file for why these exist and what they replaced.            */
/* ------------------------------------------------------------------ */
.macro EXP_NEG4
    movaps      xmm1, xmm0
    xorps       xmm1, XMMWORD PTR [rip + .Lc4_sign]
    maxps       xmm1, XMMWORD PTR [rip + .Lc4_n88]
    minps       xmm1, XMMWORD PTR [rip + .Lc4_p88]
    movaps      xmm2, xmm1
    mulps       xmm2, XMMWORD PTR [rip + .Lc4_log2e]
    movaps      xmm3, xmm2
    andps       xmm3, XMMWORD PTR [rip + .Lc4_sign]
    orps        xmm3, XMMWORD PTR [rip + .Lc4_half]
    addps       xmm3, xmm2
    cvttps2dq   xmm3, xmm3
    cvtdq2ps    xmm4, xmm3
    mulps       xmm4, XMMWORD PTR [rip + .Lc4_ln2]
    movaps      xmm2, xmm1
    subps       xmm2, xmm4
    movaps      xmm4, xmm2
    mulps       xmm4, XMMWORD PTR [rip + .Lc4_k5]
    addps       xmm4, XMMWORD PTR [rip + .Lc4_k4]
    mulps       xmm4, xmm2
    addps       xmm4, XMMWORD PTR [rip + .Lc4_k3]
    mulps       xmm4, xmm2
    addps       xmm4, XMMWORD PTR [rip + .Lc4_half]
    mulps       xmm4, xmm2
    addps       xmm4, XMMWORD PTR [rip + .Lc4_one]
    mulps       xmm4, xmm2
    addps       xmm4, XMMWORD PTR [rip + .Lc4_one]
    pslld       xmm3, 23
    paddd       xmm3, XMMWORD PTR [rip + .Lc4_bias]
    mulps       xmm4, xmm3
.endm

FUNC(qw4_vec_sigmoid_sse2, .-qw4_vec_sigmoid_sse2)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx
    mov     esi, edx
#endif
    xor     eax, eax
    mov     r9d, esi
    and     r9d, -4
    jz      .Lsig2_tail
.Lsig2_loop:
    movups  xmm0, [rdi + rax*4]
    EXP_NEG4
    movaps  xmm5, xmm4
    addps   xmm5, XMMWORD PTR [rip + .Lc4_one]
    movaps  xmm1, XMMWORD PTR [rip + .Lc4_one]
    divps   xmm1, xmm5
    movaps  xmm0, xmm1
    movups  [rdi + rax*4], xmm0
    add     eax, 4
    cmp     eax, r9d
    jb      .Lsig2_loop
.Lsig2_tail:
    cmp     eax, esi
    jge     .Lsig2_done
.Lsig2_tail_loop:
    movss   xmm0, [rdi + rax*4]
    EXP_NEG4
    movaps  xmm5, xmm4
    addss   xmm5, DWORD PTR [rip + .Lone4]
    movss   xmm1, DWORD PTR [rip + .Lone4]
    divss   xmm1, xmm5
    movss   [rdi + rax*4], xmm1
    inc     eax
    jmp     .Lsig2_tail
.Lsig2_done:
    EXIT_CALLEE

FUNC(qw4_vec_silu_sse2, .-qw4_vec_silu_sse2)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx
    mov     esi, edx
#endif
    xor     eax, eax
    mov     r9d, esi
    and     r9d, -4
    jz      .Lsil2_tail
.Lsil2_loop:
    movups  xmm0, [rdi + rax*4]
    EXP_NEG4
    movaps  xmm5, xmm4
    addps   xmm5, XMMWORD PTR [rip + .Lc4_one]
    divps   xmm0, xmm5
    movups  [rdi + rax*4], xmm0
    add     eax, 4
    cmp     eax, r9d
    jb      .Lsil2_loop
.Lsil2_tail:
    cmp     eax, esi
    jge     .Lsil2_done
.Lsil2_tail_loop:
    movss   xmm0, [rdi + rax*4]
    EXP_NEG4
    movaps  xmm5, xmm4
    addss   xmm5, DWORD PTR [rip + .Lone4]
    divss   xmm0, xmm5
    movss   [rdi + rax*4], xmm0
    inc     eax
    jmp     .Lsil2_tail
.Lsil2_done:
    EXIT_CALLEE

/* ------------------------------------------------------------------ */
/* void qw4_vec_axpy_sse2(float *dst, float s, const float *src, int n) */
/* dst[i] += s * src[i]. See kernels_x86_64.S for what uses it.        */
/* ------------------------------------------------------------------ */
FUNC(qw4_vec_axpy_sse2, .-qw4_vec_axpy_sse2)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx                /* dst */
    movaps  xmm0, xmm1              /* s */
    mov     rsi, r8                 /* src */
    mov     edx, r9d                /* n */
#endif
    shufps  xmm0, xmm0, 0           /* broadcast s */
    xor     eax, eax
    mov     r9d, edx
    and     r9d, -4
    jz      .Lax2_tail
.Lax2_loop:
    movups  xmm1, [rsi + rax*4]
    mulps   xmm1, xmm0
    movups  xmm2, [rdi + rax*4]     /* movups: dst need not be 16B aligned */
    addps   xmm1, xmm2
    movups  [rdi + rax*4], xmm1
    add     eax, 4
    cmp     eax, r9d
    jb      .Lax2_loop
.Lax2_tail:
    cmp     eax, edx
    jge     .Lax2_done
.Lax2_tail_loop:
    movss   xmm1, [rsi + rax*4]
    mulss   xmm1, xmm0
    addss   xmm1, [rdi + rax*4]
    movss   [rdi + rax*4], xmm1
    inc     eax
    jmp     .Lax2_tail
.Lax2_done:
    EXIT_CALLEE

/* ================================================================== */
/* AVX2 tier without FMA.                                             */
/* 256-bit VEX AVX2, but every fused multiply-add is vmulps + vaddps. */
/* ================================================================== */

/* ------------------------------------------------------------------ */
/* float qw4_dot_f32_avx2_nofma(const float *a, const float *b, int n) */
/* ------------------------------------------------------------------ */
FUNC(qw4_dot_f32_avx2_nofma, .-qw4_dot_f32_avx2_nofma)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx
    mov     r10, r8
    mov     rsi, rdx
    mov     edx, r10d
#endif
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    xor     eax, eax
    mov     r9d, edx
    and     r9d, -32
    jz      .Ldf3_tail

.Ldf3_loop:
    vmovups ymm4, [rdi + rax*4]
    vmovups ymm5, [rsi + rax*4]
    vmulps  ymm4, ymm4, ymm5
    vaddps  ymm0, ymm0, ymm4
    vmovups ymm4, [rdi + rax*4 + 32]
    vmovups ymm5, [rsi + rax*4 + 32]
    vmulps  ymm4, ymm4, ymm5
    vaddps  ymm1, ymm1, ymm4
    vmovups ymm4, [rdi + rax*4 + 64]
    vmovups ymm5, [rsi + rax*4 + 64]
    vmulps  ymm4, ymm4, ymm5
    vaddps  ymm2, ymm2, ymm4
    vmovups ymm4, [rdi + rax*4 + 96]
    vmovups ymm5, [rsi + rax*4 + 96]
    vmulps  ymm4, ymm4, ymm5
    vaddps  ymm3, ymm3, ymm4
    add     eax, 32
    cmp     eax, r9d
    jb      .Ldf3_loop

    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0x4E
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0xB1
    vaddps  xmm0, xmm0, xmm1

.Ldf3_tail:
    cmp     eax, edx
    jge     .Ldf3_done
.Ldf3_tail_loop:
    vmovss  xmm1, [rdi + rax*4]
    vmulss  xmm1, xmm1, [rsi + rax*4]
    vaddss  xmm0, xmm0, xmm1
    inc     eax
    cmp     eax, edx
    jl      .Ldf3_tail_loop
.Ldf3_done:
    vzeroupper
    EXIT_CALLEE

/* ------------------------------------------------------------------ */
/* ------------------------------------------------------------------ */
/* float qw4_dot_f16_avx2_nofma(const float *a, const uint16_t *b, int n) */
/* fp16-row dot, no-FMA form of qw4_dot_f16_avx2 (vmulps+vaddps).      */
/* F16C required (dispatch gates).                                     */
/* ------------------------------------------------------------------ */
FUNC(qw4_dot_f16_avx2_nofma, .-qw4_dot_f16_avx2_nofma)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx
    mov     r10, r8
    mov     rsi, rdx
    mov     edx, r10d
#endif
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    xor     eax, eax
    mov     r9d, edx
    and     r9d, -32
    jz      .Ldf163_tail

.Ldf163_loop:
    vcvtph2ps ymm4, xmmword ptr [rsi + rax*2]
    vmulps  ymm4, ymm4, [rdi + rax*4]
    vaddps  ymm0, ymm0, ymm4
    vcvtph2ps ymm5, xmmword ptr [rsi + rax*2 + 16]
    vmulps  ymm5, ymm5, [rdi + rax*4 + 32]
    vaddps  ymm1, ymm1, ymm5
    vcvtph2ps ymm4, xmmword ptr [rsi + rax*2 + 32]
    vmulps  ymm4, ymm4, [rdi + rax*4 + 64]
    vaddps  ymm2, ymm2, ymm4
    vcvtph2ps ymm5, xmmword ptr [rsi + rax*2 + 48]
    vmulps  ymm5, ymm5, [rdi + rax*4 + 96]
    vaddps  ymm3, ymm3, ymm5
    add     eax, 32
    cmp     eax, r9d
    jb      .Ldf163_loop

    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0x4E
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0xB1
    vaddps  xmm0, xmm0, xmm1

.Ldf163_tail:
    cmp     eax, edx
    jge     .Ldf163_done
.Ldf163_tail_loop:
    movzx  r10d, word ptr [rsi + rax*2]
    vmovd   xmm1, r10d
    vcvtph2ps xmm1, xmm1
    vmulss  xmm1, xmm1, [rdi + rax*4]
    vaddss  xmm0, xmm0, xmm1
    inc     eax
    cmp     eax, edx
    jl      .Ldf163_tail_loop
.Ldf163_done:
    vzeroupper
    EXIT_CALLEE

/* ------------------------------------------------------------------ */
/* void qw4_vaxpy_f16_avx2_nofma(float *out, float w, const uint16_t *v, int n) */
/* out[j] += w * half(v[j]), no-FMA form. F16C required (dispatch).    */
/* ------------------------------------------------------------------ */
FUNC(qw4_vaxpy_f16_avx2_nofma, .-qw4_vaxpy_f16_avx2_nofma)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx
    mov     rsi, r8
    mov     edx, r9d
    movss   xmm0, xmm1
#endif
    vbroadcastss ymm5, xmm0
    xor     eax, eax
    mov     r9d, edx
    and     r9d, -8
    jz      .Lvx163_tail

.Lvx163_loop:
    vcvtph2ps ymm4, xmmword ptr [rsi + rax*2]
    vmulps  ymm4, ymm4, ymm5
    vmovups ymm3, [rdi + rax*4]
    vaddps  ymm3, ymm3, ymm4
    vmovups [rdi + rax*4], ymm3
    add     eax, 8
    cmp     eax, r9d
    jb      .Lvx163_loop

.Lvx163_tail:
    cmp     eax, edx
    jge     .Lvx163_done
.Lvx163_tail_loop:
    movzx   r10d, word ptr [rsi + rax*2]
    vmovd   xmm1, r10d
    vcvtph2ps xmm1, xmm1
    vmulss  xmm1, xmm1, xmm0
    vaddss  xmm1, xmm1, dword ptr [rdi + rax*4]
    vmovss  dword ptr [rdi + rax*4], xmm1
    inc     eax
    cmp     eax, edx
    jl      .Lvx163_tail_loop
.Lvx163_done:
    vzeroupper
    EXIT_CALLEE

/* float qw4_dot_q8_avx2_nofma(const float *x, const void *blk, int n) */
/* block = { f32 d; int8 qs[32]; }  (36 bytes)                        */
/* PRECONDITION: n is a multiple of 32, same as the scalar reference. */
/* ------------------------------------------------------------------ */
FUNC(qw4_dot_q8_avx2_nofma, .-qw4_dot_q8_avx2_nofma)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx
    mov     r10, r8
    mov     rsi, rdx
    mov     edx, r10d
#endif
    vxorps  ymm0, ymm0, ymm0
    shr     edx, 5
    jz      .Lq83_done
    xor     eax, eax
    mov     r11d, edx
.Lq83_loop:
    imul    r10, rax, 36
    mov     r9, rax
    shl     r9, 7                   /* x byte offset = block * 128 */
    vbroadcastss ymm5, [rsi + r10]  /* d */
    vpmovsxbd ymm1, qword ptr [rsi + r10 + 4]
    vpmovsxbd ymm2, qword ptr [rsi + r10 + 12]
    vpmovsxbd ymm3, qword ptr [rsi + r10 + 20]
    vpmovsxbd ymm4, qword ptr [rsi + r10 + 28]
    vcvtdq2ps ymm1, ymm1
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vcvtdq2ps ymm4, ymm4
    vmulps  ymm1, ymm1, [rdi + r9]
    vmulps  ymm2, ymm2, [rdi + r9 + 32]
    vmulps  ymm3, ymm3, [rdi + r9 + 64]
    vmulps  ymm4, ymm4, [rdi + r9 + 96]
    vaddps  ymm1, ymm1, ymm2        /* 4 independent products, tree-summed, */
    vaddps  ymm3, ymm3, ymm4        /* then ONE scale+accumulate per block: */
    vaddps  ymm1, ymm1, ymm3        /* loop-carried chain is 1 op, not 4.   */
    vmulps  ymm1, ymm1, ymm5
    vaddps  ymm0, ymm0, ymm1
    inc     eax
    cmp     eax, r11d
    jb      .Lq83_loop

    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0x4E
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0xB1
    vaddps  xmm0, xmm0, xmm1
    vzeroupper
    EXIT_CALLEE
.Lq83_done:
    vxorps  xmm0, xmm0, xmm0
    vzeroupper
    EXIT_CALLEE

/* ------------------------------------------------------------------ */
/* float qw4_dot_q4_avx2_nofma(const float *x, const void *blk, int n) */
/* block = { f32 d; uint8 qs[16]; } (20 bytes)                        */
/* elem j    = (qs[j] & 0x0F) - 8      elements 0..15                  */
/* elem j+16 = (qs[j] >> 4)  - 8      elements 16..31                 */
/* PRECONDITION: n is a multiple of 32, same as the scalar reference. */
/* ------------------------------------------------------------------ */
FUNC(qw4_dot_q4_avx2_nofma, .-qw4_dot_q4_avx2_nofma)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx
    mov     r10, r8
    mov     rsi, rdx
    mov     edx, r10d
#endif
    vxorps  ymm0, ymm0, ymm0
    vpcmpeqd ymm2, ymm2, ymm2
    vpsrld  ymm2, ymm2, 28          /* 0x0000000F in every dword */
    vpcmpeqd ymm3, ymm3, ymm3
    vpsrld  ymm3, ymm3, 31          /* 1 in every dword */
    vpslld  ymm3, ymm3, 3           /* 8 in every dword */
    shr     edx, 5
    jz      .Lq43_done
    xor     eax, eax
    mov     r11d, edx
.Lq43_loop:
    imul    r10, rax, 20
    mov     r9, rax
    shl     r9, 7
    /* first eight packed bytes -> elements 0..7 and 16..23 */
    vpmovzxbd ymm4, qword ptr [rsi + r10 + 4]
    vpand   ymm5, ymm4, ymm2
    vpsrld  ymm4, ymm4, 4           /* zero-extended byte >> 4 is already 0..15 */
    vpsubd  ymm5, ymm5, ymm3
    vpsubd  ymm4, ymm4, ymm3
    vcvtdq2ps ymm5, ymm5
    vcvtdq2ps ymm4, ymm4
    vmulps  ymm5, ymm5, [rdi + r9 + 0]
    vmulps  ymm4, ymm4, [rdi + r9 + 64]
    vaddps  ymm5, ymm5, ymm4
    vmovaps ymm1, ymm5              /* first-half partial, unscaled */
    /* next eight packed bytes -> elements 8..15 and 24..31 */
    vpmovzxbd ymm4, qword ptr [rsi + r10 + 12]
    vpand   ymm5, ymm4, ymm2
    vpsrld  ymm4, ymm4, 4           /* zero-extended byte >> 4 is already 0..15 */
    vpsubd  ymm5, ymm5, ymm3
    vpsubd  ymm4, ymm4, ymm3
    vcvtdq2ps ymm5, ymm5
    vcvtdq2ps ymm4, ymm4
    vmulps  ymm5, ymm5, [rdi + r9 + 32]
    vmulps  ymm4, ymm4, [rdi + r9 + 96]
    vaddps  ymm5, ymm5, ymm4
    vaddps  ymm5, ymm5, ymm1        /* both halves, still unscaled */
    vbroadcastss ymm1, dword ptr [rsi + r10]   /* d, loaded last */
    vmulps  ymm5, ymm5, ymm1
    vaddps  ymm0, ymm0, ymm5
    inc     eax
    cmp     eax, r11d
    jb      .Lq43_loop

    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0x4E
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0xB1
    vaddps  xmm0, xmm0, xmm1
    vzeroupper
    EXIT_CALLEE
.Lq43_done:
    vxorps  xmm0, xmm0, xmm0
    vzeroupper
    EXIT_CALLEE

/* ------------------------------------------------------------------ */
/* float qw4_dot_q8h_avx2_nofma(const float *x, const void *blk, int n) */
/* block = { f16 d; int8 qs[32]; }  (34 bytes)                         */
/* Mirrors qw4_dot_q8_avx2_nofma except scale conversion and stride.   */
/* F16C required (dispatch gates). PRECONDITION: n % 32 == 0.           */
/* Every qword load sits inside its own block (blocks are >= 8 bytes   */
/* by format), so no per-tensor padding or final-block guard is needed. */
/* ------------------------------------------------------------------ */
FUNC(qw4_dot_q8h_avx2_nofma, .-qw4_dot_q8h_avx2_nofma)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx
    mov     r10, r8
    mov     rsi, rdx
    mov     edx, r10d
#endif
    vxorps  ymm0, ymm0, ymm0
    shr     edx, 5
    jz      .Lq8h3_done
    xor     eax, eax
    mov     r11d, edx
.Lq8h3_loop:
    imul    r10, rax, 34
    mov     r9, rax
    shl     r9, 7                   /* x byte offset = block * 128 */
    vcvtph2ps xmm5, qword ptr [rsi + r10]
    vbroadcastss ymm5, xmm5         /* d (m64 load: scale is the low half) */
    vpmovsxbd ymm1, qword ptr [rsi + r10 + 2]
    vpmovsxbd ymm2, qword ptr [rsi + r10 + 10]
    vpmovsxbd ymm3, qword ptr [rsi + r10 + 18]
    vpmovsxbd ymm4, qword ptr [rsi + r10 + 26]
    vcvtdq2ps ymm1, ymm1
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vcvtdq2ps ymm4, ymm4
    vmulps  ymm1, ymm1, [rdi + r9]
    vmulps  ymm2, ymm2, [rdi + r9 + 32]
    vmulps  ymm3, ymm3, [rdi + r9 + 64]
    vmulps  ymm4, ymm4, [rdi + r9 + 96]
    vaddps  ymm1, ymm1, ymm2
    vaddps  ymm3, ymm3, ymm4
    vaddps  ymm1, ymm1, ymm3
    vmulps  ymm1, ymm1, ymm5
    vaddps  ymm0, ymm0, ymm1
    inc     eax
    cmp     eax, r11d
    jb      .Lq8h3_loop

    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0x4E
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0xB1
    vaddps  xmm0, xmm0, xmm1
    vzeroupper
    EXIT_CALLEE
.Lq8h3_done:
    vxorps  xmm0, xmm0, xmm0
    vzeroupper
    EXIT_CALLEE

/* ------------------------------------------------------------------ */
/* float qw4_dot_q4h_avx2_nofma(const float *x, const void *blk, int n) */
/* block = { f16 d; uint8 qs[16]; } (18 bytes); nibble convention as q4. */
/* Mirrors qw4_dot_q4_avx2_nofma except scale conversion and stride.   */
/* F16C required (dispatch gates). PRECONDITION: n % 32 == 0.           */
/* Loads stay inside their own block (see the q8h note).               */
/* ------------------------------------------------------------------ */
FUNC(qw4_dot_q4h_avx2_nofma, .-qw4_dot_q4h_avx2_nofma)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx
    mov     r10, r8
    mov     rsi, rdx
    mov     edx, r10d
#endif
    vxorps  ymm0, ymm0, ymm0
    vpcmpeqd ymm2, ymm2, ymm2
    vpsrld  ymm2, ymm2, 28          /* 0x0000000F in every dword */
    vpcmpeqd ymm3, ymm3, ymm3
    vpsrld  ymm3, ymm3, 31          /* 1 in every dword */
    vpslld  ymm3, ymm3, 3           /* 8 in every dword */
    shr     edx, 5
    jz      .Lq4h3_done
    xor     eax, eax
    mov     r11d, edx
.Lq4h3_loop:
    imul    r10, rax, 18
    mov     r9, rax
    shl     r9, 7
    /* first eight packed bytes -> elements 0..7 and 16..23 */
    vpmovzxbd ymm4, qword ptr [rsi + r10 + 2]
    vpand   ymm5, ymm4, ymm2
    vpsrld  ymm4, ymm4, 4
    vpsubd  ymm5, ymm5, ymm3
    vpsubd  ymm4, ymm4, ymm3
    vcvtdq2ps ymm5, ymm5
    vcvtdq2ps ymm4, ymm4
    vmulps  ymm5, ymm5, [rdi + r9 + 0]
    vmulps  ymm4, ymm4, [rdi + r9 + 64]
    vaddps  ymm5, ymm5, ymm4
    vmovaps ymm1, ymm5              /* first-half partial, unscaled */
    /* next eight packed bytes -> elements 8..15 and 24..31 */
    vpmovzxbd ymm4, qword ptr [rsi + r10 + 10]
    vpand   ymm5, ymm4, ymm2
    vpsrld  ymm4, ymm4, 4
    vpsubd  ymm5, ymm5, ymm3
    vpsubd  ymm4, ymm4, ymm3
    vcvtdq2ps ymm5, ymm5
    vcvtdq2ps ymm4, ymm4
    vmulps  ymm5, ymm5, [rdi + r9 + 32]
    vmulps  ymm4, ymm4, [rdi + r9 + 96]
    vaddps  ymm5, ymm5, ymm4
    vaddps  ymm5, ymm5, ymm1        /* both halves, still unscaled */
    vcvtph2ps xmm1, qword ptr [rsi + r10]
    vbroadcastss ymm1, xmm1         /* d, converted last (as in q4) */
    vmulps  ymm5, ymm5, ymm1
    vaddps  ymm0, ymm0, ymm5
    inc     eax
    cmp     eax, r11d
    jb      .Lq4h3_loop

    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0x4E
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0xB1
    vaddps  xmm0, xmm0, xmm1
    vzeroupper
    EXIT_CALLEE
.Lq4h3_done:
    vxorps  xmm0, xmm0, xmm0
    vzeroupper
    EXIT_CALLEE

/* ------------------------------------------------------------------ */
/* void qw4_rmsnorm_avx2_nofma(float *out, const float *in,          */
/*                              const float *w, int n, float eps)      */
/* out = in * (1/sqrt(mean(in^2)+eps)) * w                             */
/* The scale is 1.0f/sqrtf(s) with a real division, like the scalar    */
/* reference, not rsqrtps.                                             */
/* ------------------------------------------------------------------ */
FUNC(qw4_rmsnorm_avx2_nofma, .-qw4_rmsnorm_avx2_nofma)
#ifdef _WIN32
    /* read the stack argument before pushing (pushes move [rsp+40]) */
    movss   xmm0, dword ptr [rsp + 40]
    ENTER_CALLEE
    mov     rdi, rcx
    mov     rsi, rdx
    mov     r10, r8
    mov     ecx, r9d
    mov     rdx, r10
#else
    ENTER_CALLEE
#endif
    xor     eax, eax
    vxorps  ymm2, ymm2, ymm2
    mov     r8d, ecx
    and     r8d, -16
    jz      .Lrn3_tail_start

.Lrn3_sum:
    vmovups ymm3, [rsi + rax*4]
    vmovups ymm4, [rsi + rax*4 + 32]
    vmulps  ymm3, ymm3, ymm3
    vmulps  ymm4, ymm4, ymm4
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm2, ymm2, ymm4
    add     eax, 16
    cmp     eax, r8d
    jb      .Lrn3_sum

    vextractf128 xmm1, ymm2, 1
    vaddps  xmm2, xmm2, xmm1
    vpermilps xmm1, xmm2, 0x4E
    vaddps  xmm2, xmm2, xmm1
    vpermilps xmm1, xmm2, 0xB1
    vaddps  xmm2, xmm2, xmm1

.Lrn3_tail_start:
.Lrn3_tail:
    cmp     eax, ecx
    jge     .Lrn3_have_sum
    vmovss  xmm3, [rsi + rax*4]
    vmulss  xmm3, xmm3, xmm3
    vaddss  xmm2, xmm2, xmm3
    inc     eax
    jmp     .Lrn3_tail

.Lrn3_have_sum:
    vcvtsi2ss xmm5, xmm5, ecx
    vdivss  xmm2, xmm2, xmm5
    vaddss  xmm2, xmm2, xmm0
    vsqrtss xmm2, xmm2, xmm2
    vmovss  xmm5, dword ptr [rip + .Lone]
    vdivss  xmm2, xmm5, xmm2
    vshufps xmm2, xmm2, xmm2, 0
    vinsertf128 ymm2, ymm2, xmm2, 1

    xor     eax, eax
    mov     r9d, ecx
    and     r9d, -8
    jz      .Lrn3_tail_out

.Lrn3_scale:
    vmovups ymm3, [rsi + rax*4]
    vmovups ymm4, [rdx + rax*4]
    vmulps  ymm3, ymm3, ymm2
    vmulps  ymm3, ymm3, ymm4
    vmovups [rdi + rax*4], ymm3
    add     eax, 8
    cmp     eax, r9d
    jb      .Lrn3_scale

.Lrn3_tail_out:
    cmp     eax, ecx
    jge     .Lrn3_done
    vmovss  xmm3, [rsi + rax*4]
    vmovss  xmm4, [rdx + rax*4]
    vmulss  xmm3, xmm3, xmm2
    vmulss  xmm3, xmm3, xmm4
    vmovss  [rdi + rax*4], xmm3
    inc     eax
    jmp     .Lrn3_tail_out
.Lrn3_done:
    vzeroupper
    EXIT_CALLEE

/* ================================================================== */
/* Constants                                                          */
/* ================================================================== */
#ifdef __APPLE__
.section __TEXT,__const
#else
.section .rodata
#endif
.p2align 4
.Lone:
    .float 1.0
.p2align 4
.Lmask0f:
    .byte 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f
    .byte 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f
.p2align 4
.Leight:
    .long 8, 8, 8, 8

.p2align 2
.Lone4:
    .float 1.0
.p2align 4
.Lc4_p88:
    .float 88.0, 88.0, 88.0, 88.0
.Lc4_n88:
    .float -88.0, -88.0, -88.0, -88.0
.Lc4_log2e:
    .float 1.4426950408889634, 1.4426950408889634, 1.4426950408889634, 1.4426950408889634
.Lc4_ln2:
    .float 0.6931471805599453, 0.6931471805599453, 0.6931471805599453, 0.6931471805599453
.Lc4_half:
    .float 0.5, 0.5, 0.5, 0.5
.Lc4_one:
    .float 1.0, 1.0, 1.0, 1.0
.Lc4_k5:
    .float 0.0083333338, 0.0083333338, 0.0083333338, 0.0083333338
.Lc4_k4:
    .float 0.041666667, 0.041666667, 0.041666667, 0.041666667
.Lc4_k3:
    .float 0.16666667, 0.16666667, 0.16666667, 0.16666667
.Lc4_sign:
    .long 0x80000000, 0x80000000, 0x80000000, 0x80000000
.Lc4_bias:
    .long 0x3F800000, 0x3F800000, 0x3F800000, 0x3F800000

#if defined(__ELF__)
.section .note.GNU-stack,"",@progbits
#endif
