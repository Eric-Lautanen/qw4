/*
 * QW4 ARM64 kernels (AArch64 + NEON, AAPCS64 calling convention).
 *
 * NEON is mandatory in ARMv8-A, so there is no runtime dispatch on this path:
 * these are used directly when the compiler targets aarch64.
 *
 * Addressing note: `ldr q, [xN, xM, lsl #k]` only encodes k = 0 or 4 for a
 * 128-bit access, so a float index cannot be scaled inline. Every kernel below
 * therefore walks post-indexed pointers (`ldr q4, [x0], #16`) and keeps its
 * remaining-element count in a w register. The previous version used
 * `lsl #2` throughout and had never been assembled -- it did not build at all.
 *
 * Scalar tails use `subs`/`b.ne` so the loop counter is the branch condition.
 * Each kernel is checked against its scalar C twin by `qw4 selftest`.
 */

#ifdef __APPLE__
#  define SYM(x) _##x
#else
#  define SYM(x) x
#endif

.text

/* ------------------------------------------------------------------ */
/* float qw4_dot_f32_neon(const float *a, const float *b, int n)       */
/* x0 = a, x1 = b, w2 = n, returns s0                                  */
/* ------------------------------------------------------------------ */
.globl SYM(qw4_dot_f32_neon)
SYM(qw4_dot_f32_neon):
    fmov    s0, wzr
    fmov    s1, wzr
    fmov    s2, wzr
    fmov    s3, wzr
    cmp     w2, #16
    b.lt    .Ldfn_tail

.Ldfn_loop:
    ldp     q4, q5, [x0], #32
    ldp     q6, q7, [x1], #32
    fmla    v0.4s, v4.4s, v6.4s
    fmla    v1.4s, v5.4s, v7.4s
    ldp     q16, q17, [x0], #32
    ldp     q18, q19, [x1], #32
    fmla    v2.4s, v16.4s, v18.4s
    fmla    v3.4s, v17.4s, v19.4s
    sub     w2, w2, #16
    cmp     w2, #16
    b.ge    .Ldfn_loop

    fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v0.4s, v0.4s, v2.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s

.Ldfn_tail:
    cbz     w2, .Ldfn_done
.Ldfn_tail_loop:
    ldr     s4, [x0], #4
    ldr     s5, [x1], #4
    fmadd   s0, s4, s5, s0
    subs    w2, w2, #1
    b.ne    .Ldfn_tail_loop
.Ldfn_done:
    ret

/* ------------------------------------------------------------------ */
/* float qw4_dot_q8_neon(const float *x, const void *blk, int n)       */
/* block = { f32 d; int8 qs[32]; } 36 bytes                            */
/* x0 = x, x1 = blocks, w2 = n                                         */
/* ------------------------------------------------------------------ */
.globl SYM(qw4_dot_q8_neon)
SYM(qw4_dot_q8_neon):
    fmov    s0, wzr
    lsr     w2, w2, #5              /* block count */
    cbz     w2, .Ldq8n_done

.Ldq8n_loop:
    ldr     s1, [x1], #4            /* scale */
    ld1     {v4.16b, v5.16b}, [x1], #32

    /* 32 int8 -> 8 vectors of 4 signed int32 */
    sxtl    v6.8h, v4.8b
    sxtl2   v7.8h, v4.16b
    sxtl    v16.8h, v5.8b
    sxtl2   v17.8h, v5.16b
    sxtl    v18.4s, v6.4h
    sxtl2   v19.4s, v6.8h
    sxtl    v20.4s, v7.4h
    sxtl2   v21.4s, v7.8h
    sxtl    v22.4s, v16.4h
    sxtl2   v23.4s, v16.8h
    sxtl    v24.4s, v17.4h
    sxtl2   v25.4s, v17.8h

    scvtf   v18.4s, v18.4s
    scvtf   v19.4s, v19.4s
    scvtf   v20.4s, v20.4s
    scvtf   v21.4s, v21.4s
    scvtf   v22.4s, v22.4s
    scvtf   v23.4s, v23.4s
    scvtf   v24.4s, v24.4s
    scvtf   v25.4s, v25.4s

    dup     v1.4s, v1.s[0]
    fmul    v18.4s, v18.4s, v1.4s
    fmul    v19.4s, v19.4s, v1.4s
    fmul    v20.4s, v20.4s, v1.4s
    fmul    v21.4s, v21.4s, v1.4s
    fmul    v22.4s, v22.4s, v1.4s
    fmul    v23.4s, v23.4s, v1.4s
    fmul    v24.4s, v24.4s, v1.4s
    fmul    v25.4s, v25.4s, v1.4s

    ldp     q26, q27, [x0, #0]
    ldp     q28, q29, [x0, #32]
    ldp     q30, q31, [x0, #64]
    ldp     q2,  q3,  [x0, #96]
    add     x0, x0, #128

    fmul    v18.4s, v18.4s, v26.4s
    fmul    v19.4s, v19.4s, v27.4s
    fmul    v20.4s, v20.4s, v28.4s
    fmul    v21.4s, v21.4s, v29.4s
    fmul    v22.4s, v22.4s, v30.4s
    fmul    v23.4s, v23.4s, v31.4s
    fmul    v24.4s, v24.4s, v2.4s
    fmul    v25.4s, v25.4s, v3.4s

    fadd    v18.4s, v18.4s, v19.4s
    fadd    v20.4s, v20.4s, v21.4s
    fadd    v22.4s, v22.4s, v23.4s
    fadd    v24.4s, v24.4s, v25.4s
    fadd    v18.4s, v18.4s, v20.4s
    fadd    v22.4s, v22.4s, v24.4s
    fadd    v18.4s, v18.4s, v22.4s
    fadd    v0.4s, v0.4s, v18.4s

    subs    w2, w2, #1
    b.ne    .Ldq8n_loop

    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
.Ldq8n_done:
    ret

/* ------------------------------------------------------------------ */
/* float qw4_dot_q4_neon(const float *x, const void *blk, int n)       */
/* block = { f32 d; uint8 qs[16]; } 20 bytes                           */
/* elem j    = (qs[j] & 0xF) - 8    -> elements 0..15                  */
/* elem j+16 = (qs[j] >> 4)  - 8    -> elements 16..31                 */
/* ------------------------------------------------------------------ */
.globl SYM(qw4_dot_q4_neon)
SYM(qw4_dot_q4_neon):
    fmov    s0, wzr
    lsr     w2, w2, #5
    cbz     w2, .Ldq4n_done
    movi    v2.16b, #0x0f           /* nibble mask */
    movi    v3.16b, #8              /* bias        */

.Ldq4n_loop:
    ldr     s1, [x1], #4            /* scale */
    ldr     q4, [x1], #16           /* 16 packed bytes */

    and     v5.16b, v4.16b, v2.16b        /* low nibbles  */
    ushr    v6.16b, v4.16b, #4
    and     v6.16b, v6.16b, v2.16b        /* high nibbles */
    sub     v5.16b, v5.16b, v3.16b        /* -8, wraps into two's complement */
    sub     v6.16b, v6.16b, v3.16b

    sxtl    v20.8h, v5.8b
    sxtl2   v21.8h, v5.16b
    sxtl    v22.8h, v6.8b
    sxtl2   v23.8h, v6.16b

    sxtl    v4.4s, v20.4h           /* elems  0..3  */
    sxtl2   v5.4s, v20.8h           /* elems  4..7  */
    sxtl    v6.4s, v21.4h           /* elems  8..11 */
    sxtl2   v7.4s, v21.8h           /* elems 12..15 */
    sxtl    v16.4s, v22.4h          /* elems 16..19 */
    sxtl2   v17.4s, v22.8h          /* elems 20..23 */
    sxtl    v18.4s, v23.4h          /* elems 24..27 */
    sxtl2   v19.4s, v23.8h          /* elems 28..31 */

    scvtf   v4.4s, v4.4s
    scvtf   v5.4s, v5.4s
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    scvtf   v16.4s, v16.4s
    scvtf   v17.4s, v17.4s
    scvtf   v18.4s, v18.4s
    scvtf   v19.4s, v19.4s

    dup     v1.4s, v1.s[0]
    fmul    v4.4s, v4.4s, v1.4s
    fmul    v5.4s, v5.4s, v1.4s
    fmul    v6.4s, v6.4s, v1.4s
    fmul    v7.4s, v7.4s, v1.4s
    fmul    v16.4s, v16.4s, v1.4s
    fmul    v17.4s, v17.4s, v1.4s
    fmul    v18.4s, v18.4s, v1.4s
    fmul    v19.4s, v19.4s, v1.4s

    ldp     q24, q25, [x0, #0]      /* x[0..7]    */
    ldp     q26, q27, [x0, #32]     /* x[8..15]   */
    ldp     q28, q29, [x0, #64]     /* x[16..23]  */
    ldp     q30, q31, [x0, #96]     /* x[24..31]  */
    add     x0, x0, #128

    fmul    v4.4s, v4.4s, v24.4s
    fmul    v5.4s, v5.4s, v25.4s
    fmul    v6.4s, v6.4s, v26.4s
    fmul    v7.4s, v7.4s, v27.4s
    fmul    v16.4s, v16.4s, v28.4s
    fmul    v17.4s, v17.4s, v29.4s
    fmul    v18.4s, v18.4s, v30.4s
    fmul    v19.4s, v19.4s, v31.4s

    fadd    v4.4s, v4.4s, v5.4s
    fadd    v6.4s, v6.4s, v7.4s
    fadd    v16.4s, v16.4s, v17.4s
    fadd    v18.4s, v18.4s, v19.4s
    fadd    v4.4s, v4.4s, v6.4s
    fadd    v16.4s, v16.4s, v18.4s
    fadd    v4.4s, v4.4s, v16.4s
    fadd    v0.4s, v0.4s, v4.4s

    subs    w2, w2, #1
    b.ne    .Ldq4n_loop

    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
.Ldq4n_done:
    ret

/* ------------------------------------------------------------------ */
/* void qw4_rmsnorm_neon(float*out, const float*in, const float*w,     */
/*                       int n, float eps)                             */
/* x0 = out, x1 = in, x2 = w, w3 = n, s0 = eps                         */
/* out = in * (1/sqrt(mean(in^2)+eps)) * w                             */
/* ------------------------------------------------------------------ */
.globl SYM(qw4_rmsnorm_neon)
SYM(qw4_rmsnorm_neon):
    mov     x9, x1                  /* keep the start of `in` for pass 2 */
    fmov    s1, wzr
    mov     w4, w3
    lsr     w4, w4, #2
    cbz     w4, .Lrnn_sum_tail

.Lrnn_sum:
    ldr     q2, [x1], #16
    fmla    v1.4s, v2.4s, v2.4s
    subs    w4, w4, #1
    b.ne    .Lrnn_sum

.Lrnn_sum_tail:
    /* Reduce BEFORE the scalar tail: fmadd s1,... zeroes lanes 1-3 of
     * v1, so reducing afterwards would discard the vector partial sums
     * whenever a tail runs (any n >= 5 with n % 4 != 0). qw4_dot_f32_neon
     * reduces first for the same reason. With no vector iterations v1 is
     * already zero (fmov s1, wzr), so reducing here is a no-op then. */
    faddp   v1.4s, v1.4s, v1.4s
    faddp   s1, v1.2s
    and     w5, w3, #3
    cbz     w5, .Lrnn_have
.Lrnn_tail:
    ldr     s4, [x1], #4
    fmadd   s1, s4, s4, s1
    subs    w5, w5, #1
    b.ne    .Lrnn_tail

.Lrnn_have:
    scvtf   s2, w3
    fdiv    s1, s1, s2
    fadd    s1, s1, s0
    fsqrt   s1, s1
    fmov    s2, #1.0
    fdiv    s1, s2, s1
    dup     v1.4s, v1.s[0]

    mov     x1, x9
    mov     w4, w3
    lsr     w4, w4, #2
    cbz     w4, .Lrnn_scale_tail

.Lrnn_scale:
    ldr     q2, [x1], #16
    ldr     q3, [x2], #16
    fmul    v2.4s, v2.4s, v1.4s
    fmul    v2.4s, v2.4s, v3.4s
    str     q2, [x0], #16
    subs    w4, w4, #1
    b.ne    .Lrnn_scale

.Lrnn_scale_tail:
    and     w5, w3, #3
    cbz     w5, .Lrnn_done
.Lrnn_stail:
    ldr     s2, [x1], #4
    ldr     s3, [x2], #4
    fmul    s2, s2, s1
    fmul    s2, s2, s3
    str     s2, [x0], #4
    subs    w5, w5, #1
    b.ne    .Lrnn_stail
.Lrnn_done:
    ret

/* ------------------------------------------------------------------ */
/* void qw4_vec_add_neon(float *dst, const float *src, int n)          */
/* x0 = dst, x1 = src, w2 = n                                          */
/* ------------------------------------------------------------------ */
.globl SYM(qw4_vec_add_neon)
SYM(qw4_vec_add_neon):
    mov     w3, w2
    lsr     w3, w3, #2
    cbz     w3, .Lvan_tail

.Lvan_loop:
    ldr     q0, [x0]
    ldr     q1, [x1], #16
    fadd    v0.4s, v0.4s, v1.4s
    str     q0, [x0], #16
    subs    w3, w3, #1
    b.ne    .Lvan_loop

.Lvan_tail:
    and     w4, w2, #3
    cbz     w4, .Lvan_done
.Lvan_tail_loop:
    ldr     s0, [x0]
    ldr     s1, [x1], #4
    fadd    s0, s0, s1
    str     s0, [x0], #4
    subs    w4, w4, #1
    b.ne    .Lvan_tail_loop
.Lvan_done:
    ret

/* ------------------------------------------------------------------ */
/* void qw4_vec_scale_neon(float *x, float s, int n)                   */
/* x0 = x, s0 = s, w1 = n                                              */
/* (n is in w1, not w2 -- the previous version read w2 and scaled the  */
/*  wrong number of elements whenever the caller passed anything else) */
/* ------------------------------------------------------------------ */
.globl SYM(qw4_vec_scale_neon)
SYM(qw4_vec_scale_neon):
    dup     v2.4s, v0.s[0]
    mov     w3, w1
    lsr     w3, w3, #2
    cbz     w3, .Lvsn_tail

.Lvsn_loop:
    ldr     q0, [x0]
    fmul    v0.4s, v0.4s, v2.4s
    str     q0, [x0], #16
    subs    w3, w3, #1
    b.ne    .Lvsn_loop

.Lvsn_tail:
    and     w4, w1, #3
    cbz     w4, .Lvsn_done
.Lvsn_tail_loop:
    ldr     s0, [x0]
    fmul    s0, s0, v2.s[0]
    str     s0, [x0], #4
    subs    w4, w4, #1
    b.ne    .Lvsn_tail_loop
.Lvsn_done:
    ret

/* ------------------------------------------------------------------ */
/* void qw4_vec_sigmoid_neon(float *x, int n)                          */
/* void qw4_vec_silu_neon(float *x, int n)                             */
/* x0 = x, w1 = n                                                      */
/*                                                                     */
/* The NEON rung of the pair in kernels_x86_64.S: four lanes, the same  */
/* reduction, coefficients and rounding as qw4_expf, so the result      */
/* tracks the scalar twin the way the x86 tiers do.                     */
/*                                                                     */
/* This file has no literal pool, so the constants are built in w9 and  */
/* duplicated into caller-saved v16-v26. The scalar tail reads the few  */
/* it needs back out with fmov (s26/s20/s22 are the low lanes); the     */
/* GPRs w20/w22/w26 are unrelated registers and must never be used as   */
/* if they aliased the vector lanes. Callee-saved v8-v15 untouched.     */
/* ------------------------------------------------------------------ */
.macro NEON_EXP_CONSTS
    mov     w9, #0x42B0
    lsl     w9, w9, #16
    dup     v16.4s, w9                 /* 88.0 */
    mov     w9, #0xC2B0
    lsl     w9, w9, #16
    dup     v17.4s, w9                 /* -88.0 */
    mov     w9, #0x3FB8
    lsl     w9, w9, #16
    movk    w9, #0xAA3B
    dup     v18.4s, w9                 /* log2(e) */
    mov     w9, #0x3F31
    lsl     w9, w9, #16
    movk    w9, #0x7218
    dup     v19.4s, w9                 /* ln 2 */
    mov     w9, #0x3F00
    lsl     w9, w9, #16
    dup     v20.4s, w9                 /* 0.5 */
    mov     w9, #0x3F80
    lsl     w9, w9, #16
    dup     v21.4s, w9                 /* 1.0 */
    dup     v22.4s, w9                 /* 127 << 23 */
    mov     w9, #0x3C08
    lsl     w9, w9, #16
    movk    w9, #0x8889
    dup     v23.4s, w9                 /* 1/120 */
    mov     w9, #0x3D2A
    lsl     w9, w9, #16
    movk    w9, #0xAAAB
    dup     v24.4s, w9                 /* 1/24 */
    mov     w9, #0x3E2A
    lsl     w9, w9, #16
    movk    w9, #0xAAAB
    dup     v25.4s, w9                 /* 1/6 */
    mov     w9, #0x8000
    lsl     w9, w9, #16
    dup     v26.4s, w9                 /* sign bit */
.endm

.globl SYM(qw4_vec_sigmoid_neon)
SYM(qw4_vec_sigmoid_neon):
    NEON_EXP_CONSTS
    lsr     w3, w1, #2
    cbz     w3, .Lsig_n_tail
.Lsig_n_loop:
    ldr     q0, [x0]
    fneg    v2.4s, v0.4s
    fmax    v2.4s, v2.4s, v17.4s
    fmin    v2.4s, v2.4s, v16.4s
    fmul    v3.4s, v2.4s, v18.4s
    and     v4.16b, v3.16b, v26.16b
    orr     v4.16b, v4.16b, v20.16b
    fadd    v4.4s, v4.4s, v3.4s
    fcvtzs  v4.4s, v4.4s
    scvtf   v5.4s, v4.4s
    fmul    v5.4s, v5.4s, v19.4s
    fsub    v3.4s, v2.4s, v5.4s
    fmul    v6.4s, v3.4s, v23.4s
    fadd    v6.4s, v6.4s, v24.4s
    fmul    v6.4s, v6.4s, v3.4s
    fadd    v6.4s, v6.4s, v25.4s
    fmul    v6.4s, v6.4s, v3.4s
    fadd    v6.4s, v6.4s, v20.4s
    fmul    v6.4s, v6.4s, v3.4s
    fadd    v6.4s, v6.4s, v21.4s
    fmul    v6.4s, v6.4s, v3.4s
    fadd    v6.4s, v6.4s, v21.4s
    shl     v4.4s, v4.4s, #23
    add     v4.4s, v4.4s, v22.4s
    fmul    v6.4s, v6.4s, v4.4s        /* exp(-x) */
    fadd    v7.4s, v6.4s, v21.4s
    fdiv    v0.4s, v21.4s, v7.4s
    str     q0, [x0], #16
    subs    w3, w3, #1
    b.ne    .Lsig_n_loop
.Lsig_n_tail:
    and     w4, w1, #3
    cbz     w4, .Lsig_n_done
.Lsig_n_tail_loop:
    ldr     s0, [x0]
    fneg    s2, s0
    fmax    s2, s2, s17
    fmin    s2, s2, s16
    fmul    s3, s2, s18
    fmov    w5, s3
    fmov    w6, s26
    and     w5, w5, w6
    fmov    w6, s20
    orr     w5, w5, w6
    fmov    s4, w5
    fadd    s4, s4, s3
    fcvtzs  s4, s4
    scvtf   s5, s4
    fmul    s5, s5, s19
    fsub    s3, s2, s5
    fmul    s6, s3, s23
    fadd    s6, s6, s24
    fmul    s6, s6, s3
    fadd    s6, s6, s25
    fmul    s6, s6, s3
    fadd    s6, s6, s20
    fmul    s6, s6, s3
    fadd    s6, s6, s21
    fmul    s6, s6, s3
    fadd    s6, s6, s21
    fmov    w5, s4
    lsl     w5, w5, #23
    fmov    w6, s22
    add     w5, w5, w6
    fmov    s4, w5
    fmul    s6, s6, s4
    fadd    s7, s6, s21
    fdiv    s0, s21, s7
    str     s0, [x0], #4
    subs    w4, w4, #1
    b.ne    .Lsig_n_tail_loop
.Lsig_n_done:
    ret

.globl SYM(qw4_vec_silu_neon)
SYM(qw4_vec_silu_neon):
    NEON_EXP_CONSTS
    lsr     w3, w1, #2
    cbz     w3, .Lsil_n_tail
.Lsil_n_loop:
    ldr     q0, [x0]
    mov     v1.16b, v0.16b             /* x, for the numerator */
    fneg    v2.4s, v0.4s
    fmax    v2.4s, v2.4s, v17.4s
    fmin    v2.4s, v2.4s, v16.4s
    fmul    v3.4s, v2.4s, v18.4s
    and     v4.16b, v3.16b, v26.16b
    orr     v4.16b, v4.16b, v20.16b
    fadd    v4.4s, v4.4s, v3.4s
    fcvtzs  v4.4s, v4.4s
    scvtf   v5.4s, v4.4s
    fmul    v5.4s, v5.4s, v19.4s
    fsub    v3.4s, v2.4s, v5.4s
    fmul    v6.4s, v3.4s, v23.4s
    fadd    v6.4s, v6.4s, v24.4s
    fmul    v6.4s, v6.4s, v3.4s
    fadd    v6.4s, v6.4s, v25.4s
    fmul    v6.4s, v6.4s, v3.4s
    fadd    v6.4s, v6.4s, v20.4s
    fmul    v6.4s, v6.4s, v3.4s
    fadd    v6.4s, v6.4s, v21.4s
    fmul    v6.4s, v6.4s, v3.4s
    fadd    v6.4s, v6.4s, v21.4s
    shl     v4.4s, v4.4s, #23
    add     v4.4s, v4.4s, v22.4s
    fmul    v6.4s, v6.4s, v4.4s        /* exp(-x) */
    fadd    v7.4s, v6.4s, v21.4s
    fdiv    v0.4s, v1.4s, v7.4s
    str     q0, [x0], #16
    subs    w3, w3, #1
    b.ne    .Lsil_n_loop
.Lsil_n_tail:
    and     w4, w1, #3
    cbz     w4, .Lsil_n_done
.Lsil_n_tail_loop:
    ldr     s0, [x0]
    fmov    s1, s0
    fneg    s2, s0
    fmax    s2, s2, s17
    fmin    s2, s2, s16
    fmul    s3, s2, s18
    fmov    w5, s3
    fmov    w6, s26
    and     w5, w5, w6
    fmov    w6, s20
    orr     w5, w5, w6
    fmov    s4, w5
    fadd    s4, s4, s3
    fcvtzs  s4, s4
    scvtf   s5, s4
    fmul    s5, s5, s19
    fsub    s3, s2, s5
    fmul    s6, s3, s23
    fadd    s6, s6, s24
    fmul    s6, s6, s3
    fadd    s6, s6, s25
    fmul    s6, s6, s3
    fadd    s6, s6, s20
    fmul    s6, s6, s3
    fadd    s6, s6, s21
    fmul    s6, s6, s3
    fadd    s6, s6, s21
    fmov    w5, s4
    lsl     w5, w5, #23
    fmov    w6, s22
    add     w5, w5, w6
    fmov    s4, w5
    fmul    s6, s6, s4
    fadd    s7, s6, s21
    fdiv    s0, s1, s7
    str     s0, [x0], #4
    subs    w4, w4, #1
    b.ne    .Lsil_n_tail_loop
.Lsil_n_done:
    ret

/* ------------------------------------------------------------------ */
/* void qw4_vec_axpy_neon(float *dst, float s, const float *src, int n) */
/* x0 = dst, s0 = s, x1 = src, w2 = n                                 */
/* dst[i] += s * src[i].                                              */
/* ------------------------------------------------------------------ */
.globl SYM(qw4_vec_axpy_neon)
SYM(qw4_vec_axpy_neon):
    dup     v2.4s, v0.s[0]
    lsr     w3, w2, #2
    cbz     w3, .Laxn_tail
.Laxn_loop:
    ldr     q0, [x1], #16
    fmul    v0.4s, v0.4s, v2.4s
    ldr     q1, [x0]
    fadd    v1.4s, v1.4s, v0.4s
    str     q1, [x0], #16
    subs    w3, w3, #1
    b.ne    .Laxn_loop
.Laxn_tail:
    and     w4, w2, #3
    cbz     w4, .Laxn_done
.Laxn_tail_loop:
    ldr     s0, [x1], #4
    fmul    s0, s0, s2
    ldr     s1, [x0]
    fadd    s1, s1, s0
    str     s1, [x0], #4
    subs    w4, w4, #1
    b.ne    .Laxn_tail_loop
.Laxn_done:
    ret

#if defined(__ELF__)
.section .note.GNU-stack,"",@progbits
#endif
