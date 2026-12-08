/*
 * QW4 x86-64 kernels. Hand written AVX2 + FMA.
 *
 * Two ABIs from one source:
 *   SysV  (Linux, macOS, BSD) : args rdi, rsi, rdx, rcx, r8, r9
 *   Win64 (mingw, clang-cl)   : args rcx, rdx, r8, r9, [rsp+40]
 * Each entry point moves its arguments into the SysV registers on Windows, so
 * the bodies below are shared.
 *
 * IMPORTANT: the AVX2/SSE2 paths use only xmm0-5 / ymm0-5. xmm6-15 are
 * callee-saved on Win64, so touching them would corrupt the caller; the
 * AVX-512 section additionally uses zmm16-17 (volatile on both ABIs) for
 * the q4 mask/bias instead of spilling xmm6-15. r10 and r11 are scratch on
 * both ABIs (all other GPRs used here are argument registers or caller-saved).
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
/* float qw4_dot_f32_avx2(const float *a, const float *b, int n)       */
/* ------------------------------------------------------------------ */
FUNC(qw4_dot_f32_avx2, .-qw4_dot_f32_avx2)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx
    mov     r10, r8
    mov     rsi, rdx
    mov     edx, r10d
#endif
    xor     eax, eax
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    mov     r9d, edx
    and     r9d, -32
    jz      .Ldf_tail

.Ldf_loop:
    vmovups ymm4, [rdi + rax*4]
    vmovups ymm5, [rdi + rax*4 + 32]
    vfmadd231ps ymm0, ymm4, [rsi + rax*4]
    vfmadd231ps ymm1, ymm5, [rsi + rax*4 + 32]
    vmovups ymm4, [rdi + rax*4 + 64]
    vmovups ymm5, [rdi + rax*4 + 96]
    vfmadd231ps ymm2, ymm4, [rsi + rax*4 + 64]
    vfmadd231ps ymm3, ymm5, [rsi + rax*4 + 96]
    add     eax, 32
    cmp     eax, r9d
    jb      .Ldf_loop

    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0x4E
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0xB1
    vaddps  xmm0, xmm0, xmm1

.Ldf_tail:
    cmp     eax, edx
    jge     .Ldf_done
.Ldf_tail_loop:
    vmovss  xmm1, [rdi + rax*4]
    vmulss  xmm1, xmm1, [rsi + rax*4]
    vaddss  xmm0, xmm0, xmm1
    inc     eax
    cmp     eax, edx
    jl      .Ldf_tail_loop
.Ldf_done:
    vzeroupper
    EXIT_CALLEE

/* ------------------------------------------------------------------ */
/* float qw4_dot_q8_avx2(const float *x, const void *blk, int n)       */
/* PRECONDITION: n % 32 == 0. The block count is `shr edx, 5`, so a     */
/* remainder would be dropped and the dot would be silently short - a   */
/* contract with container.c, which refuses a ragged q4/q8 tensor.      */
/* block = { f32 d; int8 qs[32]; }  (36 bytes)                         */
/* ------------------------------------------------------------------ */
FUNC(qw4_dot_q8_avx2, .-qw4_dot_q8_avx2)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx
    mov     r10, r8
    mov     rsi, rdx
    mov     edx, r10d
#endif
    vxorps  ymm0, ymm0, ymm0
    shr     edx, 5
    jz      .Ldq8_done
    xor     eax, eax
    mov     r11d, edx
.Ldq8_loop:
    imul    r10, rax, 36
    prefetcht0 [rsi + r10 + 512]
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
    vfmadd231ps ymm0, ymm1, ymm5
    inc     eax
    cmp     eax, r11d
    jb      .Ldq8_loop

    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0x4E
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0xB1
    vaddps  xmm0, xmm0, xmm1
    vzeroupper
    EXIT_CALLEE
.Ldq8_done:
    vxorps  xmm0, xmm0, xmm0
    vzeroupper
    EXIT_CALLEE

/* ------------------------------------------------------------------ */
/* float qw4_dot_q4_avx2(const float *x, const void *blk, int n)       */
/* PRECONDITION: n % 32 == 0 (see q8 above).                            */
/* block = { f32 d; uint8 qs[16]; } (20 bytes)                         */
/* elem j    = (qs[j] & 0xF) - 8      elements 0..15                   */
/* elem j+16 = (qs[j] >> 4)  - 8      elements 16..31                  */
/* ------------------------------------------------------------------ */
FUNC(qw4_dot_q4_avx2, .-qw4_dot_q4_avx2)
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
    jz      .Ldq4_done
    xor     eax, eax
    mov     r11d, edx
.Ldq4_loop:
    imul    r10, rax, 20
    prefetcht0 [rsi + r10 + 384]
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
    vbroadcastss ymm4, dword ptr [rsi + r10]   /* d, loaded last */
    vfmadd231ps ymm0, ymm5, ymm4    /* ONE FMA on the loop-carried chain */
    inc     eax
    cmp     eax, r11d
    jb      .Ldq4_loop

    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0x4E
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0xB1
    vaddps  xmm0, xmm0, xmm1
    vzeroupper
    EXIT_CALLEE
.Ldq4_done:
    vxorps  xmm0, xmm0, xmm0
    vzeroupper
    EXIT_CALLEE

/* ------------------------------------------------------------------ */
/* float qw4_dot_q8h_avx2(const float *x, const void *blk, int n)      */
/* PRECONDITION: n % 32 == 0 (see q8 above).                            */
/* block = { f16 d; int8 qs[32]; }  (34 bytes)                          */
/* Mirrors qw4_dot_q8_avx2 instruction-for-instruction except the       */
/* scale load (vcvtph2ps broadcast) and the 34-byte stride, so the      */
/* summation order - and therefore exact-subset bit equality with the   */
/* f32-scale kernel - is preserved. Requires F16C (dispatch gates).     */
/* Load-width invariant: every qword load sits inside its own block     */
/* (scale 2B + payload >= 16B here); blocks are >= 8 bytes by format,   */
/* so no per-tensor padding or final-block guard is needed.            */
/* ------------------------------------------------------------------ */
FUNC(qw4_dot_q8h_avx2, .-qw4_dot_q8h_avx2)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx
    mov     r10, r8
    mov     rsi, rdx
    mov     edx, r10d
#endif
    vxorps  ymm0, ymm0, ymm0
    shr     edx, 5
    jz      .Ldq8h_done
    xor     eax, eax
    mov     r11d, edx
.Ldq8h_loop:
    imul    r10, rax, 34
    prefetcht0 [rsi + r10 + 512]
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
    vfmadd231ps ymm0, ymm1, ymm5
    inc     eax
    cmp     eax, r11d
    jb      .Ldq8h_loop

    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0x4E
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0xB1
    vaddps  xmm0, xmm0, xmm1
    vzeroupper
    EXIT_CALLEE
.Ldq8h_done:
    vxorps  xmm0, xmm0, xmm0
    vzeroupper
    EXIT_CALLEE

/* ------------------------------------------------------------------ */
/* float qw4_dot_q4h_avx2(const float *x, const void *blk, int n)      */
/* PRECONDITION: n % 32 == 0 (see q8 above).                            */
/* block = { f16 d; uint8 qs[16]; } (18 bytes); nibble convention as q4. */
/* Mirrors qw4_dot_q4_avx2 (scale converted where the f32 broadcast     */
/* was, loaded last). Requires F16C (dispatch gates). Loads stay        */
/* inside their own block (see the q8h note: blocks are >= 8 bytes).    */
/* ------------------------------------------------------------------ */
FUNC(qw4_dot_q4h_avx2, .-qw4_dot_q4h_avx2)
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
    jz      .Ldq4h_done
    xor     eax, eax
    mov     r11d, edx
.Ldq4h_loop:
    imul    r10, rax, 18
    prefetcht0 [rsi + r10 + 384]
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
    vcvtph2ps xmm4, qword ptr [rsi + r10]
    vbroadcastss ymm4, xmm4         /* d, converted last (as in q4) */
    vfmadd231ps ymm0, ymm5, ymm4    /* ONE FMA on the loop-carried chain */
    inc     eax
    cmp     eax, r11d
    jb      .Ldq4h_loop

    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0x4E
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0xB1
    vaddps  xmm0, xmm0, xmm1
    vzeroupper
    EXIT_CALLEE
.Ldq4h_done:
    vxorps  xmm0, xmm0, xmm0
    vzeroupper
    EXIT_CALLEE

/* ------------------------------------------------------------------ */
/* ------------------------------------------------------------------ */
/* float qw4_dot_f16_avx2(const float *a, const uint16_t *b, int n)    */
/* fp16-row dot for QW4_KVF16 KV reads: 4 accumulators, 32-wide main  */
/* loop (vcvtph2ps per 8 halves), scalar tail. Requires F16C.         */
/* ------------------------------------------------------------------ */
FUNC(qw4_dot_f16_avx2, .-qw4_dot_f16_avx2)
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
    jz      .Ldf16_tail

.Ldf16_loop:
    vcvtph2ps ymm4, xmmword ptr [rsi + rax*2]
    vfmadd231ps ymm0, ymm4, [rdi + rax*4]
    vcvtph2ps ymm5, xmmword ptr [rsi + rax*2 + 16]
    vfmadd231ps ymm1, ymm5, [rdi + rax*4 + 32]
    vcvtph2ps ymm4, xmmword ptr [rsi + rax*2 + 32]
    vfmadd231ps ymm2, ymm4, [rdi + rax*4 + 64]
    vcvtph2ps ymm5, xmmword ptr [rsi + rax*2 + 48]
    vfmadd231ps ymm3, ymm5, [rdi + rax*4 + 96]
    add     eax, 32
    cmp     eax, r9d
    jb      .Ldf16_loop

    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0x4E
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0xB1
    vaddps  xmm0, xmm0, xmm1

.Ldf16_tail:
    cmp     eax, edx
    jge     .Ldf16_done
.Ldf16_tail_loop:
    movzx  r10d, word ptr [rsi + rax*2]
    vmovd   xmm1, r10d
    vcvtph2ps xmm1, xmm1
    vmulss  xmm1, xmm1, [rdi + rax*4]
    vaddss  xmm0, xmm0, xmm1
    inc     eax
    cmp     eax, edx
    jl      .Ldf16_tail_loop
.Ldf16_done:
    vzeroupper
    EXIT_CALLEE

/* ------------------------------------------------------------------ */
/* void qw4_vaxpy_f16_avx2(float *out, float w, const uint16_t *v, int n) */
/* out[j] += w * half(v[j]) for f16 KV gathers. 8-wide main loop,      */
/* scalar tail. F16C required (dispatch gates).                        */
/* ------------------------------------------------------------------ */
FUNC(qw4_vaxpy_f16_avx2, .-qw4_vaxpy_f16_avx2)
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
    jz      .Lvx16_tail

.Lvx16_loop:
    vcvtph2ps ymm4, xmmword ptr [rsi + rax*2]
    vmulps  ymm4, ymm4, ymm5
    vmovups ymm3, [rdi + rax*4]
    vaddps  ymm3, ymm3, ymm4
    vmovups [rdi + rax*4], ymm3
    add     eax, 8
    cmp     eax, r9d
    jb      .Lvx16_loop

.Lvx16_tail:
    cmp     eax, edx
    jge     .Lvx16_done
.Lvx16_tail_loop:
    movzx   r10d, word ptr [rsi + rax*2]
    vmovd   xmm1, r10d
    vcvtph2ps xmm1, xmm1
    vmulss  xmm1, xmm1, xmm0
    vaddss  xmm1, xmm1, dword ptr [rdi + rax*4]
    vmovss  dword ptr [rdi + rax*4], xmm1
    inc     eax
    cmp     eax, edx
    jl      .Lvx16_tail_loop
.Lvx16_done:
    vzeroupper
    EXIT_CALLEE

/* void qw4_rmsnorm_avx2(float*out, const float*in, const float*w,     */
/*                       int n, float eps)                             */
/* out = in * (1/sqrt(mean(in^2)+eps)) * w                             */
/* ------------------------------------------------------------------ */
FUNC(qw4_rmsnorm_avx2, .-qw4_rmsnorm_avx2)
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
    jz      .Lrn_tail_start

.Lrn_sum:
    vmovups ymm3, [rsi + rax*4]
    vmovups ymm4, [rsi + rax*4 + 32]
    vfmadd231ps ymm2, ymm3, ymm3
    vfmadd231ps ymm2, ymm4, ymm4
    add     eax, 16
    cmp     eax, r8d
    jb      .Lrn_sum

    vextractf128 xmm1, ymm2, 1
    vaddps  xmm2, xmm2, xmm1
    vpermilps xmm1, xmm2, 0x4E
    vaddps  xmm2, xmm2, xmm1
    vpermilps xmm1, xmm2, 0xB1
    vaddps  xmm2, xmm2, xmm1

.Lrn_tail_start:
.Lrn_tail:
    cmp     eax, ecx
    jge     .Lrn_have_sum
    vmovss  xmm3, [rsi + rax*4]
    vmulss  xmm3, xmm3, xmm3
    vaddss  xmm2, xmm2, xmm3
    inc     eax
    jmp     .Lrn_tail

.Lrn_have_sum:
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
    jz      .Lrn_tail_out

.Lrn_scale:
    vmovups ymm3, [rsi + rax*4]
    vmovups ymm4, [rdx + rax*4]
    vmulps  ymm3, ymm3, ymm2
    vmulps  ymm3, ymm3, ymm4
    vmovups [rdi + rax*4], ymm3
    add     eax, 8
    cmp     eax, r9d
    jb      .Lrn_scale

.Lrn_tail_out:
    cmp     eax, ecx
    jge     .Lrn_done
    vmovss  xmm3, [rsi + rax*4]
    vmovss  xmm4, [rdx + rax*4]
    vmulss  xmm3, xmm3, xmm2
    vmulss  xmm3, xmm3, xmm4
    vmovss  [rdi + rax*4], xmm3
    inc     eax
    jmp     .Lrn_tail_out

.Lrn_done:
    vzeroupper
    EXIT_CALLEE

/* ------------------------------------------------------------------ */
/* void qw4_vec_add_avx2(float *dst, const float *src, int n)          */
/* ------------------------------------------------------------------ */
FUNC(qw4_vec_add_avx2, .-qw4_vec_add_avx2)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx
    mov     r10, r8
    mov     rsi, rdx
    mov     edx, r10d
#endif
    xor     eax, eax
    mov     r9d, edx
    and     r9d, -8
    jz      .Lva_tail
.Lva_loop:
    vmovups ymm0, [rdi + rax*4]
    vaddps  ymm0, ymm0, [rsi + rax*4]
    vmovups [rdi + rax*4], ymm0
    add     eax, 8
    cmp     eax, r9d
    jb      .Lva_loop
.Lva_tail:
    cmp     eax, edx
    jge     .Lva_done
    vmovss  xmm0, [rdi + rax*4]
    vaddss  xmm0, xmm0, [rsi + rax*4]
    vmovss  [rdi + rax*4], xmm0
    inc     eax
    jmp     .Lva_tail
.Lva_done:
    vzeroupper
    EXIT_CALLEE

/* ------------------------------------------------------------------ */
/* void qw4_vec_scale_avx2(float *x, float s, int n)                   */
/* s is the 2nd argument, so it arrives in xmm1 on Win64 and in xmm0  */
/* on SysV, and n in r8d / esi respectively; the body uses the Win64  */
/* slots, so normalise SysV into them here (as the SSE2 rung does in  */
/* the other direction). Without this the SysV build scales by the    */
/* caller's leftover xmm1 and takes its trip count from leftover edx. */
/* ------------------------------------------------------------------ */
FUNC(qw4_vec_scale_avx2, .-qw4_vec_scale_avx2)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx
    mov     r10, r8
    mov     edx, r10d
    vbroadcastss ymm1, xmm1
#else
    mov     edx, esi
    vbroadcastss ymm1, xmm0
#endif
    xor     eax, eax
    mov     r9d, edx
    and     r9d, -8
    jz      .Lvs_tail
.Lvs_loop:
    vmovups ymm0, [rdi + rax*4]
    vmulps  ymm0, ymm0, ymm1
    vmovups [rdi + rax*4], ymm0
    add     eax, 8
    cmp     eax, r9d
    jb      .Lvs_loop
.Lvs_tail:
    cmp     eax, edx
    jge     .Lvs_done
    vmovss  xmm0, [rdi + rax*4]
    vmulss  xmm0, xmm0, xmm1
    vmovss  [rdi + rax*4], xmm0
    inc     eax
    jmp     .Lvs_tail
.Lvs_done:
    vzeroupper
    EXIT_CALLEE

/* ------------------------------------------------------------------ */
/* void qw4_vec_sigmoid_avx2(float *x, int n)                          */
/* void qw4_vec_silu_avx2(float *x, int n)                             */
/* In place: y = 1/(1+exp(-x)) and y = x/(1+exp(-x)).                 */
/*                                                                    */
/* They replace the serial loops around qw4_expf that the hyper-       */
/* connection mix and the GDN conv ran per element: 655k sigmoids and  */
/* 328k silus a token, measured at 6.1 ms of a 115 ms warm token and   */
/* the largest non-matvec stretch left in the token.                  */
/*                                                                    */
/* exp(-x) uses the same reduction, the same six coefficients and the  */
/* same rounding (add +-0.5, truncate toward zero) as qw4_expf in       */
/* src/sys.c, so the result matches the scalar twin to the last ulp.   */
/* Past +-88 the scalar saturates and this clamps; both then give 0 or */
/* 1 to within 1e-38. NaN is clamped rather than propagated, which is  */
/* a deliberate divergence from the twin: no per-token input to these  */
/* kernels is NaN, and the compare would cost a pass per vector.       */
/* ------------------------------------------------------------------ */
.macro EXP_NEG8
    vxorps      ymm1, ymm0, YMMWORD PTR [rip + .Lc_sign]
    vmaxps      ymm1, ymm1, YMMWORD PTR [rip + .Lc_n88]
    vminps      ymm1, ymm1, YMMWORD PTR [rip + .Lc_p88]
    vmulps      ymm2, ymm1, YMMWORD PTR [rip + .Lc_log2e]
    vandps      ymm3, ymm2, YMMWORD PTR [rip + .Lc_sign]
    vorps       ymm3, ymm3, YMMWORD PTR [rip + .Lc_half]
    vaddps      ymm3, ymm3, ymm2
    vcvttps2dq  ymm3, ymm3
    vcvtdq2ps   ymm5, ymm3
    vmulps      ymm5, ymm5, YMMWORD PTR [rip + .Lc_ln2]
    vsubps      ymm2, ymm1, ymm5
    vmulps      ymm4, ymm2, YMMWORD PTR [rip + .Lc_k5]
    vaddps      ymm4, ymm4, YMMWORD PTR [rip + .Lc_k4]
    vmulps      ymm4, ymm4, ymm2
    vaddps      ymm4, ymm4, YMMWORD PTR [rip + .Lc_k3]
    vmulps      ymm4, ymm4, ymm2
    vaddps      ymm4, ymm4, YMMWORD PTR [rip + .Lc_half]
    vmulps      ymm4, ymm4, ymm2
    vaddps      ymm4, ymm4, YMMWORD PTR [rip + .Lc_one8]
    vmulps      ymm4, ymm4, ymm2
    vaddps      ymm4, ymm4, YMMWORD PTR [rip + .Lc_one8]
    vpslld      ymm5, ymm3, 23
    vpaddd      ymm5, ymm5, YMMWORD PTR [rip + .Lc_bias]
    vmulps      ymm4, ymm4, ymm5
.endm

FUNC(qw4_vec_sigmoid_avx2, .-qw4_vec_sigmoid_avx2)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx
    mov     esi, edx
#endif
    xor     eax, eax
    mov     r9d, esi
    and     r9d, -8
    jz      .Lsig_tail
.Lsig_loop:
    vmovups ymm0, [rdi + rax*4]
    EXP_NEG8
    vaddps  ymm5, ymm4, YMMWORD PTR [rip + .Lc_one8]
    vmovaps ymm1, YMMWORD PTR [rip + .Lc_one8]
    vdivps  ymm0, ymm1, ymm5
    vmovups [rdi + rax*4], ymm0
    add     eax, 8
    cmp     eax, r9d
    jb      .Lsig_loop
.Lsig_tail:
    cmp     eax, esi
    jge     .Lsig_done
.Lsig_tail_loop:
    vmovss  xmm0, [rdi + rax*4]
    EXP_NEG8
    vaddss  xmm5, xmm4, DWORD PTR [rip + .Lone]
    vmovss  xmm1, DWORD PTR [rip + .Lone]
    vdivss  xmm0, xmm1, xmm5
    vmovss  [rdi + rax*4], xmm0
    inc     eax
    jmp     .Lsig_tail
.Lsig_done:
    vzeroupper
    EXIT_CALLEE

FUNC(qw4_vec_silu_avx2, .-qw4_vec_silu_avx2)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx
    mov     esi, edx
#endif
    xor     eax, eax
    mov     r9d, esi
    and     r9d, -8
    jz      .Lsil_tail
.Lsil_loop:
    vmovups ymm0, [rdi + rax*4]
    EXP_NEG8
    vaddps  ymm5, ymm4, YMMWORD PTR [rip + .Lc_one8]
    vdivps  ymm0, ymm0, ymm5
    vmovups [rdi + rax*4], ymm0
    add     eax, 8
    cmp     eax, r9d
    jb      .Lsil_loop
.Lsil_tail:
    cmp     eax, esi
    jge     .Lsil_done
.Lsil_tail_loop:
    vmovss  xmm0, [rdi + rax*4]
    EXP_NEG8
    vaddss  xmm5, xmm4, DWORD PTR [rip + .Lone]
    vdivss  xmm0, xmm0, xmm5
    vmovss  [rdi + rax*4], xmm0
    inc     eax
    jmp     .Lsil_tail
.Lsil_done:
    vzeroupper
    EXIT_CALLEE

/* ------------------------------------------------------------------ */
/* void qw4_vec_axpy_avx2(float *dst, float s, const float *src, int n) */
/* dst[i] += s * src[i].                                               */
/*                                                                    */
/* The delta rule writes its 128-wide state rows with this 8.4M times a */
/* token and the hyper-connection combine rewrites four 2048-wide        */
/* streams with it; both were plain scalar C in the token path.         */
/* ------------------------------------------------------------------ */
FUNC(qw4_vec_axpy_avx2, .-qw4_vec_axpy_avx2)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx                /* dst */
    vmovaps xmm0, xmm1              /* s: arg 1 is xmm1 on Win64 */
    mov     rsi, r8                 /* src */
    mov     edx, r9d                /* n */
#endif
    vbroadcastss ymm1, xmm0
    xor     eax, eax
    mov     r9d, edx
    and     r9d, -8
    jz      .Lax_tail
.Lax_loop:
    vmovups ymm0, [rsi + rax*4]
    vmulps  ymm0, ymm0, ymm1
    vaddps  ymm0, ymm0, [rdi + rax*4]
    vmovups [rdi + rax*4], ymm0
    add     eax, 8
    cmp     eax, r9d
    jb      .Lax_loop
.Lax_tail:
    cmp     eax, edx
    jge     .Lax_done
.Lax_tail_loop:
    vmovss  xmm0, [rsi + rax*4]
    vmulss  xmm0, xmm0, xmm1
    vaddss  xmm0, xmm0, [rdi + rax*4]
    vmovss  [rdi + rax*4], xmm0
    inc     eax
    jmp     .Lax_tail
.Lax_done:
    vzeroupper
    EXIT_CALLEE

#ifdef __APPLE__
.section __TEXT,__const
#else
.section .rodata
#endif
.p2align 2
.Lone:
    .float 1.0

/* 8-lane copies for the vector exp above: a VEX arithmetic instruction has
 * no broadcast-from-memory form, so each constant is stored eight times. */
.p2align 5
.Lc_p88:
    .float 88.0, 88.0, 88.0, 88.0, 88.0, 88.0, 88.0, 88.0
.Lc_n88:
    .float -88.0, -88.0, -88.0, -88.0, -88.0, -88.0, -88.0, -88.0
.Lc_log2e:
    .float 1.4426950408889634, 1.4426950408889634, 1.4426950408889634, 1.4426950408889634
    .float 1.4426950408889634, 1.4426950408889634, 1.4426950408889634, 1.4426950408889634
.Lc_ln2:
    .float 0.6931471805599453, 0.6931471805599453, 0.6931471805599453, 0.6931471805599453
    .float 0.6931471805599453, 0.6931471805599453, 0.6931471805599453, 0.6931471805599453
.Lc_half:
    .float 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5
.Lc_one8:
    .float 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0
.Lc_k5:
    .float 0.0083333338, 0.0083333338, 0.0083333338, 0.0083333338
    .float 0.0083333338, 0.0083333338, 0.0083333338, 0.0083333338
.Lc_k4:
    .float 0.041666667, 0.041666667, 0.041666667, 0.041666667
    .float 0.041666667, 0.041666667, 0.041666667, 0.041666667
.Lc_k3:
    .float 0.16666667, 0.16666667, 0.16666667, 0.16666667
    .float 0.16666667, 0.16666667, 0.16666667, 0.16666667
.Lc_sign:
    .long 0x80000000, 0x80000000, 0x80000000, 0x80000000
    .long 0x80000000, 0x80000000, 0x80000000, 0x80000000
.Lc_bias:
    .long 0x3F800000, 0x3F800000, 0x3F800000, 0x3F800000
    .long 0x3F800000, 0x3F800000, 0x3F800000, 0x3F800000
#if defined(__ELF__)
.section .note.GNU-stack,"",@progbits
#endif

/* ================================================================== */
/* AVX-512 kernels.                                                    */
/* NOTE: the rmsnorm constant above opens .rodata, so return to .text   */
/* before emitting code again or the kernels land in read-only data.    */
/* ================================================================== */
.text
/* ------------------------------------------------------------------ */
/* Kernels                                                            */
/* Zen4/Zen5, Skylake-SP and later. 512-bit: 16 floats or 16 dwords     */
/* per vector, with vpmovzxbd / vpmovsxbd doing the quantised expand.   */
/* Only zmm0-5 are used, plus zmm16-17 (nibble mask, bias) in the q4     */
/* kernel. zmm16-31 are caller-saved on Win64, so no spill is needed.    */
/* ================================================================== */

/* float qw4_dot_f32_avx512(const float *a, const float *b, int n) */
FUNC(qw4_dot_f32_avx512, .-qw4_dot_f32_avx512)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx
    mov     r10, r8
    mov     rsi, rdx
    mov     edx, r10d
#endif
    vpxord  zmm0, zmm0, zmm0
    vpxord  zmm1, zmm1, zmm1
    vpxord  zmm2, zmm2, zmm2
    vpxord  zmm3, zmm3, zmm3
    xor     eax, eax
    mov     r9d, edx
    and     r9d, -64
    jz      .Ldf5_tail

.Ldf5_loop:
    vmovups zmm4, [rdi + rax*4]
    vmovups zmm5, [rsi + rax*4]
    vfmadd231ps zmm0, zmm4, zmm5
    vmovups zmm4, [rdi + rax*4 + 64]
    vmovups zmm5, [rsi + rax*4 + 64]
    vfmadd231ps zmm1, zmm4, zmm5
    vmovups zmm4, [rdi + rax*4 + 128]
    vmovups zmm5, [rsi + rax*4 + 128]
    vfmadd231ps zmm2, zmm4, zmm5
    vmovups zmm4, [rdi + rax*4 + 192]
    vmovups zmm5, [rsi + rax*4 + 192]
    vfmadd231ps zmm3, zmm4, zmm5
    add     eax, 64
    cmp     eax, r9d
    jb      .Ldf5_loop

    vaddps  zmm0, zmm0, zmm1
    vaddps  zmm2, zmm2, zmm3
    vaddps  zmm0, zmm0, zmm2
    vextractf64x4 ymm1, zmm0, 1
    vaddps  ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0x4E
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0xB1
    vaddps  xmm0, xmm0, xmm1

.Ldf5_tail:
    cmp     eax, edx
    jge     .Ldf5_done
.Ldf5_tail_loop:
    vmovss  xmm1, [rdi + rax*4]
    vmulss  xmm1, xmm1, [rsi + rax*4]
    vaddss  xmm0, xmm0, xmm1
    inc     eax
    cmp     eax, edx
    jl      .Ldf5_tail_loop
.Ldf5_done:
    vzeroupper
    EXIT_CALLEE

/* float qw4_dot_q8_avx512(const float *x, const void *blk, int n) */
/* PRECONDITION: n % 32 == 0 - `shr edx, 5` drops a remainder. */
FUNC(qw4_dot_q8_avx512, .-qw4_dot_q8_avx512)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx
    mov     r10, r8
    mov     rsi, rdx
    mov     edx, r10d
#endif
    vpxord  zmm0, zmm0, zmm0
    shr     edx, 5
    jz      .Ldq85_done
    xor     eax, eax
    mov     r11d, edx

.Ldq85_loop:
    imul    r10, rax, 36
    prefetcht0 [rsi + r10 + 512]
    mov     r9, rax
    shl     r9, 7
    vbroadcastss zmm5, dword ptr [rsi + r10]
    vpmovsxbd zmm1, xmmword ptr [rsi + r10 + 4]
    vpmovsxbd zmm2, xmmword ptr [rsi + r10 + 20]
    vcvtdq2ps zmm1, zmm1
    vcvtdq2ps zmm2, zmm2
    vmulps  zmm1, zmm1, [rdi + r9]
    vmulps  zmm2, zmm2, [rdi + r9 + 64]
    vaddps  zmm1, zmm1, zmm2
    vfmadd231ps zmm0, zmm1, zmm5     /* one scale+accumulate per block */
    inc     eax
    cmp     eax, r11d
    jb      .Ldq85_loop

    vextractf64x4 ymm1, zmm0, 1
    vaddps  ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0x4E
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0xB1
    vaddps  xmm0, xmm0, xmm1
    vzeroupper
    EXIT_CALLEE
.Ldq85_done:
    vxorps  xmm0, xmm0, xmm0
    vzeroupper
    EXIT_CALLEE

/* float qw4_dot_q4_avx512(const float *x, const void *blk, int n) */
/* PRECONDITION: n % 32 == 0 (see q8_avx512 above). 384 B prefetch. */
FUNC(qw4_dot_q4_avx512, .-qw4_dot_q4_avx512)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx
    mov     r10, r8
    mov     rsi, rdx
    mov     edx, r10d
#endif
    vpxord  zmm0, zmm0, zmm0
    vpternlogd zmm16, zmm16, zmm16, 0xFF   /* all ones; zmm16-31 are volatile on */
    vpsrld  zmm16, zmm16, 28               /* Win64, so nothing is saved/restored */
    vpternlogd zmm17, zmm17, zmm17, 0xFF
    vpsrld  zmm17, zmm17, 31
    vpslld  zmm17, zmm17, 3                /* 8 per dword */
    shr     edx, 5
    jz      .Ldq45_done
    xor     eax, eax
    mov     r11d, edx

.Ldq45_loop:
    imul    r10, rax, 20
    prefetcht0 [rsi + r10 + 384]
    mov     r9, rax
    shl     r9, 7
    vbroadcastss zmm5, dword ptr [rsi + r10]
    vpmovzxbd zmm2, xmmword ptr [rsi + r10 + 4]
    vpandd  zmm3, zmm2, zmm16
    vpsrld  zmm2, zmm2, 4                  /* already 0..15 */
    vpsubd  zmm3, zmm3, zmm17
    vpsubd  zmm2, zmm2, zmm17
    vcvtdq2ps zmm3, zmm3
    vcvtdq2ps zmm2, zmm2
    vmulps  zmm3, zmm3, [rdi + r9]
    vmulps  zmm2, zmm2, [rdi + r9 + 64]
    vaddps  zmm3, zmm3, zmm2
    vfmadd231ps zmm0, zmm3, zmm5
    inc     eax
    cmp     eax, r11d
    jb      .Ldq45_loop

    vextractf64x4 ymm1, zmm0, 1
    vaddps  ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0x4E
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0xB1
    vaddps  xmm0, xmm0, xmm1
    vzeroupper
    EXIT_CALLEE
.Ldq45_done:
    vxorps  xmm0, xmm0, xmm0
    vzeroupper
    EXIT_CALLEE

/* float qw4_dot_q8h_avx512(const float *x, const void *blk, int n) */
/* PRECONDITION: n % 32 == 0. block = { f16 d; int8 qs[32]; } (34 B).  */
/* Mirrors qw4_dot_q8_avx512 except scale conversion and stride;      */
/* F16C required (dispatch gates).                                    */
FUNC(qw4_dot_q8h_avx512, .-qw4_dot_q8h_avx512)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx
    mov     r10, r8
    mov     rsi, rdx
    mov     edx, r10d
#endif
    vpxord  zmm0, zmm0, zmm0
    shr     edx, 5
    jz      .Ldq8h5_done
    xor     eax, eax
    mov     r11d, edx

.Ldq8h5_loop:
    imul    r10, rax, 34
    prefetcht0 [rsi + r10 + 512]
    mov     r9, rax
    shl     r9, 7
    vcvtph2ps xmm5, qword ptr [rsi + r10]
    vbroadcastss zmm5, xmm5
    vpmovsxbd zmm1, xmmword ptr [rsi + r10 + 2]
    vpmovsxbd zmm2, xmmword ptr [rsi + r10 + 18]
    vcvtdq2ps zmm1, zmm1
    vcvtdq2ps zmm2, zmm2
    vmulps  zmm1, zmm1, [rdi + r9]
    vmulps  zmm2, zmm2, [rdi + r9 + 64]
    vaddps  zmm1, zmm1, zmm2
    vfmadd231ps zmm0, zmm1, zmm5
    inc     eax
    cmp     eax, r11d
    jb      .Ldq8h5_loop

    vextractf64x4 ymm1, zmm0, 1
    vaddps  ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0x4E
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0xB1
    vaddps  xmm0, xmm0, xmm1
    vzeroupper
    EXIT_CALLEE
.Ldq8h5_done:
    vxorps  xmm0, xmm0, xmm0
    vzeroupper
    EXIT_CALLEE

/* float qw4_dot_q4h_avx512(const float *x, const void *blk, int n) */
/* PRECONDITION: n % 32 == 0. block = { f16 d; uint8 qs[16]; } (18 B). */
/* Mirrors qw4_dot_q4_avx512 except scale conversion and stride;      */
/* F16C required (dispatch gates).                                    */
FUNC(qw4_dot_q4h_avx512, .-qw4_dot_q4h_avx512)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx
    mov     r10, r8
    mov     rsi, rdx
    mov     edx, r10d
#endif
    vpxord  zmm0, zmm0, zmm0
    vpternlogd zmm16, zmm16, zmm16, 0xFF
    vpsrld  zmm16, zmm16, 28
    vpternlogd zmm17, zmm17, zmm17, 0xFF
    vpsrld  zmm17, zmm17, 31
    vpslld  zmm17, zmm17, 3                /* 8 per dword */
    shr     edx, 5
    jz      .Ldq4h5_done
    xor     eax, eax
    mov     r11d, edx

.Ldq4h5_loop:
    imul    r10, rax, 18
    prefetcht0 [rsi + r10 + 384]
    mov     r9, rax
    shl     r9, 7
    vcvtph2ps xmm5, qword ptr [rsi + r10]
    vbroadcastss zmm5, xmm5
    vpmovzxbd zmm2, xmmword ptr [rsi + r10 + 2]
    vpandd  zmm3, zmm2, zmm16
    vpsrld  zmm2, zmm2, 4                  /* already 0..15 */
    vpsubd  zmm3, zmm3, zmm17
    vpsubd  zmm2, zmm2, zmm17
    vcvtdq2ps zmm3, zmm3
    vcvtdq2ps zmm2, zmm2
    vmulps  zmm3, zmm3, [rdi + r9]
    vmulps  zmm2, zmm2, [rdi + r9 + 64]
    vaddps  zmm3, zmm3, zmm2
    vfmadd231ps zmm0, zmm3, zmm5
    inc     eax
    cmp     eax, r11d
    jb      .Ldq4h5_loop

    vextractf64x4 ymm1, zmm0, 1
    vaddps  ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0x4E
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0xB1
    vaddps  xmm0, xmm0, xmm1
    vzeroupper
    EXIT_CALLEE
.Ldq4h5_done:
    vxorps  xmm0, xmm0, xmm0
    vzeroupper
    EXIT_CALLEE

/* float qw4_dot_f16_avx512(const float *a, const uint16_t *b, int n) */
/* fp16-row dot for QW4_KVF16 KV reads: 4 zmm accumulators, 64-wide   */
/* main loop (vcvtph2ps zmm per 16 halves), scalar tail. F16C req.    */
FUNC(qw4_dot_f16_avx512, .-qw4_dot_f16_avx512)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx
    mov     r10, r8
    mov     rsi, rdx
    mov     edx, r10d
#endif
    vpxord  zmm0, zmm0, zmm0
    vpxord  zmm1, zmm1, zmm1
    vpxord  zmm2, zmm2, zmm2
    vpxord  zmm3, zmm3, zmm3
    xor     eax, eax
    mov     r9d, edx
    and     r9d, -64
    jz      .Ldf165_tail

.Ldf165_loop:
    vcvtph2ps zmm4, ymmword ptr [rsi + rax*2]
    vfmadd231ps zmm0, zmm4, [rdi + rax*4]
    vcvtph2ps zmm5, ymmword ptr [rsi + rax*2 + 32]
    vfmadd231ps zmm1, zmm5, [rdi + rax*4 + 64]
    vcvtph2ps zmm4, ymmword ptr [rsi + rax*2 + 64]
    vfmadd231ps zmm2, zmm4, [rdi + rax*4 + 128]
    vcvtph2ps zmm5, ymmword ptr [rsi + rax*2 + 96]
    vfmadd231ps zmm3, zmm5, [rdi + rax*4 + 192]
    add     eax, 64
    cmp     eax, r9d
    jb      .Ldf165_loop

    vaddps  zmm0, zmm0, zmm1
    vaddps  zmm2, zmm2, zmm3
    vaddps  zmm0, zmm0, zmm2
    vextractf64x4 ymm1, zmm0, 1
    vaddps  ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0x4E
    vaddps  xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0xB1
    vaddps  xmm0, xmm0, xmm1

.Ldf165_tail:
    cmp     eax, edx
    jge     .Ldf165_done
.Ldf165_tail_loop:
    movzx  r10d, word ptr [rsi + rax*2]
    vmovd   xmm1, r10d
    vcvtph2ps xmm1, xmm1
    vmulss  xmm1, xmm1, [rdi + rax*4]
    vaddss  xmm0, xmm0, xmm1
    inc     eax
    cmp     eax, edx
    jl      .Ldf165_tail_loop
.Ldf165_done:
    vzeroupper
    EXIT_CALLEE

/* void qw4_vaxpy_f16_avx512(float *out, float w, const uint16_t *v, int n) */
/* out[j] += w * half(v[j]) for f16 KV gathers. 16-wide main loop,     */
/* scalar tail. F16C required (dispatch gates).                       */
FUNC(qw4_vaxpy_f16_avx512, .-qw4_vaxpy_f16_avx512)
    ENTER_CALLEE
#ifdef _WIN32
    mov     rdi, rcx
    mov     rsi, r8
    mov     edx, r9d
    movss   xmm0, xmm1
#endif
    vbroadcastss zmm5, xmm0
    xor     eax, eax
    mov     r9d, edx
    and     r9d, -16
    jz      .Lvx165_tail

.Lvx165_loop:
    vcvtph2ps zmm4, ymmword ptr [rsi + rax*2]
    vmulps  zmm4, zmm4, zmm5
    vmovups zmm3, [rdi + rax*4]
    vaddps  zmm3, zmm3, zmm4
    vmovups [rdi + rax*4], zmm3
    add     eax, 16
    cmp     eax, r9d
    jb      .Lvx165_loop

.Lvx165_tail:
    cmp     eax, edx
    jge     .Lvx165_done
.Lvx165_tail_loop:
    movzx   r10d, word ptr [rsi + rax*2]
    vmovd   xmm1, r10d
    vcvtph2ps xmm1, xmm1
    vmulss  xmm1, xmm1, xmm0
    vaddss  xmm1, xmm1, dword ptr [rdi + rax*4]
    vmovss  dword ptr [rdi + rax*4], xmm1
    inc     eax
    cmp     eax, edx
    jl      .Lvx165_tail_loop
.Lvx165_done:
    vzeroupper
    EXIT_CALLEE
