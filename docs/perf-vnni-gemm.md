# Design note: tiled GEMM (then VNNI) for prefill dense projections

Status: design only, no code. Every number below was measured on this box
(Ryzen 7 8840HS, 8C/16T) unless attributed. Written 2026-12-05 after the
prefill batching stages (hc_mix, GDN and SA projections via
`qw4_matvec_multi`) landed.

## Why prefill, why now

Prefill is compute-bound, not read-bound (kepler's arithmetic, #405): the
routed MoE alone is 2.26 GFLOP/token and dense projections carry the
other ~7 GFLOP/token; at the measured 89 ms/token that is the whole
forward running at roughly the current kernel's rate (~100 GFLOP/s).
Batching already amortises slab reads, so there is little read left to
save — a 4K prompt costs ~6 minutes because ~36 TFLOP at ~100 GFLOP/s.

The current `qw4_matvec_multi` still dequantises each weight row once per
token dot. For a 64-token chunk that is 64 unpacks per weight element to
feed 64 FMA dots. The ceiling case is a tiled GEMM: unpack each weight
tile once, reuse it across the token tile in registers. llama.cpp reports
3–7× for its tiled int8 mul_mat on prompt processing (PR #27851) and
1.68–3.24× for VNNI repack kernels (PR #30036). Neither number transfers
directly — their shapes and baseline differ — but the direction is the
same: prefill is the only phase with a published multiple left.

Decode does not benefit: llama measures VNNI at 1.00× for token
generation, and decode here runs at the memory rate (25.6 GB/s aggregate
at plateau). This design is prefill-only; the GEMV decode path is
untouched.

## Step 1 (recommended first): tiled f32 GEMM, no quality change

Unpack-once with existing f32 accumulation keeps outputs bit-identical
(up to summation order, which for a fixed tile shape is deterministic),
needs no activation quantisation, and reuses the same microkernel shape
a later VNNI version would. If it does not beat `qw4_matvec_multi` by
>2× on GDN shapes in a scratch prototype, the VNNI version will not
either and both should be dropped.

Tile sketch for one projection (weights W[M×K] q4/q8, activations
X[B×K], B = chunk tokens):

- M-tile 16 rows × K in steps of 64: load 16 weight rows × 64 cols,
  dequantise once into zmm registers (16×64 f32 = 64 zmm regs — too
  many; work in 4-row × 64-col panels: 4 rows unpacked, then loop over
  B tokens' activations in zmm broadcasts/FMA).
- Per panel: unpack cost O(4×64) amortised over B=64 tokens; FMA work
  O(4×64×B). At B=64 the unpack share falls by ~64× vs per-token dots.
- Accumulate in f32 exactly as the dot kernels do (per-row sequential
  over K), so results are bit-identical if the K-loop order matches the
  existing kernel's block order. Verify against `qw4_matvec_multi`
  output byte-for-byte on random fixtures before trusting it.

Integration: a new `qw4_gemm_q4/q8` entry behind the existing dispatch
seam is wrong for R2/R3 reasons (selection must stay in dispatch.c, and
every tier needs its asm). The honest shape mirrors the dot kernels:
`qw4_gemm_q4_avx512` etc. in kernels_x86_64.S + fallback tiers + NEON +
scalar twin + selftest cases. That is the expensive part, and it is why
the scratch prototype gates it: measure the ceiling with intrinsics in
scratch first (allowed there, removed after), and only write tiers if
the ceiling clears 2×.

Shapes that matter (from the batched prefill, B=64):
GDN qk/v/z 4096×2048, GDN out 2048×4096, SA wq 8192×2048, SA wo
2048×4096, hc up 8192×256 and down 260×8192 (small-M, still GEMM-shaped).
MoE experts are excluded initially: per-expert token counts are small
(~1–4), so GEMV is already the right shape there.

## Step 2: VNNI int8 GEMM (only if step 1's ceiling says compute is the wall)

Activation quantisation per 32 values (amax scale, uint8 offset +128 as
in the spike) feeding `vpdpbusd`. The spike in docs/perf-gaps.md is the
cautionary tale: per-block reduction makes naive VNNI *slower* than
dequant+FMA (12.3 vs 14.2 Gelem/s). The winning form is llama's repacked
layout: weights repacked at load into panels where one zmm `vpdpbusd`
feeds 16 s32 lanes with a fixed token×group mapping, scales applied as
f32 FMA per 32-column superblock segment. Repacking dense weights only
(~2.4 GB) at load is seconds; experts stay.

Quality gate exists now: `qw4-ppcheck` on README.md (240 scored tokens)
must not regress beyond noise vs the f32-tiled version before any of
this ships. Activation int8 quantisation error measured in the spike
was small on random data (scalar-quant reference matched f32 to
~0.5% of dot std); real activations with outliers are the risk, and
per-32 amax scaling is the mitigation already in the spike design.

## What this does not solve

- Cold decode (disk-bound): bytes, not FLOPs. 2-bit slabs are the lever
  there, costed separately in perf-gaps.
- MTP verify: a 4-token verify pass would use this GEMM at B=4, where
  unpack amortisation is only 4× — measured verify/decode ratio is
  currently ~2.3×; even a 3× GEMM leaves it marginal. MTP stays parked
  until prefill GEMM exists and is re-measured at B=4.
- Small prompts: B=1–8 prefill (chat TTFT for short prompts) gains
  little from tiling; the GEMV path remains correct there.

## Prototype plan (scratch, before any src/)

1. Microkernel: 4-row × 64-col panel, B=64 tokens, f32 FMA loop with
   intrinsics in scratch C; shapes 4096×2048 (q4) and 8192×2048 (q8 wq
   is q4 in slim — use q4).
2. Compare Gelem/s and GFLOP/s vs `qw4_matvec_multi` on identical data,
   interleaved, single lock session, plateau rule.
3. Gate: >2× → write the R2 kernel set (asm both ABIs, scalar twin,
   selftest); <2× → record and drop, revisit only if a discrete-GPU or
   wider-vector target appears.

## Prototype result (2026-12-05, autovec version)

Scratch C (`-march=native -ffast-math`, single thread, 4096×2048 q4,
B=64, weights L3-resident): per-token dots 24.8–25.5 GFLOP/s; tiled
unpack-once panel (stack panel, autovectorised FMA) 32.8–33.7 GFLOP/s —
**1.32×**, below the 2× gate. Two consecutive runs agreed. A hand-written
register-blocked asm microkernel (panel held in zmm registers across all
64 tokens instead of spilling through a stack array) would do better,
but by how much is unproven — llama's 3–7× is int8 tiled vs their
per-token unpack baseline on their shapes. Verdict: do not start the R2
kernel set on this evidence; revisit if a register-blocked asm prototype
in scratch clears 2×, or if VNNI repack work is undertaken for other
reasons and can share the tile structure.
