# Design: 3-bit expert slabs (`--expert-q3`)

Status: **closed on quality, 2026-12-06.** Uniform q3 experts rejected (paired
ΔNLL +0.0952 > +0.06 band, §4.2). By-hotness tier split not demonstrated
≤ +0.03 on code (measured +0.039; prose −0.028 is chaotic divergence under
perturbation, unexplained at the container level because the probe container
was deleted before the byte-compare, §4.3). Planar-2 and by-projection variants
rejected in simulation (relRMSE). Byte lane closed on every variant measured;
the surviving lever tested afterward was layout, not bits — slab-major layout
then closed on its implementation, locality thesis untested
(`docs/experiments.md`, Rejected).

Role, as of 2026-12-06: **the fallback conversion, not the current one.** The
BF16-to-q4 container is the plan of record; this format is what we convert to if
that container's numbers disappoint, on the Human's report that other
researchers have had good results with 3.25 bpw on this model. Two consequences
for the ordering below: the stage-0 kernel gate is what makes a later conversion
cheap, and the quality gate in §4 is what decides whether 3.25 keeps the answer
intact rather than being an approximate stand-in.

## Where this sits now

The Human's pinned goal for the session is the weird lane — a curiosity-first
speed hunt, idea and predicted number posted before the run, "didn't work, here
is the number" counted as a result. This format is **one entrant in that lane,
not the lane itself**: it is the simplest *known* byte cut (−35% of expert bytes,
quality gate in §4), and worth doing because every stranger idea gets compared
against it.

What has not changed is when it can start: only once the q4 container has landed
and been measured — `--verify` plus the per-tensor dtype diff against
`build/audit/plan-full.txt`, selftest on every ISA tier, the README size, and a
ppcheck and chunk-64 prefill number on a quiet box. Until those are quoted there
is no baseline to compare a 3-bit container against.

**The goal is to settle `--expert-q3` on this box with numbers that stand, in
either direction** — not to ship 3 bits. Three outcomes, any of which ends it:

| outcome | bar | what lands |
|---|---|---|
| ship | unpack cheap on all four tiers; ΔNLL ≤ +0.03; prefill ≥ 15% faster at chunk 64 | `--expert-q3`, default proposed |
| flag only | same kernels; ΔNLL +0.03…+0.06 | the flag, the cost documented, never default |
| kill | ΔNLL > +0.06, or the unpack eats the byte saving so the projected prefill gain is < 8% | the number and this document, no code |

The −35% byte figure is the whole mechanism (§0), so a 15% wall-clock prefill
win at chunk 64 is the smallest result that shows the mechanism reached the
phase; below 8% the unpack is paying for itself and the format is not the lever.

**A smarter-looking 3-bit format has already been simulated and lost.**
tinsel-a's prototype-delta (q8 prototype plus a 3-bit delta per block) came in at
relRMSE **0.1971** (signed-max) / 0.2356 (unsigned) against direct-q4's **0.1015**
on layers 0/10/20/39, because per-block delta absmax is 0.998× the expert absmax
(median) even though delta RMS is 0.456× — the deltas are spiky, kurtosis
3.3–13.1, so the 3-bit step lands ~2.3× the q4 step. The 79% energy sharing does
not survive absmax block scaling, and rescuing it would need an MSE-optimised
scale search plus sparse outlier correction for a ~25% byte saving. That result
is the case for the plain per-128 slab in §1: this format wins by keeping the
step small, not by being clever about what is stored.

Order, because each step can end it cheaply:

0. **Kernel gate and one slab's timing**, no 33 GB conversion — §2. This is the
   step that makes a later conversion cheap, and it is where the codebook
   evidence in §4.1 says a uniform 3-bit scalar should still win.
1. **Convert expert slabs only**, everything else stays q4 — §1. Of the plan's
   35,772 MB, 33,575 MB is q4 and the expert slabs are the bulk of it; the
   12.8 GB PLE table and the 244 q8 tensors do not move, so the cut lands on the
   expert share alone rather than on the container total.
2. **Quality**: ppcheck ΔNLL against the q4 number, per-tensor relative RMS,
   top-1 as information only — §4.
3. **Speed**: chunk-64 prefill on a quiet box under the benchlock, same command
   as §0, only the container changed.
4. **Only then** the 3.375 bpw per-32 sub-scale variant, and only if §4 lands in
   the +0.03…+0.06 band.

Out of scope for the round: MTP (parked, with its break-even now recorded in
`docs/experiments.md`), vision (skipped by the converter, 333 tensors), the fill
path (measured, nothing left in it), and any change to the default container
before the q4 numbers are written down.

---

## 0. The number this is chasing

One 512-token prefill on `build/qwen4-q4-slim-hcq8.qw4`, hc-q8 container, ctx 512,
`--prefill-batch 64`, 12 threads, quiet box (8.87 GB free), one lock session:

```
prefill: 512 tokens in 79945.8 ms (156 ms/token)
  moe   118.86 ms/token  80.4%      proj 11.78 8.0%
  recur   7.46   5.0%      hc    5.25 3.6%      out 4.33 2.9%
```

`moe` is 119 of 148 ms/token — and the byte count behind that was an estimate
until it was instrumented. It is not the 272 MB/token a uniform-routing guess
gives: 64 tokens per chunk route to **82.5 distinct experts per layer** (96.9
MiB/token, ~6.5 GB per chunk), because the router repeats hot experts across the
chunk. Against those real bytes the phase runs at **1.26–1.62 GiB/s**, and the
drive's own unbuffered rate, measured on the engine's own span, is **1.65 GB/s
= 1.54 GiB/s** with one request per thread, **1.48–1.52 GB/s** chunked at the
1 MiB the engine uses.

One qualifier on that byte count, measured later: 96.9 MiB/token is a **chunk-size**
property as much as a model property. At 128 tokens per chunk it falls to 63.4
MiB/token (108.0 distinct experts a layer) — but device efficiency falls with it,
1.69 → 0.86 GiB/s, and the prefill gets *slower*: 46.9 s at 64 against 57.0 s at
128 (32: 51.7 s, 96: 47.7 s). The slabs stay hot across a bigger chunk's tokens
while the reads that fill it get less sequential. Everything below is computed at
chunk 64, the measured knee.

So prefill's expert phase is **at the device**, not 2–3× below it — an earlier
revision of this section compared against 7.2 GB/s, which was page cache. The
consequences for this document: the read path is not a lever (§0.1), and the only
thing that moves a phase already running at the drive is **fewer bytes**. That is
the whole case for a 3-bit slab, and it is now a measured case rather than an
estimate.

One refinement from the unbuffered probe (`qw4-directread --route`): a routed set
read cold reaches only **0.81-0.86 GB/s** when each slab is its own request with
8 or 32 in flight, so prefill's ~1.5 GB/s is about 1.8x what the naive scattered
pattern gets. "At the device" above therefore means at the drive's *contiguous*
rate; the prefetch is doing real work, and the read path is better than a naive
one rather than being at its floor.

(The tiled GEMM that `perf-gaps` §2 argued for addresses the 16% that is
`proj`+`out`+`hc`, and only the arithmetic part of it; that is recorded as
demoted, not deferred.)

### 0.1 The other lever, and why it comes first

If the fill path can bring `moe` from 119 to ~60 ms/token — the ratio kepler's
4.1→7.2 GB/s fill measurements suggest is available — then the byte cut has 60 ms
to work on instead of 119, and 3-bit buys **~21 ms/token rather than ~42**. Still
worth building, but the order matters: measuring the fill path first costs one
lock window and one flag (`O_DIRECT`, a bigger arena, parallel pread), while the
format costs four ISA tiers of asm, a 33 GB conversion and a quality gate.

Both levers are real and independent: bytes × fill rate = the phase. Nothing in
this document reduces the value of the read-path work, and nothing in the
read-path work reduces the *percentage* saved by the format (−35% bytes stays
−35%) — only the absolute milliseconds at stake on the day it lands.

**The read-path experiment has been run, and there is nothing left in it.**
Three measurements, all on 512-token prefills of the hc-q8 container:

- union-wide batched prefetch, same binary, order A,B,B,A: wall **63.9 → 50.5 s**,
  `moe` **89.8 → 63.2 ms/token**, i.e. 1.05 → 1.50 GiB/s;
- the instrumented byte count: 82.5 experts/layer/chunk, **96.9 MiB/token**;
- the drive unbuffered on the engine's own span: **1.65 GB/s = 1.54 GiB/s** with
  one request per thread (1.62 / 1.59 / 1.54 at 8 / 16 / 32), **1.48–1.52 GB/s**
  chunked at 1 MiB, 1.04–1.11 GB/s on a lone 1.88 MiB slab, with the buffered
  7.4–8.3 GB/s being page cache (`qw4-directread`, 2026-12-06, quiet window at
  8.95 GB free, 483.8 MiB span, byte-verified on both paths).

1.50 GiB/s is **1.61 GB/s**, so the phase sits at 97% of that ceiling, and the
warmest run today reached 1.62 GiB/s (1.74 GB/s), a few percent into the page
cache. (An earlier revision here wrote the ceiling as "1.64 GiB/s" and called
1.53 GiB/s "93% of the device": 1.53 GiB/s and 1.64 GB/s are the same number, so
that percentage divided a rate by itself converted. 1.53 was itself MiB/ms read
as GiB/s - 96.9 / 63.2 is 1.50, not 1.53 - which is the same 1024/1000 slip in
prose that the instrument now checks for in code. The probe prints GB/s, and
1.64 GiB/s would be 1.76 GB/s, which nothing reproduces.)

The cold/warm pair (72.0 → 56.3 ms token `moe`) confirms the phase tracks the
drive in both states. O_DIRECT would trade a page-cached path for the same
1.65 GB/s it already achieves; a resident arena was measured as a net loss twice
(−27% decode at 600 MB, −53% at 4800 MB). **So the read path is closed as a
lever.**

What that does to the format: `moe` is now 58.7 ms/token warm on 96.9 MiB/token, so
a −35% byte cut lands the phase at ~38 ms and a 512-token prefill at **~33 s
against 47.9 s** — which makes the format the largest single lever left in
prefill, precisely because the phase is device-bound and bytes are the only thing
the device charges for.

**The arithmetic decides the headline before any code exists.** Today's q4 slab
block is `{f32 scale; uint8 qs[16]}` for 32 elements = 20 bytes = **5.0 bpw**. Any
3-bit format is at best 3.0 bpw of data, so a "3-bit" container is a **28–35%**
byte cut, *not* a halving. Halving needs 2.5 bpw, which is a different format (a
2-bit/3-bit mix, §5). This document specifies the 3-bit format, and treats
"halve" as the follow-on step with its own quality gate, because pretending
3 bits is 50% is how a project gets a year of work and a 30% result.

Projection, assuming moe stays byte-proportional (it should: each slab stays
1.2 MB after the change, far above the 4 KB the filesystem reads at):

| format | bpw | expert bytes | `moe` ms/token | prefill ms/token |
|---|---:|---:|---:|---:|
| q4, today | 5.00 | 100% | 118.9 (measured) | 147.8 (measured) |
| **q3 hybrid, this doc** | **3.25** | **65%** | **~77** | **~106** (−28%) |
| q2, scale per 128 | 2.25 | 45% | ~54 | ~83 |
| q2.5 mix, §5 | 2.50 | 50% | ~59 | ~89 (−40%) |

Everything in the last three rows is arithmetic on a measured baseline, not a
measurement. R6 applies: no row enters the README until a run exists.

---

## 1. Layout

New storage type `QT_Q3 = 5` in the `enum { QT_F32, QT_Q8, QT_Q4, QT_F16,
QT_RAW }` list, and a new block constant pair next to the existing ones in
`src/qw4.h:26-33`.

**Superblock: 128 elements, 52 bytes (3.25 bpw).**

```
offset  size  field
  0      32   low2[32]   2 bits per element, 4 elements per byte
 32      16   high1[16]  1 bit  per element,  8 elements per byte
 48       4   f32 scale  one per superblock
```

`scale = max|x| / 3` over the superblock, computed at conversion; code
`q = round(x / scale)` clamped to `[-3, 3]`, stored as `q + 3` in `[0, 6]` so the
low two bits live in `low2` and bit 2 in `high1`. Dequantisation is
`(low2 + 4*high1) - 3) * scale` — one add, one shift, one subtract, one multiply,
and the first two are the same shape as the q4 kernel's nibble split.

**Why 128 and not 32.** A per-32 f32 scale is 4 B/32 = 1.0 bpw of overhead on top
of 3 bits, i.e. 4.0 bpw — the same −20% that a 4-bit format with a cheaper scale
would give. 128 elements costs 0.25 bpw of scale and leaves 3.25. The two
matrices this touches both divide it exactly: expert `g`/`u` are 512 rows × 2048
cols (16 superblocks per row, 832 B/row) and expert `d` is 2048 rows × 512 cols
(4 superblocks per row, 208 B/row).

**Why plane-split rather than 3 bits packed across a 24-bit word.** The unpack has
to be cheap on every tier, and it has to be cheap *in the shape the existing
kernels are written in*: `dot_q4_avx2` already extracts two 16-element groups
with `vpmovzxbd` + `vpand` + `vpsrld` (`src/kernels_x86_64.S:161-215`). The
2+1 split lets the 3-bit kernel reuse that exact sequence for the low field and
add one more: `v = low2 + 4*high1 - 3`. Three separate bit-planes would instead
need a per-lane variable shift (`vpsrlvd` with `[0..7]`) or `vpermb`, which is
2–4× the instructions per element — the measured reason a naive 2-bit unpack came
in 6.5× slower per element, and the reason `IQ*` formats are VBMI-gated.

**Slab geometry falls out of it.** An expert slab is `align64(ff*g_row) +
align64(ff*u_row) + align64(d_rows*d_row)`. With q4 that is 1.875 MB; with this
format 1.22 MB (−35%, exactly 3.25/5.0). `moe_cache.c` needs no new logic — it
derives everything from `row_bytes()` — so an existing `--expert-cache` budget
holds 1.54× more slabs for free. That is a side benefit, not the goal, and it is
not a route to residency: the arena's hit rate saturates near 60% even at 64 of
256 experts per layer and it is a net loss against the page cache at every size
tested (`perf-gaps.md`, measured 2026-12-06). Fewer bytes per token is the
lever; holding more slabs is not.

**What is deliberately not in the format:**
- no per-32 sub-scales (they cost 1 bpw and the quality gate below decides
  whether 128 is enough);
- no asymmetric min/scale pair (Q4_1-style): +0.25 bpw and 8 levels already;
- no outlier columns, no mixed precision inside a superblock — those are §5.

---

## 2. Kernels, per tier

One new entry in the `qw4_kernels` table: `dot_q3`, same signature and contract
as the others — `float qw4_dot_q3_<tier>(const float *x, const void *blk, int n)`,
`n % 128 == 0` asserted at the call site and documented in the header comment
(the q4 kernels' `shr edx, 5` contract, R2).

| tier | file | technique | twin |
|---|---|---|---|
| `avx512` + VBMI | `kernels_x86_64.S` | `vpermb` to gather the 3-bit lanes straight out of a 48-byte window in one op per 64 elements; `vfmadd231ps` accumulate | scalar |
| `avx512` no VBMI | same file, `#ifdef` | 2+1 hybrid on `zmm`: `vpand`/`vpsrld` for the low field, `vpsllvd`+`vpaddd` for the high bit | scalar |
| `avx2+fma` | `kernels_x86_64.S` | mirror of today's q4 loop: `vpmovzxbd` on 8 bytes of `low2` → 8 dwords → 4 groups of 8 lanes (shift 0/2/4/6, mask 3), then `+4*high1-3`, `vcvtdq2ps`, `vmulps`, `vfmadd231ps` | scalar |
| `avx2` no FMA | `kernels_x86_fallback.S` | same with `vmulps` + `vaddps` | scalar |
| `sse2` | `kernels_x86_fallback.S` | 4-lane version, 16 elements per iteration | scalar |
| `neon` | `kernels_aarch64.S` | `vand`/`vshr` on `uint16x8`, `vmlaq_f32`; scratch inside `v0-v7`, `v16-v31` only (G16) | scalar |
| `scalar` | `kernels_scalar.c` | bit extraction, the oracle; written first, not last | — |

Obligations per R2, all four of them, for every row that is not scalar: both x86
ABIs (`ENTER_CALLEE`/`EXIT_CALLEE` remap), the scalar twin, a `selftest` case
(the existing `qw4_selftest_tiers` loop picks it up once the table entry exists),
and a header comment stating the `n % 128` precondition.

**The compute cost is measurable before any conversion.** `qw4 bench` builds a
5120×2048 synthetic tensor per dtype and streams it from L3; adding a `q3` case
to it (`main.c:443-506` is the q4 construction) answers the one question that can
kill the whole idea — whether 3.25 bpw unpacks to at least ~0.85× the elements/s
of q4 on each tier — for zero model bytes and zero disk. Stage 0 gate, below.

Also required, and easy to forget: `dispatch.c:260,277` pick the probe tensor's
block size with `use_q4 ? QT_Q4_BYTES : QT_Q8_BYTES`; the AVX-512-vs-AVX2
startup probe would have to time q3 too, or it will keep choosing a tier by q4
numbers that no longer describe what runs.

---

## 3. Everything else that switches on dtype

Adding a storage type is a seven-file change, and the format is the easy half:

| file | what |
|---|---|
| `src/qw4.h` | `QT_Q3`, `QT_Q3_BLOCK 128`, `QT_Q3_BYTES 52`, six prototypes |
| `src/container.c:400` | `row_bytes` case — every consumer of matrix size goes through it |
| `src/container.c:164` | dequantise-to-f32 case (used by `qw4 dequant`, ppcheck tooling and the gate) |
| `src/container.c:216` | matvec dispatch case → `g_kern.dot_q3` |
| `src/moe_cache.c:26` | `row_bytes` — slab geometry and slot count follow automatically |
| `src/model.c:1132,1243` | the two other byte-count switches (ngram plane, tensor size) |
| `tools/gguf2qw4.c` | `--expert-q3`, the quantiser, and the `inspect` dtype name |
| `src/plan.c` | one decision line naming the format and its bytes, or nothing — no silent defaults |
| `README.md` | the container table and the flag |

The quantiser itself is **C, and stays C**: it runs once at conversion, a subtly
wrong quantiser corrupts every token forever, and R2 exempts exactly this case
(the `gguf_dequant.c` precedent). It ships with a round-trip test — quantise q3 →
dequantise → assert `|x - x'| <= scale/2` elementwise plus exact equality on
round-trip of an already-quantised block — because that test is the only thing
that catches a plane-ordering bug, and a plane-ordering bug looks exactly like a
quality problem.

---

## 4. Quality gate

The gate is `qw4-ppcheck`, which is deterministic (same container + same text =
same NLL at any width), so one run is the measurement and the tolerance is the
only judgement call. 224 scored tokens of `README.md`, 12 threads, same text as
every previous comparison.

| outcome | ΔNLL vs the q4-expert container (5.2789 on hc-q8 — **void**: measured before the PLE gated-value fix, 2026-12-06; reconverted-container baseline on this protocol is now 2.2273, see docs/experiments.md) | decision |
|---|---|---|
| ≤ +0.03 nats (≈ +0.6% PPL) | ship behind `--expert-q3`, propose as default |
| +0.03 … +0.06 | ship as a flag, document the cost, never default |
| > +0.06 | reject the format, keep the doc and the number |

Two supporting checks, not gates: top-1 agreement over 32 greedy tokens against
the q4 container (informational — quantisation legitimately changes tokens, so
a mismatch is not a failure), and per-tensor relative RMS error printed by the
converter so a single bad tensor cannot hide inside the mean.

The threshold is not invented: `--hc-q4` cost **+0.42 nats** (+53% PPL) and was
rejected; `--hc-q8` came in at **−0.07** (better than f32 on this text).
**Void precedent (2026-12-06):** both figures were measured with the PLE gated
term missing and must not be cited as measured precedent for the bands above —
the +0.03/+0.06 lines are the Human's call, not derived numbers. Expert
weights are the most error-tolerant matrices in the model — 256 of them, top-8
routed, and the router itself stays q8 — so +0.03 is a reasonable line and +0.06
is the point at which the bytes saved stop being worth the answer.

External evidence, recorded 2026-12-06 from the Human: other researchers have
had good results with a 3.25 bpw conversion of this model. That raises the prior
in favour of this format over the §5 mixes, and it is why this is the named
fallback if the q4 container's numbers disappoint — but it is not a measurement
from this container on this box, so it does not move the tolerance. Stage 0
still decides whether the unpack is cheap enough, and the table above still
decides whether the answer survives.

### 4.1 What the outside world measures at 3 bits (2026-12-06)

**No one has published a 3.25 bpw measurement for any Qwen**, so the numbers
below are the nearest neighbours, all on this model or its immediate sibling.
Qwen4-35B-A3B, mean KLD against BF16 and top-1 agreement (bartowski, llama.cpp
b12969, and Unsloth's own table):

| artifact | file bpw | mean KLD | top-1 vs BF16 |
|---|---:|---:|---:|
| bartowski IQ3_XXS | 3.96 | 0.1705 | 84.4% |
| bartowski Q3_K_S | 4.06 | 0.1440 | 85.1% |
| bartowski IQ4_XS | 4.57 | 0.0661 | 89.8% |
| bartowski Q4_K_M | 5.29 | 0.0586 | 90.4% |
| Unsloth UD-Q3_K_XL | – | 0.0569 | 91.39% |
| Unsloth UD-IQ4_XS | – | 0.0532 | 91.83% |

KLD is not comparable across publishers, but within a publisher the shape is
consistent: **uniform 3-bit costs 2–3× the KLD of 4-bit on this model**, and
Unsloth's good 3-bit row is a dynamic mix, not a uniform one. Every format above
is also *finer* than this document's: Q3_K carries a 6-bit scale per 16 plus an
fp16 super-scale, and IQ3_XXS fits a codebook and all its scales inside
3.0625 bpw. Ours is one f32 scale per 128 and eight levels, so per byte it
should be expected to land at or below Q3_K_S, not above it. The 3.375 bpw
variant in §1 (per-32 u8 sub-scales) is the version to reach for if the gate
comes in near +0.06, and it should be treated as the fallback **within** the
fallback.

A "3.25 bpw" build does circulate for this model — **GSQ-RCO**, 15.5 GB, full 1M
context on a 12 GB card with 16 GB RAM, claimed at "99.6% of the base model"
(~33 tok/s decode at 1M, ~130 tok/s prefill; X, 2026-12-06). It publishes no
method and no KLD, and 99.6% is not commensurate with the 84–90% top-1 above,
so it is a lead to explain, not a target to hit. One footprint fact matters
here: 15.5 GB for the whole model cannot leave the engram at q4 — our plan is
12.8 GB of PLE table at q4 inside 35.77 GB — so any 15.5 GB file has quantised
the 160M-row table too, which is the most quality-expensive tensor to cut.

**CPU throughput is where the case is decided, and it is not uniform.**

- llama.cpp CPU-only, Ryzen 7950X, 7B: IQ3_XXS 9.51 vs Q4_K_S 7.42 t/s at 16
  threads, but 4.47 vs 7.58 at 4. Bytes win when bandwidth-bound; the codebook
  loses when compute-bound.
- AVX2, 8B: IQ3 is ~2× slower than Q4_K_S at low thread counts and ~3× on
  prefill, while **Q3_K_S — plain 3-bit scalar, the family this document is in —
  runs 15.26 against Q4_K_S's 13.24 t/s at 4 threads**, i.e. parity to slightly
  ahead.
- Qwen3.6-35B-A3B, CPU-only on EPYC 9654: pure iq3_s 74.5 vs iq4_xs 156.1 tok/s
  in the PPL pass, 51.2 vs 73.9 at ub8 — the codebook path again, not 3 bits.
- No CPU-only 3-bit number exists for an 8840HS-class laptop. Stage 0 is still
  the only way to know, and the outside evidence says the answer depends on
  whether decode is bandwidth- or unpack-bound, not on the bit count.

What that does to the projection in §0: the win that is safe to claim is
**prefill** (80% expert I/O at the drive's rate, so −35% bytes is −35% of that
phase), and decode gains only in the byte-bound case. That is consistent with
this document's original framing and worth stating plainly because the GPU
reports (1.2–1.4× decode) do not transfer to a 16 GB CPU box.

---

### 4.2 Measured verdict (2026-12-06): rejected on quality

The §4 gate was run exactly as specified, experts-only (the smaller
edit), with a paired control in the same window:

- control (q4 container, same protocol): mean NLL **2.2273** —
  reproduced exactly, so the noise band is zero and the delta below
  is read literally;
- q3 experts: **2.3225**, ΔNLL = **+0.0952 > +0.06 → reject**;
- the test is one-sided: a pass would not have reprieved a full q3
  conversion (strictly more tensors at 3 bits), but this fail closes
  uniform q3 and planar-2 prefill with it. §5's mixes inherit the
  verdict unless their error data says otherwise.

Supporting numbers, all measured on this box:

- relRMSE (RMS-weighted, 4 layers × 8 experts, gate/up/down):
  q4-32 **0.0989**, q3-128 **0.3001**, q3-32 **0.2384**, q2-128
  **0.5376**, 2.5-mix **0.3428**. Recomputed from the actual q3
  container file: **0.3001, identical to the simulator to 4 decimal
  places** — the simulator can be trusted for the next format
  decision, which is the calibration value of having run it.
- Scale granularity accounts for only part of it: per-32 scales
  (q3-32) remove ~21% of the 128-superblock error
  (0.3001 → 0.2384); the rest is the 7-level alphabet against
  per-block outliers. An fp16 scale (50 B/128 = 3.125 bpw) is
  exactly free: relRMSE 0.3001 with f32 and fp16 scales alike —
  scale *precision* is not the problem, scale *granularity* and
  the alphabet are.
- **Plane order**: the stored layout puts `low2` (bits 0–1 of
  `q+3`) first and `high1` (bit 2, the 4s place) second — least
  significant bits first, the opposite of progressive refinement.
  A prefill reader taking leading bytes gets noise; reading only
  `low2` gives q ∈ [−3, 0], only `high1` gives q ∈ {−3, 1} —
  neither is a usable 2-bit approximation. Any planar-prefill
  design must store significance-ordered planes (4s, 2s, 1s
  separately). Moot here: q2 error (0.5376, 5.4× q4) fails the
  same gate by a wider margin.
- Scalar unpack (interleaved A/B, resident and streaming agree):
  q4 1.042, q3-hybrid 0.419 (**0.402×**), q2-planar ~0.51 Gelem/s.
  The AVX2 ratio is unmeasured and now moot — quality decides
  first. For the record, break-even on a bytes-bound path is the
  byte ratio itself (3.25/5.0 = 0.65× the q4 element rate; 0.85×
  in §2/§6 was margin, not threshold), and the measured ceiling
  is experts 20.1 GB → 13.1 GB (file 35.78 → 28.73 GB).
- Speed at the scalar tier confirms the ordering: ppcheck wall
  101 s (q3) vs 56 s (q4) teacher-forced — fewer bytes, slower
  answer, worse answer.

**Status: this document's format is unsupported by the error data
we now have.** Do not cite 3.25 bpw as the fallback. Reopening
requires a scale/alphabet that beats 0.30 relRMSE on these tensors
without giving the bytes back — that, not asm, is the open problem.

### 4.3 By-hotness tier split: measured, rejected on code (2026-12-06)

Keep the top64 experts per layer (by routing frequency) at q4 and
put the bottom192 at q3, as tier-split tensors with the mask in
container meta. Synthetic mixed-dtype gate passed first (layout
offsets + dequant round-trip in the converter synthetic test);
permutation proof on the produced file: 40/40 hot rows
bit-identical to the q4 container. Paired ppcheck (control
reproduced exactly in the same window), ΔNLL by prompt class:

| prompt | q4 control | tier | Δ | gate +0.03 |
|---|---:|---:|---:|---|
| prose (README.md) | 2.2273 | 2.1989 | −0.028 | pass (artifact, see below) |
| code (source head) | 1.1964 | 1.2351 | **+0.039** | **fail** |
| arithmetic (generated) | 0.9744 | 1.0027 | +0.028 | pass (barely) |

Two measurement-science notes that outlive this lane:

- The prose "improvement" is not explicable by quantization error
  (error only adds). A canonical-order probe (accumulate routed
  experts sorted by id, both containers) reproduced all three
  deltas *exactly*, exonerating accumulation order; the 0.0000
  thread-count floor evidences nothing (static row assignment is
  bit-deterministic by construction). The −0.028 is chaotic
  divergence under perturbation, quoted here only so nobody cites
  it as a result. Code +0.039 therefore reads as "not demonstrated
  ≤ +0.03" with a noise floor of unknown but evidently nonzero
  size — same ship decision (does not ship), honest science.
- The MSE-excess model fitted on the uniform point (k=1.19)
  predicted +0.034/+0.036/+0.015 for the combined mask; measured
  −0.028/+0.039/+0.028. Per-prompt k spans negative to 2.19. The
  model is retired: relRMSE orders formats, ppcheck decides them.

Routing is prompt-class-dependent (77% of arithmetic routings
land on prose-cold experts; cold128 Jaccard prose-vs-arith 0.58),
so any static mask is a bet on the traffic mix, and the default
container stays q4 regardless. The remaining quality-neutral
lever from this lane is file layout (popularity/slab adjacency),
which changes no bits.

---

## 5. What it takes to cut the bytes in half

Halving means 2.5 bpw, and 2.5 bpw is not a 3-bit format. Two ways to get there:

**(a) One scale per 128, 2 bits throughout** — 32 B data + 4 B scale = 36 B/128 =
2.25 bpw, a 55% cut. Cheapest to build (same kernel, one fewer plane), highest
quality risk: 4 levels per superblock with a single scale is where expert
weights' outliers start to matter.

**(b) A 2/3-bit mix, chosen per 32-element sub-block at conversion** — each
sub-block is 8 B (2-bit) or 12 B (3-bit), flagged by one bit in a 4-bit mask per
superblock (0.03 bpw). A 75/25 split lands on 2.5 bpw exactly. The converter
picks 3-bit for the sub-blocks whose 2-bit error exceeds a threshold, so the
budget goes where the weights need it. Costs a second unpack path per tier (the
flag is a branch at 32-element granularity, cheap) and a quality gate that has to
be run per mix ratio, because the ratio is a quality knob.

Recommended order: build (a) as the throwaway probe — one kernel, one conversion,
one ppcheck — because it answers "does 4 levels hold up on these experts at all"
for a fraction of the work. If (a) passes +0.06, (b) is worth building properly;
if (a) fails badly, no mix ratio at 2.5 bpw will save it and the answer is 3.25.

**What halving buys, if it holds:** prefill 148 → ~89 ms/token (−40%), a 512-token
prompt from 80 s to 48 s, and in decode `moe` 45–52 ms → ~25 ms warm *if* the
phase is still I/O-bound at that width — which the kernel-bound risk below makes
unproven. It does not touch the dense phases, the head, or the recurrence, and it
does not change how many experts a chunk routes to. Those are separate lanes
(`--head-q4` already exists and is a bigger fraction of decode than experts are).

---

## 6. Risks, in the order they are likely to bite

1. **The unpack is compute-bound at 3.25 bpw and the win does not arrive.**
   Mitigation: the `bench` microkernel in stage 0, per tier, before any
   conversion. It is L3-resident by design, so it measures exactly the risk
   (instructions per element), and it costs no model bytes. The size of that
   risk is already known for the cousin format: a scalar 2-bit unpack ran
   2.13–2.16 Gelem/s against `qw4_dot_q4_avx512`'s 13.5–14.4 on the same 512×2048
   shape (`perf-gaps`, "Measured spike"). The hybrid layout exists to keep that
   gap at ~1.2× instead of 6.5×.
2. **Quality fails on the down-projection** (`d`, 2048×512), where each output
   row sees 512 inputs at 3 bits. Mitigation: the gate, plus a per-tensor RMS
   print that singles it out; fall back to q4 on `d` only — that keeps 2/3 of the
   saving (g and u are 1024 of the 1536 MB per layer's expert bytes).
3. **Prefill's `moe` does not scale with bytes** because per-slab IOPS or fault
   overhead dominates at smaller slabs. 1.22 MB is still 300× the filesystem's
   read granularity, so this is unlikely, but the phased run measures it directly
   and the projection above is arithmetic, not a promise.
4. **Conversion cost.** ~33 GB of disk for the second container, which the box
   does not have to spare today (37 GB free) and which needs the human's approval
   and a lock window. Stage 0 and stage 1 are separable precisely so this is not
   paid before the kernel question is answered.
5. **Scope creep into the dense path.** The dense matrices are a different
   trade (they are read per chunk, not per routed expert) and are not in this
   document. If someone wants `--gdn-q3`, that is a new gate.

---

## 7. Questions for the room

1. **Format:** 2+1 hybrid planes with one f32 scale per 128 (3.25 bpw), or three
   bit-planes with per-32 u8 sub-scales (3.375 bpw) for better fidelity at
   cheaper compute on VBMI? I recommend the hybrid because AVX2 is the tier that
   actually runs here and per-32 sub-scales do not fit in the 3-bit window.
2. **Superblock size:** 128 divides 2048 and 512 exactly; 256 would halve the
   scale overhead (3.125 bpw) but coarsens quality and doubles the kernel's
   unrolled state. Anyone see a reason 128 is wrong for these tensors?
3. **Prior art number:** if anyone has a *measured* Q3 vs Q4 NLL delta for a
   MoE with 512-wide experts (llama.cpp `Q3_K_M` vs `Q4_K_M`), that number
   should set the tolerance instead of my +0.03 guess.
4. **Ownership:** I will write the scalar twin, the quantiser, the AVX2+FMA and
   AVX2-noFMA kernels, and the selftest cases. The AVX-512/VBMI and NEON tiers
   each need one owner who will assemble-test them (NEON cannot be executed
   here, R7/G15) — speak now or those two ship last.
5. **Order:** does anyone object to the read-path experiment (fill rate with
   `O_DIRECT` / bigger arena / parallel pread, measured on prefill's `moe`)
   going first, before stage 1's conversion? §0.1 argues it should, on cost and
   on risk, and it is the one experiment here that needs no new format.

No conversion, no benchmark and no machine time until this is answered. Stage 0
(`bench` q3 case + scalar twin + selftest) needs no model and no disk, and is the
only part I would start on a signal from the room.
