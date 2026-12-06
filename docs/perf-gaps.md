# Performance gaps: what the fastest CPU engines do that qw4 does not

Written 2026-12-04 after reading the ggml/ik_llama.cpp work on Zen 4 rather than
inventing more local tuning. Every claim below is sourced; none of it has been
implemented in qw4 yet, so none of it is a measured qw4 result.

The local numbers to beat: decode 5.3 tok/s warm (2.2–2.4 when the model spills),
prefill 5.1 tok/s on a 38-token prompt after MoE grouping and read overlap.

## 1. We do not use VNNI. This is the biggest single gap.

`src/kernels_x86_64.S` dequantises q4/q8 to f32 and accumulates with FMA. Zen 4
has `avx512_vnni` — our own probe prints it — and an int8 `vpdpbusd` dot does 4
multiply-adds per lane per instruction without ever producing a float.

- llama.cpp PR #30036 (VNNI repack kernels for Q8_0/Q4_0, Zen 4/5): prompt
  processing **1.68x–3.24x** faster, token generation **1.00x** (unchanged).
  https://github.com/ggml-org/llama.cpp/pull/30036
- llama.cpp PR #33331 (AVX-512 VBMI/VNNI for IQ2/IQ3): **1.15–2.3x** over AVX2,
  explicitly "used for token generation, small batches and MoE experts with
  fewer than 8 tokens; larger batches take the tiled path".
  https://github.com/ggml-org/llama.cpp/pull/33331
- The kernels are built around a **repacked weight layout** (8x4 ymm, 16x4 zmm),
  not the row-major layout we store. Repacking at load is what makes `vpdpbusd`
  cheap; without it the shuffles eat the win.

What it would take here: quantise the activation to int8 per 32 values (that is
the `q8_K` trick), repack q4/q8 rows into the 16x4 window at load, add
`qw4_dot_q4_vnni` / `qw4_dot_q8_vnni` in assembly, a scalar twin, and a selftest
case. R2 requires the asm and the twin; the repack is a layout change in the
container loader, not a kernel change.

llama.cpp measured VNNI as neutral for token generation, and that is consistent
with their model fitting in RAM: they are bandwidth-bound, we are not always.
Our own thread scaling says which regime we are in — 1/2/4/8 threads measured
1.10 / 1.50 / 2.99 / 5.07 tok/s warm, i.e. **4.6x from 8x the threads**. A decode
that was purely DRAM-bound would flatten by 4 threads. Warm decode here is
limited by kernel throughput, which is exactly the quantity VNNI multiplies, so
the 2–3x should land on warm decode as well as prefill. Thrashed decode (2.2–2.4
tok/s) is disk-bound and will not move at all.

## 2. We have no tiled GEMM, only GEMV per token.

llama.cpp PR #27851 replaces the vec_dot mul_mat with a 256x256 tiled int8 matmul
that unpacks each quant block once per window instead of once per dot:
"**3–7x faster** CPU mul_mat … 2x compared to repack … for tall src1 (prefills)".
https://github.com/ggml-org/llama.cpp/pull/27851

Our prefill batches the MoE (measured 1.9x) but every dense projection is still a
GEMV per prompt token, which re-unpacks the same weights once per token. The
tiled path is the same idea applied to the weights instead of the routing, and
the reported gain is much larger than what routing gave us.

What it would take: a tiled kernel with an int8 microkernel (VNNI, i.e. item 1
first), plus calling it from prefill for the attention/GDN projections. This is
the "batch the attention projections" item on my list, with a published size.

**Measured on this machine, and it demotes the idea (2026-12-05).** The prefill
phase clock (`85a2a93`) on a 512-token prompt, hc-q8 container: `moe` 118.9 of
147.8 ms/token, `proj` 11.8, `recur` 7.5, `hc` 5.3, `out` 4.3. The projections
this section targets are 16% of prefill all told, and they run at 1.1 GB/s — the
SSD's rate, not a compute rate — so dequantisation is not what costs the time
and a tiled GEMM can only remove the arithmetic part of that 16%. The published
3-7x assumes weights that fit in RAM; here they do not. What owns prefill is
expert bytes at ~1.5 GB/s - the drive's unbuffered rate - which is item 3's
problem, not item 2's.

## 3. ik_llama.cpp is +74% decode and 3x prefill over llama.cpp on the same MoE.

CPU-only, Qwen3.5-35B-A3B Q5, Asus ROG Flow Z13 (16 threads):
decode 13.06 → **22.74 tok/s**, prompt 512: 112 → **346 tok/s**.
https://github.com/jimliddle/ik-llama-cpu-moe-benchmarks

That machine has far more RAM than ours (the model nearly fits), so the absolute
numbers are not transferable. The technique list is: repacked quants (`Q4_0_R8`,
`MXFP4_R8`), MoE-specialised kernels for small batches, AVX-512 VNNI + `vpdpwssd`
scales, indexer top-k optimisation, and quantised KV.
https://github.com/ikawrakow/ik_llama.cpp

## 4. Smaller items we are also behind on

- **Quantised KV cache.** We keep KV in f32: 45 KB/token. q8 halves that and q4
  quarters it, which matters for context length on a 15.6 GB machine, not for
  tok/s at ctx 256.
- **Weight repacking for row reuse.** Their `_R8` quants store 8 rows
  interleaved so one load feeds 8 dots. We read row-major and rely on L1.
- **Nothing about decode on a machine where the model does not fit.** Neither
  project has a trick for that: they assume the model fits. Our expert grouping,
  read overlap and the 34.5 GB container are the local answers, and they are
  ahead of both projects *for this machine*.

## The integrated GPU is not a win here, and the reason is structural

Re-measured 2026-12-04 on the head-q4 container, same prompt, same machine:

| run | prefill | decode |
|---|---:|---:|
| CPU | 0.3 tok/s | 0.22 tok/s |
| `QW4_GPU=1` (forced) | 0.2 tok/s | **0.05 tok/s** |

(The absolute numbers are a cold-cache run; the comparison is what matters, and
it agrees with the earlier 6x measurement.) Three things cause it, and none of
them is a tuning mistake:

1. **The backend only uploads QT_F32 matrices** (`gpu_accel.c` calls
   `qw4_gpu_upload_f32` and nothing else). The model is 96% q4, so the GPU sits
   idle for almost every matvec and the only work it could take is 1.4 GB of
   hyper-connection tensors.
2. **Each matrix is copied** into a device buffer (`clCreateBuffer(..., NULL)`
   then `clEnqueueWriteBuffer`) in a **512 MB** carve-out, against an 18.75 GB
   expert set. Nothing stays resident, so the copy cost is paid forever.
3. **An APU shares DRAM with the CPU.** The GPU adds FLOPs, not bandwidth, and
   this model is disk-bound when it spills. The dense part it *could* accelerate
   is 714 MB per token, which is ~18 ms of shared DRAM traffic at ~40 GB/s no
   matter which engine reads it, against ~89 ms of CPU time today.

To use the 780M at all you would need q4/q8 OpenCL kernels **and** zero-copy
buffers (`CL_MEM_USE_HOST_PTR` over the mapped weights; the expert slabs happen
to be 4 KB-aligned, so it is legal). The ceiling on that work is the dense part,
i.e. decode from ~420 ms to maybe ~370 ms per token — **10–15%**, for a new
kernel set and a new failure surface. Vulkan over shared GPU memory would be the
only route to more, and it is a whole backend.

`plan` already refuses the GPU on this class of device (512 MB = integrated);
that decision is correct and now measured, not assumed.

## What this changes about the plan

1. VNNI int8 dots + repacked rows (items 1 and 4) — the only change with a
   published 2–3x attached, and it is what makes every batched-projection idea
   viable. Big: 3 file-tiers of asm plus the scalar twin, and an int8 activation
   path through `qw4_matvec`. It is also the honest alternative to the GPU: same
   target (the compute-bound dense work), no 512 MB ceiling, no new runtime.
2. Tiled GEMM for prefill (item 2), on top of VNNI: 3–7x reported.
3. 3-bit expert slabs — **closed on quality** (`docs/experiments.md`: uniform q3
   ΔNLL +0.0952 against a +0.06 reject band), not a standing lever. Reopening
   needs a scale/alphabet that beats 0.30 relRMSE without giving the bytes back,
   and the engine-side support no longer exists either: reopening starts from
   the format spec in `docs/q3-expert-slabs.md` (128 elements in 52 bytes, 2-bit
   lows in 0–31, 1-bit highs in 32–47, f32 scale at 48, `d*(lo+4*hi-3)`,
   3.25 bpw), not from a conversion.
4. A real accuracy suite, because every quantisation claim in this repo is
   currently a single-prompt spot check.

## Rejected: row-ahead prefetch in the dense matvec driver

`mv_worker` gives each thread every *nt*-th row, so the next address a thread will
touch is `nt` rows away. Prefetching it one row early (`qw4_prefetch_rows(m, r+nt,
r+nt+1)` inside `mv_worker`) was measured twice, interleaved, on the head-q4
container, 16 tokens, `--temp 0`, ctx 128, 8 threads, Ryzen 7 8840HS:

| round | without | with |
|---|---:|---:|
| warm | 3.27 s | 9.47 s |
| warm | 3.17 s | 9.03 s |

**Cause, corrected by tinsel-a:** `qw4_prefetch_rows` does not emit a prefetch
instruction, it calls `qw4_prefetch_mem`, which is an OS call
(`PrefetchVirtualMemory` / `madvise`). The measurement was therefore one system
call per row, ~10k of them per token, not a cache-line effect. The same
hypothesis tested with `prefetcht0` per line in an in-process scratch probe was
a 5-9% **win** on resident streaming (0.91-0.95x time at 65536x2048), so the
idea is live and only the helper was wrong. Nothing was reverted in the engine
for this reason: the driver still calls `qw4_row_dot` directly.

The kernel's own 384-512 B prefetch stays: that one is inside the row being read.

## Measured: the dense phase's gap is not dispatch, and not the kernel

`bench` times through `qw4_matvec`, i.e. the real pooled driver, so every
published number already contains pool dispatch and the row loop. Sweeping the
row count at 8 threads, q4, `./build/qw4 bench --rows N --threads 8`:

| rows | adapters | q4 |
|---:|---|---|
| 512 | 0.02 ms | 34.2 GB/s, 109.6 GFLOP/s |
| 1024 | 0.04 ms | 33.6 GB/s, 107.5 |
| 2048 | 0.08 ms | 34.3 GB/s, 109.6 |
| 4096 | 0.16 ms | 33.7 GB/s, 108.0 |
| 8192 | 0.34 ms | 30.9 GB/s, 99.0 |

Flat within 2% from 512 to 4096 rows. A full dispatch at the *smallest* of those
shapes costs 0.02 ms, so a 2048-row matvec — the model's shape — pays nothing
measurable for being one call rather than part of a bigger one. Fusing a layer's
dense projections into one dispatch therefore has nothing to win: the prototype
was not built.

At bench's rate, 714 MB/token of dense weights is 21 ms. The profile said that
phase takes 89 ms. That gap was first read as ~1.13M out-of-line `qw4_expf`
calls per token in serial silu/sigmoid loops, and the call count was right —
but the *cost* was not: a probe over exactly those counts (655k sigmoid, 328k
silu, the same qw4_expf, -O3) measures them at **4.15 + 1.91 = 6.1 ms**, not
68 ms. The phase figure itself predates blocked row partitioning, which lifted
every phase per byte; the gap was mostly partitioning, not arithmetic.

## Measured and fixed: `vec_sigmoid` / `vec_silu`

The 6.1 ms was still worth removing, and it was the last elementwise work in
the token path that ran one element at a time. Both are kernel-table entries
now — AVX2, SSE2 and NEON, each with a scalar twin the tier selftest checks
against — using the same reduction, coefficients and rounding as `qw4_expf`.
Wired into `qw4_hc_mix` (one call over the 8192-wide gate block instead of 8192
calls inside the accumulation loop) and the rank projection's silu. Measured
with `QW4_PHASE=1`, slim, ctx 128, 12 threads, two interleaved pairs against the
pre-change binary: mix **37.71/35.41 → 31.92/31.29 ms/token**, wall 139.0/127.7
→ 129.4/124.9 ms. Mix is the phase the change is in, so its −5.0 ms median is
the attributable part; the wall delta agrees with it. Greedy output is
byte-identical to the pre-change binary (12 tokens, France, and the tiny
fixture), so this is free throughput.

The GDN conv's silu (328k of the 983k calls) lives in `src/model.c` and is not
wired yet — `src/model.c` was held by another agent when this landed. The
kernel is there; it is a two-line change for whoever holds that file.

## Where the bytes a token moves actually go

Computed from the tensor directory, not from the phase table or the conversion
flags: `qw4 inspect build/qwen4-q4-slim.qw4`, every tensor's `dt` and size, with
the expert slabs scaled by the 8-of-256 routing. Total **3.79 GB per token** on
the slim container (decoding at ctx 128, which does not read the KV cache).

| group | dtype | bytes/token |
|---|---|---:|
| hyper-connection matrices (80 tensors) | f32 | 1369 MB |
| GDN `qk`/`v`/`z` (30 layers x 3) | q8 for 42, q4 for 48 | 648 MB |
| `output.weight` (lm head) | q8 | 572 MB |
| MoE expert gate+up+down (8 of 256) | q4 | 629 MB |
| sparse-attention `q`, `o`, `kv`, indexer | q4 / f32 | 226 MB |
| MoE shared expert + router | q8 / f32 | 199 MB |
| GDN `out` + `a`/`b`/`conv` vectors | q4 / f32 | 165 MB |
| embeddings, norms | q4 / f32 | lookups |

That table is the whole optimisation surface for decode on this container, and
it says three things:

1. **f32 is 1.45 GB of it.** The hyper-connection matrices alone are 36% of the
   traffic a token moves. `--hc-q8` cuts that to 0.43 GB in one flag; it is the
   largest single item in the tree and the only one that needs no kernel.
2. **The q8 tensors are exactly the Q6_K-sourced ones.** `dst_dtype()` returns
   `QT_Q4` for a `GT_Q4_K` source before consulting any flag, so 48 of the 90
   GDN projections are already q4 and the 42 that are not are the ones the
   reference Q4_K_M quantiser keeps at 6 bits on purpose — the head and a
   subset of the GDN projections. `--head-q4 --gdn-q4` takes all 1005 MB of
   q8 down to 559 MB (446 MB, ~10 ms a token at the measured 43 GB/s), but
   that is a quality experiment and needs `ppcheck` before anyone quotes it.
3. **Nothing else is cheap.** After those two, the expert slabs (629 MB, disk
   and DRAM bound) and the GDN q4 projections are the floor of this container
   format. The remaining lever is bytes per expert: 3-bit, or the 2-bit cousin
   measured as 6.5x slower per element above.

One correction this produced: the `--gdn-q4` help text says "276 MB -> 138 MB".
The container has 30 GDN layers, so the real group is 648 MB, and the 42 tensors
the flag can move are 396 MB of it. The help text predates the fix in README
("matched the source name instead of the destination"), i.e. it was sized for a
build where the flag was a no-op; both the text and the size want redoing on
the next conversion.

## Why the expert cache stays off by default

`plan` sets `expert_cache_mb = 0` and points users at `--expert-cache` on a
thrashed machine. It was measured once and it lost (2.93-3.04 tok/s with the
cache against 3.81-3.98 without). The reason is structural rather than a tuning
miss: the OS page cache is already an LRU over the *same* 2.4 MB objects, and the
hottest 8 experts per layer are exactly the most recently used pages, so residency
is what LRU already gets right. A userspace slot cache on top of that can only
add a 2.4 MB `memcpy` and a lookup per slab to save a hit it was going to get
anyway. Only revisit if the cache becomes the thing that *reads* (O_DIRECT, no
page cache), which is a different design and would cost the warm case.

## Rejected: rolling slab prefetch in the decode MoE path

Prefetching expert i+1's three slabs (`qw4_prefetch_rows`, i.e.
`PrefetchVirtualMemory`) while computing expert i, so slab fault latency
overlaps the previous expert's compute. Env-gated experiment, reverted after
measurement. Slim container, France prompt, 16 tokens, ctx 128, 8 threads,
blocked partitioning + gate/up fusion on both sides, moe phase by
`QW4_PHASE=1`:

| regime | off | rolling (1 ahead) |
|---|---:|---:|
| warm moe ms/token | 44.0, 44.1 | 82.8, 82.9 |
| cold-evicted moe ms/token | 268.5 | 227.0 |

Cold it helps (−12%: faults overlap compute), warm it nearly doubles the moe
phase: ~960 `PrefetchVirtualMemory` calls per token walk ~190k pages in kernel
context on the caller thread whether the pages are resident or not. The earlier
all-at-once variant measured the same sign (5.27 → 4.22 tok/s). Only revisit if
a cheaper issue path exists (e.g. one call per layer for all eight slabs is
still 24 ranges — the per-page walk is the cost, not the call count).

## Measured spike: naive VNNI (per-block reduction) is slower than dequant+FMA

Item 1 above needs the repacked layout, and a scratch probe (intrinsics,
single thread, 2048×2048 q8, this 8840HS) shows why the naive form is not a
shortcut: a per-32-block `vpdpbusd` with a horizontal reduction per block ran
12.3–13.3 Gelem/s against `qw4_dot_q8_avx512`'s 14.2–15.7 Gelem/s, in both
GEMV and 64-token GEMM shapes (first attempt measured 1.3× by accident — a
128-bit load processed half of each block; corrected numbers above). The
reduction and scale handling per 32 values eat the instruction's advantage.
llama's published gains come from the 16×4 repacked windows that avoid the
reduction entirely, and their decode measurement is neutral — consistent with
warm decode here now running at the memory rate (25.6 GB/s aggregate). VNNI
remains a prefill-GEMM project (repack + tiling + activation quantisation,
with the quality gate that implies), not a decode kernel swap.

## Measured spike: naive 2-bit unpack is 6.5x slower per element

Item 3 (3-bit slabs) has a cheaper cousin: gate/up experts at a custom
packed 2-bit type (12 B per 32 values vs q4's 20 B). A scratch prototype
(scalar unpack, four accumulators, `-march=native -ffast-math`, single
thread, 512×2048) ran 2.13–2.16 Gelem/s against `qw4_dot_q4_avx512`'s
13.5–14.4 Gelem/s on the same shapes. Closing that gap needs VBMI-grade
unpack (llama's IQ2/IQ3 kernels are the existence proof) across all four
ISA tiers plus scalar twins per R2 — days of asm, for a cold-regime win
only (halved slab faults; warm is kernel-bound). Recorded so the format
choice is made with the kernel cost attached.

**Update 2026-12-06 — the "cold-regime only" part is wrong.** The prefill phase
clock shows prefill spending 80% of its time in `moe`, and with the byte count
instrumented (82.5 distinct experts a layer per chunk, 96.9 MiB/token — not the
272 MB a uniform-routing guess gives) that phase runs at **1.26–1.62 GiB/s
against a 1.54 GiB/s (1.65 GB/s) unbuffered device**. It is at the drive, so the bytes are
the whole cost there and the read path has nothing left to give. The format, the per-tier kernels and
twins, the quality gate, and the arithmetic showing that 3 bits is a 35% cut
rather than a halving (2.5 bpw is what halves these bytes) are in
[`q3-expert-slabs.md`](q3-expert-slabs.md).

## Refuted: the expert slab was never a column stripe

An earlier revision of this section claimed the MoE phase loses 3-4x its
bandwidth because an expert is a column stripe of 320 bytes on an 81,920-byte
stride, and that storing experts expert-major would buy `moe` 61 -> 38 ms.
**That is wrong, and the probe that appeared to confirm it measured a pattern
the engine never performs on these tensors.**

The engine selects an expert by *row*, not by column:

- `model.c` `moe_expert`: `col = e * ff` is passed as `row0` to
  `qw4_matvec_ex(..., col, col + ff)`, and `dcol = e * n_embd` likewise.
- `container.c` `qw4_row_dot`: a row starts at `row * (cols/32) * 20` bytes, so
  the gate row stride is 1280 bytes and expert *e* is 512 consecutive rows —
  **640 KB contiguous**. `up` is the same; `down` is 2048 consecutive rows of
  320 bytes, also 640 KB.
- `moe_cache.c` sizes a slab as `ff*row_bytes(gate) + ff*row_bytes(up) +
  n_embd*row_bytes(down)` and preads it into one contiguous, 64-byte aligned
  arena slot.
- `prefetch_experts` prefetches `qw4_prefetch_rows(e*ff, (e+1)*ff)` — one run.

So the container is already expert-major in the only sense that matters: the
proposed layout change does not exist, and the 33 GB conversion it implied would
have been wasted. The stale line in the earlier revision claiming `qw4_matvec_multi(..., col,
col + ff)` "selects expert *e* as columns" was mine; those arguments are row
indices.

What the probe did measure, and it is still true: a 320-byte walk on an
81,920-byte stride runs at 3.86 GB/s against 15.89 GB/s for the same bytes
contiguous, and widening the touch to 640 bytes does not recover it (2.92). That
is a real property of column-strided reads on this part — it is simply not what
the expert path does, so it says nothing about `moe`.

What is still unexplained, and is the thing to measure: `moe` moves ~614 MB of
expert traffic per token in 61 ms, i.e. 12.8 GB/s, while `bench` measures 34-37
GB/s on the same q4 kernel over a contiguous matrix. With contiguous slabs the
remaining candidates are page-cache residency (33 GB container, 15.3 GB RAM),
the pread fill, and thread scaling — not arithmetic, and not layout.
## Measured: moe's gap is residency and the fill, not compute

With the slabs contiguous (previous section), the open question was why `moe`
takes 61 ms/token for ~614 MB of expert traffic when `bench` measures 34-37 GB/s
on the same kernels. The `tools/expertwalk.c` probe (built as `qw4-expertwalk`) answers
it: it preads layer 0's three expert tensors into RAM, confirms by measurement
that the engine's row range `e*ff` addresses the same bytes (so the layout claim
is verified, not assumed), and walks the experts through the engine's own
kernels four ways. 12 threads, medians of 9 (8-expert) and 7 (32-expert)
interleaved reps, under `tools/benchlock.sh`, quiet box, AMD Ryzen 7 8840HS
(Zen 4), 8.6 GiB free, layer 0 of the `--hc-q8` container:

| walk | 8 experts (15 MiB) | 32 experts (60 MiB, past L3) |
|---|---:|---:|
| A single thread, resident | 1.844 ms (7.95 GB/s) | 7.472 ms (7.84 GB/s) |
| B 12 threads, resident | **0.459 ms (31.9 GB/s)** | **2.089 ms (28.1 GB/s)** |
| C 12 threads, each slab pread first | 2.560 ms (5.7 GB/s) | 12.226 ms (4.8 GB/s) |
| D one expert's fill (3 x 640 KiB, parallel pread) | 0.273 ms (6.7 GB/s) | 0.317 ms (5.8 GB/s) |
| D whole layer, 480 MiB, one pread at a time | 108.6 ms (4.3 GB/s) | 108.0 ms (4.3 GB/s) |

What it settles:

- **Thread scaling is 4.0x (8 experts) / 3.6x (32), measured.** The 2.7x this
  file used to quote was arithmetic from one single-threaded probe, and it was
  low.
- **On resident slabs the walk runs at the bench rate** (31.9 and 28.1 GB/s
  against `bench`'s 34-37), so the kernels are not what `moe` is losing. The
  32-expert case is past L3 and gives the same answer, so this is not an
  L3 artefact.
- **The fill is the cost, and it runs at 1.4-1.5 GB/s on the device.** A token's
  8 experts x 3 slabs is 15 MiB per layer, 600 MiB over 40 layers. Those are
  ~330 ms of drive time per token, so a decode that misses its slabs is bounded
  at ~1.4 tok/s by the drive and not by the CPU. The rates that price it are
  the unbuffered ones: 484 MiB of expert tensors through the engine's own
  `qw4_pread_at` on a `NO_BUFFERING` handle takes **1.45-1.52 GB/s** at 4, 8, 16
  and 32 threads (`qw4-directread`, which byte-compares both paths before it
  prints). Request shape barely moves that - one large request per thread reads
  1.57-1.65, so the 1 MiB chunking inside `qw4_pread_at` costs ~10% and is not
  worth changing on its own. Fill size does move it: a lone 1.88 MiB slab reads
  0.99-1.22 against a serial sweep's 1.32-1.45 at the same thread count, and the
  same slab split over 8 threads collapses to 0.31, so a slab is filled whole
  and parallelism spent on other experts. The C and D rows above are buffered
  reads - 484 MiB runs at 7.5-9.0 GB/s when the bytes are already resident - so
  they price the page cache as much as the drive, and the 51-61 ms `moe` is a
  warm-cache figure.
- **The ceiling, if every routed slab were resident:** B x 40 = 18.4 ms/token,
  so `moe` 61 -> ~18 ms would take a 183 ms token to ~140 ms, about **+30%**
  decode. That was the largest single number left on the table; the next
  section measures the hit-rate half of it away and finds the ceiling is not
  reachable by arena sizing on this box.

Does scattering help? No. `qw4-directread --route K` reads K experts a layer on
all 40 layers - K x 120 slabs, one request each, unbuffered, first layer
byte-verified: 603 MiB at K=8 reads **0.83 GB/s** at 8 threads and 0.81 at 32;
4.8 GiB at K=64 reads 0.83 and 0.86. A routed set costs about half the
contiguous sweep, and queue depth does not recover it. Prefill's own instrument
agrees on the magnitude and beats that naive pattern: "moe reads: 39.4
experts/layer/chunk, 49.3 MiB/token, 1.44 GiB/s" on a 660-token prompt (1.62 on an
identical second run), ~1.8x what a cold scattered read achieves and at the
contiguous rate - which is `prefetch_many` earning its keep. Neither pattern
reaches the 2-2.6 GB/s this tree used to quote for prefill: that came from
counting all 256 experts per chunk rather than the 39-83 the router picks.

Run it: `qw4-expertwalk <container.qw4> --experts 8 --reps 9` under the bench
lock (add `--experts 32` for the past-L3 case); `qw4-expertwalk <c> --dry-run`
resolves the geometry without reading a byte of weights.

## Measured: the arena cannot buy that hit rate (cache on/off, warm plateau)

The ceiling above assumed the routed slabs could be *held*. They can be stored:
one token routes to 8 experts x 3 matrices in each of 40 layers, 320 slabs of
1.875 MiB, 600 MB - so `--expert-cache 600` is exactly that size, and it reports
`8 of 256 experts per layer (600 MB)`. Sizing the arena to it is also the flaw:
the next token routes somewhere else, so the arena spends its memory holding the
previous token's set.

hc-q8 container, France prompt, 16 tokens, ctx 128, 12 threads, `--temp 0`,
`QW4_PHASE=1`, under `tools/benchlock.sh` with `qw4` at zero and 9.2 GiB free
(the first rep of any window pays a cold page cache and is excluded):

| config | decode tok/s | moe ms/token | slab hit rate | read per 16 tokens |
|---|---:|---:|---:|---:|
| cache off, warm | 9.46, 9.48, 9.52 | 51.1, 51.3, 50.8 | - | page cache |
| 600 MB, 8 experts/layer | 7.15, 6.92, 5.88 | 81.7, 85.5, 102.0 | 26.9% | 10.32 GB |
| 4800 MB, 64 experts/layer | 4.48, 5.13 | 149.9, 125.5 | 63.0% | 4.30 GB |

Hit rate against size, counted (so contention cannot touch it; identical across
runs to 0.1 point): 8/layer 25.6-26.9%, 24/layer 54.4%, 64/layer 60.1-63.0%.

What it settles:

- **A token's routed set is not reuse.** 26.9% hit rate, so 73% of the traffic
  is still a miss and the arena adds a pread and a copy per slab on top. The
  size the ceiling assumed is the wrong size by construction, not by tuning.
- **Hit rate saturates near 60%.** 8x the memory (600 -> 4800 MB) buys +36
  points and then stops, because 256 experts x 40 layers is 186 GB of slabs and
  a 4.8 GB arena holds 64 of 256 per layer - a quarter of the box's RAM spent
  on a quarter of the set.
- **Both sizes lose, and the bigger one loses more:** -27% decode at 600 MB,
  -53% at 4800 MB, against 9.48 tok/s warm with the cache off. Lower bytes read
  and slower at the same time is the mechanism, not a contradiction: the arena
  takes RAM the page cache was using, and its misses become real disk reads
  where the OS had been serving the same 1.875 MiB slabs at 9.4 GB/s.
- **The +30% ceiling is withdrawn for this box.** It needed hit rate, hit rate
  is not tunable here, and the earlier cold-regime measurement in "Why the
  expert cache stays off by default" (2.93-3.04 against 3.81-3.98 tok/s) is the
  same effect in the other regime. Shrinking the slab (q3, 1.22 MB) does not
  raise the hit rate either - the same 256 experts per layer are still routed -
  it shrinks bytes moved, which is the lever `docs/q3-expert-slabs.md` takes.

An earlier six-rep set with these flags is not quoted: another agent's `qw4` was
in flight and it gave 3.13/5.69/4.52 tok/s. Its hit rates were identical to the
table's, which is what counted instrumentation buys over timed.

## Three decode series: no length claim, and the q3 gate moves to prefill

The question after the cold/warm split was whether a long generation decays
toward the 1.4 tok/s the drive allows. `tools/benchrun.c` was run three times
with its plateau rule (hc-q8, France, `--temp 0`, 12 threads, claim free,
8.9-9.2 GB free):

| series | per-rep decode tok/s | plateau |
|---|---|---:|
| 16 tokens, ctx 128 | 3.31, 8.66, 8.42, 8.72, 7.97 | 8.42 |
| 128 tokens, ctx 512 | 6.94, 6.96, 7.22 | 7.09 |
| 512 tokens, ctx 1024 | 9.71, 9.11, 8.92 | 9.02 - not converged, a floor |

Three series cannot support a claim about length, least of all when one of them
is unconverged, and the numbers say why: 128 tokens came back slower than 16
and 512 faster than both. Consecutive series share a page cache. The 128-token
series ran on what the 16-token series had filled, swept four times the bytes and
cooled it, and the 512-token series then found the hot set resident - so length
and cache state moved together, and a whole-run average cannot separate them.
This is the trap `benchrun.c`'s own header describes for A/B protocols.

What the three series do support: decode stayed between 7.0 and 9.7 tok/s in
these runs, the first rep of a cold window was 3.31, and none of them approached
the 1.4 tok/s a fully streaming token would be bounded by. The within-run slope
is unknown, because the engine prints per-run averages only (`QW4_PHASE`
included), and it is not claimed.

Consequence for the byte-reduction work: 300 -> 200 ms of fill arithmetic is
real for prefill and for a cold start, but at 7-9.7 tok/s decode is not I/O
bound enough for 35% fewer expert bytes to appear as 35% more tokens. If q3
slabs are picked up, gate them on prefill seconds and time-to-first-token, which
is also the number a user feels.
