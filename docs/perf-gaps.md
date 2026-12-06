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
expert bytes at 2-2.6 GB/s, which is item 3's problem, not item 2's.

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
3. 3-bit expert slabs — still the only decode lever, because decode is disk-bound
   and no instruction set fixes that.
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

## Measured: the expert slab is a column stripe, and it costs 3-4x the bandwidth

`qw4 inspect` on the slim / `--hc-q8` container:

```
blk.N.moe.exp.gate  dt=2 [2048 x 131072]  160 MiB
blk.N.moe.exp.up    dt=2 [2048 x 131072]  160 MiB
blk.N.moe.exp.down  dt=2 [512  x 524288]  160 MiB
```

131072 is 256 experts x ff 512, and `qw4_matvec_multi(..., col, col + ff)`
selects expert *e* as columns `[e*512, (e+1)*512)`. 2048 x 131072 elements in
160 MiB is 0.625 bytes per element (20 per 32), so one expert's gate slab is
2048 rows of 512 q4 values = **320 bytes on an 81,920-byte row stride**, and
`up` is the same shape. `down` is 512 rows of 2048 values = 1280 bytes on a
327,680-byte stride. (An earlier revision of this section said 288 bytes on
73,728, which is the 4.5-bit arithmetic; the container's own byte count says 5
bits. Everything below is on the corrected geometry.)

A token walks 40 layers x 8 experts x 3 matrices = 960 such slabs, 614 MB.
Each moves the right number of bytes (640 KB) but as 2048 (or 512) separate
320-byte touches on an 80 KB or 320 KB stride, which no hardware prefetcher
follows. The phase clock agrees: `moe` 61 ms/token is 12.8 GB/s on the expert
half, against the 43 GB/s the `mix` phase reaches when it streams a contiguous
matrix, and it is why prefetching expert pages cost more than it saved — the
helper walks one page per 320 bytes.

**Measured 2026-12-05, with no conversion.** A read-only in-process probe
(`build/scratch/stripes.c`, removed after use) allocates a span the size of the
tensor, walks one expert's slab the way the kernel does — rows ascending at the
tensor's stride, `rowbytes` per touch — and compares it against the same number
of bytes walked contiguously. Seven interleaved reps, medians, single thread,
160 MB span so nothing stays resident in L3. AMD Ryzen 7 8840HS (Zen 4), 16
logical cores, win32/mingw, 8.6 GB free, no other process, run under
`tools/benchlock.sh`.

| walk | GB/s | same bytes contiguous |
|---|---:|---:|
| gate/up slab, 320 B on 81,920 | **3.86** | 15.89 (4.1x slower) |
| `down` slab, 1280 B on 327,680 | **5.36** | 15.87 (3.0x slower) |
| gate/up, 2 adjacent experts (640 B) | 2.92 | 16.11 (5.5x slower) |
| `down`, 2 adjacent experts (2560 B) | 5.15 | 16.10 (3.1x slower) |
| 160 MB sequential stream (DRAM reference) | 14.7 / 10.4 | — |

Two things matter beyond the headline ratio:

- **Widening the touch does not recover the bandwidth.** 640 bytes per row on
the gate stride measured 2.92 GB/s, *worse* than 320, and 2560 on the `down`
stride was flat at 5.15. So this is not a fixed per-touch cost that wider chunks
amortise; it is the stride. A first sweep on the older (wrong) geometry says the
same: 4096 bytes per touch on a 72 KB stride still ran 6.5 GB/s, while 288 bytes
on a 4 KB stride ran 10.8.
- **The probe is single-threaded and the engine is not.** `moe`'s 61 ms over
614 MB of expert traffic is 12.8 GB/s at 12 threads, about 2.7x the
single-thread strided rate, so the number to carry across is the ratio, not the
milliseconds. The 160 MB sequential stream (14.7 GB/s) is the single-thread DRAM
reference; `contig-1`/`contig-8` fit in L2/L3 and are not.

The same layout governs prefill, and there it matters more: a 512-token chunk
spends 118.9 of its 147.8 ms/token in `moe` (the `QW4_PHASE` split buffy ran on
2026-12-05), so expert reads are the dominant term in *both* phases, and a
layout change moves both. Later measurements of the whole batch should keep
that in view before any tiled-GEMM work on the projections.

**Fix:** store the experts expert-major, `[256][rows][ff]`, so a slab is
contiguous. That is a converter layout plus a loader descriptor change: no
arithmetic, no quality change, no new kernel. It also makes the rejected rolling
prefetch viable again, because an expert becomes one 640 KB range instead of
2048 pages.

**Expected size:** the expert half of `moe` is ~48 of the 61 ms. Streaming it at
even 25 GB/s — well under the 43 GB/s `mix` already reaches — takes 614 MB to
~25 ms, so `moe` lands near 38 ms and a 183 ms token near 160 ms: **about +14%**,
with +20% the optimistic end. That is less than the 61 -> 22 ms this section
previously implied, and still worth doing before any kernel work because it is
a layout change rather than an arithmetic one.
