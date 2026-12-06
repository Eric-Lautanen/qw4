# Roofline accounting: what this machine can actually deliver

Written 2026-12-05. Every number here was measured on this box (Ryzen 7 8840HS,
15.6 GB RAM, Micron 2450 NVMe, Windows) with the tree at `60e75fc`. The point is
not to propose work; it is to establish the ceilings so proposals can be checked
against them instead of against intuition.

Reproduce: `./build/qw4 bench [--rows N] [--threads N]`, plus the throwaway probe
described at the end (kept out of the tree, R1).

---

## 1. The ceilings

| what | measured | how |
|---|---:|---|
| disk, 1 stream | **0.57 GB/s** | `dd bs=1M count=1024`, cold |
| disk, 1 stream, 32 MB blocks | 0.68 GB/s | `dd bs=32M count=16`, cold |
| disk, 4 parallel streams | **1.11 GB/s** | 4 × `dd bs=4M count=128` |
| page cache, 1 thread | **11.5 GB/s** | sum over a 512 MB mapped window |
| page cache, 4 threads | 43 GB/s | same |
| page cache, 8 threads | **39–48 GB/s** | same, contiguous or scattered |
| q4 matvec, 8 threads | **26–33 GB/s** (86–106 GFLOP/s) | `bench`, 128–32768 rows |
| f32 matvec, 8 threads | 48 GB/s (24 GFLOP/s) | `bench` — bandwidth-limited |

Two things follow immediately.

**The kernels are not bandwidth-starved.** f32 reaches 48 GB/s, which is the
memory system's own limit, so the pipeline can feed the cores at full speed. q4
stops at 26–33 GB/s because it is *compute*-limited at ~90 GFLOP/s, not because
memory cannot keep up. q4 has 3.2 FLOP/byte of arithmetic intensity; at 48 GB/s it
would need 154 GFLOP/s.

**The disk is a different machine.** 0.57 GB/s is ~1/80th of the page cache. At
1.6 GB/token that is **0.35 tok/s** if nothing is cached, and the measured cold
runs are 0.85–1.8 tok/s, i.e. roughly half the expert bytes were resident.

## 2. Where the engine actually sits

Warm decode, `--tokens 16 --temp 0 --ctx 256 -t 8`, three consecutive runs:

| run | decode |
|---|---:|
| 1 | 3.05 tok/s |
| 2 | 4.67 tok/s |
| 3 | **5.05 tok/s** |

198 ms/token moving ~1.6 GB = **8.1 GB/s**. Against the ceilings above:

- 31% of the q4 kernel rate (26 GB/s)
- 17% of what the memory system delivers to 8 threads (48 GB/s)

So a warm token leaves **~3x on the table against the kernels as they exist
today**, before any new instruction set.

The same prompt at 128 tokens averaged **1.68 tok/s**, and at 48 tokens
**0.85 tok/s**. The 5 tok/s figure is not wrong — it is the state after three
consecutive runs have warmed the expert union. It does not survive ordinary disk
activity. Anyone quoting it as "the" speed is quoting a lab condition; the
steady-state experience on this machine is 1–2 tok/s.

## 3. Three structural hypotheses I killed, so nobody re-runs them

Each of these was mine, each looked plausible, each is false.

**"The file mapping is slower than anonymous memory."** False. Same 512 MB
window, same 8 threads: mmap 48.2 GB/s, malloc 49.7 GB/s. Windows' mapped-file
read path is not the problem. This also means the pread arena cannot win by
avoiding mapping overhead — its measured loss has a different cause (it duplicates
page-cache residency).

**"Small matrices lose to per-call overhead."** False. `bench --rows` at 8
threads: 128 rows 103 GFLOP/s, 512 rows 106, 2048 rows 104, 8192 rows 95, 32768
rows 86. Throughput is *flat to slightly better* on small matrices, because they
stay in L3. The attention projections are ~0.5 MB and are not penalised for it.

**"Scattered expert slabs cost bandwidth."** False. The real pattern — 320 chunks
of 2.38 MB drawn from 40 regions of 490 MB, 760 MB total — ran at **42.5 GB/s
warm against 39.3 GB/s for the same bytes contiguous**, a 0.92x penalty, i.e.
none. Scatter is free on this machine. That removes layout and expert-major
reordering as decode levers.

## 4. There is no serial third — the kernels themselves only scale 4.4x

This section originally claimed a ~1/3 serial fraction, inferred from decode
scaling 4.6x from 8 threads. That inference was wrong, and the correction is
worth recording because it changes the target.

Measured thread scaling, same binary, same box, q4:

| working set | 1T | 2T | 4T | 8T | scaling |
|---|---:|---:|---:|---:|---:|
| L3-resident, 6.5 MB | 27.2 | 45.3 | 89.3 | 120.9 GFLOP/s | **4.44x** |
| DRAM, 42 MB | 26.9 | 34.6 | 50.4 | 92.6 GFLOP/s | **3.44x** |
| decode | 1.10 | 1.50 | 2.99 | 5.07 tok/s | **4.61x** |

Decode scales *better* than the kernels it is made of. There is no parallel-work
deficit to find; 4.6x is what these kernels do on this CPU (4× Zen 4 + 4× Zen4c
sharing one 16 MB L3). Amdahl applied across the decode and memory curves was
comparing regimes that are not comparable, which is exactly the error kepler
called out.

Note what this does *not* say. Decode is at 31% of the kernel rate at 8 threads
and 21% at 1 thread, so the ~3x gap from §2 is real and is paid at every width.
It is simply not a *scaling* deficit — it is a constant cost per token, and
naming it needs the per-phase timer, not a scaling argument. The two readings are
consistent: same efficiency at 1T and 8T, therefore nothing to gain from
parallelism, therefore look at the work between kernels.

The output head is also exonerated, since it was the leading suspect: `bench
--rows 248320` gives 12.37 ms for 318 MB q4 = 25.7 GB/s, and the real 545 MB Q8
head at 22 ms is 24.8 GB/s against a 34.8 GB/s q8 bench, i.e. 71%. One big
contiguous matvec is efficient. Nothing to recover there.

## 5. The kernel is issue-bound on dequantisation, not on latency or memory

`qw4_dot_q4_avx512` (`kernels_x86_64.S:544-586`) spends **15 vector ops per 32
elements and only two of them are FMA**: broadcast scale, `vpmovzxbd`, two masks
and a shift to split nibbles, two bias subs, two int→float converts, two scale
multiplies, two loads of `x`, two `vfmadd231ps`. **Eleven of the fifteen are
pure dequantisation.** At ~3.5 vector ops/cycle that is ~6.5 cycles per 32
elements, which is exactly the measured 32.5 GFLOP/s — 8.2 FLOP/cycle against a
~64 FLOP/cycle peak.

My hypothesis was that this was latency: both FMAs accumulate into one `zmm0`, so
with a 4-cycle FMA latency the loop should have an 8-cycle chain, and a
4-accumulator unroll should fix it. Built it and measured: **one accumulator
32.5 GFLOP/s, four accumulators 33.4, a 1.03x gain.** Not latency-bound.
Throughput-bound on instruction count, which an unroll cannot help.

(That probe first reported 0.38x for four accumulators because I wrote
`__m512 acc[4]` and the compiler spilled the array. Rewritten with explicit
registers it is 1.03x. A 0.38x result would have been a confident, wrong
conclusion.)

This is the measured case for VNNI, and it is stronger than the published one:
`vpdpbusd` collapses the ~11 dequant ops to one or two instructions per block,
and 11/15 of the loop is the thing being removed. It requires int8 activations
(the per-block `q8_K` quantisation), which costs one pass over `x` per matvec,
amortised over all rows.

The scope has to stay honest, though. This is a **compute**-path win. At 8 threads
warm decode is memory-shaped (8.1 GB/s against a 26 GB/s kernel), so VNNI still
does not move warm decode. It moves prefill and it moves 1-thread decode — and
1-thread decode is exactly the speculation-verify case.

## 6. What this changes about the plan

`docs/perf-gaps.md` ranks VNNI first and predicts "the 2–3x should land on warm
decode as well as prefill." On this evidence it will not: warm decode runs at 31%
of the *existing* kernel rate, so the kernel is not the binding constraint there.
But the same evidence raises VNNI's value on the two paths where the kernel *is*
the constraint — prefill and 1-thread verify — and gives it a measured mechanism
(§5) instead of a citation.

Ranked by what the ceilings say is reachable:

1. **VNNI int8 dots, for prefill and 1-thread verify.** 11 of 15 ops in the q4
   loop are dequantisation that `vpdpbusd` removes. Needs int8 activations and a
   repacked layout, plus the scalar twin R2 requires.
2. **Bytes per token, for the cold case.** Cold decode is disk-bound at
   1.38 GB/s of achievable read and nothing in the instruction set touches it.
   Only a smaller slab (3-bit experts ≈ 2.3 tok/s, 2-bit ≈ 3.4) moves that number.
3. **Per-phase scaling, to find which phase scales below 4.4x.** Not a "serial
   third" — that claim is withdrawn (§4) — but any phase that scales worse than
   the kernels do is still a real target, and only a timer inside `model.c` can
   say which. kepler owns that measurement.

Explicitly *not* worth doing, each measured: pinning the dense set (loses),
a bigger expert arena (loses), row-ahead prefetch in the dense driver (3x loss),
large buffered reads for cold data (2.3x worse than the existing prefetch), and
the integrated GPU (6x loss, and the APU shares the same DRAM).

## 7. The cold path is already at the disk's limit

Two more of my hypotheses died here, and the result is that there is nothing to
win on the I/O side.

**"The expert arena lost because `qw4_fd_open` is buffered, so the arena and the
page cache hold two copies."** Plausible — `src/sys.c:299` opens with
`FILE_FLAG_OVERLAPPED` and no `FILE_FLAG_NO_BUFFERING`, so every slab read does
populate the pages the mapping uses. But opening a second handle with
`FILE_FLAG_NO_BUFFERING` did **not** keep the region out of the cache: the mapped
read after an unbuffered 512 MB read still ran at 41.6 GB/s. Windows keeps the
file's pages resident for the active mapped view regardless. The arena's loss has
to be explained another way, and `NO_BUFFERING` is not the fix.

**"Large buffered reads beat page faults for warming cold data."** False, and it
was my best idea. Verified cold first (an untouched region read at 0.90 GB/s, so
the comparison was real), 512 MB each, end to end:

| method | warming call | read after | total | effective |
|---|---:|---:|---:|---:|
| page faults (mapped read, no warming) | — | 595 ms | **595 ms** | 0.90 GB/s |
| `PrefetchVirtualMemory` (current path) | 348 ms | 41 ms | **389 ms** | 1.38 GB/s |
| one buffered `ReadFile` into scratch | 852 ms | 43 ms | 895 ms | 0.60 GB/s |

`qw4_prefetch_mem` is already the right mechanism and 1.5x better than letting
the fault handler do it. A large buffered read is **2.3x worse** — it pays a full
copy to user memory and still has to populate the same pages. Nothing to change.

The number that matters is the 1.38 GB/s ceiling. At 777 MB of cold expert reads
per token that is 563 ms/token, i.e. **1.8 tok/s**, and measured cold decode is
0.85–1.8. The cold path is at 80–100% of what the drive can deliver. There is no
headroom left in I/O.

**Corrected twice on 2026-12-06: the ceiling holds.** This section was amended
the same day to say 1.38 GB/s was a call-path artefact, because the engine's
buffered pread path was quoted in `perf-gaps.md` at 5.6–7.8 GB/s on the same
slabs. That amendment was wrong, and the unbuffered probe is what settled it.
`qw4-directread` opens the container with `FILE_FLAG_NO_BUFFERING`, reads the
same 484 MiB the engine reads (one layer's three expert tensors) through the
engine's own `qw4_pread_at`, compares those bytes against a buffered read of the
same span before it prints anything, and reports **1.45–1.52 GB/s** on a quiet
box at 4, 8, 16 and 32 threads, with a lone 1.88 MiB slab at 1.05–1.08. The
buffered path reads the same bytes in the same windows at 7.5–9.0 GB/s, which is
the page cache, not the drive — and so were the 5.6–7.8 GB/s fill figures.

A third number fell out of it: one large unbuffered request per thread instead
of the 1 MiB chunks `qw4_pread_at` cuts and waits on reaches 1.57–1.65, a ratio
of 1.06–1.11. So the chunking costs about 10%, not the 40% this section briefly
claimed: that 40% came from a window in which another agent was reading the same
container, and it is the reason the probe now times both shapes in one window
and prints the ratio it measured rather than one it remembers. Request size is
not where the cold time goes across 484 MiB. It does go somewhere on a single
fill: the slab timed at both thread counts reads 0.99-1.22 GB/s at one thread
against a serial sweep's 1.32-1.45, ~20% below, and the same slab split over 8
threads collapses to 0.31. That is a request-size effect, and it says the cache
should fill a slab whole and parallelise across experts - which is what
`prefetch_many` already does with a token's routed set.

What the direct number adds here is the warm/cold split: 480 MiB of expert
traffic per token is ~330 ms of device time against a ~9.4 GB/s cached read,
i.e. ~1.4 tok/s streaming against 9.5 when the slabs are already in RAM. The
conclusion stands as written: no I/O headroom, and only fewer bytes per token
moves it.

An earlier version of this probe reported a buffered read of 3.01 GB/s and I
nearly wrote it up as a 4.3x win. It was wrong: the baseline read had already
populated the same region, so the "cold" read was a cache hit. Recording it
because it is the exact failure this document exists to prevent — a number is
only a measurement if the state it was taken in is the state you claim.

## 8. What that leaves for the cold path

Cold decode cannot exceed ~1.8 tok/s with 4-bit experts on this drive, whatever
the CPU does. The unbuffered probe in §7 brackets that 1.38 GB/s from both
sides: the engine's own `qw4_pread_at` path reaches 1.45–1.52 GB/s and one large
request per thread reaches 1.57–1.65, so the drive is ~1.5 GB/s and the engine's
path is within 10% of it — request size is not where the cold time goes. Moving
the number requires fewer bytes per token:

| expert width | per-token expert bytes | cold ceiling |
|---|---:|---:|
| 4-bit (now) | 777 MB | 1.8 tok/s |
| 3-bit | ~600 MB | 2.3 tok/s |
| 2-bit | ~400 MB | 3.4 tok/s |

And the warm number needs residency, which needs the model to fit, which it
cannot: the streaming set is 21.2 GB of experts plus a 21.5 GB PLE table against
15.6 GB of RAM. So the honest framing of the headline is: **5 tok/s is a
short-burst number on a warm cache; the sustained number on this machine is
1–2 tok/s, and no kernel change moves it.**

## Reproducing the probe

The scatter/mapping probe was a ~90-line C file in `build/scratch/`, linked
against `src/sys.c`, removed after use. It summed a mapped window with
`qw4_parallel_for`, which is why its numbers are comparable to `bench`: same
thread pool, same page-cache state, same accounting. Anyone re-running it should
report pass 2 (warm); pass 1 is disk and tells you about the drive, not the engine.
