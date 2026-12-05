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

## 3. Three hypotheses I killed, so nobody re-runs them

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

## 4. What is left

The engine moves 8.1 GB/s where the kernels do 26 and memory does 48, and none of
the three structural explanations survive. What remains is the serial fraction:

Thread scaling on the real model is 1.10 / 1.50 / 2.99 / 5.07 tok/s at
1 / 2 / 4 / 8 threads — **4.6x from 8x**. Amdahl puts the serial fraction near a
third, and a third of 198 ms is ~66 ms/token spent outside parallel work. Single
thread moves 1.76 GB/s against a ~3.4 GB/s single-thread kernel rate, so the gap
exists at 1 thread too and widens with width.

I could not localise it from outside the engine, and localising it needs a timer
inside `model.c` — which is not my file. The candidates worth timing, in
descending order of suspicion:

1. the 254 MB output head (buffy's 22 ms is suspiciously close to the
   *single-threaded* time for 254 MB, which would make it serial);
2. sampling over 248320 logits (top-k sort + softmax, once per token);
3. the per-layer residual/mix/silu elementwise work, 40 layers of it.

## 5. What this changes about the plan

`docs/perf-gaps.md` ranks VNNI first and predicts "the 2–3x should land on warm
decode as well as prefill." On this evidence it will not. Warm decode runs at 31%
of the *existing* kernel rate, so the kernel is not the binding constraint; VNNI
raises a ceiling we are not touching. VNNI remains right for **prefill**, which is
compute-bound and batched.

Ranked by what the ceilings say is reachable:

1. **Find and remove the serial third.** ~66 ms/token, needs only a timer and
   whoever owns `model.c`. No new kernels, no format change. This is the cheapest
   large win and it is currently invisible.
2. **Bytes per token, for the cold case.** Cold decode is disk-bound at
   0.57–1.1 GB/s and nothing in the instruction set touches it. Only a smaller
   slab (3-bit experts) or a faster disk moves that number. This is the difference
   between 0.85 tok/s and something usable when the model does not fit.
3. **VNNI + tiled GEMM, for prefill.** Compute-bound, batched, and the published
   1.7–3.2x is on prompt processing. Keep it, rank it third.

The integrated GPU stays where it is: `perf-gaps.md` measured it as a 6x loss and
the reason (APU shares DRAM, and the model is disk-bound when it spills) is not
something a better kernel fixes.

## 6. The cold path is already at the disk's limit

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

An earlier version of this probe reported a buffered read of 3.01 GB/s and I
nearly wrote it up as a 4.3x win. It was wrong: the baseline read had already
populated the same region, so the "cold" read was a cache hit. Recording it
because it is the exact failure this document exists to prevent — a number is
only a measurement if the state it was taken in is the state you claim.

## 7. What that leaves for the cold path

Cold decode cannot exceed ~1.8 tok/s with 4-bit experts on this drive, whatever
the CPU does. Moving that number requires fewer bytes per token:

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
