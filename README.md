# qw4

**A CPU inference engine for Qwen4-35B-A3B, written from scratch in C11 and
hand-written assembly.** No BLAS, no ggml, no third-party code — libc and `cc`.

It runs the real checkpoint on a 15.6 GB laptop, streams the experts it needs,
and degrades by measured ISA tier from AVX-512 down to scalar C.

| | |
|---|---|
| Model | Qwen4-35B-A3B, 40 layers (30 Gated DeltaNet + 10 attention), 256 experts top-8 |
| Weights | 34.5 GB `.qw4` from a 34 GB GGUF; 964 tensors — 34.7 GB without
`--head-q4`, 47.1 GB with the reference conversion |
| Throughput | **~8.7 tok/s** decode, 12 threads (planner default here), hot page
cache — 2.8 tok/s with the mapping evicted (blocked row partitioning +
gate/up fusion; the previous strided, unfused assignment at 8 threads
measured 5.5 warm and 1.5 cold on the same prompt) |
| Source | 12.5k lines of engine source, 19% of it assembly; `cc` is the whole build system |
| Verified | every ISA tier checked against a scalar oracle; byte-identical output at 1…8 threads |

```sh
./build.sh                                            # ~20 s, no dependencies
./build/qw4-gguf2qw4 Qwen4-35B-A3B-Q4_K_M.gguf model.qw4 --ple --ple-q4 --down-q4 --head-q4
./build/qw4 run model.qw4 --prompt "The capital of France is" --tokens 16 -t 8
./build/qw4 serve model.qw4 --port 8080               # OpenAI-compatible API
```

## Benchmarks

Measured on **Ryzen 7 8840HS** (Zen 4, 8C/16T, 16 MB L3), **15.6 GB RAM**,
Windows 11 / mingw, `-O3`, AVX-512 tier selected at runtime. Reproduce with the
commands in each section; the numbers move with the page cache, which is why
both states are reported.

### Real tasks, end to end

`./build/qw4 run model.qw4 --prompt "<task>" --tokens N --temp 0 --ctx 512 -t 8`,
median of three passes. This run measured the **saturated** state: Windows had
93 MB of 15.6 GB free, so every token's expert set came off disk.

| task | tokens | prefill tok/s | decode tok/s |
|---|---:|---:|---:|
| Python code generation | 32 | 0.9 | **1.96** |
| Concept explanation | 32 | 0.9 | **1.72** |
| Arithmetic word problem | 24 | 0.8 | **1.01** |
| JSON extraction | 32 | 0.7 | **1.76** |

### The same binary with a warm cache

| measurement | threads | decode tok/s |
|---|---:|---:|
| thread scaling, 16 tokens, slim, ctx 128 | 1 | 2.61 |
| | 2 | 4.15 |
| | 4 | 6.90 |
| | 8 | 8.15 |
| | 12 | **8.68** |

Plateau runs, same prompt, blocked row partitioning and gate/up fusion (both now
default; the strided, unfused assignment measured 5.50 tok/s at 8 threads in the
same session). 16 threads lose to 8 (7.4 tok/s). The planner defaults to
physical×1.5 capped at logical — 12 here — which interleaved runs confirm beats 8
by ~4.5% on decode and by 15–40% on the streaming bench. Scaling saturates after
4 threads — blocked streams reach the DRAM rate there. The gap between 8.68 and
the saturated table above is not the engine changing — it is 3.4 GB of weights
per token against 15.6 GB of RAM. A machine that holds the hot set sees the upper
row.

**How "warm" is measured matters more than any single digit in this file.** Nine
consecutive identical runs (slim, France, 16 tokens, t12) on a box whose cache
had just been evicted measure 0.36, 0.69, 2.53, 2.25, 3.21, 4.63, 8.13, 7.68,
7.69 tok/s — the cache needs about six runs, two minutes of streaming, before
the hot set stays resident. On a quiet box the second run is already there:
7.76, 8.06, 8.22, 8.20 back to back, plateau 8.20. A "second of two consecutive
runs" protocol therefore reports anywhere from 2.3 to 8.2 tok/s for the same
binary depending on what ran before it, and an A/B that compares run 2 of one
build against run 2 of another measures cache warm-up, not the change. The
protocol used here: discard runs until two consecutive runs agree within 5% and
sit near the best run seen, then report the median of the next three and say
which run index it came from. `qw4-benchrun` does this mechanically, holds the
machine lock while it runs, and records free RAM per rep so a contended box is
visible afterwards:

```sh
./build/qw4-benchrun build/qwen4-q4-slim.qw4 --prompt "The capital of France is" \
    --tokens 16 --temp 0 --ctx 128 -t 12 --reps 9
```

The 12-thread row above (8.68) was taken in a quieter cache state than the
verification run that produced the 9-run curve, whose plateau was 7.7–8.1; the
spread is the page cache, not the code.

### What a real prompt costs

Context size is not a throughput knob, and the measurement that says so is worth
showing because the naive one lies. Alternating ctx 128 and ctx 4096 on the same
prompt, same binary, three pairs: 1.56 / 1.69, 1.09 / 1.17, 1.53 / 1.28 tok/s.
Within noise in both directions, in a state where the whole engine was running at
1.5 tok/s. Run the same two settings in sequence instead of alternating and 4096
"beats" 128 (1.77, 3.19, 1.94, 5.21) purely because every run warms the cache for
the next. The KV cache does grow — 22.5 MB at ctx 512, 180 MB at 4096, 1.26 GB at
28,672 — but it is allocated, not scanned, so it costs nothing per token.

**Prefill is the binding constraint, not context, and prefill is not a rate.**
Measured end to end on this box — t12, ctx 4096, `--prompt-file`, f32 slim, nothing
else running: 1805 tokens in 197 s, 3610 in 418 s, 4096 in 477 s. That is 109–116
ms per token, linear in length, ~8.6–9.1 tok/s. The hc-q8 container measures
10.7–11.3 tok/s on the same shape, which is the same engine 25% cheaper.

| prompt | time to first token | decode at that length |
|---:|---:|---:|
| 1.8K tokens | 3.3 min | 3.6 tok/s |
| 3.6K tokens | 7.0 min | 5.2 tok/s |
| 4K tokens | 8.0 min | — (context full) |
| 32K tokens | ~63 min (projected at 115 ms/token) | — |

Two walls, not one. A 4K prompt costs eight minutes before the first token and
then decodes at 3.6–5.2 tok/s instead of 8.2, because attention reads every
position. Those two decode figures are one run each and do not order
monotonically — the point is that both are well under the short-context rate, not
which is faster. So "usable context" today is about 1–2K tokens: 4K is a coffee
break plus half speed.

**Chunk size is not the lever, and neither is a faster dequantiser.** The phase
clock on a 512-token prefill splits 147.8 ms/token as moe 118.9, proj 11.8, recur
7.5, hc 5.3, out 4.3 — 80% in the experts, and that phase runs at 1.4–1.6 GiB/s:
the drive's own rate, measured unbuffered on the same bytes (1.45–1.52 GB/s). So
prefill is reading expert slabs per token, from disk; a tiled GEMM
addresses 16% of the time and only the arithmetic inside it, which is why
`--prefill-batch` 64 / 128 / 256 measure 7.7 / 8.1 / 7.4 tok/s on a 486-token
prompt — flat. The lever is bytes per expert: the 2-bit/3-bit slab work in
[`docs/perf-gaps.md`](docs/perf-gaps.md), not the chunk size and not the kernel.

Attention is the only phase that grows with context: 39.9 ms at 5 tokens, 54.9 at
504, 60.4 at 1009 — about +0.011 ms per context token in the phase clock, though
the wall-clock decode figures above say the end-to-end cost at 1.8–3.6K is larger
than that slope suggests. Both are measured; the phase clock is one instrument and
the run is another.

### What the container costs

Every variant below is a conversion of the same 36 GB GGUF, measured at ctx 256,
8 threads, `--temp 0`, two rounds of `The capital of France is`, each round
warming its own file first so a new file's first touch is not part of the number:

| variant | flags | file | decode tok/s (thrashed) | answer |
|---|---|---:|---|---|
| reference | `--ple` | 47.1 GB | 2.15, 2.17 | `Paris.` |
| slim | `--ple --ple-q4 --down-q4` | 34.7 GB | **2.70, 2.75** | `Paris.` |
| head-q4 | the above plus `--head-q4` | 34.5 GB | 1.22, 2.38 (slim 1.06, 2.12) | `Paris.` |

The `head-q4` file was deleted during a disk emergency and regenerates with that
one flag (~25 min).

- **PLE and the expert down projections at q4 carry the whole win**: 26% smaller
  file, 26% more throughput where bytes are the limit, and no change once the
  model is warm (5.1–5.3 tok/s either way). Per-token expert traffic falls from
  760 to 600 MiB.
- **The output head at q4** is 545 → 303 MB that every token reads, worth +12–15%
  in the thrashed state for 0.7% less file.
- **The hyper-connection matrices are the largest single traffic item, and
  they are still f32 by default**: 1.31 GB read every token, 39% of the
  3.37 GB a token moves (see `QW4_PHASE=1` below). `--hc-q8` requantises
  them to 0.37 GB/token (file 34.7 → 33.8 GB): **mix 37.2 → 14.6 ms/token and
  decode 7.17 → 8.72 tok/s (+22%)**, measured at plateau. Three consecutive
  runs of each container in one window: slim 7.13, 7.17, 7.19 against hc-q8
  8.65, 8.72, 8.90 (ctx 128, `The capital of France is`, 16 tokens, `--temp 0`,
  12 threads); the phase clock on the same runs gives mix 37.2 → 14.6, attn
  39.9 → 39.9, moe 65.4 → 61.1, head 12.8 → 12.6 ms. An earlier version of this
  paragraph said warm decode was unchanged (5.48 vs 5.54) — that was a two-run
  comparison in a thrashed cache, and the clock shows what it hid: a 1.31 GB
  phase cut to 0.37 GB, which is 22% of a token. A 138-token prefill dropped
  35.8 → 30.6 s too (−15%, identical input tokens, strided partitioning at the
  time). **Do not A/B this by alternating containers.** Alternating them
  re-faults each one's slab set and both collapse to ~1.9 and ~2.2 tok/s: the
  16 runs behind the numbers above produced exactly that whenever the two were
  interleaved, and the trustworthy pairs are consecutive runs of one container,
  repeated in a second window. `--hc-q4` (0.20 GB/token) is faster still (mix 35 → 12 ms/token
  warm, warm decode 8.15 → 9.4 tok/s, cold-evicted wall −8%) but costs
  measurable quality. `qw4-ppcheck` on README.md gives
  mean NLL **5.346 (f32) / 5.279 (q8)** over the same 224 scored tokens of this
  file's text at 12 threads (241 read), on the regenerated container: q8 is
  neutral, not a trade, and it is slightly *better* here, which is what noise
  looks like at this sample size. The q4 figure of 5.605 came from an earlier
  revision of this text whose f32 baseline was 5.183 (+0.42 nats), so it is a
  different baseline and is quoted for its sign, not for subtraction. The q8
  container is the recommended one for this machine: −22% file, +22% warm
  decode, unchanged attention and head numbers; q4 remains an
  explicitly-flagged trade.
- **After that, what is left is small.** Measured from the tensor directory
  (`qw4 inspect`, per token): 3.79 GB total, of which 1.45 GB is f32 (1.37 of it
  hyper-connections) and 1.0 GB is q8 — 572 MB `output.weight`, 648 MB of GDN
  `qk/v/z` (396 q8 + 252 already q4), 37 MB shared-expert down. Going below the
  slab types it has means a **3-bit slab type**, which is a new kernel in four
  ISA tiers plus its scalar twin (R2), not a converter flag.
- **A container's name is not its dtype.** `qwen4-q4-slim.qw4` carries a q8
  output projection and q8 GDN `qk/v/z`, because those are the tensors the source
  GGUF keeps at Q6_K and `--head-q4`/`--gdn-q4` were not used. Read `qw4 inspect`
  (`dt=0` f32, `dt=1` q8, `dt=2` q4), never the file name: this file's q8 head is
  254 MB a token that the name had been credited with removing.
- **f16 is a trap.** The container carries `QT_F16`, but `qw4_row_dot` has no asm
  kernel for it and falls back to a scalar per-element loop, so halving the bytes
  makes those tensors slower.
- **`--gdn-q4` is offered but unmeasured.** It matched the GGUF source name
  (`attn_qkv_gate`) instead of the destination (`gdn.qk`), so it was a no-op in the
  34.5 GB build; the converter now matches the name it emits, and the flag still
  needs a conversion and an accuracy check before anyone trusts it. The GDN
  matrices are the recurrence, not a projection you can misquantise quietly.

### Measured on the hc-q8 container, 2026-12-05

`--hc-q8` is the one variant whose accuracy has been checked on the container
that exists, with the same binary and the same scored tokens, rather than
recalled from an earlier build (`qw4-ppcheck README.md 240 12`, 224 scored
tokens, 12 threads, Ryzen 7 8840HS):

| container | hyper-connections | mean NLL | ppl | teacher-forced wall |
|---|---|---:|---:|---:|
| `qwen4-q4-slim` (33.8 GB) | f32, 1.37 GB/token | 5.3457 | 209.7 | 62.0 s |
| `qwen4-q4-slim-hcq8` (33.8 GB) | q8, 0.43 GB/token | **5.2789** | 196.1 | **51.0 s** |

The −0.067 nat difference is inside the ±0.2 standard error of 224 tokens, so
the flag is quality-neutral on this text. The wall column is a forward-pass
workload, not a bench: 62.0 → 51.0 s is −17.8% from the dtype alone, which is
independent corroboration of the +19% the phase table predicts for the mix row.

Treat **5.3457** as the comparison point for this container. The 5.183 / 5.142 /
5.605 numbers above were scored over 240 tokens by an earlier `ppcheck` and are
not directly comparable to what the current binary reports.

The spot checks are not accuracy evaluations: q4 is lossy, and no task suite has
been run on any of these variants.

### Prefill: what batching the experts buys

`--prefill-batch N` (default 64) routes a chunk of prompt tokens and then runs
the MoE expert by expert. Same machine and container, ctx 256, 8 threads, in the
state where the model does not fit:

| prompt | token path | batched | gain |
|---|---:|---:|---:|
| 5 tokens | 2.09 s | 1.97 s | 1.06× |
| 38 tokens | 38.6 s | **20.1 s** | **1.9×** |
| 102 tokens | 90.1 s | **70.3 s** | **1.3×** |

Prefill also starts its expert reads ahead of the compute that needs them
(`madvise`/`PrefetchVirtualMemory`): on Windows the default hints the whole routed
union once per chunk, on POSIX it is still the two-groups-ahead lookahead, and
`QW4_PREFETCH` overrides both (`1` lookahead, `union` union, `0` no hints).
In interleaved rounds the 38-token prompt went 28.5 s → 21.6 s with it, and in a
later pair 46.3 s → 7.5 s; the sign never flipped, the size moved with how much
of the expert set the page cache still held. The same call in the **token** path
measured *slower* (5.27 → 4.22 tok/s over three rounds) because a single token has
no compute to overlap the read with, so it is applied only to chunks.

The gain tracks the expert union, not the chunk size: 38 tokens draw 304 expert
slots from 256, so ~178 distinct experts are read instead of 304 (1.7× less
slab traffic, plus the shared expert and router amortised); 5 tokens draw 40
slots and share almost nothing. The 102-token row runs as two chunks and its
second chunk starts with a cold cache, which is why it gains less than the
38-token row. Nothing here changes decode.

### Where a token goes: `QW4_PHASE=1`

`QW4_PHASE=1 ./build/qw4 run ...` keeps a clock on each phase of the token path
and prints it to stderr when the state is freed: `ple`, `mix` (the
hyper-connection mix and combine), `attn` (GDN or sparse attention), `moe`,
`head` and `rest`, with ms/token, each phase's share of the phases, calls/token,
the wall clock the same tokens took and an `other` line for everything the hooks
did not cover. One run, one cache state, so the rows add up — the phase figures
scattered through the source were taken in different states and do not.

It is off unless the variable is set, and the off path is one predictable branch
per phase, so it never sits inside a measured run.

The same switch now clocks the chunked prefill path as well (`qw4_prefill_batch`,
used when `--prefill-batch > 0`, default 64), printing a second table of six
stages: `embed`, `hc`, `proj` (the batched GDN/SA projections), `recur` (the
per-token recurrence, which stays serial and in order), `out`, and `moe`. A
prefill token is not a decode token: the projections run once per chunk with the
weight rows staying in L1, while the recurrence and the expert reads do not, so
the decode table cannot say where a prefill second goes.

Prefill numbers need a container with residual streams. The `tiny` fixture has
`hc == 0`, so `qw4_prefill_batch` refuses it and the prompt runs the per-token
fallback instead — 793 ms for 42 tokens against 11 ms on a
`mkfixture build/x.qw4 hc` model. That fallback is a different code path and not
what the new table measures.

The prefill table earned its keep on the read path. Expert slab hints used to go
out two groups ahead of the loop; `QW4_PREFETCH=union` hints the whole routed set
once per chunk, through one batched `PrefetchVirtualMemory` call holding every
range. On hc-q8, one 512-token prompt, same binary, order A,B,B,A: **63.9 → 50.5 s
wall and `moe` 89.8 → 63.2 ms/token**. Measured against the real byte count (82.5
distinct experts a layer, 96.9 MB/token) that is **1.08 → 1.53 GiB/s**, and this
drive's unbuffered rate on the engine's own span is 1.64 GiB/s: the lookahead was
feeding it two thirds of what it can take, and the phase now runs at 93% of the
device. There is no more read-path headroom to find — the phase is the drive.

Union is the **Windows default** because it also wins the case it was kept back
for: with free RAM held at 2 GB (the union is 6.5 GB per chunk, so it cannot
fit), union took the same 512-token prompt in **135.9 s against the lookahead's
150.4 s** (`moe` 197 vs 225 ms/token). Both modes are ~3.5× slower at that
pressure than at 9.4 GB free — the page cache is gone and every byte is a device
read — but the union does not thrash, which was the fear.

The chunk size is the other half of that trade, and it is not flat: the same
512-token prompt takes **51.7 s at `--prefill-batch 32`, 46.9 at 64, 47.7 at 96,
57.0 at 128**. A bigger chunk reads fewer bytes a token (142 → 63 MB) because hot
experts repeat inside it, but the drive serves that set at 2.12 → 0.86 GiB/s, so
64 is the knee. `--prefill-batch 64` is the default used in every number here.

POSIX keeps the lookahead by default, and not out of caution: `qw4_prefetch_many`
there is a loop of ~250 sequential `madvise(MADV_WILLNEED)` calls per layer per
chunk, where Windows has one `PrefetchVirtualMemory` call for the same range set.
The cost of that loop has never been timed, so union is available on POSIX as
`QW4_PREFETCH=union` but is not the default until someone measures it against the
lookahead on the same hardware.

Ryzen 7 8840HS, 8 threads, head-q4 container, ctx 128, 16 tokens, `--temp 0`,
warm (one warm-up run first), blocked row partitioning + gate/up fusion
(both default): 123.4 ms/token wall = 8.10 tok/s. Bytes are counted from
`qw4 inspect` over all 964 tensors, not estimated:

| phase | ms/token | share | bytes/token | GB/s |
|---|---:|---:|---:|---:|
| mix (hyper-connections) | 34.3 | 27.8% | 1306 MB | 38.1 |
| attn (GDN + SA projections) | 33.9 | 27.5% | 1000 MB | 29.5 |
| moe (experts, shared, router) | 45.0 | 36.5% | 765 MB | 17.0 |
| head | 9.1 | 7.4% | 303 MB | 33.3 |
| ple | 0.6 | 0.4% | ~0 | — |
| **total** | **123.4** | | **3374 MB** | **27.3** |

Two things this says that the prose figures above do not. A token moves 3.37 GB,
not the 1.6 GB that dense-plus-MoE-plus-head accounting gives, because the
hyper-connection matrices are stored f32 and are 1.31 GB of the total. And the
row partitioning matters more than any phase's kernel: with the previous
strided assignment (each thread every nt-th row) the same run took 186.0 ms —
mix 45.0, moe 81.5 ms at 9.4 GB/s — because eight threads interleaved on the
same pages and each core's address stream jumped ~9 KB between rows. Blocked
assignment (one contiguous run per thread) lifts every phase, moe most of all,
and in an evicted-cache pair it halves MoE fault time (545 → 269 ms/token).
Gate+up fusion (one dispatch per expert instead of two) then takes moe from
52.6 to 45.0 ms warm. MoE remains the lowest-bandwidth phase.
`QW4_PART=strided` and `QW4_FUSEGU=0` restore the old forms for A/B.

The mix row is the one the elementwise kernels moved. `vec_sigmoid`, `vec_silu`
and `vec_axpy` are kernel-table entries now (AVX2, SSE2 and NEON, each with the
scalar twin `qw4 selftest` checks), so the 655k sigmoid and 328k silu
applications a token run eight at a time instead of one out-of-line `qw4_expf`
call each. Measured on the same phase clock, slim container, ctx 128, 12
threads, two interleaved pairs against the pre-change binary: mix **36.6 →
31.6 ms/token** (−14%) and wall 133.3 → 127.1 ms (−4.7%). The saving is larger
than the 6.1 ms the same loops cost in a standalone probe, because in place
here they no longer interleave a call per element with the accumulation. Greedy
generation is unchanged: the 12-token France continuation is byte-identical to
the pre-change binary, as is the tiny fixture. The `--hc-q8` follow-up (`2c98850`,
conv silu and delta-rule axpy through the same table) adds another **9.21 → 10.19
tok/s, +10.7% over four pairs with the order alternating**, on top of it: mix
11.2 → 10.2 and attn 34.1 → 28.4 ms/token, the second because the 245k
`qw4_expf` calls the conv silu made live inside `attn`.

### Kernels

`./build/qw4 bench --threads N` — a 5120×2048 matvec, L3-resident, which
measures the compute path rather than the memory path:

| dtype | 1 thread | 8 threads |
|---|---:|---:|
| q4 | 25.6 GFLOP/s | 95.4 GFLOP/s (29.8 GB/s) |
| q8 | 26.0 GFLOP/s | 98.5 GFLOP/s (55.4 GB/s) |
| f32 | — | 30.1 GFLOP/s (60.2 GB/s) |

The pass itself runs at ~33 GFLOP/s: it is waiting on bytes, not instructions.

## What it runs

```sh
./build/qw4 run model.qw4 --prompt "..." --tokens 64 --ctx 4096 -t 8
```

Everything in the checkpoint is implemented: hyper-connections (4 × 2048
residual via `hc_*` mixers), the PLE 3-gram branch on layer 1 (16 heads × 128),
the 256-expert router (softmax top-8 plus a sigmoid shared-expert gate),
block-sparse attention with its indexer on the 10 full-attention layers, the
Gated DeltaNet recurrence, and the final `hc_head` mixer in place of
`output_norm`.

Getting there took six forward-pass bugs, each written up in
[`docs/qwen4exp-arch.md`](docs/qwen4exp-arch.md): rotary read as an integer,
a GDN convolution fed its own zeros, an inverted decay, an unscaled delta query,
a double-injected PLE term, and the value/key head pairing.

## How it works

- **Map and compute.** Weights are `mmap`ed and matvecs read straight from the
  mapping. Copying them into a private arena measured *slower* here
  (2.93–3.04 tok/s against 3.81–3.98), so it is opt-in.
- **Stream the experts.** A token routes 8 of 256 experts per layer — 600 MiB per
  token in the slim container against 760 MiB in the reference one (622,592 KB of
  expert weights per layer, a 32nd of it read) — plus 3.2 GB of dense weights and
  a 545 MB q8 output head.
- **Prefill never samples.** Every prompt token runs the stack, but only the last
  one needs logits, so the other `n-1` skip the output projection: 545 MB of reads
  per prompt token that nothing reads back.
- **Prefill batches the experts.** Attention and the GDN recurrence stay
  token-serial (they carry state and causality), but the MoE is
  position-independent, so a chunk of prompt tokens is routed first and then
  executed expert by expert. Each expert's three slabs are read once for every
  token in the chunk that chose it, and the reads come out in expert order. This
  is the only reason prefill can beat decode: both read the same 600 MiB of slabs
  per token, and decode has no second token to share them with.
- **Plan to the machine.** `qw4 plan` sizes threads, context, n-gram residency
  and the GPU decision from the probe, prints the number behind each choice, and
  never fails: `qw4 plan model.qw4`.

## Portability

Baseline flags only (`-O3 -std=c11`, no `-march`); the ISA is chosen once at
startup by timing the candidates. `qw4 selftest` runs every tier the machine can
run against the scalar reference.

| machine | tier |
|---|---|
| x86-64 + AVX-512 | `avx512` (measured, not CPUID) |
| x86-64 + AVX2/FMA | `avx2+fma` |
| AVX2 without FMA | `avx2` (`_nofma` kernels) |
| SSE2 only (pre-2013, most VMs) | `sse2` |
| anything else | scalar C — correct, just slow |
| AArch64 | NEON; assembles clean, **never executed** |

Exercise hardware you do not have:

```sh
./build/qw4 plan model.qw4 --assume ram=4096,cores=2,isa=scalar,disk=80
./build/qw4 plan model.qw4 --assume gpu=12000      # or gpu=none
```

GPU offload is offered only when the device has ≥8 GB of its own memory
(`src/gpu_accel.c` over OpenCL); below that it is treated as an integrated part
and stays on the CPU. Forcing it on this machine's 780M gave **0.18 tok/s
against 1.11** — that measurement is the reason for the threshold.
`QW4_GPU=1` and `QW4_GPU=0` override either way.

## HTTP API

`qw4 serve` is an OpenAI-compatible endpoint over raw sockets — no HTTP or JSON
library, no TLS.

| method | path |
|---|---|
| `GET` | `/health`, `/v1/models`, `/v1/models/{id}`, `/v1/admin/stats` |
| `POST` | `/v1/chat/completions`, `/v1/completions`, `/v1/tokenize`, `/v1/detokenize` |
| `POST` | `/v1/models/load`, `/v1/models/{id}/unload` |

Streaming is SSE with deltas cut on UTF-8 boundaries. One completion at a time,
deliberately: a second request queues rather than thrashing the page cache.

```sh
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'
```

## Limitations

1. **One model family.** The forward pass is Qwen4's stack; a checkpoint with a
   different function would be computed wrongly rather than rejected.
2. **Repacking, not passthrough.** Conversion dequantises and re-quantises into
   q4/q8, so output is not bit-identical to the source. `--ple-q4` and
   `--down-q4` trade further accuracy for 12 GB of file size, and that trade has
   only been checked on single prompts.
3. **No vision, no MTP drafting.** Text in, text out.
4. **ARM path unproven.** Assembles and is ABI-reviewed; has never run.
5. **Long context is RAM-bound.** 45 KB per token (5.6 MB at ctx 128), so 1M
   tokens needs ~45 GB on top of the weights.
6. **The GPU offload is unproven on real cards.** The 8 GB rule is a device
   class, not a measurement on discrete hardware.
7. **The server is plaintext and serial.** Put a reverse proxy in front.
8. **Prefill batches the MoE, not the attention.** The routed experts are grouped
   per chunk, but every attention and GDN projection is still one matvec per
   prompt token, and those are the RAM-resident 714 MB read once per token. That
   is the largest remaining optimisation: batching them is worth roughly another
   2× on a 64-token prompt, and it needs gdn_forward/sa_forward split into
   projection, recurrence and output projection.

## What we are missing

`docs/perf-gaps.md` records what llama.cpp and ik_llama.cpp do that this engine
does not, with sources: AVX-512 VNNI int8 dots and repacked rows (2–3x on
prompt processing), a 256x256 tiled matmul for prefill (3–7x reported), and
ik_llama.cpp's MoE-specific kernels (+74% decode, 3x prefill on a machine where
the model mostly fits). The local thread scaling says warm decode here is
kernel-bound, not bandwidth-bound, so the VNNI work should lift it too.

`docs/experiments.md` is the reverse index: what has already been tried, what it
measured, and why it was rejected. Read it before proposing a lever — most of the
obvious ones are in that table with the number that killed them.

## Repository

```
src/          engine: loader, kernels (.S), model, planner, server, CLI
  kernels_x86_64.S      AVX2/FMA + AVX-512, both ABIs
  kernels_x86_fallback.S SSE2 and AVX2-without-FMA rungs
  kernels_aarch64.S     NEON
  kernels_scalar.c      the oracle selftest compares against
tools/        gguf2qw4 (converter), mkfixture (toy models), ppcheck (NLL gate),
              benchrun (plateau runner), expertwalk (MoE residency/thread probe),
              directread (uncached drive rate),
              benchlock.sh (one bencher at a time)
docs/         experiments.md — every change tried, with its number and verdict
              perf-gaps.md — what the fastest CPU engines do that we do not
              perf-roofline.md — measured ceilings, and the hypotheses they killed
              qwen4exp-arch.md — the checkpoint, confirmed tensor by tensor
AGENTS.md     engineering rules, measurement discipline, known gaps
```

Container: 48-byte header, `key = value` metadata, 128-byte tensor headers,
64-byte aligned data; q8 blocks are `{f32; int8[32]}`, q4 blocks
`{f32; u8[16]}`.

## License

Apache-2.0, matching the model.
