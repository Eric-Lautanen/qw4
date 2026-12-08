# qw4

**A CPU inference engine for Qwen4-35B-A3B, written from scratch in C11 and
hand-written assembly.** No BLAS, no ggml, no third-party code — libc and `cc`.
It runs the real checkpoint on a 15.6 GB laptop by streaming the experts it
needs, and degrades by measured ISA tier from AVX-512 down to scalar C.

| | |
|---|---|
| Model | Qwen4-35B-A3B: 40 layers (30 Gated DeltaNet + 10 block-sparse attention), 256 experts top-8 |
| Container | **35.78 GB (33.3 GiB)** `.qw4` (`safetensors2qw4` defaults from the official BF16 checkpoint); 964 tensors |
| Decode | **8.2 tok/s** at 1.8K context (steady state, 12 threads); 1.0–2.0 on real tasks at ctx 512 with the mapping evicted |
| Prefill | 512 tokens in **46.9 s** (10.9 tok/s) on the same container |
| Source | 23,596 lines, 13.0% of them assembly (every file under src/ and tools/, recursive, + build.sh + Makefile, `[IO.File]::ReadAllLines`); every weight×activation operation is assembly |
| Verified | every ISA tier checked against a scalar oracle; output byte-identical at 1–8 threads |

Every number below is from **Ryzen 7 8840HS** (Zen 4, 8C/16T, 16 MB L3),
15.6 GB RAM, Windows 11 / mingw, `-O3`, AVX-512 tier selected at runtime, on a
quiet machine. Benchers take `machine:bench` (see `AGENTS.md` R6); `docs/experiments.md`
records what was tried and rejected, with the number that killed it.

Sizes and rates are **GiB** (2^30), the units `qw4 inspect` prints, except the
drive figure, which is quoted in GB/s as it was measured. Context 128 appears
nowhere in this file: it is a cache-resident regression check and lives in
`docs/experiments.md`.

Container format is fixed from commit `8fe1122`: the merge table is now a
self-delimiting pair record, so a `.qw4` built before it will not tokenize
correctly. Rebuild containers; do not A/B against an old one.

## Build and run

```sh
./build.sh                                            # ~20 s, no dependencies
./build/qw4 selftest                                  # correctness gate
./build/qw4-tok build/Qwen4-35B-A3B build/tok/vocab.bin build/tok/merges.bin --check
./build/qw4-safetensors2qw4 build/Qwen4-35B-A3B model.qw4 \
    --vocab-blob build/tok/vocab.bin --merges-blob build/tok/merges.bin --plan-print
./build/qw4 plan model.qw4                            # sizes threads/context to this machine
./build/qw4 run model.qw4 --prompt "The capital of France is" --tokens 16 -t 12
./build/qw4 serve model.qw4 --port 8080                # OpenAI-compatible API
```

`qw4 plan` never fails: on an unknown machine it picks 1 thread, ctx 2048,
scalar kernels and prints the reason for each choice. It can be pointed at
hardware you do not have:

```sh
./build/qw4 plan model.qw4 --assume ram=4096,cores=2,isa=scalar,disk=80
```

## Containers

Pre-2026-12-06 numbers (5.3457 / 5.2789 and the hc-q4 +0.42 nats comparison) were
measured with the PLE gated term missing and are void; the corrected baseline is
2.2273, see docs/experiments.md.

Every variant is a conversion of the same checkpoint. The container that exists
today, built by `qw4-safetensors2qw4` from the official BF16 checkpoint with the
slim-hcq8 recipe dtypes:

| variant | flags | file | decode |
|---|---|---:|---|
| q4-bf16src (current) | safetensors2qw4 defaults | 35.78 GB | ~4.7–5.0 tok/s steady at a 685-token prompt, ctx 4096 (docs/experiments.md) |

- **The win is bytes.** `--ple-q4 --down-q4` takes expert traffic from 760 to
  600 MiB a token for 26% less file and 26% more throughput where bytes bind.
- **`--hc-q8` is the largest single item**: the hyper-connection matrices are
  1.31 GiB of f32 read every token, 39% of the ~3.4 GiB a token moves. q8 makes it
  0.37 GB a token, and warm decode goes 7.17 → 8.72 tok/s (+22%, three
  consecutive runs each, `mix` 37.2 → 14.6 ms/token, attention unchanged). The
  accuracy check is below: on the current container the corrected prose baseline
  is **NLL 2.2273** (the pre-fix 5.3457 → 5.2789 comparison is void, see above).
- **`--hc-q4`** is faster again (warm decode 8.15 → 9.4 tok/s) and costs quality.
  The historical +0.42 nats figure is void (measured with the PLE gated term
  missing) and must not be cited as precedent for quality bands — the +0.03/+0.06
  gates elsewhere in the docs are the Human's call, not derived numbers. Do not
  default it without a fresh paired measurement.
- **A name is not a dtype.** `qwen4-q4-slim.qw4` carries a q8 output projection
  and q8 GDN because the source GGUF keeps those at Q6_K. Read `qw4 inspect`
  (`dt=0` f32, `dt=1` q8, `dt=2` q4), never the filename.
- **f16 is a trap.** The format carries it, but `qw4_row_dot` has no assembly
  kernel for it, so halving the bytes makes those tensors slower.
- **What is left in 4-bit**: the 1313 MB of q8, of which 546 MB is the output
  head and 378 MB is GDN. `--head-q4 --gdn-q4` would halve that (462 MB/token,
  −12%) but the current container has neither, and `--gdn-q4` was a no-op until
  a name-matching fix — it needs a conversion and an NLL check before anyone
  quotes it. Below this the only lever is bytes per expert: a 3-bit slab type,
  which is a new kernel in four ISA tiers, not a flag.

## Performance

### Decode

Long prompts are what this engine is for. Measured on the recommended hc-q8
container, ctx 4224, `--prefill-batch 64`, 12 threads, two runs per depth:

| prompt | time to first token | decode at that depth |
|---:|---:|---:|
| 582 tokens | 56–65 s | 8.4 tok/s |
| 2022 tokens | 4.3 min | **5.6 tok/s** |
| 4086 tokens | 8.8–11.5 min | 2.9–3.5 tok/s (unsettled) |

Steady-state decode is measured by differencing two generation lengths at the
same depth (e.g. `(T48−T16)/32` at ~1.8K context = 122 ms/token = **8.2 tok/s**),
so prefill and page-cache recovery cancel; first-16-tokens-after-prefill readings
measure the cache recovering, not decode. At 5757 tokens the first decode token pays a cold-cache head cost
(637 ms unpinned in the pin-pair window; the 603–1240 ms/token figures
quoted here earlier were that single first-token sample, not steady
state). Per-token head dumps (`QW4_PHASE_TOK`) show steady-state head at
~12.5 ms from token 2 onward in both arms, and `QW4_PIN=1` (RAM copy of
the 545.6 MiB head) measured no benefit even on token 1 (1885 ms pinned
in a slower box window) — docs/experiments.md head-pin row.

Prefill costs 96–130 ms per prompt token and rises with depth as attention grows;
the 4086 row's two runs differed by 30% (`moe` 1.13 against 1.56 GiB/s), so its
decode is a range rather than a number. **Decode at depth is the open question in
this table**: 5.6 tok/s at 2022 tokens here, against 8.2 tok/s reported on a warm
slim container at the same depth — the gap tracks page-cache state (`moe`
1.29–1.59 GiB/s across these runs), not depth, and a warm-up-then-A/B pass is the
test that would settle it. The 3.6–5.2 tok/s this file used to quote at
1.8K/3.6K were the *first 16 tokens after a long prefill*, which measure the
cache recovering. With the mapping evicted (93 MB free) real tasks run 1.0–2.0
tok/s at ctx 512.

Threads saturate after four — each thread streams its own contiguous row block,
and four reach the DRAM rate. The planner picks physical×1.5 capped at logical
(12 here).
**Blocked row partitioning** (one contiguous run per thread, `QW4_PART=strided`
for the old form) is worth more than any kernel here: the previous strided
assignment ran 186.0 ms/token against 123.4, `moe` 81.5 → 45.0 ms. **Gate/up
fusion** (`QW4_FUSEGU=0` to disable) takes `moe` 52.6 → 45.0 ms.

**Warm means settled.** Nine consecutive runs after a cache eviction measure
0.36, 0.69, 2.53, 2.25, 3.21, 4.63, 8.13, 7.68, 7.69 tok/s — the hot set takes
about six runs to stay resident. A "second of two runs" protocol therefore
reports 2.3 to 8.2 tok/s for the same binary. Protocol used here: discard until
two consecutive runs agree within 5% near the best, then take the median of the
next three. `qw4-benchrun` does this mechanically, holds the lock, and records
free RAM per repetition:

```sh
./build/qw4-benchrun model.qw4 --prompt "The capital of France is" \
    --tokens 16 --temp 0 --ctx 512 -t 12 --reps 9
```

Thrashed, with 93 MB of 15.6 GB free, `--ctx 512` and real tasks decode at
1.0–2.0 tok/s. The difference from 8.7 is 3.4 GB a token against 15.6 GB of RAM,
not the engine.

### Prefill

A prefill token costs the same expert slabs as a decode token, but a chunk of
tokens shares them: route the chunk first, then run the MoE expert by expert.
512-token prompt (this file), hc-q8, `--prefill-batch 64`, 12 threads:

```
prefill: 512 tokens in 46.9 s (10.9 tok/s)
moe: 55.8 ms/token, 82.5 distinct experts/layer, 96.9 MiB/token, 1.69 GiB/s
```

The drive reads that span at **1.65 GB/s (1.54 GiB/s)** unbuffered with one
request per thread, and 1.48–1.52 GB/s chunked — so `moe` at 1.69 GiB/s is
already *above* the device ceiling, and the excess is page cache, not extra
drive. There is no read-path headroom left; the lever is bytes.

**Reads are hinted ahead of the compute.** `QW4_PREFETCH` unset hints the whole
routed union once per chunk through one batched `PrefetchVirtualMemory` call
(Windows default), `1` restores the older two-groups-ahead lookahead, `0`
disables. Union took the same prompt 63.9 → 50.5 s and `moe` 89.8 → 63.2
ms/token (order A,B,B,A); it still wins with free RAM held at 2 GB (135.9 s
against 150.4 s), so it does not thrash when the union is larger than memory.
On POSIX the union path is ~250 sequential `madvise` calls per layer per chunk
and has never been timed, so POSIX keeps the lookahead until someone measures it.

**Chunk size is a real trade**, not a free knob: a bigger chunk reads fewer bytes
a token because hot experts repeat, at worse device efficiency.

| `--prefill-batch` | 32 | 64 | 96 | 128 |
|---|---:|---:|---:|---:|
| prefill 512 tokens | 51.7 s | **46.9 s** | 47.7 s | 57.0 s |
| MiB/token | 142.3 | 96.9 | 79.3 | 63.4 |
| `moe` GiB/s | 2.12 | 1.69 | 1.36 | 0.86 |

64 is the knee and the default. (2.12 above the device rate at chunk 32 is the
page cache serving a union small enough to survive between chunks.)

At depth, prefill is expert-stream-bound and its wall time is state-sensitive:
a 5757-token prefill's best recorded run is 691.7 s (~8.3 tok/s), and 3-rep
interleaved medians overlap across configurations (822.6 s vs 795.4 s), so no
single prefill-wall percentage at depth is quotable — the paired
attention-recur ratios (−29.9% @2474 tokens, −28.6% @5757) are the defensible
numbers (docs/experiments.md). `moe` reads 113.7 MiB/token there (chunk-64,
union-amortised) at 1.0–1.4 GiB/s. Per-token bytes differ by regime and must
not be added: decode moves ~629 MB/token of routed experts plus ~2.27 GB of
static weights; prefill amortises the experts across the chunk.

**Time to first token** on the f32 slim container, ctx 4096, `--prompt-file`,
12 threads: 1805 tokens in 197 s, 3610 in 418 s, 4096 in 477 s — 109–116 ms per
token, linear. The hc-q8 container is ~25% cheaper on the same shape. Prefill,
not context, is what a long prompt costs.

### KV cache storage (opt-in)

Long-context attention cost follows KV bytes, and both compressed forms are
quality-gated by paired ppcheck (docs/experiments.md):

- `QW4_KVF16=1` (fp16 KV): same-window @5757 tokens, prefill recur −39.5%
  (29.02 → 17.55 ms/token) and wall −18% (897 → 732 s); paired ΔNLL at
  960 tokens is prose −0.0030, code −0.0071, arith −0.0005, and +0.0012 at
  2381 tokens — inside the ±0.03 ship band at both depths. Default off;
  `qw4 plan` auto-enable is not wired.
- `QW4_KV8=1` (QT_Q8H KV blocks, 8.5 bpw): @960 paired ΔNLL prose −0.0209,
  code −0.0090, arith +0.0025 — all inside the band. The @2381-token deep
  check is the remaining gate before stage 2 (asm V-gather).

Snapshot files stay in f32 regardless of KV storage mode, so saved states are
portable across both flags.

### Where a token goes

`QW4_PHASE=1` clocks every phase of the token path and of the chunked prefill
and prints both tables when the state is freed; the branch is off otherwise.
On the head-q4 container a token moved ~3.4 GiB: `mix` (hyper-connections)
1.31 GB of it, `attn` 1.0 GB, `moe` 0.75 GB, `head` 0.3 GB. The 1.6 GB that
dense-plus-MoE-plus-head accounting gives misses the hyper-connections, which
are f32 and were the largest single item — which is why `--hc-q8` exists.

### Accuracy

`./build/qw4-ppcheck model.qw4 README.md 240 12` — mean NLL over 224 scored
tokens, 12 threads. Measured 2026-12-06 on `build/qwen4-q4-bf16src.qw4`, paired
in one window (control reproduced exactly on re-run):

Container: q4 expert weights, q8 output head and GDN matrices, f32 norms
(311 / 244 / 407 tensors by dtype, `qw4 inspect`). `bf16src` names the
checkpoint it was converted from, not the stored precision.

Pre-2026-12-06 numbers (5.3457 / 5.2789 and the hc-q4 +0.42 nats comparison) were
measured with the PLE gated term missing and are void; the corrected baseline is
2.2273, see docs/experiments.md. The earlier q8-vs-f32 neutrality claim was
measured under the same missing term: it is retired, not merely unmeasured (the
difference it showed is not attributable to dtype), and has not been
re-established — restoring it needs a q8 conversion, costed in
docs/experiments.md (Open). The scores below are absolute per-prompt scores on
this one container; they compare prompts, not precisions.

| prompt | mean NLL | ppl |
|---|---:|---:|
| README.md (prose) | **2.2273** | 9.275 |
| source-code head | 1.1964 | 3.308 |
| arithmetic (generated) | 0.9744 | 2.649 |

These are not accuracy evaluations: no task suite has been run on any variant.

### Kernels

`./build/qw4 bench --threads N` — a 5120×2048 matvec, L3-resident, so it measures
the compute path, not the streaming that dominates inference (`--large` streams a
working set past L3, which is the regime real decode runs in):

| dtype | 1 thread | 8 threads |
|---|---:|---:|
| q4 | 25.6 GFLOP/s | 95.4 GFLOP/s (29.8 GB/s) |
| q8 | 26.0 GFLOP/s | 98.5 GFLOP/s (55.4 GB/s) |
| f32 | — | 30.1 GFLOP/s (60.2 GB/s) |

**Numerics note.** The quantised dot kernels sum each 32-element block by
tree-summing its four 8-wide products and applying the block scale once,
instead of scaling each product and accumulating serially. Results therefore
differ from the scalar oracle at ulp level (worst observed selftest error
9.2e-05, AVX-512 q-dots at n=1024). The selftest contract is tolerance-based,
not bit-exact: 1e-4 relative to |want| with a 1e-4 absolute floor
(`cmp_rel`/`cmp_arr` in `src/selftest.c`).

## What it runs, and how

Everything in the checkpoint is implemented: hyper-connections (4 × 2048 residual
`hc_*` mixers), the PLE 3-gram branch on layer 1, the 256-expert router (softmax
top-8 plus a sigmoid shared gate), block-sparse attention with its indexer on the
10 full-attention layers, the Gated DeltaNet recurrence, and the final `hc_head`
mixer in place of `output_norm`. The six forward-pass bugs that stood between the
converter and correct output are written up in
[`docs/qwen4exp-arch.md`](docs/qwen4exp-arch.md).

- **Map and compute.** Weights are `mmap`ed and matvecs read from the mapping.
  Copying them into a private arena measured slower (2.93 vs 3.81 tok/s), so it
  is opt-in; prefill reads what it needs through a batched prefetch.
- **Stream the experts.** A token routes 8 of 256 experts a layer — 600 MiB a
  token here, plus ~3.2 GB of dense weights.
- **Prefill never samples.** Only the last prompt token needs logits, so the
  other n−1 skip the output projection.
- **Prefill batches the MoE and the projections.** A chunk's GDN/SA projections
  go through `qw4_matvec_multi` (weight rows outer, tokens inner), so a weight
  row is read once per chunk, and the MoE is routed per chunk then executed
  expert by expert. Only the GDN recurrence and attention over positions stay
  token-serial — they carry state.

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
| AArch64 | NEON; assembles and is ABI-reviewed, **never executed** |

The bottom rung is the promise: the build never fails and the binary never
refuses to run. GPU offload is offered only to devices with ≥8 GB of their own
memory; forcing it on this machine's integrated 780M gave 0.18 tok/s against
1.11, which is why the threshold exists (`QW4_GPU=1`/`0` overrides).

## HTTP API

`qw4 serve` is an OpenAI-compatible endpoint over raw sockets — no HTTP library,
no JSON library, no TLS.

| method | path |
|---|---|
| `GET` | `/health` (also `/v1/health`), `/v1/models`, `/v1/models/{id}`, `/v1/admin/stats` |
| `POST` | `/v1/chat/completions`, `/v1/completions`, `/v1/tokenize`, `/v1/detokenize` |
| `POST` | `/v1/models/load`, `/v1/models/{id}/unload` |
| `POST` | `/v1/embeddings` — present so a client gets a clear refusal: this engine has no embedding head |

Streaming is SSE with deltas cut on UTF-8 boundaries. One completion at a time,
deliberately: a second request queues rather than thrashing the page cache.

**Prefix reuse.** Each slot keeps a prompt-end snapshot; a follow-up request
whose prompt exactly extends the previous one restores KV/recurrent state
instead of re-prefilling (a changed prefix falls back to full prefill and
matches fresh output). Measured two-turn seeded control: turn 2 in **12.1 s**
against 100.5 s for a fresh server, outputs identical — the largest
user-visible win in the engine at long prompts.

```sh
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'
```

## Limitations

1. **One model family.** The forward pass is Qwen4's stack; a different
   checkpoint is computed wrongly rather than rejected.
2. **Repacking, not passthrough.** Conversion dequantises and re-quantises, so
   output is not bit-identical to the source; the q4 flags trade accuracy for
   size and have only been checked by NLL on one text.
3. **Prefill runs at the drive.** Projections and MoE are batched, so the phase
   is at the device and the remaining lever is fewer bytes per expert — a new
   slab type, not a scheduling change.
4. **Long context is RAM-bound** at ~45 KB a token in f32 KV (22.5 MB at ctx 512,
   180 MB at 4096; `QW4_KVF16`/`QW4_KV8` halve or quarter that, see Performance);
   prefill at 4K costs eight minutes before the first token.
5. **ARM path unproven**: assembles, ABI-reviewed, never executed.
6. **The server is plaintext and serial.** Put a reverse proxy in front.

## Repository

```
src/          engine: loader, kernels (.S), model, planner, server, CLI
  kernels_x86_64.S       AVX2/FMA + AVX-512, both ABIs
  kernels_x86_fallback.S SSE2 and AVX2-without-FMA rungs
  kernels_aarch64.S      NEON
  kernels_scalar.c       the oracle selftest compares against
tools/        safetensors2qw4 (the converter), qw4tok (tokenizer blobs), gguf2qw4
              (the GGUF path, reference only), mkfixture, ppcheck (NLL gate),
              benchrun (plateau runner), expertwalk (MoE residency probe),
              directread (uncached drive rate), benchlock.sh (one bencher at a time)
              qw4tok <hfdir> build/buffy-tok/vocab.bin build/buffy-tok/merges.bin
              regenerates the tokenizer blobs from the HF mirror
docs/         experiments.md — everything tried, with its number and verdict
              perf-gaps.md — what the fastest CPU engines do that we do not
              perf-roofline.md — measured ceilings and the hypotheses they killed
              qwen4exp-arch.md — the checkpoint, tensor by tensor
              q3-expert-slabs.md — the 3-bit slab design (not implemented)
AGENTS.md     engineering rules, measurement discipline, known gaps
```

Container: 48-byte header, `key = value` metadata, 128-byte tensor headers,
64-byte aligned data; q8 blocks are `{f32; int8[32]}`, q4 blocks `{f32; u8[16]}`.

## License

Apache-2.0, matching the model.
