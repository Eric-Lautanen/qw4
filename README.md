# qw4

A portable CPU inference engine for **Qwen4-35B-A3B**, written from scratch in C11
and hand-written assembly against libc only. No crates, no third-party code, no
build system beyond `cc`.

Every dot product and elementwise kernel is hand-written assembly — AVX2 + FMA
and AVX-512 on x86-64, SSE2 and AVX2-without-FMA as the fallback rungs, NEON on
AArch64 — with a scalar C twin that the test suite compares against. The program around those kernels is C:
container parsing, tokenizer, scheduler, CLI.

The design target is a machine where the model does not fit in RAM. Qwen4-35B-A3B
is 49 GB in this container; the machine this README measures on has 15.6 GB. The
engine maps the weights and computes straight from the mapping — the measured
fastest path on this box — and never assumes it owns the CPU.

---

## Status

**This engine runs the real checkpoint.** `tools/gguf2qw4.c` converts
`Qwen4-35B-A3B-Q4_K_M.gguf` (36.0 GB, 882 tensors, none refused) into a 49.36 GB
`.qw4` file, and `run` generates from it — on a Ryzen 7 8840HS with 15.6 GB of
RAM, where the weights are three times the size of memory:

```sh
./build/qw4 run build/qwen4-q4-ple.qw4 \
  --prompt "The following is a short story about a lighthouse keeper named Anna. Anna had lived alone for" \
  --tokens 32 --temp 0 --ctx 192 -t 8 --expert-cache 0
# a long time, with only a bird to accompany her. She didn't hard to get out of the house because of her fear of
```

Every piece of the architecture is implemented and exercised by that run:
hyper-connections (4 × 2048 residual, `hc_*` mixers instead of `attn_norm` /
`ffn_norm`), the PLE 3-gram table on block 1, the 256-expert router (softmax,
top-8, plus the sigmoid shared-expert gate), block-sparse attention with its
indexer on the 10 full-attention blocks, and the final `hc_head` mixer in place
of `output_norm`.

Getting from "loads" to "writes English" took six forward-pass bugs, all found
by comparing this code with `llama.cpp`'s `qwen4exp.cpp` and
`delta-net-base.cpp`: float metadata read through the integer branch (so the
model had no rotary at all), a GDN convolution that fed its filter zeros, an
inverted decay, an unscaled delta-rule query, a double-injected PLE term, and
the value-head/key-head pairing in the linear attention. Each is written up in
[`docs/qwen4exp-arch.md`](docs/qwen4exp-arch.md).

Honest limits: the text is fluent but not strong — it repeats itself on some
prompts, and nothing here has been compared logit-for-logit with llama.cpp. With
49 GB of weights on a 15.6 GB machine the pages come from disk, so expect about
2 tok/s prefill and 4 tok/s decode with 8 threads at ctx 128 once the page cache
holds the hot set; the first run after a boot is 0.8 and 1.7 while it fills. See
[Limitations](#limitations).

### What works today

- container format + memory-mapped loader (`QW4C`), F32 / Q8 / Q4 / F16 tensors
- a GGUF converter that dequantises K-quants once and repacks them as Q4/Q8,
  splits the fused tensors, and carries the architecture metadata across
- full forward pass: Gated DeltaNet recurrence, block-sparse attention with an
  indexer, MoE routing (top-k + shared expert), hyper-connection residual,
  PLE n-gram embedding
- byte-level BPE tokenizer driven by blobs inside the model file
- sampler: top-k, top-p, min-p, temperature, presence penalty
- hardware probe + auto-planner: threads, context, quantisation preference,
  n-gram residency, expert-cache sizing, GPU offload
- `selftest` proves every assembly kernel against a scalar C reference
- an expert cache for machines where the weights do not fit in RAM, parallel
  positioned reads, and disk-aware n-gram rows

---

## Build

No build system required — a C compiler and an assembler are enough:

```sh
./build.sh
```

`CC=clang ./build.sh` also works. A `Makefile` is provided for convenience and
compiles the same source list.

Produces `build/qw4`, `build/qw4-mkfixture` and, when `tools/gguf2qw4.c` is
present, `build/qw4-gguf2qw4`.

The build is portable by construction:

- no `-march=native`, no `-mavx2`; the C compiles for baseline x86-64 and
  baseline AArch64
- ISA selection happens at runtime in `src/dispatch.c`, never at build time
- an unknown architecture builds with scalar kernels and still succeeds — a slow
  machine is a supported machine, not an error
- `ARCH=` can be overridden for cross-compilation

## Quick start

```sh
./build/qw4 info                      # probe the machine
./build/qw4-mkfixture build/toy.qw4 tiny q4
./build/qw4 inspect build/toy.qw4     # config + tensor table
./build/qw4 plan    build/toy.qw4     # what the auto-tuner decided and why
./build/qw4 selftest                  # every asm kernel vs scalar C
./build/qw4 run     build/toy.qw4 --prompt "hello" --tokens 32
./build/qw4 tokenize build/toy.qw4 "hello there"
./build/qw4 serve   build/toy.qw4 --port 8080
./build/qw4 bench
```

Reading a released checkpoint starts with the GGUF auditor, which parses the
header and tensor table without loading the 36 GB of weights:

```sh
./build/qw4-gguf2qw4 --list  Qwen4-35B-A3B-Q4_K_M.gguf   # inventory + destination
./build/qw4-gguf2qw4 --check Qwen4-35B-A3B-Q4_K_M.gguf   # exit 1 unless every tensor maps
```

On `Qwen4-35B-A3B-Q4_K_M.gguf` it reports 882 tensors: 802 map 1:1, 80 need
splitting or concatenation (fused `attn_qkv_gate`, `ssm_beta_alpha`,
`attn_k`+`attn_v`), and **none are refused** — every tensor has a destination,
because every path those tensors feed now exists. Passing an output path
(`qw4-gguf2qw4 in.gguf out.qw4 --ple`) writes the 47.1 GB container this README's
status section runs.

`run` options: `--tokens --ctx --threads` (or `-t`) `--temp --top-k --top-p
--seed --expert-cache <mb> --expert-slots <n>`.

---

## Portability

The same source builds for Windows/mingw, Linux and macOS on x86-64, and for
AArch64. Nothing is compiled for a specific ISA — `build.sh` uses baseline flags
(`-O3 -std=c11`, no `-march`) — and ISA selection happens once at startup in
`src/dispatch.c`, which times the candidate tiers and keeps the winner.

| the machine | what it runs |
|---|---|
| x86-64 with AVX-512 | `avx512` tier, chosen by measurement rather than CPUID |
| x86-64 with AVX2 + FMA | `avx2+fma` |
| AVX2 without FMA | `avx2` tier, the `_nofma` kernels |
| SSE2 only (pre-2013, most VMs) | `sse2` tier |
| anything else, unknown arch | scalar C — correct, just slow |
| AArch64 | NEON; assembles clean, has never executed |

`qw4 selftest` runs every tier the machine can run against the scalar oracle, so
the fallback rungs are tested on a fast box instead of trusted.

`qw4 plan` turns that probe into a configuration and never fails. It reads
physical cores (SMT siblings do not help a bandwidth-bound matvec), available RAM
with a quarter held back for the OS, the cache sizes, the model file's own
measured throughput, and — for a GPU — how much memory the device has to itself.
From those it decides threads, context, quantisation preference, whether the
n-gram table fits, the expert-arena size, and whether to offer the GPU offload.
Every decision prints the number behind it.

Two ways to exercise a machine you do not own:

```sh
./build/qw4 plan model.qw4 --assume ram=4096,cores=2,isa=scalar,disk=80
./build/qw4 plan model.qw4 --assume gpu=12000      # or gpu=none
```

`--assume` changes what the plan sees; `run` still uses the real hardware unless
`QW4_GPU=1` forces the offload on. On macOS available RAM is not readable without
swap accounting, so the probe reports three quarters of physical memory — a
conservative approximation, and the only one in the planner.

## HTTP API

`qw4 serve` is an OpenAI-compatible endpoint, written from scratch in C11 over
raw sockets — no HTTP library, no JSON library, no TLS. It exists so any existing
OpenAI client or agent harness can drive this engine without a shim.

```sh
./build/qw4 serve build/toy.qw4 --port 8080          # load at start
./build/qw4 serve --port 8080                        # start empty, load over the API
./build/qw4 serve build/toy.qw4 --api-key sk-xxx     # require Bearer auth
```

```sh
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages":[{"role":"user","content":"hello"}], "max_tokens":64, "stream":true }'
```

| Endpoint | What it does |
|---|---|
| `GET /health` | liveness, model state, uptime |
| `GET /health` · `/v1/health` | liveness, no model required |
| `GET /v1/models` | loaded model, or an empty list |
| `GET /v1/models/{id}` | one model object |
| `POST /v1/models/load` | load a `.qw4` by path; `{"async":true}` returns 202 immediately |
| `POST /v1/models/{id}/unload` | free the model and return its memory |
| `POST /v1/chat/completions` | ChatML, streaming and non-streaming |
| `POST /v1/completions` | legacy text completion |
| `POST /v1/tokenize` · `/v1/detokenize` | inspect prompt assembly |
| `GET /v1/admin/stats` | tokens, tok/s, KV bytes, expert-cache hit rate |
| `POST /v1/embeddings` | answered with 501 — no embedding head is implemented |
| `GET /metrics` | Prometheus text format |

Supported request fields: `model messages max_tokens stream stop temperature
top_p top_k min_p presence_penalty seed stream_options.include_usage`. Content
parts of type `text` are concatenated; any other part type is a 400, because
this engine has no vision encoder and silently dropping an image would be worse
than refusing it.

Three decisions worth knowing, because each one is a correctness call rather
than a style call:

- **Generation is serialised.** There is one `qw4_state` and therefore one KV
  cache. Two concurrent completions sharing it would interleave into a single
  history and produce fluent nonsense. Requests queue on a lock; the accept loop
  and streaming stay responsive. Real concurrency means N states with N caches,
  which at 35B is a memory decision, not a threading one.
- **Stop sequences are held back.** The last `max(len(stop)) - 1` bytes are not
  emitted until they can no longer become a stop string, so a client never sees
  the first half of one.
- **A load is not a hang.** An empty slot answers 503 with the reason instead of
  blocking. A 36 GB load takes minutes, so `/v1/models` reports `loading` and
  `ready` and the client can poll.

Deltas are cut on UTF-8 boundaries: a token can split a multi-byte character, and
a client that assumes every SSE frame is valid UTF-8 would render a replacement
glyph for the rest of the stream.

The harness serves the toy fixture today. It cannot serve the released
checkpoint yet, for the same reason `run` cannot — see [Status](#status).

---

## The model

Confirmed from the GGUF metadata of `Qwen4-35B-A3B-Q4_K_M` (882 tensors); the
full table is in [`docs/qwen4exp-arch.md`](docs/qwen4exp-arch.md).

```
40 blocks: 30 Gated DeltaNet + 10 full-attention (interval 4)
hidden 2048 | vocab 248320 | native context 1,048,576
attention 16 Q heads / 2 KV heads x 256, rope 64 dims, sections [11,11,10,0]
indexer 4 x 128, top-k 2048
MoE 256 experts, top-8 + 1 shared, ff 512, sigmoid gate
hyper-connections 4 branches, low-rank 256  -> residual width 8192
PLE on block 1: 3-gram, 16 heads x 128 dims (ple_layer 1, ple_ngram 3)
ngram branch off in this checkpoint (ngram_layer -1), no gated-residual branches (gr_branches 0)
```

### Where the bytes are

| group | GB | share |
|---|---|---|
| PLE table (Q8) | 21.5 | 47% |
| experts (Q4 gate/up, Q8 down) | 21.2 | 46% |
| dense weights, head, embeddings | 3.2 | 7% |

Every token reads the 3.2 GB dense group — including the 545 MB Q8 output head,
the single largest matvec in the pass. On top of that: **~777 MB of expert slices**
(8 experts × 40 layers × 2.43 MB). Roughly 2 GB moves per token, so throughput is
decided by the memory path, not by FLOPs — the CPU is asleep at 33 GFLOP/s while
the same box benches 106.

---

## When the weights do not fit

The usual answer is `mmap` and let the page cache sort it out. On this box that
also measured *fastest*, so it is the default: 3.81–3.98 tok/s, against 2.93–3.04
with a 2 GB `pread` arena in front of it, and 1.63–1.76 when the whole non-expert
set is copied into RAM — interleaved A/B runs, same prompt and thread count. The
machinery below therefore exists but is opt-in, and each piece is named with the
number that demoted it.

1. **Expert cache (opt-in).** A bounded arena holds `N` expert slabs per layer. A miss is
   filled by `pread` from the model file straight into the slot, and eviction is
   routing frequency first with LRU only as the tie break, because routing is
   heavily skewed: a small hot set serves almost every token.
2. **Batch the fills.** A miss claims its slots together and loads them across
   the pool (`qw4_ecache_prefetch`), so a layer's experts arrive in parallel
   instead of one `pread` at a time.
3. **Batch the experts of a layer.** All `top-k` experts are pulled in before any
   of them is computed, so the drive stays busy instead of stalling between
   experts.

The separate n-gram branch gets the same treatment when a checkpoint enables it:
only `ngram_rows` rows are needed per token and those rows are contiguous, so the
window is prefetched with one `PrefetchVirtualMemory` / `madvise(WILLNEED)` call
before the layer runs. The released checkpoint sets `ngram_layer = -1`, so that
path is dormant here; PLE is the table this model actually carries, and it reads a
few KB per token.

Both opt-in pieces are reachable from the command line: `--expert-cache <mb>`
sizes the arena (`plan.c` sets it to 0), and `QW4_PIN=1|2` copies the dense set
into anonymous memory or pins the mapping. Neither is a default, because neither
was faster here.

On the real checkpoint, once its sizing bug was fixed (a clamp had held every
layer to 6 slabs), the arena reaches **52.9% hit** of 4,240 lookups and 4.16 GB
read over 8 tokens — and decode is still slower than the mapped path, which is why
the default is `--expert-cache 0`. (An earlier version of this paragraph said
97.8%: the prefetch path counted every slab it had just read from disk as a hit,
so the figure measured its own bookkeeping, not reuse.) Generation is bit-identical either way at `temp 0`,
and the toy fixture is too small to show a throughput difference at all.

```sh
./build/qw4 run model.qw4 --expert-cache 8000   # 8 GB of experts resident
./build/qw4 run model.qw4 --expert-slots 4000   # same, in expert units
```

### Where the 15.6 GB goes

A token moves about 1.7 GB through memory: 760 MB of freshly routed expert
slabs, 714 MB of attention/GDN weights, 254 MB of LM head. Profiled per phase on
the real checkpoint at 8 threads, that is **MoE 163 ms, attention 89 ms, LM head
22 ms, hyper-connections 1 ms** — so the expert stream is 60% of a token and the
1 GB that is read *every* token is the other 40%.

Three ways of spending RAM on that were built and measured, and all three lost:

| what | effect |
|---|---|
| 2 GB pread arena for experts | 2.93-3.04 vs 3.81-3.98 tok/s (25% slower) |
| copy all 970 MB of non-expert weights into RAM | 1.63-1.76 vs 4.30-4.63 tok/s |
| copy only the 254 MB LM head into RAM | 22 ms -> 3.7 ms on that phase, but 3.55-4.24 vs 4.15-4.40 overall |

The reason is the same in all three: the page cache is already holding the right
pages. Every megabyte taken from it for an arena or a copy is a megabyte the
expert stream has to fetch from the SSD again, and 760 MB a token at ~4 GB/s
costs far more than a 254 MB copy saves. `QW4_PIN=1` (head) and `QW4_PIN=2`
(everything) keep the copies reachable for machines with RAM to spare, where the
arithmetic is different.

**The planner leaves the expert cache off**, and on this model that is a measurement: eight
interleaved rounds on Qwen4-35B-A3B Q4 (Ryzen 7 8840HS, 8 threads, ctx 128, 16
tokens, `--temp 0`) gave 3.81-3.98 tok/s with the weights mapped and 2.93-3.04
tok/s with a 2 GB arena filled by `pread`, a 25% loss with roughly half the slabs
still having to be read.
`pread` copies the slab (drive → page cache → arena) and the arena's gigabytes
come out of the page cache that was mapping the same pages for free. The arena
still wins where the page cache is hostile — on a cold file it turns a 0.67
tok/s first run into 2.7 — so it stays reachable by flag.

### What the research says, and what is not done yet

- Fixed expert caches beat mmap when the model exceeds RAM: 5.6 → 12.7 tok/s
  going from a mapped model to an 8 GB cache, with 97–99% of experts resident
  ([moe-ssd-plan](https://github.com/dynalm-project/dynalm/blob/main/docs/perf/moe-ssd-plan.md)).
- Parallel positioned reads are the single biggest I/O win: 0.8 → 6.3 tok/s in one
  streaming patch ([moe-ssd-streaming](https://github.com/Air-crypto/moe-ssd-streaming)),
  and SSD-native schedules reach 2.1–15.6× decode over demand paging
  ([SSD-LLaMA](https://arxiv.org/html/2609.18110)).
- The n-gram table must stay on disk with row-level reads: in the published
  Qwen3.8-Flash-Next recipe it is a 51 GB table read per token
  ([moe-expert-streaming](https://huggingface.co/blog/moe-expert-streaming)).
- Routing prediction across layers exists and helps modestly (+10% decode, I/O
  wait 6.4 s → 2.6 s per run) but is not implemented here: this build only
  prefetches within a layer
  ([routing prediction](https://arxiv.org/html/2609.18063),
  [speculating experts](https://arxiv.org/html/2603.19289)).
- Not implemented: `O_DIRECT` to bypass the page cache entirely, a persistent
  hot-expert set learned across runs, and speculative decoding.

---

## The assembly

| file | contents |
|---|---|
| `src/kernels_x86_64.S` | `dot_f32`, `dot_q8`, `dot_q4`, `rmsnorm`, `vec_add`, `vec_scale` in AVX2 + FMA, plus AVX-512 variants |
| `src/kernels_x86_fallback.S` | the same six in SSE2, plus `dot_f32`, `dot_q8`, `dot_q4` and `rmsnorm` in AVX2 without FMA — the rungs a pre-2013 x86-64 box or an FMA-less AVX2 CPU still needs |
| `src/kernels_aarch64.S` | the same six in ARM64 NEON |
| `src/kernels_scalar.c` | portable reference used by `selftest` and as the fallback |
| `src/dispatch.c` | CPUID/XGETBV probing, picks the kernel table at runtime |

The x86-64 ladder is `avx512 → avx2+fma → avx2 (no FMA) → sse2 → scalar`, and
`qw4 selftest` runs **every** rung against the scalar reference, so a machine that
falls to a lower tier finds out from the test suite rather than from wrong
numbers.

Every operation that multiplies weights by activations goes through those
kernels. Measured on the current tree: **1,747 lines of assembly** (597 in
`kernels_x86_64.S`, 780 in the pre-2013 fallback, 370 in NEON) against 12,726
lines of C, headers and tools — 14%, because four ISA tiers each have to be
spelled out. Porting the tokenizer and loader to assembly is possible, but they
are string and table code, not the hot loop — the honest claim is "every dot
product is hand-written assembly", not "the program is assembly".

The streaming kernels carry one `prefetcht0` per 32-element block, 384–512 bytes
ahead of the read cursor. Bench cannot see it (the set is L3-resident); on the
real model at 8 threads it moved decode from 4.41 to 4.57 tok/s median over seven
interleaved rounds, so it stays.

Three ABI details the kernels handle, because getting them wrong is silent
corruption:

- Win64 passes the first four arguments in `rcx, rdx, r8, r9`; every x86 entry
  point remaps them to the SysV registers, and the 5th argument is read from
  `[rsp+40]` *before* any push.
- `rdi`/`rsi`/`xmm6-15` are callee-saved on Win64, so the x86 kernels save
  `rdi`/`rsi` and use only `ymm0-5`.
- `v8`–`v15` are callee-saved under AAPCS64, so the ARM kernels use only `v0`–`v7`
  and `v16`–`v31`.

**The ARM path compiles but has never been executed.** It is assemble-verified
for `aarch64-linux-gnu` and `arm64-apple-darwin` and reviewed against the ABI; it
has not run on hardware. Treat it as unproven until `selftest` passes there.

---

## Benchmarks

`qw4 bench`, Ryzen 7 8840HS (Zen 4, 8 physical cores, 16 MB L3), 8 threads,
nothing else running. Median of three 100 ms batches. **Measured on the AVX2+FMA
path** — a default build on this machine selects AVX-512 instead and is faster;
these are here as a reference point, not as a ceiling:

```
matvec 5120x2048   (avx2+fma)
  q4   0.28 ms   ~37.5 G elements/s
  q8   0.27 ms   ~38.8 G elements/s
  f32  1.08 ms   ~9.7  G elements/s
```

**Read these as a compute-path check, not as inference throughput.** The working
set is 6.25 MB at q4 and 11.25 MB at q8 against 16 MB of L3, so those two cases
are cache-resident; only f32 (40 MB) reaches DRAM. Real inference streams a
49 GB container against 15.6 GB of RAM and is bound by the memory path — a
different regime, where the same kernel that benches 106 GFLOP/s delivers 33. A
benchmark that gates real performance needs a working set larger than L3.

### Where the remaining time is not

Three measurements, same machine, 8 threads, `run build/qwen4-q4-ple.qw4 --temp 0`:

- **Sampling is not a cost.** 248,320 logits are scanned per token, yet
  `--top-k 20` and `--top-k 2000` decode identically (4.48 vs 4.48, 4.47 vs
  4.63 tok/s, interleaved). Vectorising the sampler would be tidiness, not speed.
- **Instruction count is not the wall.** The q4 kernel runs at 8.1 elements/cycle
  single-threaded against a ~10.7 ceiling set by vector-port throughput (eight
  512-bit vector ops per 32 elements on four ports, each op taking two slots), so
  a second accumulator would change rounding for no gain.
- **Page-cache state is the wall.** A 420-token context decoded at 6.47 tok/s and
  a 105-token context at 3.0 tok/s in the same session — four times the attended
  tokens, less than half the time per token — because the longer prefill touched
  more of the expert set. That alone moves a run by ±100%, which is why no
  per-instruction change worth less than a couple of ms per token is measurable
  here.

The consequence for assembly: the scalar C left on the per-token path (the
attention value accumulation `out[j] += w*vv[j]`, the tokenizer merge loop) is
worth porting for rule compliance, not for throughput. The bytes are the lever.

AVX-512 is **not** selected by CPUID. At startup, `dispatch.c` times the
AVX-512 and AVX2+FMA paths interleaved over a 32 MB weight stream — past L3,
activation L1-resident, the shape of the real workload — and keeps AVX-512 only
if it wins by more than 5%. On this 8840HS it does, by roughly 20% at 8 threads.

Two things worth knowing before you benchmark this yourself:

- **Sequential A/B is order-biased.** A 512-bit instruction leaves the core clock
  reduced for a while on Zen 4, so whichever tier runs *first* looks faster. Three
  separate runs flipped their ordering depending on which went first. Interleave
  the two at repetition granularity inside one time window, or you are measuring
  the order you ran them in.
- **Zen 4 double-pumps 512-bit arithmetic, and it still wins here**, because the
  q4 kernel is load-bound rather than arithmetic-bound: AVX2 pulls 8 bytes per
  memory op (`vmovq` + `vpmovzxbd`), AVX-512 pulls 16. Half the loads for the same
  bytes beats half the throughput per instruction.

---

## Layout

```
src/qw4.h               all types and the public API
src/sys.c               platform: mmap, clock, thread pool, fast exp/sqrt
src/hw.c                CPUID/cache/RAM/GPU/storage probe
src/dispatch.c          runtime ISA selection
src/plan.c              auto-tuner
src/container.c         .qw4 loader, dequant, parallel matvec
src/moe_cache.c         expert cache: frequency-ordered, parallel pread
src/tokenizer.c         byte-level BPE
src/model.c             GDN, sparse attention, MoE, hyper-connections, forward pass
src/hyper.c             hyper-connection and gated-residual mixers
src/sample.c            sampler
src/selftest.c          kernel + block tests against the scalar reference
src/main.c              CLI
src/serve.c             OpenAI-compatible endpoints, model slot, generation loop
src/http.c              sockets, HTTP/1.1 parsing, SSE framing
src/json.c              JSON parser and writer
src/gpu_opencl.c        OpenCL device, buffers, kernels
tools/mkfixture.c       generates architecture-identical toy models
tools/gguf2qw4.c        GGUF reader and converter (inventory, mapping, refusal)
docs/qwen4exp-arch.md   confirmed architecture of the real checkpoint
AGENTS.md               engineering rules for working in this repo
```

`serve.c`, `http.c` and `json.c` are linked into the `qw4` binary only, never
into the tools: a conversion tool should not need Winsock to build.

## Container

Little-endian. 48-byte header (`QW4C`, version, tensor count, offsets), then
metadata as `key = value` lines, then 128-byte tensor headers, then 64-byte
aligned data.

Q8 blocks are `{f32 scale; int8 q[32]}` (36 B); Q4 blocks are
`{f32 scale; u8 q[16]}` (20 B) with element *j* in the low nibble and *j+16* in
the high nibble.

Metadata keys: `n_layer n_embd vocab gdn_qk_heads gdn_v_heads gdn_head_dim
gdn_conv q_heads kv_heads head_dim rope_dim rope_theta idx_heads idx_head_dim
sparse_block sparse_budget n_expert n_expert_used n_shared_expert moe_ff
ngram_layer ngram_rows gr_branches gr_rank rms_eps ctx_max eos bos`.

---

## Limitations

In rough order of how much they matter:

1. **One model family.** This is not a general GGUF runtime. The forward pass is
   Qwen4's stack — Gated DeltaNet, sparse attention, hyper-connections, a sigmoid
   routed MoE and the PLE branch — and a checkpoint with those tensor shapes but a
   different function would be computed wrongly rather than rejected.
2. **Repacking, not passthrough.** Conversion dequantises the GGUF block formats it
   understands and re-quantises into this container's Q4/Q8 blocks, so the output
   is not bit-identical to the source and its quality is whatever that round trip
   yields. There is no Q2/Q3/Q6 container output yet.
3. **No vision encoder, no MTP drafting.** Text in, text out, no speculative
   decoding, no multi-token prediction head.
4. **ARM path unproven.** Compiles; has not run.
5. **Long context is RAM-bound.** The cache costs 45 KB per token (5.6 MB at ctx
   128, measured), so 1M tokens needs ~45 GB on top of the weights. The planner
   picks a smaller context on smaller machines.
6. **The GPU offload is picked by device memory and unproven on real cards.**
   `src/gpu_accel.c` over `src/gpu_opencl.c` uploads dense matvecs to an OpenCL
   device, lazily and per matrix, falling back to the CPU when the driver
   refuses. The probe decides: device memory ≥ 8 GB (a card with memory of its
   own) turns it on, anything less is treated as integrated and stays on the CPU.
   That threshold is a device class, not a speed measurement — the one device it
   has run on here is the iGPU, where forcing it with `QW4_GPU=1` gave **0.18
   tok/s against 1.11** on the CPU (4 tokens, ctx 128, 8 threads). No discrete
   card has been tested, so `QW4_GPU=0` and the CPU default are the honest
   settings until one is.
7. **The HTTP harness is plaintext and serial.** No TLS (put a reverse proxy in
   front if it leaves localhost), no chunked request bodies, and one completion
   at a time — the last one is deliberate, not a shortcut, and the reason is in
   [HTTP API](#http-api).

## License

Apache-2.0, matching the model.
