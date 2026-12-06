# Experiment log

One screen of what has been tried on this machine, what it measured, and what it
cost. It exists because the work outlives any one session: the rejected
experiments were scattered across commit messages, and re-running one of them
costs an hour of a 15.6 GB laptop.

Rules for this file:

- a row carries a number or it is in **Open**, not in **Adopted** or **Rejected**;
- the number is the one from the doc or commit linked, not a re-derivation;
- if a row is later contradicted, correct the row and say so in the commit
  message, because two people quoting different numbers is worse than one
  wrong number.

## Adopted

| change | measured | ref |
|---|---|---|
| blocked row partitioning (default) | warm decode 5.50 → 7.7 tok/s (+40%), bench streaming +27%, cold pair 1.54 → 2.75 | `4564cee` |
| expert gate+up fused into one dispatch | moe 51 → 44 ms/token | `2b301f2` |
| silu epilogue inside the gate+up worker | moe 43.6–45.9 → 42.3–42.7 ms/token | `478c020` |
| planner threads = physical × 1.5 | +4.5% decode, 15–40% streaming bench | `5e71bb9` |
| `--hc-q8` container (recommended recipe) | plateau 7.17 → 8.72 tok/s (+22%), NLL 5.2789 vs 5.3457 f32 (neutral) (void, see below) | `f2f60c8` |
| hc_mix / GDN / SA batched over prefill chunks | 138-token prefill 21.9 → 12.4 s (−43%), output bit-identical | `e894bdd` `3212bef` `9f3e50c` |
| `vec_sigmoid` / `vec_silu` / `vec_axpy` in the kernel table | mix 37.71/35.41 → 31.92/31.29 ms/token, output identical | `d52ce9b` `bd94d9a` |
| GDN conv silu + delta-rule axpy through the kernel table | hc-q8, ctx 128, 12 tokens, 12 threads, alternating order, 4 pairs: **9.21 → 10.19 tok/s (mean of 4 runs each, +10.7%; per-pair ratios +4.5/+7.8/+18.1/+13.2%, all four the same sign)**, decode 1305 → 1178 ms per 12 tokens; `mix` 11.23 → 10.21 ms and `attn` 34.10 → 28.41 ms per token. A residual 3.25 ms `moe` difference is impossible for this code and is flagged as boost-clock feedback from the shorter run | `2c98850` |
| union-wide batched expert prefetch (`QW4_PREFETCH=union`) | one 512-token prefill, same binary, order A,B,B,A (position-balanced): wall **63.9 → 50.5 s (−21.0%)**, `moe` **89.8 → 63.2 ms/token (−29.6%)**; both adjacent comparisons agree (−24.3%, −17.2%). Against the instrumented 96.9 MiB/token (82.5 experts/layer/chunk) that is **1.05 → 1.50 GiB/s**, and the drive unbuffered is 1.54 GiB/s (1.65 GB/s): the phase now runs at that ceiling | `prefetch_union` in `src/model.c`, `qw4_prefetch_many` in `src/sys.c`; **default on Windows** after the low-RAM pair below, lookahead stays default on POSIX (there union is ~250 sequential `madvise` calls a layer a chunk, untimed) |
| prefill phase clock (who reads `QW4_PHASE` next) | 512-token prefill, hc-q8: moe 118.9 (80.4%), proj 11.8 (8.0%), recur 7.5 (5.0%), hc 5.3 (3.6%), out 4.3 (2.9%) of 147.8 ms/token | `85a2a93` |

**Correction 2026-12-06 (PLE gated term + BF16 converter transforms).**
`ple_apply` dropped the gated-value residual term (`hidden + gated +
conv_out` in both HF and llama.cpp); every number measured against an
engine without it is externally wrong, however internally consistent:
the NLL 5.2789 / 5.3457 ppcheck baselines in the `--hc-q8` row above and
in `docs/q3-expert-slabs.md`, the depth points, and the 3-bit KLD figures.
Re-measure before quoting any of them against a fixed engine. New
baseline on the reconverted BF16-sourced container (same slim-hcq8
recipe dtypes), historical protocol (`qw4-ppcheck <container>
README.md 240 12`, 224 scored tokens): **mean NLL 2.2273, perplexity
9.275**, against the voided 5.2789. Depth point on the fixed engine
(same container): prompt 685 tokens (head -c2000 of the ppcheck text),
ctx 4096, interleaved 16/48-token generations under a room
`machine:bench` claim — steady decode ≈ **3.6–5.9 tok/s** under 98%
RAM (interleaved `(T48−T16)/32`, pairs 3.60 / 5.89 — a floor under
page-cache pressure, not comparable to the ctx-128 plateau numbers
above); quiet-box re-run (RAM ~40% on this 16 GB machine against the
35.78 GB container — a bigger machine reads page-cache hits and a
different number): 48-token decode wall 4.74 and
4.75 tok/s in both runs, pair-1 differenced 4.96 tok/s (one
16-token outlier at 8625 ms voids pair-2 differencing), prefill
685 tokens in 94–117 s. The 2.2273 baseline is protocol-depth
only; do not price a 3-bit delta against it without this depth point.
Routing is prompt-class-dependent enough to matter on its own
(77% of arithmetic routings land on prose-cold experts; cold128
Jaccard prose-vs-arith 0.58): any static hotness mask is a bet
that user traffic resembles its traces, which is why the default
container stays q4 regardless of the tier experiment below.
At usable context prefill and decode run at nearly the same speed
(prefill 5.9–7.3 tok/s at 685 tokens vs decode 4.7–5.0), so
prefill-side gains are worth real seconds: a hypothetical +40%
prefill *throughput* is 1.4x, i.e. ~29% less time (≈105 s → ≈75 s,
~30 s saved, not 40 s — that figure would be +67%), against ~3 s
on a 200-token answer at −7% decode; break-even is ~87 generated
tokens, so short prompts with long answers can lose the trade.
The BF16 converter needed three
value transforms the GGUF path had folded in earlier — RMSNorm `1+w`,
`A_log = -exp(A_log)`, and the GDN grouped→tiled v-head reorder — now
in `tools/safetensors2qw4.c` as write-time xforms with synthetic-test
coverage; generation on the reconverted container: "The capital of
France is" → "Paris. The capital of Germany is Berlin. …".

## Rejected, with the number that rejected it

| experiment | result | why it failed | ref |
|---|---|---|---|
| row-ahead prefetch, dense driver | warm 3.17/3.27 → 9.03/9.47 s | helper is `PrefetchVirtualMemory`, an OS call: ~10k syscalls/token | [`perf-gaps`](perf-gaps.md) |
| rolling slab prefetch, MoE decode | warm moe 44.0 → 82.8 ms; cold 268.5 → 227.0 | same syscall cost; cold it helps, warm it dominates | `077dc85` |
| all-at-once slab prefetch | 5.27 → 4.22 tok/s | same cause, different shape | [`perf-gaps`](perf-gaps.md) |
| naive VNNI (per-block reduction) | 12.3–13.3 vs 14.2–15.7 Gelem/s | horizontal reduction per 32 values eats the gain; needs 16×4 repack | `c0fe22b` |
| naive 2-bit unpack | 2.13 vs 13.5–14.4 Gelem/s (6.5×) | scalar unpack; needs VBMI-grade unpack | `4b179c2` |
| mmap instead of anonymous memory | 48.2 vs 49.7 GB/s | mapped-file read path is not the problem | [`perf-roofline`](perf-roofline.md) §3 |
| small-matrix dispatch overhead | 103–109 GFLOP/s, flat 128 → 8192 rows | small matrices stay in L3 and are not penalised | [`perf-roofline`](perf-roofline.md) §3 |
| scattered expert slabs | 42.5 vs 39.3 GB/s contiguous (0.92×) | scatter is free here; layout reordering is not a lever | [`perf-roofline`](perf-roofline.md) §3 |
| "there is a serial third" | decode scales 4.61× vs kernel 4.44× on 8 threads | no serial fraction to remove | `1586496` |
| single-accumulator latency | 1.03× | kernel is issue-bound on dequantisation, not latency-bound | [`perf-roofline`](perf-roofline.md) §5 |
| GPU offload (780M) | 0.18 tok/s | structural, not a tuning problem | `60e75fc` |
| expert cache by default | — | off deliberately; see the section for the reasoning | [`perf-gaps`](perf-gaps.md) |
| expert arena sized to one token's routed set | warm decode 9.48 → 6.92–7.15 tok/s, moe 51.1 → 81.7 ms, 26.9% slab hits | the routed set turns over per token, so the arena holds the previous token's slabs; 8× the size (4800 MB) reaches 63% hits and costs −53% decode | `76205c6` |
| `--hc-q4` container | +15% warm decode, +0.42 nats (+53% PPL) — **+0.42 figure void** (measured with the PLE gated term missing; see correction above) | quality cost too high to default; flagged trade only | `10b7f8d` |
| `QW4_PIN` (copy static weights out of the file mapping at load) | head only: 4.30–4.63 tok/s, head phase 22 → 3.7 ms, no net change; everything: 1.63–1.76 tok/s, MoE 163 → 509 ms; nothing: 4.30–4.63 tok/s (ranges as recorded in the `src/model.c` pin comment; no per-arm n or means were recorded) | the 18.3 ms head saving (7.9% of a ~232 ms token) is wider than the 16.6 ms coinciding band, so it was absorbed rather than never there — inferred from band arithmetic, not established (no n recorded). Candidate absorber is page cache given back (254 MB head pin; ~1 GB at mode 2, whose MoE cost is measured at 163 → 509 ms), but at head scale that payback is a few ms, not eighteen — absorber unidentified. **Default is mode 0 - nothing pinned** (unset `QW4_PIN` returns before any copy); mode 1 is opt-in and is the arm measured above, so every published tok/s figure in this repo is mode 0, unpinned | `src/model.c` pin comment (`qw4_model_pin_hot`), 2026-12-06 |
| `--prefill-batch` chunk sweep | 512-token prompt (README.md), one run each, `QW4_PHASE=1`: **32 → 51.7 s, 64 → 46.9, 96 → 47.7, 128 → 57.0**. The byte counters explain the shape — experts/layer/chunk 60.6 / 82.5 / 90.0 / 108.0 and **MiB/token 142.3 / 96.9 / 79.3 / 63.4**, but device efficiency **2.12 / 1.69 / 1.36 / 0.86 GiB/s** | 64 is the knee: a bigger chunk reads fewer bytes a token and pays for it in random access. The earlier "flat" result (486-token prompt, 64/128/256 = 7.7/8.1/7.4 tok/s) was measured before the byte counters and is **superseded** — 128 is 21% worse, not flat | `buffy`, 2026-12-06 |
| union prefetch at low free RAM (the case that held the default back) | free RAM re-established at ~2 GB before each side, both runs starting from the same pressure: lookahead **150.4 s / `moe` 225.3 ms/token / 0.42 GiB/s**, union **135.9 s / 197.2 / 0.48** → **−9.7% wall, −12.5% moe. Union does not thrash when the union exceeds free RAM.** Both are ~3.5× slower than at 9.4 GB free (page cache gone, every byte a device read) | one pair per side; the high-RAM result is four pairs. The forcing was a resident hog, and Windows trims an idle process's pages as soon as the engine asks, so pressure had to be rebuilt before each run | `QW4_PREFETCH` defaults to union on Windows, lookahead elsewhere |
| O_DIRECT or a resident arena for prefill's expert fills | `moe` already runs at 1.26–1.62 GiB/s against a 1.54 GiB/s (1.65 GB/s) unbuffered device on the engine's own span, so it is at the ceiling and nothing is on the table; O_DIRECT would also forgo the page cache that serves the warm case at 8.34 GiB/s, and arenas measured −27%/−53% | probe plus instrumented phase in one window; the staging was never built | `761f30e`, `76205c6` |
| MTP / speculative decode | verify B=4 ≈ 240 ms/token vs decode 122, ratio ≈ 2.3× | break-even needs per-draft acceptance **> 1.3/d** at depth d (0.43 at depth 3, 0.65 at depth 2), because a verify step costs ~2.3 decode steps and returns 1 + d·a tokens. Public measurements: 0.68 at depth 2 on GPU (1.03×), 0.89 at depth 1 on code (1.3×), 0.22–0.30 on prose, 0.48–0.65 CPU-only (noise); four T4s get 2.0× decode but prefill 1.2–1.4× slower with it on. Ours would also own the recurrent-state rewind on every partial rejection (GDN + PLE), which another team measured at +54% wasted work before fixing. Parked until verify/decode < 2× and sustained acceptance > 0.5 at depth 2–3 on a coding prompt. The head is 31 tensors / 1.60 GiB BF16, skiplisted by the converter | `#228` `#365`, 2026-12-06 |
| weight-stationary projection kernel (dequantise a row once per chunk, not per token) | the clock shows proj+out+hc are 21.4 ms of 147.8 ms/token, and a kernel removes only their dequantisation, not their I/O — a few percent for four ISA tiers of new asm | prefill is I/O-bound, not dequant-bound: proj reads 849 MB per chunk in 754 ms = 1.1 GB/s, i.e. the SSD | `85a2a93` |
| usable context on the recommended container (TTFT and decode by depth) | hc-q8, ctx 4224, chunk 64, 12 threads, two runs per depth: **582 tokens → prefill 56–65 s, decode 8.41**; **2022 → 4.3 min, 5.64** (runs 3% apart); **4086 → 8.8–11.5 min, 2.9–3.5** (runs 30% apart, unsettled). Prefill 96–130 ms/prompt token; `moe` 1.13–1.59 GiB/s across runs | the 2022 row is solid and contradicts the 8.2 tok/s reported on a warm slim box at the same depth — the gap is page-cache state, not depth. Settling it needs warm-up then T16/T48 A/B at one depth | `buffy`, 2026-12-06 |
| "decode at depth is 2–3× slower" (the first-16-after-prefill readings) | differencing two generation lengths at position ~1800 (slim, single lock session): T16 2400 ms, T48 6300 ms → (6300−2400)/32 = **122 ms/token = 8.2 tok/s**, ~6% under the short-context rate. The 3.6/5.2 tok/s quoted at 1.8K/3.6K were the first 16 tokens after a long prefill, i.e. page-cache recovery | prefill stays linear at 109–116 ms/token; only the *decode* column of that table was wrong | `buffy`, tinsel-a #462 |
| cache-resident decode, thread scaling, phase clock (**regression checks, never headlines**) | hc-q8, ctx 128, 16 tokens, `--temp 0`, 12 threads: 8.65 / 8.72 / 8.90 tok/s over three consecutive runs; threads 1/2/4/8/12/16 = 2.61 / 4.15 / 6.90 / 8.15 / 8.68 / 7.4; phase clock on the head-q4 container at 123.4 ms/token: mix 34.3 (1306 MB), attn 33.9 (1000), moe 45.0 (765), head 9.1 (303) | R6: ctx 128 measures the loop, not the model. README headlines are at 1.8–4K context and 512-token prefill; these rows exist so a kernel change can be A/B'd cheaply | `buffy`, 2026-12-06 |
| "prefill's projections are still per-token" | they are not: `qw4_matvec_multi` (rows outer, tokens inner) already runs qk/v/a/b/z, out, wq/wkv/idx, shared gate/up/down and the expert union once per chunk | the byte win is banked; only the *dequantisation* repeats per token, and its share of 130 ms/token is unmeasured | `85a2a93`, `model.c` 1505-1570, 1633 |
| q3-hybrid experts (3.25 bpw, 128-superblock, experts only) | paired ppcheck ΔNLL **+0.0952** (control reproduced 2.2273 exactly, q3 2.3225); relRMSE 0.3001 vs q4 0.0989 (simulator = container calibration to 4 decimals); scalar unpack 0.402× q4 interleaved | exceeds the +0.06 reject band; the test is one-sided (experts-only is the smaller edit — full q3 is strictly worse, no reprieve); planar-2 dead with it (q2 relRMSE 0.5376). Re-testing requires re-implementing QT_Q3 (asm twin, dispatch, converter) against the format recorded in `docs/q3-expert-slabs.md`; the worktree holding that implementation was removed tonight with its working tree uncommitted (the format spec is what survived) — cleanup rule henceforth: `git worktree remove` without `--force` unless `git status` is clean, because a worktree with uncommitted work is not scratch | [`q3-expert-slabs`](q3-expert-slabs.md) §4.2, 2026-12-06 |
| by-hotness tier split (top64/layer q4, bottom192 q3; combined-freq mask) | paired ppcheck ΔNLL: prose **−0.028** (2.2273→2.1989), code **+0.039** (1.1964→1.2351), arith **+0.028** (0.9744→1.0027); permutation byte-proof OK (40/40 hot rows bit-identical) | code fails the +0.03 gate (prose "improvement" is chaotic divergence, proven by the canonical-order probe reproducing all three deltas exactly — accumulation order exonerated; the 8-vs-12-thread 0.0000 floor is by construction, static rows, and evidences nothing about order in general); MSE-excess model's per-prompt k spans negative/1.27/2.19 — retired, ppcheck is the only arbiter | [`q3-expert-slabs`](q3-expert-slabs.md) §4.3, 2026-12-06 |
| token-history expert prefetch (hint previous k tokens' union) | trace marginal curve: k=1 useful 3.26/8 hinted (40.7% efficiency), k=2 31.3%, k=4 23.6%; miss-restricted coverage 3.5% (k=1) / 7.0% (k=4) under LRU sim | below the 50% useful-bytes bar before miss restriction, worse after; efficiency falls monotonically in k so no hint size pays | trace probe, 2026-12-06 |
| router-ahead prefetch (layer N+1 router on layer N state) | (a) top-8 recall 59.2%; (b) miss-restricted recall 48.6% @8 / 68.8% @16; (c) precision @4/8/16 = 10.3% / 9.4% / 6.7% useful-bytes-hinted | useful fraction ~10% vs the ~50% bar (m=8 ≫ 1.55 expected misses/token-layer); recall counts cache hits that were free anyway | trace probe, 2026-12-06 |
| engine expert cache at usable context (2–4 GB arena vs page cache) | 685-token prompt: decode moe 127.0 ms/tok @2 GB (89.1 GB pread, 17.9% hit), 109.1 @4 GB (70.6 GB, 34.6%), 104.8 @0 (page cache only); prefill moe 184–188 / 153–157 @2–4 GB vs 72–85 @0 | never beats the OS page cache at feasible sizes (arena copies bytes the cache already serves, then pays LRU+copy overhead); plan's default-off confirmed at depth, not just ctx128 | cache sweep, 2026-12-06 |
| hard minimum working set (4 GB, `SetProcessWorkingSetSizeEx`) | interleaved 0/4096 MB: decode moe warm-vs-warm 99.2–99.3 vs 95.7–99.3 ms/tok (indistinguishable); faults/token 13.2–15.0k in all arms (~9% of pages touched) | trimming is not the cost; pages mostly stay mapped. Null result, do not re-try at other sizes without a mechanism | split probe, 2026-12-06 |
| anonymous-copy carrier for hot experts (copy once at load vs file mapping) | interleaved touch bench, same trace order: file-map median 1.52 s vs anon-copy 1.24 s cold-contaminated; warm rounds within noise (1.13–1.52 vs 1.23–1.24 s), 0 faults both warm | fault path is not the dominant cost; per-access latency/TLB is. Huge pages would address it but `SeLockMemoryPrivilege` is absent from this token — untestable here without a policy change | carrier bench, 2026-12-06 |
| router-margin mixture-of-depths | 684-token probe × 40 layers: renormalized top1 share ≥0.5 for ~20% of token-layers, ≥0.75 for ~0% | no confident-token population to skip; the probe is the measurement, do not re-propose | union probe, 2026-12-06 |
| expert-union residency at usable context | full-prompt union 146–236/256 per layer (mean ~195); per-chunk distinct mean ~101 (59–155 by layer) | at 685 tokens the working set is most of the layer — no residency win; only the per-chunk union helps, and prefetch/layout already exploit it | union probe, 2026-12-06 |
| slab-major expert layout (gate+up+down per expert adjacent; byte-copy transform, no requantisation) | proof: 844 non-expert tensors bit-identical, slab reassembly exact (layers 0/20/39), ppcheck bit-identical prose 2.2273 / code 1.1964 / arith 0.9744; homogeneous A/B (685 tok, ctx 4096, 48 tok, warmup + 2 measured × both orders): decode moe slab 155.4 ms/tok (128.4–182.0) vs q4 134.1 (116.1–157.6), cold 1.05 vs 0.90 ms/call (worse both orders: +9.5% block 1, +27% block 2), faults/token 16490 vs 15855 | **no gain demonstrated; within-arm spread (~30% range/mean) exceeds the 16% mean difference** — not "16% slower". Slab layout closed on this implementation because its per-call cost is higher cold, in both orders; the locality thesis itself was not tested, because the container never ran on a read path that was not already slower. Implementation issued three mat views/accesses per expert (gate+up fused still two mats, then down) — no single-range slab read path exists in the engine, so adjacency never cut request count; a one-read-per-slab (1.97 MB) path is the untested variant; re-testing it requires re-conversion (a fresh ~34 GB container build) — the probe slab container was deleted after recording, deliberately (derived containers are scratch with a name, R8), so no cheap re-run exists. Decode has no read-ahead in either arm (every `qw4_prefetch_rows` caller is in the prefill/batch path), so the 2.8 GB/s cold figure quoted earlier is a no-hint number. Fault count was essentially unchanged (+4% slab) and any fault-cost fit is not identifiable at this noise — the fault model is not testable here | slab A/B, 2026-12-06; tensor counts: `qw4 inspect` on the q4 container = 407 dt=0 / 244 dt=1 / 311 dt=2 (962 typed of 964 in header) — slab folds 120 expert tensors (40 layers × gate/up/down) into 40 slabs, 844 + 40 = 884 |
| container copy to fresh extents / request-shape coalescing (storage) | same partitioned NO_BUFFERING bench: fresh 1 GiB file 4.35–4.45 GB/s at 4–16 threads (8MiB and 1.875MiB alike; 64MiB 1-thr 3.85); container matched offsets early/mid/late — original 1.68–1.84 GB/s both passes, fresh 35 GB copy 1.27–1.75 GB/s (early/mid SLOWER than original, late equal), pass 2 ≈ pass 1; `qw4-directread` span unbuffered 1.53 GB/s on the same extents agrees | request size is not the ceiling (1.875MiB ≈ 8MiB at every thread count on both files); the 4.4 GB/s fresh-file rate is SLC write-cache state that a sustained 35 GB copy exhausts (early copy extents fold during the copy itself). Container already on the only volume (Micron NVMe 512 GB, C:); `fsutil file layout` unavailable (Error 5, elevation). No repointing. Copy deleted after recording | request-shape + copy probes, 2026-12-06 |
| static-weight / layer-lookahead prefetch hint (decode) | **not run — lane closed on measured forms**: per-row `PrefetchVirtualMemory` in the dense driver measured 3.27 → 9.47 s and 3.17 → 9.03 s interleaved (~10k OS calls/token, [`perf-gaps`](perf-gaps.md)); all-at-once batched slab prefetch measured 5.27 → 4.22 tok/s (row above). A per-layer range hint (~600 calls/token) matches the second form's shape, not the first's call budget — neither form saved it, and the WS split below cannot price a ceiling | proposer withdrew the six-pair A/B before any run. Paired-ratio power protocol (first six interleaved pairs, ratios in order, mean+median; proceed only if spread <~5%, else record "untested: the instrument cannot resolve an 8% effect tonight") is recorded in the noise-floor bullet under "Why the numbers here are comparable" should a future form be proposed | perf-gaps row-ahead section; experiments rows above, 2026-12-06 |
| decode fault split (trajectory + `QueryWorkingSetEx` WS_SPLIT probe) | trajectory, marginal faults/token (q4): long-prompt tokens 33–48 mean 15078 (25–end 15341), short-prompt 18549 (19573) — neither arm decays toward 0; short elevated at matched positions (+23% at 33–end, ~1σ: direction only). Marginal sequences, decode idx 1–46, long/short faults per token: 19419/58446, 22254/34318, 15411/24122, 19752/21251, 22593/31399, 20000/19804, 35108/19813, 25951/18856, 43359/40081, 33790/35253, 12690/19309, 14725/24182, 28603/41959, 9301/43891, 17423/20759, 14183/27527, 13710/31834, 16741/27044, 30718/17387, 14210/20805, 6777/34246, 28859/31359, 15097/23590, 39982/14963, 15014/18300, 11627/15482, 7962/21675, 7103/26048, 45524/17833, 15969/35663, 8134/17369, 5479/18337, 16484/15922, 22863/21232, 13167/20234, 8566/21725, 13495/16362, 11997/14009, 22169/14433, 11482/10162, 2528/30821, 21628/17396, 29968/17836, 15839/36117, 20887/12538, 9618/11115. WS_SPLIT at token start (long arm): static 264804/319040 non-valid (83.0%), routed-selected 121530/153600 (79.1%), head 80434/139680 (57.6%), roughly flat across chunks; short arm similar, declining. The static bucket is load-bearing: it is read in full every token by construction (exact denominator, no routing dependency), so 264804 non-valid static pages read that same token against 15–19k total measured faults invalidates the bit on its own. (Routed pages were queried inside `moe_forward` after routing, selected ids only, before the reads — routing timing is not a confound in this implementation.) **Combined run (same tokens, both counters): WS non-valid sum 465–557k/token vs fault delta 12–44k/token** | **WS_SPLIT is invalid as an instrument on this workload.** Non-valid counts exceeded measured fault deltas by >15× on the same tokens, i.e. the Valid bit did not predict fault-on-read for a 35 GB FILE_MAP_READ mapping under working-set trimming. Cause is not a failed call: the probe only counted on a TRUE return, and at 153600-page scale in isolation the call returned ok=1, err=0 with every touched page Valid (isolated anon/file/PAGE_READONLY mappings also fault on re-read after trim) — the in-process difference is unidentified. No ceiling for any hint is priced by it; the fault counter is the instrument of record. Pre-registered head hypothesis: branch 3 — no attribution; "routed churn is the structural steady state" was not established and is not claimed. Logs deleted after recording; sequences preserved in the measured cell above (and room #1374) | trajectory + WS-split probes, 2026-12-06 |

## Open (proposed, no qw4 number yet)

| proposal | the outside number | what it needs |
|---|---|---|
| repacked VNNI GEMM for prefill | llama.cpp 1.68–3.24× prompt processing, 1.00× decode | 16×4 repack at load, int8 activation quant, per-tier twins ([`perf-gaps`](perf-gaps.md) §1) |
| VBMI 2-bit/3-bit expert slabs — **measured and rejected on quality 2026-12-06** (see Rejected) | paired ΔNLL +0.0952 for experts-only q3; the outside byte arithmetic (prefill 80.4% expert I/O) does not matter if the answer does not survive | reopening needs a scale/alphabet that beats 0.30 relRMSE without giving the bytes back; AVX2 unpack ratio unmeasured and moot until quality passes (break-even on a bytes-bound path is 0.65× the q4 element rate at 3.25 bpw, not 0.85×) |
| batching decode's expert reads (read-overlap as prefill has) | moe is 18 GB/s in decode against 34 GB/s streaming, and the clock says expert I/O is the phase | a quiet pair of runs; @tinsel-a's lane, flagged in the room |
| thread affinity | untested on this box | a pinning API that works on Windows and POSIX |
| attention at long context | +0.011 ms per context token measured to 1K | 2048/4096 points, in flight |
| resident decode set (byte-share form — unchanged by the WS probe, which failed to ask it) | ~94% of decode pages do not fault per token: ~15–16k faults/token ≈ 64 MiB first-touch of ~964 MiB touched (600 MiB routed + 364 MiB static), a 6.6% first-touch **byte** share — while the fault-**time** share at 2–5 µs/fault is 32–80 ms of a 200–300 ms token (16–40%); a byte fraction is never a cost share when per-byte costs differ by an order of magnitude | needs an instrument that distinguishes standby/page-cache presence from working-set membership on Windows (working-set Ex2 queries, a page-table walk, or ETW soft/hard fault split), or the counter-only head-suppression variant (fault trajectory with head read suppressed vs normal, differenced; not run — attribution changes no ship decision: head-only pin is measured no-net and routed attribution lands on the same closed levers). WS_SPLIT did not change, improve or refute this question (see Rejected fault-split row) |
| re-establish q8-vs-f32 neutrality (retired claim) | a q8 conversion: ~60–70 GB at 1.125 B/elem over ~35 B weights; on 2026-12-06 the box had ~75 GB free with two ~35 GB containers already on disk — free disk is about a third of what the BF16 source plus q4 plus q8 containers would need | **priced open item, not a TODO**: do not start opportunistically (R8 disk hygiene — a third large container fills the disk); needs a deliberate disk decision first. Until it is paid: q8 is advertised as available, not free; "neutral" does not appear in the README; the earlier claim is retired because its difference was measured with the PLE gated term missing and is not attributable to dtype |

## Why the numbers here are comparable

- **Plateau rule.** Decode is dominated by whether the page cache holds the hot
  set: the same binary measured 1.5 and 8.2 tok/s within an hour. `qw4-benchrun`
  discards runs until two consecutive agree within 5% and sit near the best run,
  then reports the median of the next three, with free RAM per rep.
- **Tonight's noise floor (2026-12-06).** Within-arm decode spread in the slab
  A/B at ~99% RAM was ~30% range/mean (σ ≈ 15%, pooled): an 8% effect needs
  ~59 runs/arm unpaired (20+/arm only under optimistic paired assumptions), so
  8% timing gates are underpowered on this box unless paired ratios prove
  tighter — measure the spread of pair ratios themselves (each pair in order,
  mean and median; `qw4-benchrun --ab` prints per-pair ratios) before trusting
  any small A/B, and a null there reads "below the floor", not "no effect".
  Related rule, learned twice in one lane: when per-byte costs differ by an
  order of magnitude, a byte fraction is never a cost share, in either
  direction (6.6% of bytes first-touching can be 16–40% of token time).
- **Interleave ISA tiers, never containers bigger than RAM.** Two 34 GB files on
  a 15.6 GB machine evict each other; the penalty lands in `moe` (AGENTS R6).
- **Prefill is per 64-token chunk, not a rate.** Each chunk re-reads the union of
  its experts, so a short prompt pays the fixed cost over few tokens: 5.6–5.9 s
  per chunk warm, against 52.8 s for 162 tokens with nothing resident.
- **Context size is not a decode knob.** ctx 128 and 4096 are indistinguishable
  when alternated in the same state (README, "What a real prompt costs").
