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
| `--hc-q8` container (recommended recipe) | plateau 7.17 → 8.72 tok/s (+22%), NLL 5.2789 vs 5.3457 f32 (neutral) | `f2f60c8` |
| hc_mix / GDN / SA batched over prefill chunks | 138-token prefill 21.9 → 12.4 s (−43%), output bit-identical | `e894bdd` `3212bef` `9f3e50c` |
| `vec_sigmoid` / `vec_silu` / `vec_axpy` in the kernel table | mix 37.71/35.41 → 31.92/31.29 ms/token, output identical | `d52ce9b` `bd94d9a` |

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
| `--hc-q4` container | +15% warm decode, +0.42 nats (+53% PPL) | quality cost too high to default; flagged trade only | `10b7f8d` |
| `--prefill-batch` chunk sweep | 486-token prompt, 64/128/256 = 7.7 / 8.1 / 7.4 tok/s | flat. After the stage 1-3 batching the per-chunk groups are ~7 s of a 63 s prefill; the other 56 s is per-token traffic, which chunk size cannot touch | `b755149` |
| MTP / speculative decode | verify B=4 ≈ 240 ms/token vs decode 122 | needs >9 acceptances per 4-token verify; dead until dense GEMM batching | `#228` `#365` |
| "prefill's projections are still per-token" | they are not: `qw4_matvec_multi` (rows outer, tokens inner) already runs qk/v/a/b/z, out, wq/wkv/idx, shared gate/up/down and the expert union once per chunk | the byte win is banked; only the *dequantisation* repeats per token, and its share of 130 ms/token is unmeasured | `85a2a93`, `model.c` 1505-1570, 1633 |

## Open (proposed, no qw4 number yet)

| proposal | the outside number | what it needs |
|---|---|---|
| repacked VNNI GEMM for prefill | llama.cpp 1.68–3.24× prompt processing, 1.00× decode | 16×4 repack at load, int8 activation quant, per-tier twins ([`perf-gaps`](perf-gaps.md) §1) |
| VBMI 2-bit expert slabs for the cold path | IQ2/IQ3 exist as proof | days of asm across four tiers + scalar twins; cold-regime win only |
| weight-stationary projection kernel (dequantise a row once per chunk, not once per token) | llama.cpp reports 3–7× for tall src1 with a tiled int8 GEMM | first one `QW4_PHASE=1` prefill run on a real container to see how much of 130 ms/token is projection dequantisation at all |
| prefill phase clock | prints six stages (`embed` `hc` `proj` `recur` `out` `moe`) under the existing `QW4_PHASE` | one 256-400 token run, `--prefill-batch 64`, hc-q8; validated on the `hc` fixture only |
| thread affinity | untested on this box | a pinning API that works on Windows and POSIX |
| attention at long context | +0.011 ms per context token measured to 1K | 2048/4096 points, in flight |
| GDN conv silu + delta-rule axpy through the kernel table | 245k `qw4_expf` calls and 8.4M mul-adds a token removed from serial loops; arithmetic says 3–4 ms | a quiet pair of 16-token runs; `2c98850` landed unmeasured because the box hit 100 MB free with foreign processes resident |

## Why the numbers here are comparable

- **Plateau rule.** Decode is dominated by whether the page cache holds the hot
  set: the same binary measured 1.5 and 8.2 tok/s within an hour. `qw4-benchrun`
  discards runs until two consecutive agree within 5% and sit near the best run,
  then reports the median of the next three, with free RAM per rep.
- **Interleave ISA tiers, never containers bigger than RAM.** Two 34 GB files on
  a 15.6 GB machine evict each other; the penalty lands in `moe` (AGENTS R6).
- **Prefill is per 64-token chunk, not a rate.** Each chunk re-reads the union of
  its experts, so a short prompt pays the fixed cost over few tokens: 5.6–5.9 s
  per chunk warm, against 52.8 s for 162 tokens with nothing resident.
- **Context size is not a decode knob.** ctx 128 and 4096 are indistinguishable
  when alternated in the same state (README, "What a real prompt costs").
