# Qwen4-35B-A3B (`qwen4exp`) — confirmed architecture

Source: GGUF metadata of `ggml-org/Qwen4-35B-A3B-Q4_K_M.gguf` (36,007,915,136 bytes,
downloaded 2026-12-04), parsed from the first 16 MiB (header + full tensor table, 882 tensors).
Tensor byte sum 35,996,910,080 + 11 MB metadata/alignment = file size, so the parse is complete.

## Hyperparameters (from `qwen4exp.*` keys)

| key | value |
|---|---|
| architecture | `qwen4exp` |
| block_count | 40 |
| embedding_length (hidden) | 2048 |
| attention.head_count / head_count_kv | 16 / 2 (full-attention layers) |
| attention.key_length / value_length | 256 / 256 |
| attention.full_attention_interval | 4 |
| attention.recurrent_layers | 30 of 40 (GDN; 3 of every 4) |
| attention.compress_ratios | 40 entries, `4` on full-attention layers, `0` on recurrent |
| attention.indexer | head_count 4, key_length 128, top_k 2048 |
| rope.dimension_count | 64, sections `[11,11,10,0]`, freq_base 1e7 |
| ssm.inner_size | 4096 |
| ssm.state_size | 128 |
| ssm.group_count | 16 |
| ssm.time_step_rank | 32 |
| ssm.conv_kernel | 4 |
| expert_count | 256 |
| expert_used_count | 8 |
| expert_feed_forward_length | 512 |
| expert_shared_feed_forward_length | 512 |
| hyper_connection.count | 4 |
| hyper_connection.low_rank | 256 |
| ple.ngram_size | 3 |
| ple.heads_per_ngram | 8 |
| ple.conv_kernel | 4 |
| ple.layers | `[1]` (only block 1) |
| ple.head_vocab_sizes | 16 heads, ~10 M rows each (total rows 160,003,584) |
| embedding_length_per_layer_input | 128 |
| vocab (token_embd rows) | 248320 |
| eos_token_id | 248046 |

## Engine status against this checkpoint

The math below is taken from the reference implementation (llama.cpp
`src/models/qwen4exp.cpp`, `build_hc_mix` / `build_hc_combine` / `build_ple` /
`build_layer_attn_linear` / `build_layer_ffn`), not inferred from tensor shapes.

| piece | state |
|---|---|
| GGUF header + tensor inventory | `tools/gguf2qw4.c --list/--check` |
| wide residual (hc streams) | implemented, `src/hyper.c` |
| hyper-connection mix/combine | implemented, both mixers per block + final head mixer |
| shared-expert sigmoid gate | implemented (`moe.shexp_gate`) |
| routed gate | softmax already matched the reference; no change |
| GDN L2 norm on q/k | implemented |
| GDN per-head norm + sigmoid z-gate | implemented (`gdn.norm.weight`) |
| QSA `[q\|gate]` interleave + gate | implemented (`qq_gate`) |
| QSA per-head q/k norms | implemented (`sa.q_norm`, `sa.k_norm`) |
| PLE branch | implemented (`ple_apply`), head ranges and multipliers carried in the file |
| indexer k-pooling | implemented (`idx_kpool` = compress ratio, 4:1 block pooling) |
| GGUF -> `.qw4` writer | written: `qw4-gguf2qw4 in.gguf out.qw4 [--ple]`, 964 tensors |
| rope / eps metadata | fixed: f32 keys were read through the int branch, so theta and eps were 0 |

Testable today without the real weights: `qw4-mkfixture out.qw4 hc q8` emits
the released layout in miniature (117 tensors: 4 residual streams, both mixers,
the shared gate, the fused q|gate projection, per-head norms and the PLE
tensors), and the forward pass runs on it deterministically.

## What is checked, and what is not

Checked against the released file or the reference source:

- the tokenizer: `__vocab` round-trips and "The capital of France is" encodes to
  `The | capital | of | France | is`, with the embedding row matching the file
  byte for byte;
- rope and `rms_eps` now carry the values from the checkpoint (they were 0);
- `build_hc_mix` / `build_hc_combine`, `build_ple`, `build_layer_attn_linear`
  and the delta rule in `delta-net-base.cpp` were compared line by line with the
  reference, which is where the four forward bugs below were found.

Fixed after the first real generation, each found by comparing the engine with
that source rather than by tuning:

1. **No rotary at all.** f32 metadata was parsed through the int branch, so
   `rope_theta` and `rms_eps` were written as 0.
2. **GDN conv saw only zeros.** The history buffer was filled after the conv and
   with the post-conv value, so `silu(0)=0` made `v=0`, the delta-rule state
   stayed exactly zero and all 30 linear layers emitted exactly 0.0.
3. **GDN decay inverted.** The checkpoint stores `ssm_a` as `-exp(A_log)`; the
   engine exponentiated it again, turning fast decay into none.
4. **GDN q unscaled.** The delta rule scales `q` by `1/sqrt(dk)` after the L2
   norm; without it every linear layer wrote ~11x too much into the residual.
5. **PLE gated value dropped (and later misremembered as "injected twice").**
   The reference adds both terms: `output = gated_value +
   silu(conv(normed gated_value))` (HF `Qwen4MoeTextPLELayer.forward`;
   llama.cpp qwen4exp returns `hidden + gated + conv_out`). The engine
   originally added only the conv term. Corrected 2026-12-06 after the
   BF16-sourced container exposed it; every pre-fix ppcheck/NLL baseline
   was measured with the term missing (see docs/experiments.md).

6. **Wrong key head per value head.** With 16 key heads and 32 value heads the
   delta rule has to choose a pairing. The engine paired value head `h` with key
   head `h / 2`, the HF `repeat_interleave` idiom; `llama.cpp` broadcasts with
   `ggml_repeat`, which tiles the head axis, so the pairing is `h % 16`. That one
   index was the difference between prompt echo and output: "The capital of
   France is" went from "capital of capital of ..." to "Paris.", and "One two
   three four" from fragments to "five six seven eight nine ten".

   The container-side half of that fix, found 2026-12-06: HF stores v heads
   grouped by k head (`[G0_v0, G0_v1, G1_v0, ...]`), so an HF-sourced
   container must reorder v heads to tiled order at conversion
   (`safetensors2qw4.c` now does, for v/z/a/b rows, A_log/dt_bias, conv
   v-channels and out_proj columns), exactly as llama.cpp's conversion
   does for GGUF. Skipping the reorder left 15 of 16 value heads reading
   the wrong key again, by the opposite route.

That last fix is what made the model work. It writes fluent, on-topic English
now, and it is a reminder that the pairing choice is not cosmetic: 15 of 16
value heads were reading the wrong key, which is enough to destroy the
representation while leaving single-token statistics intact.

Still open:

1. **No numeric parity against the reference.** Nothing is compared
   logit-for-logit with llama.cpp; every fix so far came from reading the source
   and testing a hypothesis end to end. A per-layer numeric reference for one
   block would catch the next class of bug faster.
2. **Generation drifts into repetition.** Some prompts run long and coherent
   (a lighthouse story continues in character for a sentence or two), others
   collapse into repeated fragments after the first good token. No sampling or
   context tuning has been tried against this yet, and the checkpoint has not
   been run under its chat template.
3. **The expert cache still does not pay.** It was fixed (a bug clamped every
   layer to 6 slabs; with correct sizing it reports 52.9% hit and 4.16 GB read
   over 8 tokens -- the 97.8% this line used to carry counted every prefetched
   slab as a hit) and it is still a net loss on this box: A/B over
   interleaved runs gave 2.93–3.04 tok/s with the cache against 3.81–3.98 without,
   because the page cache already holds the hot set. It remains opt-in
   (`--expert-cache <mb>`), default off.

## Byte accounting (the GGUF source; container numbers after it)

| group | GB | % |
|---|---|---|
| `per_layer_token_embd` (PLE, Q5_0) | 14.080 | 39.1 |
| `ffn_gate_exps` (Q4_K) | 6.040 | 16.8 |
| `ffn_up_exps` (Q4_K) | 6.040 | 16.8 |
| `ffn_down_exps` (Q6_K) | 7.424 | 20.6 |
| everything else (dense) | 2.413 | 6.7 |
| **total** | **35.997** | |

By dtype: Q4_K 15.97 GB, Q5_0 14.08 GB, Q6_K 5.13 GB, BF16 0.72 GB, F32 0.09 GB.

The container the engine actually runs (`build/qwen4-q4-ple.qw4`, 47,075 MB,
964 tensors) is distributed differently, because the converter re-quantises
rather than copying blocks: **PLE table Q8 21.5 GB (47%)**, routed experts 21.2 GB
(Q4 gate/up, Q8 down, 46%), dense + Q8 output head + embeddings 3.2 GB (7%). The
PLE table is nearly half the file yet costs almost no bandwidth — 16 rows per
token — so it occupies page-cache space without moving bytes.

Resident set that must be in RAM: ~2.4 GB (dense) — fits in 15.6 GB with room for the
expert cache. PLE and experts stream from SSD.

## Per-token I/O budget (the number that decides tok/s)

- One expert slice in the **container**: gate 2048×512 Q4 = 0.625 MB, up 0.625 MB,
  down 512×2048 Q8 = 1.125 MB → **2.43 MB** (the GGUF's Q6_K down is 2.04 MB).
- 8 experts × 40 layers = 320 slices → **~777 MB of expert reads per token**.
- Dense weights + Q8 head: 714 MB of attention/GDN projections plus the 545 MB
  output head, both read every token → **~1.2 GB**.
- Measured split of a decode step at 8 threads, ctx 128: MoE 163 ms, attention
  89 ms, head 22 ms, hyper-connections 1 ms. ~2 GB moves per token at 4.4 tok/s,
  so the run is memory-path bound; the q4 dot bench reaches 106 GFLOP/s and the
  pass runs at 33.
- PLE costs a few KB of reads per token (16 rows of 128 values), whatever its
  21.5 GB footprint costs in page-cache space: 160,003,584 rows x 128 values,
  which is far more rows than the vocabulary.

## Routing consequence

Expert routing is per-layer per-token over 256 experts. Cache policy must be
frequency + LRU over 40 separate 256-entry tables (already what `moe_cache.c` does),
sized from free RAM after the 2.4 GB dense set.
