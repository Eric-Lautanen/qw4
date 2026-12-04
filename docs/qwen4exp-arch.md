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

## What the engine currently does not implement

1. **Hyper-connections** — the residual stream is 4 × hidden (8192) wide, not 2048:
   `hc_attn_up` 256×8192, `hc_attn_down_inject` 8192×260, `hc_attn_norm` 8192, and the same
   trio for FFN, on **every** block, plus a global `output_hc_{up,down,norm}` mixer at the end.
   There are no `attn_norm`/`ffn_norm` tensors — the `hc_*_norm` weights replace them.
2. **PLE (per-layer embedding / engram)** — block 1 only: `per_layer_token_embd` (128 × 160 M,
   Q5_0), `ple_key` 2048×8192, `ple_value` 2048×2048, `ple_conv1d` 4×8192, three norms.
   3-gram lookup, 8 of 16 heads, multiplied by `ple.layer_multipliers`.
3. **Sigmoid MoE gate** — `ffn_gate_inp` + `ffn_gate_inp_shexp`; gate is sigmoid (not softmax)
   and the shared expert has its own scalar gate.
4. **Attention compression** — `compress_ratios = 4` on the 10 full-attention layers.
5. **Fused QKV** — recurrent layers ship a single `attn_qkv_gate` (2048×12288: q, k, v, z).
6. **GGUF container support** — dtypes Q4_K (144 B/256), Q6_K (210 B/256), Q5_0 (22 B/32),
   BF16, F32. Our kernels today are F32/Q8_0/Q4_0-shaped.

## Byte accounting (why this quant suits the expert cache)

| group | GB | % |
|---|---|---|
| `per_layer_token_embd` (PLE, Q5_0) | 14.080 | 39.1 |
| `ffn_gate_exps` (Q4_K) | 6.040 | 16.8 |
| `ffn_up_exps` (Q4_K) | 6.040 | 16.8 |
| `ffn_down_exps` (Q6_K) | 7.424 | 20.6 |
| everything else (dense) | 2.413 | 6.7 |
| **total** | **35.997** | |

By dtype: Q4_K 15.97 GB, Q5_0 14.08 GB, Q6_K 5.13 GB, BF16 0.72 GB, F32 0.09 GB.

Resident set that must be in RAM: ~2.4 GB (dense) — fits in 15.6 GB with room for the
expert cache. PLE and experts stream from SSD.

## Per-token I/O budget (the number that decides tok/s)

- One expert slice per layer: gate 2048×512 Q4_K = 0.590 MB, up 0.590 MB,
  down 512×2048 Q6_K = 0.860 MB → **2.04 MB**.
- 8 experts × 40 layers = 320 slices → **~653 MB of expert reads per token**.
- At 3 GB/s NVMe ≈ 0.22 s/token (4.6 tok/s); at 7 GB/s ≈ 0.09 s/token (10 tok/s);
  with the expert cache hitting (2 resident experts of 8 measured 92.8% before) the
  unique-expert misses fall and throughput rises toward compute limits.
- PLE is negligible: 3-gram × 8 heads × 128 dims = a few KB per token, so it can live on
  disk permanently and never enter the arena.

## Routing consequence

Expert routing is per-layer per-token over 256 experts. Cache policy must be
frequency + LRU over 40 separate 256-entry tables (already what `moe_cache.c` does),
sized from free RAM after the 2.4 GB dense set.
