/* GGUF K-quant dequantisation to f32. The converter needs this before it can
 * write a .qw4 from the real Qwen4 GGUF; the inference engine never calls it. */
#ifndef QW4_GGUF_DEQUANT_H
#define QW4_GGUF_DEQUANT_H
#include <stdint.h>

#define QW4_GGUF_Q4_K_BYTES 144
#define QW4_GGUF_Q6_K_BYTES 210
#define QW4_GGUF_K_BLOCK    256

/* 256 f32 values out per block, dst must hold 256*nblocks floats. */
void qw4_gguf_dequant_q4_k(float *dst, const uint8_t *src, int nblocks);
void qw4_gguf_dequant_q6_k(float *dst, const uint8_t *src, int nblocks);
void qw4_gguf_dequant_q4_k_scalar(float *dst, const uint8_t *src, int nblocks);
void qw4_gguf_dequant_q6_k_scalar(float *dst, const uint8_t *src, int nblocks);

#endif
