/* QW4 - a portable inference engine specialised for Qwen4-35B-A3B.
 *
 * Layout of the model this engine implements (from the published model card):
 *   40 layers = 10 x ( 3 x (Gated DeltaNet -> MoE) , 1 x (Qwen Sparse Attn -> MoE) )
 *   hidden 2048, vocab 248320, 1M native context,
 *   GDN: 16 QK heads / 32 V heads, head_dim 128
 *   QSA: 16 Q heads / 2 KV heads, head_dim 256, rope over 64 dims,
 *        indexer: 4 Q heads / 1 shared K head, dim 128, budget 512 blocks (2048 tokens)
 *   MoE: 256 experts, top-8 + 1 shared, intermediate 512
 *   optional gated residual: 4 branches, rank 256
 *   optional n-gram embedding table applied at layer 2 (16 rows per token)
 */
#ifndef QW4_H
#define QW4_H

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h> /* qw4_half_to_f32 below */

#define QW4_MAGIC0 'Q'
#define QW4_VERSION 1      /* default emit version (f32 scales) */
#define QW4_VERSION_F16 2  /* f16-scale blocks (QT_Q8H/QT_Q4H); loader accepts 1 and 2 */
#define QW4_NAME_MAX 72
#define QW4_MAX_DIMS 4

/* storage types inside the container */
enum { QT_F32 = 0, QT_Q8 = 1, QT_Q4 = 2, QT_F16 = 3, QT_RAW = 4, QT_Q8H = 5, QT_Q4H = 6 };

/* Q8 block: fp32 scale + 32 int8       (36 bytes) */
#define QT_Q8_BLOCK 32
#define QT_Q8_BYTES 36
/* Q4 block: fp32 scale + 16 packed u8  (20 bytes); elem j = low nibble,
 * elem j+16 = high nibble of byte j (same convention as ggml Q4_0) */
#define QT_Q4_BLOCK 32
#define QT_Q4_BYTES 20
/* f16-scale blocks (container v2): fp16 scale + payload, same quantisers.
 * 34 bytes = 8.5 bpw, 18 bytes = 4.5 bpw. */
#define QT_Q8H_BYTES 34
#define QT_Q4H_BYTES 18

/* fp16 -> fp32 widening: the single definition of the f16 bit format for
 * QT_F16 values and f16 block scales (kernels, container, converters). */
static inline float qw4_half_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    int32_t e2 = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FFu, bits;
    float f;
    if (e2 == 0) {
        if (mant == 0) bits = sign;
        else {
            e2 = 1;
            while (!(mant & 0x400u)) { mant <<= 1; e2--; }
            mant &= 0x3FFu;
            bits = sign | ((uint32_t)(e2 + 112) << 23) | (mant << 13);
        }
    } else if (e2 == 31) bits = sign | 0x7F800000u | (mant << 13);
    else bits = sign | ((uint32_t)(e2 + 112) << 23) | (mant << 13);
    memcpy(&f, &bits, 4);
    return f;
}

typedef struct {
    char     name[QW4_NAME_MAX];
    uint32_t dtype;
    uint32_t ndim;
    uint64_t shape[QW4_MAX_DIMS];
    uint64_t offset;   /* relative to the start of the file */
    uint64_t nbytes;
} qw4_tensor_hdr;

/* On disk container header, fixed 48 bytes, little endian. */
typedef struct {
    char     magic[4];      /* "QW4C" */
    uint32_t version;
    uint32_t n_tensors;
    uint32_t hdr_bytes;     /* sizeof(qw4_tensor_hdr) == 128 */
    uint64_t meta_len;
    uint64_t meta_off;
    uint64_t tensor_hdr_off;
    uint64_t data_off;
} qw4_disk_hdr;

/* a weight matrix as the engine sees it */
typedef struct {
    const uint8_t *p;
    uint32_t dtype;
    int rows, cols;    /* rows = output features, cols = input features */
    uint64_t off;      /* byte offset of row 0 inside the model file */
} qw4_mat;

typedef struct {
    int   n_layer;
    int   n_embd, vocab;
    int   n_gdn_qk_heads, n_gdn_v_heads, gdn_head_dim, gdn_conv;
    int   n_q_heads, n_kv_heads, head_dim, rope_dim;
    int   idx_heads, idx_head_dim;
    float rope_theta;
    int   sparse_block, sparse_budget;
    int   n_expert, n_expert_used, n_shared_expert, moe_ff;
    int   ngram_layer, ngram_rows;
    int   gr_branches, gr_rank;
    float rms_eps;
    int   ctx_max;

    /* qwen4exp: the residual is hc parallel streams of n_embd, mixed by a
     * low-rank gated projection instead of layer norms. hc == 0 means the
     * older single-stream layout (the toy fixture and every model built
     * before the released checkpoint). */
    int   hc, hc_rank;
    /* per-layer n-gram embedding branch, on one layer only */
    int   ple_layer, ple_ngram, ple_heads, ple_head_dim;
    /* wq holds [q | gate] interleaved per head (2 x head_dim rows per head) */
    int   qq_gate;
    /* indexer keys are pooled over blocks of this many cells (0 = no pooling) */
    int   idx_kpool;
} qw4_config;

/* One hyper-connection module: grouped norm, low-rank down/up gate, and the
 * per-stream scatter weights. The down and inject rows live in one matrix
 * (rows 0..rank-1 then rows rank..rank+hc-1), exactly as the released file
 * stores them, so nothing needs to be re-cut at load. */
typedef struct {
    const float *norm;   /* [hc * n_embd], gamma per stream */
    qw4_mat up;          /* [hc*n_embd] rows x rank cols */
    qw4_mat down_inject; /* rank+hc rows x [hc*n_embd] cols */
} qw4_hc;

typedef struct {
    const float *attn_norm, *ffn_norm;   /* NULL when the model uses hc_* instead */
    int is_linear;                       /* 1 = Gated DeltaNet, 0 = sparse attention */

    /* qwen4exp residual plumbing: two mixers per block, no layer norms */
    qw4_hc hc_attn, hc_ffn;
    const float *sh_gate_inp;            /* shared expert scalar gate, [n_embd] */

    /* PLE branch, present on cfg.ple_layer only */
    qw4_mat  ple_key, ple_value;
    const float *ple_norm_key, *ple_norm_query, *ple_norm_conv, *ple_conv1d;

    /* GDN */
    qw4_mat qk;                          /* [(qk_heads+v_heads? no) qk_heads*d] x n_embd */
    qw4_mat v;
    qw4_mat a, b, z, out;
    const float *conv_w; int conv_len, conv_ch;
    const float *dt_bias, *alog;
    const float *gdn_norm;               /* per v-head rms norm, gdn_head_dim wide */

    /* QSA */
    qw4_mat wq, wkv, wo;
    qw4_mat wq_idx, wk_idx;
    const float *sa_qnorm, *sa_knorm;    /* per-head rms norms, head_dim wide */

    /* MoE */
    qw4_mat router, sh_gate, sh_up, sh_down;
    qw4_mat e_gate, e_up, e_down;

    /* gated residual (optional) */
    qw4_mat gr_u, gr_v, gr_g;
} qw4_layer;

typedef struct qw4_model {
    qw4_config cfg;
    uint8_t *map;
    size_t   map_size;
    int      owns_map;
    qw4_tensor_hdr *tensors;
    int      n_tensors;

    qw4_mat  tok_embd, lm_head, out_norm;
    qw4_mat  ngram;
    int      pinned_mb;                  /* hot weights copied out of the mapping */
    uint64_t ngram_vocab;

    /* final hyper-connection mixer; it replaces the output norm */
    qw4_hc   hc_head;

    /* PLE table: [ple_heads * ple_head_dim] rows of ple_head_dim, gathered by
     * n-gram hash. Kept out of the arena: a token reads a few rows. */
    qw4_mat  ple_table;
    int      ple_n_heads;
    uint64_t ple_mult[8];                /* per n-gram position */
    uint64_t *ple_off, *ple_size;         /* per head row range */

    qw4_layer *layers;

    /* tokenizer blobs (raw) */
    const uint8_t *vocab_blob; size_t vocab_blob_len;
    const uint8_t *merge_blob; size_t merge_blob_len;
    uint32_t token_eos, token_bos, token_im_start, token_im_end;

    char *meta; size_t meta_len;
    char path[1024];
} qw4_model;

/* ---- model / container ------------------------------------------------- */
int  qw4_model_load(const char *path, qw4_model *m, char *err, size_t errlen);
int  qw4_model_pin_hot(qw4_model *m);   /* copy the every-token weights into RAM */
void qw4_model_free(qw4_model *m);
const qw4_tensor_hdr *qw4_tensor_find(const qw4_model *m, const char *name);
void qw4_matvec(float *out, const qw4_mat *mat, const float *x);
void qw4_matvec_ex(float *out, const qw4_mat *mat, const float *x, int row0, int row1);

/* Optional accelerator hook. The GPU backend installs one of these when it has
 * a device and can serve the tensor's dtype; returning 0 means "not mine", and
 * the caller runs the CPU kernel. Stays NULL when no GPU source is compiled in,
 * so containers never depend on the backend being present. */
typedef int (*qw4_accel_mv_fn)(float *out, const qw4_mat *mat, const float *x, int row0, int row1);
extern qw4_accel_mv_fn qw4_accel_mv;

/* ---- inference --------------------------------------------------------- */
typedef struct qw4_state qw4_state;

qw4_state *qw4_state_new(const qw4_model *m, int n_threads, int n_ctx, char *err, size_t errlen);
void       qw4_state_free(qw4_state *s);
int        qw4_reset(qw4_state *s);
/* feed one token, returns 0; logits (vocab floats) available through qw4_logits */
int        qw4_forward(qw4_state *s, int token, float **logits);
/* hand the state an expert cache of `total_slots` slabs across all layers;
 * returns slots per layer, 0 when disabled, -1 on error */
int        qw4_set_expert_cache(qw4_state *s, int total_slots, char *err, size_t errlen);
void       qw4_expert_cache_stats(const qw4_state *s, uint64_t *hits, uint64_t *misses,
                                  uint64_t *bytes_read, int *slots);
float     *qw4_logits(qw4_state *s);
int        qw4_pos(const qw4_state *s);
const int *qw4_state_hist(const qw4_state *s);
/* Prefix-state snapshot for KV/prefix reuse: saves every piece of state a
 * later prompt sharing this prefix must not recompute (hist, SA KV slices,
 * GDN S/conv, HC residual streams, PLE ring, indexer pool, logits).
 * Restore verifies the snapshot's hist equals ids[0..pos) and returns the
 * restored pos, or -1 (state then needs qw4_reset before any reuse). */
int qw4_state_snapshot(const qw4_state *s, const char *path, char *err, size_t errlen);
int qw4_state_restore(qw4_state *s, const char *path, const int *ids, int nids, char *err, size_t errlen);
/* In-memory variants (tmpfile-backed): serve keeps one prompt-end snapshot
 * per slot so a following request sharing the prefix restores by memcpy. */
int qw4_state_snapshot_mem(const qw4_state *s, uint8_t **out, size_t *outlen);
int qw4_state_restore_mem(qw4_state *s, const uint8_t *buf, size_t len, const int *ids, int nids, char *err, size_t errlen);
double     qw4_kv_bytes(const qw4_state *s);

/* ---- sampler ----------------------------------------------------------- */
typedef struct {
    float temp, top_p, min_p, presence_penalty;
    int   top_k;
    uint64_t seed;
} qw4_sampler;

void qw4_sampler_default(qw4_sampler *s, int thinking);
int  qw4_sample(const qw4_sampler *s, const float *logits, int n, const uint8_t *recent,
                uint64_t *rng);

/* ---- tokenizer --------------------------------------------------------- */
typedef struct qw4_tokenizer qw4_tokenizer;
qw4_tokenizer *qw4_tok_new(const uint8_t *vocab, size_t vocab_len,
                           const uint8_t *merges, size_t merges_len);
void qw4_tok_free(qw4_tokenizer *t);
int  qw4_tok_count(const qw4_tokenizer *t);
/* returns number of tokens written, or -1 */
int  qw4_tok_encode(const qw4_tokenizer *t, const char *text, int *out, int out_cap);
/* returns bytes written (not nul terminated), or -1 */
int  qw4_tok_decode(const qw4_tokenizer *t, const int *ids, int n, char *out, int out_cap);

/* ---- kernels ----------------------------------------------------------- */
typedef struct {
    float (*dot_f32)(const float *, const float *, int);
    float (*dot_q8)(const float *, const void *, int);
    float (*dot_q4)(const float *, const void *, int);
    float (*dot_q8h)(const float *, const void *, int); /* f16-scale blocks */
    float (*dot_q4h)(const float *, const void *, int);
    float (*dot_f16)(const float *, const uint16_t *, int); /* fp16 KV rows */
    void  (*vaxpy_f16)(float *, float, const uint16_t *, int);
    void  (*rmsnorm)(float *, const float *, const float *, int, float);
    void  (*vec_add)(float *, const float *, int);
    void  (*vec_scale)(float *, float, int);
    /* in place, one element at a time: y = 1/(1+exp(-x)) and y = x/(1+exp(-x)).
     * These are the two functions the hyper-connection mix and the GDN conv
     * apply to every element of their streams; they were the largest serial
     * stretch left in a token that is not a dot product. */
    void  (*vec_sigmoid)(float *, int);
    void  (*vec_silu)(float *, int);
    /* dst[i] += s * src[i]: the delta rule's state update and the residual
     * combine are both this, and both were scalar C in the token path. */
    void  (*vec_axpy)(float *, float, const float *, int);
    const char *isa;
} qw4_kernels;

extern qw4_kernels g_kern;
void qw4_kernels_init(void);
/* force one rung of the ladder ("scalar", "sse2", "avx2", "avx2+fma",
 * "avx512"); -1 when that rung is not available on this machine */
int  qw4_kernels_select(const char *isa);
/* compare every available tier against the scalar reference; returns the
 * number of failures */
int  qw4_selftest_tiers(void);

float qw4_dot_f32_scalar(const float *a, const float *b, int n);
float qw4_dot_q8_scalar(const float *a, const void *blk, int n);
float qw4_dot_q4_scalar(const float *a, const void *blk, int n);
float qw4_dot_q8h_scalar(const float *a, const void *blk, int n);
float qw4_dot_q4h_scalar(const float *a, const void *blk, int n);
float qw4_dot_f16_scalar(const float *a, const uint16_t *b, int n);
void  qw4_vaxpy_f16_scalar(float *out, float w, const uint16_t *v, int n);
void  qw4_rmsnorm_scalar(float *out, const float *in, const float *w, int n, float eps);
void  qw4_vec_add_scalar(float *dst, const float *src, int n);
void  qw4_rmsnorm_avx2(float *out, const float *in, const float *w, int n, float eps);
void  qw4_rmsnorm_neon(float *out, const float *in, const float *w, int n, float eps);
void  qw4_vec_scale_scalar(float *x, float s, int n);
void  qw4_vec_sigmoid_scalar(float *x, int n);
void  qw4_vec_silu_scalar(float *x, int n);
void  qw4_vec_axpy_scalar(float *dst, float s, const float *src, int n);

float qw4_dot_f32_avx2(const float *a, const float *b, int n);
float qw4_dot_q8_avx2(const float *a, const void *blk, int n);
float qw4_dot_q4_avx2(const float *a, const void *blk, int n);
float qw4_dot_q8h_avx2(const float *a, const void *blk, int n);
float qw4_dot_q4h_avx2(const float *a, const void *blk, int n);
float qw4_dot_f16_avx2(const float *a, const uint16_t *b, int n);
void  qw4_vaxpy_f16_avx2(float *out, float w, const uint16_t *v, int n);
void  qw4_vec_add_avx2(float *dst, const float *src, int n);
void  qw4_vec_scale_avx2(float *x, float s, int n);
void  qw4_vec_sigmoid_avx2(float *x, int n);
void  qw4_vec_silu_avx2(float *x, int n);
void  qw4_vec_axpy_avx2(float *dst, float s, const float *src, int n);

float qw4_dot_f32_avx512(const float *a, const float *b, int n);
float qw4_dot_q8_avx512(const float *a, const void *blk, int n);
float qw4_dot_q4_avx512(const float *a, const void *blk, int n);
float qw4_dot_q8h_avx512(const float *a, const void *blk, int n);
float qw4_dot_q4h_avx512(const float *a, const void *blk, int n);
float qw4_dot_f16_avx512(const float *a, const uint16_t *b, int n);
void  qw4_vaxpy_f16_avx512(float *out, float w, const uint16_t *v, int n);

/* Fallback rungs of the x86 ladder. The SSE2 set is the x86-64 baseline, so
 * it is what a pre-2013 machine or a VM without AVX2 gets instead of scalar
 * C. The nofma set is AVX2 width without a fused multiply-add, for a CPU that
 * has AVX2 but not FMA3. */
float qw4_dot_f32_sse2(const float *a, const float *b, int n);
float qw4_dot_q8_sse2(const float *a, const void *blk, int n);
float qw4_dot_q4_sse2(const float *a, const void *blk, int n);
void  qw4_rmsnorm_sse2(float *out, const float *in, const float *w, int n, float eps);
void  qw4_vec_add_sse2(float *dst, const float *src, int n);
void  qw4_vec_scale_sse2(float *x, float s, int n);
void  qw4_vec_sigmoid_sse2(float *x, int n);
void  qw4_vec_silu_sse2(float *x, int n);
void  qw4_vec_axpy_sse2(float *dst, float s, const float *src, int n);

float qw4_dot_f32_avx2_nofma(const float *a, const float *b, int n);
float qw4_dot_q8_avx2_nofma(const float *a, const void *blk, int n);
float qw4_dot_q4_avx2_nofma(const float *a, const void *blk, int n);
float qw4_dot_q8h_avx2_nofma(const float *a, const void *blk, int n);
float qw4_dot_q4h_avx2_nofma(const float *a, const void *blk, int n);
float qw4_dot_f16_avx2_nofma(const float *a, const uint16_t *b, int n);
void  qw4_vaxpy_f16_avx2_nofma(float *out, float w, const uint16_t *v, int n);
void  qw4_rmsnorm_avx2_nofma(float *out, const float *in, const float *w, int n, float eps);

float qw4_dot_f32_neon(const float *a, const float *b, int n);
float qw4_dot_q8_neon(const float *a, const void *blk, int n);
float qw4_dot_q4_neon(const float *a, const void *blk, int n);
void  qw4_vec_add_neon(float *dst, const float *src, int n);
void  qw4_vec_scale_neon(float *x, float s, int n);
void  qw4_vec_sigmoid_neon(float *x, int n);
void  qw4_vec_silu_neon(float *x, int n);
void  qw4_vec_axpy_neon(float *dst, float s, const float *src, int n);

/* ---- hyper-connections (src/hyper.c) ------------------------------------
 * Mixed in at the top of every block: the wide residual is normed per stream,
 * gated by a low-rank sigmoid projection, and collapsed by a plain mean. The
 * block output then goes back into every stream scaled by its own inject
 * weight, so `res` stays hc streams wide for the whole model. */
/* floats a caller must give qw4_hc_mix as scratch */
size_t qw4_hc_scratch_floats(int n_embd, int n_stream, int rank);
void qw4_hc_mix(float *mixed, float *inject, const float *res, const qw4_hc *hc,
                int n_embd, int n_stream, float eps, float *scratch);
void qw4_hc_combine(float *res, const float *delta, const float *inject,
                    int n_embd, int n_stream);
/* Reference implementation of the same two functions, plain loops and no
 * kernels, plus a selftest that compares the two. */
void qw4_hc_mix_ref(float *mixed, float *inject, const float *res, const qw4_hc *hc,
                    int n_embd, int n_stream, float eps, float *scratch);
void qw4_hc_combine_ref(float *res, const float *delta, const float *inject,
                        int n_embd, int n_stream);
int  qw4_hc_selftest(void);

/* The prefill instrument prints MiB/token beside GiB/s; the two must be one
 * rate in one unit. Exposed so selftest can prove it, not just the print path. */
int  qw4_moe_units_ok(double mib_per_token, double ms_per_token, double gib_per_s);

/* ---- expert cache -------------------------------------------------------
 * When the model is larger than RAM, mapping it and letting the OS page in
 * whatever it likes is the slowest possible policy: every token touches a new
 * random set of experts and the page cache thrashes. This keeps a fixed
 * working set of expert slabs in a private arena, reads misses straight from
 * the file with parallel pread (bypassing the page cache churn), and evicts by
 * routing frequency with LRU as the tie break. */
typedef struct qw4_ecache qw4_ecache;

qw4_ecache *qw4_ecache_new(const char *path, const qw4_mat *gate, const qw4_mat *up,
                           const qw4_mat *down, int n_expert, int slots,
                           char *err, size_t errlen);
void qw4_ecache_free(qw4_ecache *c);
/* 1 when the three mats point at the resident copy of this expert */
int  qw4_ecache_get(qw4_ecache *c, int expert, qw4_mat *gate, qw4_mat *up, qw4_mat *down);
int  qw4_ecache_prefetch(qw4_ecache *c, int n, const int *experts);
void qw4_ecache_stats(const qw4_ecache *c, uint64_t *hits, uint64_t *misses,
                      uint64_t *bytes_read, int *slots);
/* how many slots a megabyte budget buys for this layer's experts */
int  qw4_ecache_slots_for_mb(const qw4_mat *gate, const qw4_mat *up,
                             const qw4_mat *down, int n_expert, int mb);

/* ---- dequant helpers --------------------------------------------------- */
void  qw4_dequant_row(float *dst, const qw4_mat *m, int row);
float qw4_row_dot(const float *x, const qw4_mat *m, int row);

/* ---- hardware ---------------------------------------------------------- */
typedef struct {
    char cpu_brand[64];
    int  n_physical, n_logical;
    int  has_avx2, has_fma, has_avx512f, has_avx512bw, has_neon, has_sve;
    int  has_avx512_vnni;   /* AVX512_VNNI: 8-bit dot in one instruction */
    int  l1_kb, l2_kb, l3_kb;
    uint64_t ram_total_mb, ram_avail_mb;
    uint64_t disk_read_mbps;
    int  gpu_present;
    char gpu_name[96];
    uint64_t gpu_vram_mb;
    const char *os, *arch;
} qw4_hw;

void qw4_hw_probe(qw4_hw *hw, const char *model_path);
void qw4_hw_print(const qw4_hw *hw, FILE *f);
/* 1 when the device has enough memory of its own for the offload to be worth
 * offering. Decides what is offered; it is not a speed claim. */
int  qw4_hw_gpu_useful(const qw4_hw *hw);
/* Run the stack without the 545 MB output projection (prefill tokens that are
 * never sampled). Use qw4_forward for the token whose logits you need. */
int  qw4_forward_prefill(qw4_state *s, int token);
/* Layer-major prefill: route a chunk of prompt tokens, then run the MoE expert
 * by expert so each slab is read once per chunk instead of once per token.
 * Returns the number of tokens consumed, or -1 if the path cannot run here. */
int  qw4_prefill_batch(qw4_state *s, const int *ids, int n, int batch);
/* Apply one weight row to n activations while the row is still in L1. */
void qw4_matvec_multi(float *out, size_t out_stride, const qw4_mat *mat,
                      const float *x, size_t x_stride, int n, int row0, int row1);
/* Hand the load-time GPU decision to the offload backend (see gpu_accel.c). */
void qw4_gpu_accel_auto(int on);

/* ---- plan -------------------------------------------------------------- */
typedef struct {
    int   threads;
    int   n_ctx;
    int   use_ngram;
    int   prefer_dtype;      /* QT_F32 / QT_Q8 / QT_Q4 */
    int   mmap_weights;
    int   kv_f16;
    int   expert_cache_mb;
    int   use_gpu;           /* 1 when the probe says the offload is worth offering */
    char  notes[1024];
} qw4_plan;

void qw4_plan_make(const qw4_hw *hw, const qw4_model *m, uint64_t file_bytes, qw4_plan *p);
void qw4_plan_print(const qw4_plan *p, FILE *f);

/* ---- platform ---------------------------------------------------------- */
typedef void (*qw4_task_fn)(void *ctx, int task);
int   qw4_pool_init(int nthreads);
int   qw4_pool_threads(void);
void  qw4_parallel_for(int ntasks, qw4_task_fn fn, void *ctx);
void  qw4_pool_shutdown(void);
double qw4_time_ms(void);

void *qw4_map_file(const char *path, size_t *size_out, int *owns);
/* ask the OS to start reading these pages now (non blocking) */
void  qw4_prefetch_mem(const void *p, size_t n);
/* Start the read for rows [row0,row1) of a mat ahead of the matvec that needs
 * them (best effort; no-op when the range is already resident). */
void  qw4_prefetch_rows(const qw4_mat *m, int row0, int row1);
/* Why the last qw4_map_file returned NULL: the failing call and the OS error.
 * A 33 GB container that will not map under commit pressure and one whose file
 * is missing are different problems and used to produce the same message. */
const char *qw4_map_error(void);
/* bytes per row for a storage type; 0 when the dtype is not a packed weight */
size_t qw4_row_bytes(const qw4_mat *m);
/* Wake many ranges at once. On Windows this is one PrefetchVirtualMemory call
 * carrying every range, instead of one syscall per expert slab, which is the
 * difference between filling the drive queue and feeding it two at a time. */
void  qw4_prefetch_many(const void *const *ptrs, const size_t *lens, int n);
/* positioned reads; parallel splits the range across the thread pool */
intptr_t qw4_fd_open(const char *path);
void  qw4_fd_close(intptr_t fd);
int   qw4_pread_at(intptr_t fd, uint64_t off, void *dst, size_t n);
int   qw4_pread_parallel(intptr_t fd, uint64_t off, void *dst, size_t n);
void  qw4_unmap_file(void *p, size_t size, int owns);
int   qw4_file_read_at(int fd, uint64_t off, void *dst, size_t n);

/* fast, allocation free math */
float qw4_expf(float x);
float qw4_sqrtf(float x);

#endif /* QW4_H */
