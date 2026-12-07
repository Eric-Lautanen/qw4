/* Shared .qw4 container writer for the converters.
 *
 * One place that can get the on-disk layout wrong: the 48-byte header, the
 * 128-byte tensor directory, 64-byte alignment of every tensor, and the two
 * trailing tokenizer blobs (__vocab, __merges). Both converters (gguf2qw4
 * and safetensors2qw4) go through here and through qw4.h's QT_* enum, so
 * the format has a single definition (see src/container.c for the reader).
 *
 * Usage: describe every output tensor up front (name, dtype, cols, rows),
 * open with the metadata text and the two blob sizes, then stream tensor
 * data in plan order: qw4out_next() pads to the next tensor's offset,
 * qw4out_write() appends bytes. Call qw4out_next() before the first tensor,
 * between tensors, before each blob, and once at the end.
 */
#ifndef QW4OUT_H
#define QW4OUT_H

#include "qw4.h"

#include <stddef.h>
#include <stdint.h>

typedef struct {
    const char *name;   /* at most 71 chars (QW4_NAME_MAX - 1) */
    int         dtype;  /* QT_F32 / QT_Q8 / QT_Q4 */
    uint32_t    cols;   /* input features per row; % 32 == 0 for q4/q8 */
    uint64_t    rows;   /* output features */
} qw4out_tensor;

typedef struct qw4out qw4out;

/* bytes for one row of `cols` values at `dtype`; 0 if cols is not divisible
 * by the block size (a plan bug the loader would refuse anyway) */
uint64_t qw4out_row_bytes(int dtype, uint32_t cols);
uint64_t qw4out_tensor_bytes(int dtype, uint32_t cols, uint64_t rows);

/* quantise one row of f32 into container form (the exact requantisation
 * rules gguf2qw4 has always used; shared so the two converters cannot
 * drift apart on what "q4" means) */
void qw4out_requant_row(uint8_t *dst, const float *src, int cols, int dtype);

/* same, but returns -1 if any input is non-finite (NaN/Inf would take the
 * (int) cast into UB and silently write garbage) or the dtype has no
 * requantiser. Converters should use this and abort naming the tensor. */
int qw4out_requant_row_checked(uint8_t *dst, const float *src, int cols, int dtype);

/* f16-scale accounting for QT_Q8H/QT_Q4H blocks (converter evidence):
 * zero blocks (amax==0, stored scale 0), scales that rounded to zero from
 * a nonzero ideal (must be 0; the converter aborts on any), subnormal
 * stored scales, exactly-representable scales, and min/max stored scale
 * over nonzero blocks. Reset at conversion start; print at the end. */
void     qw4out_scale_stats_reset(void);
uint64_t qw4out_scale_round0_nonzero(void);
void     qw4out_print_scale_stats(void);

/* create/truncate the file, write header + metadata + directory.
 * vocab_bytes/merges_bytes are the exact blob sizes (0 allowed only if the
 * caller writes empty blobs). Returns NULL on any error (bad plan, bad
 * name length, I/O failure). */
qw4out *qw4out_open(const char *path, const char *meta, size_t meta_len,
                    const qw4out_tensor *tensors, int ntensors,
                    uint64_t vocab_bytes, uint64_t merges_bytes);

/* same, with an explicit container version (QW4_VERSION_F16 for f16-scale
 * dtypes); qw4out_open is the v1 spelling */
qw4out *qw4out_open_ex(const char *path, const char *meta, size_t meta_len,
                       const qw4out_tensor *tensors, int ntensors,
                       uint64_t vocab_bytes, uint64_t merges_bytes,
                       uint32_t version);

/* pad with zeros to the next tensor/blob offset and advance to it */
int qw4out_next(qw4out *w);
/* append bytes at the current position (call after qw4out_next) */
int qw4out_write(qw4out *w, const void *buf, size_t n);
int qw4out_write_u32(qw4out *w, uint32_t v);

/* the layout qw4out_open() would produce, without writing anything:
 * offsets_out (ntensors+2 entries) and data_off filled when non-NULL.
 * Returns the file size. Used by --verify to check a written container
 * against its plan. */
uint64_t qw4out_layout(const qw4out_tensor *tensors, int ntensors,
                       size_t meta_len, uint64_t vocab_bytes,
                       uint64_t merges_bytes, uint64_t *offsets_out,
                       uint64_t *data_off_out);

/* planned offset of tensor i (i == ntensors: __vocab; ntensors+1: __merges) */
uint64_t qw4out_offset(const qw4out *w, int tensor_idx);
uint64_t qw4out_file_size(const qw4out *w);

/* pad to file size, flush, close. 0 on success, -1 on any failure. */
int qw4out_close(qw4out *w);

#endif /* QW4OUT_H */
