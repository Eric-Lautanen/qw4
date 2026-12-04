/* GPU backend. Runtime-loaded, optional, and never required for the build.
 *
 * No OpenCL headers or SDK are used: the tiny ABI below is declared locally and
 * the library is loaded with LoadLibrary/dlopen. If it is absent, qw4_gpu_open
 * reports that and the caller keeps the CPU path. */
#ifndef QW4_GPU_H
#define QW4_GPU_H
#include <stddef.h>
#include <stdint.h>

typedef struct qw4_gpu qw4_gpu;
typedef struct qw4_gpu_buf qw4_gpu_buf;

/* 0 = ready, 1 = no usable GPU (not an error), 2 = load/init failure */
int  qw4_gpu_open(qw4_gpu **out, char *err, size_t errlen);
void qw4_gpu_close(qw4_gpu *g);
const char *qw4_gpu_name(const qw4_gpu *g);
int  qw4_gpu_cus(const qw4_gpu *g);

qw4_gpu_buf *qw4_gpu_upload_f32(qw4_gpu *g, const float *w, int rows, int cols,
                                char *err, size_t errlen);
/* Container quantised layouts: 20 bytes per 32 q4 values, 36 per 32 q8. */
qw4_gpu_buf *qw4_gpu_upload_q4(qw4_gpu *g, const uint8_t *w, int rows, int cols,
                               char *err, size_t errlen);
qw4_gpu_buf *qw4_gpu_upload_q8(qw4_gpu *g, const uint8_t *w, int rows, int cols,
                               char *err, size_t errlen);
/* out[row] = sum_col w[row][col] * x[col]. Returns 0 on success. */
int  qw4_gpu_matvec_f32(qw4_gpu *g, qw4_gpu_buf *b, const float *x, float *out,
                        char *err, size_t errlen);
int  qw4_gpu_matvec_q4(qw4_gpu *g, qw4_gpu_buf *b, const float *x, float *out,
                       char *err, size_t errlen);
int  qw4_gpu_matvec_q8(qw4_gpu *g, qw4_gpu_buf *b, const float *x, float *out,
                       char *err, size_t errlen);
void qw4_gpu_buf_free(qw4_gpu *g, qw4_gpu_buf *b);

#endif
