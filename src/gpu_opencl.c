/* Runtime-loaded OpenCL backend. No SDK, no headers, no link-time dependency.
 *
 * Why dynamic loading: the build contract is `cc` against libc only, and the
 * bottom rung of portability is "no GPU, still runs". Declaring the small part
 * of the ABI we use here and resolving it at startup satisfies both: a machine
 * with a driver gets a GPU path, a machine without one never sees the symbol.
 *
 * Constants and signatures are from Khronos CL/cl.h (Apache-2.0). */
#include "gpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

/* cl_event is an opaque pointer; only used as a NULL argument type here. */
typedef struct _cl_event *cl_event;

#if defined(_WIN32) && !defined(_WIN64)
#define QCL_CALL __stdcall
#else
#define QCL_CALL
#endif
#define QCL_CALLBACK QCL_CALL
typedef void (QCL_CALLBACK *qcl_notify)(const char *, const void *, size_t, void *);

#if defined(_WIN32)
#include <windows.h>
#define QCL_LIB "OpenCL.dll"
#define QCL_GET(lib, nm) GetProcAddress((HMODULE)(lib), nm)
#else
#include <dlfcn.h>
#define QCL_LIB "libOpenCL.so.1"
#define QCL_GET(lib, nm) dlsym((lib), nm)
#endif

typedef struct _cl_platform_id *cl_platform_id;
typedef struct _cl_device_id *cl_device_id;
typedef struct _cl_context *cl_context;
typedef struct _cl_command_queue *cl_command_queue;
typedef struct _cl_mem *cl_mem;
typedef struct _cl_program *cl_program;
typedef struct _cl_kernel *cl_kernel;
typedef unsigned int cl_uint;
typedef int cl_int;

#define CL_SUCCESS 0
#define CL_TRUE 1
#define CL_FALSE 0
#define CL_DEVICE_TYPE_GPU (1u << 2)
#define CL_DEVICE_MAX_COMPUTE_UNITS 0x1002
#define CL_DEVICE_NAME 0x102B
#define CL_MEM_READ_ONLY (1u << 2)
#define CL_MEM_WRITE_ONLY (1u << 1)
#define CL_PROGRAM_BUILD_LOG 0x1183

typedef cl_int (QCL_CALL *fn_get_platforms)(cl_uint, cl_platform_id *, cl_uint *);
typedef cl_int (QCL_CALL *fn_get_devices)(cl_platform_id, unsigned long long,
                                          cl_uint, cl_device_id *, cl_uint *);
typedef cl_int (QCL_CALL *fn_get_device_info)(cl_device_id, cl_uint, size_t,
                                              void *, size_t *);
typedef cl_context (QCL_CALL *fn_create_context)(const intptr_t *, cl_uint,
        const cl_device_id *, qcl_notify, void *, cl_int *);
typedef cl_command_queue (QCL_CALL *fn_create_queue)(cl_context, cl_device_id,
        unsigned long long, cl_int *);
typedef cl_mem (QCL_CALL *fn_create_buffer)(cl_context, unsigned long long,
        size_t, void *, cl_int *);
typedef cl_program (QCL_CALL *fn_create_program)(cl_context, cl_uint,
        const char **, const size_t *, cl_int *);
typedef cl_int (QCL_CALL *fn_build_program)(cl_program, cl_uint,
        const cl_device_id *, const char *, void (**)(cl_program, void *), void *);
typedef cl_kernel (QCL_CALL *fn_create_kernel)(cl_program, const char *, cl_int *);
typedef cl_int (QCL_CALL *fn_set_arg)(cl_kernel, cl_uint, size_t, const void *);
typedef cl_int (QCL_CALL *fn_ndrange)(cl_command_queue, cl_kernel, cl_uint,
        const size_t *, const size_t *, const size_t *, cl_uint,
        const cl_event *, cl_event *);
typedef cl_int (QCL_CALL *fn_write_buf)(cl_command_queue, cl_mem, cl_int,
        size_t, size_t, const void *, cl_uint, const cl_event *, cl_event *);
typedef cl_int (QCL_CALL *fn_read_buf)(cl_command_queue, cl_mem, cl_int,
        size_t, size_t, void *, cl_uint, const cl_event *, cl_event *);
typedef cl_int (QCL_CALL *fn_finish)(cl_command_queue);
typedef cl_int (QCL_CALL *fn_release_mem)(cl_mem);
typedef cl_int (QCL_CALL *fn_release_kernel)(cl_kernel);
typedef cl_int (QCL_CALL *fn_release_program)(cl_program);
typedef cl_int (QCL_CALL *fn_release_queue)(cl_command_queue);
typedef cl_int (QCL_CALL *fn_release_context)(cl_context);
typedef cl_int (QCL_CALL *fn_build_info)(cl_program, cl_device_id, cl_uint,
        size_t, void *, size_t *);

static const char k_matvec_f32[] =
"__kernel void qw4_matvec_f32(__global const float *w, __global const float *x,\n"
"                             __global float *y, const int cols)\n"
"{\n"
"    int row = get_global_id(0);\n"
"    const __global float *wr = w + (size_t)row * (size_t)cols;\n"
"    float sum = 0.0f;\n"
"    for (int i = 0; i < cols; ++i) sum += wr[i] * x[i];\n"
"    y[row] = sum;\n"
"}\n";

/* Container Q4: 20 bytes per 32 values (f32 scale + 16 packed nibbles,
 * dequant ((n & 15) - 8) * d). Q8: 36 bytes (f32 scale + 32 int8). */
static const char k_matvec_q4[] =
"__kernel void qw4_matvec_q4(__global const uchar *w, __global const float *x,\n"
"                            __global float *y, const int cols)\n"
"{\n"
"    int row = get_global_id(0);\n"
"    int nb = cols / 32;\n"
"    __global const uchar *wr = w + (size_t)row * (size_t)nb * 20;\n"
"    float sum = 0.0f;\n"
"    for (int b = 0; b < nb; ++b) {\n"
"        __global const uchar *blk = wr + b * 20;\n"
"        float d = *((__global const float *)blk);\n"
"        for (int i = 0; i < 16; ++i) {\n"
"            uchar q = blk[4+i];\n"
"            sum += d * ((int)(q & 15) - 8) * x[b*32+i];\n"
"            sum += d * ((int)(q >> 4) - 8) * x[b*32+16+i];\n"
"        }\n"
"    }\n"
"    y[row] = sum;\n"
"}\n";

static const char k_matvec_q8[] =
"__kernel void qw4_matvec_q8(__global const uchar *w, __global const float *x,\n"
"                            __global float *y, const int cols)\n"
"{\n"
"    int row = get_global_id(0);\n"
"    int nb = cols / 32;\n"
"    __global const uchar *wr = w + (size_t)row * (size_t)nb * 36;\n"
"    float sum = 0.0f;\n"
"    for (int b = 0; b < nb; ++b) {\n"
"        __global const uchar *blk = wr + b * 36;\n"
"        float d = *((__global const float *)blk);\n"
"        for (int i = 0; i < 32; ++i)\n"
"            sum += d * (int)((signed char)blk[4+i]) * x[b*32+i];\n"
"    }\n"
"    y[row] = sum;\n"
"}\n";

struct qw4_gpu {
    void *lib;
    cl_context ctx;
    cl_command_queue q;
    cl_device_id dev;
    cl_program prog;
    cl_kernel kn, kn_q4, kn_q8;
    cl_uint cus;
    char name[128];
    cl_mem x, y;
    int cap_cols, cap_rows;
    fn_get_platforms get_platforms;
    fn_get_devices get_devices;
    fn_get_device_info get_device_info;
    fn_create_context create_context;
    fn_create_queue create_queue;
    fn_create_buffer create_buffer;
    fn_create_program create_program;
    fn_build_program build_program;
    fn_create_kernel create_kernel;
    fn_set_arg set_arg;
    fn_ndrange ndrange;
    fn_write_buf write_buf;
    fn_read_buf read_buf;
    fn_finish finish;
    fn_release_mem release_mem;
    fn_release_kernel release_kernel;
    fn_release_program release_program;
    fn_release_queue release_queue;
    fn_release_context release_context;
    fn_build_info build_info;
};

struct qw4_gpu_buf { cl_mem w; int rows, cols; };

static void qerr(char *err, size_t n, const char *s)
{
    if (err && n) snprintf(err, n, "%s", s);
}

#define QSYM(field, symname) do { \
    void *sym = (void *)QCL_GET(g->lib, symname); \
    memcpy(&g->field, &sym, sizeof(sym)); \
    if (!g->field) { qerr(err, errlen, "OpenCL missing symbol " symname); return 2; } \
} while (0)

int qw4_gpu_open(qw4_gpu **out, char *err, size_t errlen)
{
    qw4_gpu *g = (qw4_gpu *)calloc(1, sizeof(*g));
    cl_platform_id plat = NULL;
    cl_device_id dev = NULL;
    cl_uint np = 0, nd = 0;
    cl_int st = 0;
    size_t sz = 0;
    const char *src[3];
    size_t srclen[3];

    if (!g) { qerr(err, errlen, "out of memory"); return 2; }
    *out = NULL;
    qerr(err, errlen, "");
#if defined(_WIN32)
    g->lib = (void *)LoadLibraryA(QCL_LIB);
#else
    g->lib = dlopen(QCL_LIB, RTLD_NOW);
#endif
    if (!g->lib) { qerr(err, errlen, "no OpenCL runtime (" QCL_LIB ")"); free(g); return 1; }
    QSYM(get_platforms, "clGetPlatformIDs");
    QSYM(get_devices, "clGetDeviceIDs");
    QSYM(get_device_info, "clGetDeviceInfo");
    QSYM(create_context, "clCreateContext");
    QSYM(create_queue, "clCreateCommandQueue");
    QSYM(create_buffer, "clCreateBuffer");
    QSYM(create_program, "clCreateProgramWithSource");
    QSYM(build_program, "clBuildProgram");
    QSYM(create_kernel, "clCreateKernel");
    QSYM(set_arg, "clSetKernelArg");
    QSYM(ndrange, "clEnqueueNDRangeKernel");
    QSYM(write_buf, "clEnqueueWriteBuffer");
    QSYM(read_buf, "clEnqueueReadBuffer");
    QSYM(finish, "clFinish");
    QSYM(release_mem, "clReleaseMemObject");
    QSYM(release_kernel, "clReleaseKernel");
    QSYM(release_program, "clReleaseProgram");
    QSYM(release_queue, "clReleaseCommandQueue");
    QSYM(release_context, "clReleaseContext");
    QSYM(build_info, "clGetProgramBuildInfo");

    if (g->get_platforms(1, &plat, &np) != CL_SUCCESS || !np) {
        qerr(err, errlen, "no OpenCL platform"); qw4_gpu_close(g); return 1;
    }
    if (g->get_devices(plat, CL_DEVICE_TYPE_GPU, 1, &dev, &nd) != CL_SUCCESS || !nd) {
        qerr(err, errlen, "no OpenCL GPU device"); qw4_gpu_close(g); return 1;
    }
    g->dev = dev;
    g->get_device_info(dev, CL_DEVICE_NAME, sizeof(g->name) - 1, g->name, &sz);
    if (sz < sizeof(g->name)) g->name[sz] = 0; else g->name[sizeof(g->name) - 1] = 0;
    sz = sizeof(g->cus);
    g->get_device_info(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sz, &g->cus, NULL);

    g->ctx = g->create_context(NULL, 1, &dev, NULL, NULL, &st);
    if (!g->ctx || st != CL_SUCCESS) { qerr(err, errlen, "clCreateContext failed"); qw4_gpu_close(g); return 2; }
    /* clCreateCommandQueue is deprecated but present in 1.x/2.x drivers, and
     * avoids a build-time OpenCL version dependency. */
    g->q = g->create_queue(g->ctx, dev, 0, &st);
    if (!g->q || st != CL_SUCCESS) { qerr(err, errlen, "clCreateCommandQueue failed"); qw4_gpu_close(g); return 2; }

    src[0] = k_matvec_f32; srclen[0] = strlen(k_matvec_f32);
    src[1] = k_matvec_q4;  srclen[1] = strlen(k_matvec_q4);
    src[2] = k_matvec_q8;  srclen[2] = strlen(k_matvec_q8);
    g->prog = g->create_program(g->ctx, 3, src, srclen, &st);
    if (!g->prog || st != CL_SUCCESS) { qerr(err, errlen, "clCreateProgramWithSource failed"); qw4_gpu_close(g); return 2; }
    st = g->build_program(g->prog, 1, &dev, NULL, NULL, NULL);
    if (st != CL_SUCCESS) {
        char log[512] = {0};
        g->build_info(g->prog, dev, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1, log, NULL);
        qerr(err, errlen, log[0] ? log : "kernel build failed");
        qw4_gpu_close(g); return 2;
    }
    g->kn = g->create_kernel(g->prog, "qw4_matvec_f32", &st);
    g->kn_q4 = g->create_kernel(g->prog, "qw4_matvec_q4", &st);
    g->kn_q8 = g->create_kernel(g->prog, "qw4_matvec_q8", &st);
    if (!g->kn || !g->kn_q4 || !g->kn_q8 || st != CL_SUCCESS) {
        qerr(err, errlen, "clCreateKernel failed"); qw4_gpu_close(g); return 2;
    }
    *out = g;
    return 0;
}

void qw4_gpu_close(qw4_gpu *g)
{
    if (!g) return;
    if (g->x) g->release_mem(g->x);
    if (g->y) g->release_mem(g->y);
    if (g->kn) g->release_kernel(g->kn);
    if (g->kn_q4) g->release_kernel(g->kn_q4);
    if (g->kn_q8) g->release_kernel(g->kn_q8);
    if (g->prog) g->release_program(g->prog);
    if (g->q) g->release_queue(g->q);
    if (g->ctx) g->release_context(g->ctx);
    if (g->lib) {
#if defined(_WIN32)
        FreeLibrary((HMODULE)g->lib);
#else
        dlclose(g->lib);
#endif
    }
    free(g);
}

const char *qw4_gpu_name(const qw4_gpu *g) { return g ? g->name : ""; }
int qw4_gpu_cus(const qw4_gpu *g) { return g ? (int)g->cus : 0; }

qw4_gpu_buf *qw4_gpu_upload_f32(qw4_gpu *g, const float *w, int rows, int cols,
                                char *err, size_t errlen)
{
    qw4_gpu_buf *b;
    cl_int st = 0;
    if (!g || !w || rows <= 0 || cols <= 0) { qerr(err, errlen, "bad upload arguments"); return NULL; }
    b = (qw4_gpu_buf *)calloc(1, sizeof(*b));
    if (!b) { qerr(err, errlen, "out of memory"); return NULL; }
    b->w = g->create_buffer(g->ctx, CL_MEM_READ_ONLY, (size_t)rows * cols * 4, NULL, &st);
    if (!b->w || st != CL_SUCCESS) { qerr(err, errlen, "clCreateBuffer failed"); free(b); return NULL; }
    st = g->write_buf(g->q, b->w, CL_TRUE, 0, (size_t)rows * cols * 4, w, 0, NULL, NULL);
    if (st != CL_SUCCESS) { qerr(err, errlen, "weight upload failed"); g->release_mem(b->w); free(b); return NULL; }
    b->rows = rows; b->cols = cols;
    return b;
}

int qw4_gpu_matvec_f32(qw4_gpu *g, qw4_gpu_buf *b, const float *x, float *out,
                       char *err, size_t errlen)
{
    cl_int st;
    size_t global[1];
    if (!g || !b || !x || !out) { qerr(err, errlen, "bad matvec arguments"); return 1; }
    if (b->cols > g->cap_cols || b->rows > g->cap_rows) {
        if (g->x) g->release_mem(g->x);
        if (g->y) g->release_mem(g->y);
        g->x = g->create_buffer(g->ctx, CL_MEM_READ_ONLY, (size_t)b->cols * 4, NULL, &st);
        g->y = g->create_buffer(g->ctx, CL_MEM_WRITE_ONLY, (size_t)b->rows * 4, NULL, &st);
        if (!g->x || !g->y) { qerr(err, errlen, "scratch buffer allocation failed"); return 1; }
        g->cap_cols = b->cols; g->cap_rows = b->rows;
    }
    st = g->write_buf(g->q, g->x, CL_TRUE, 0, (size_t)b->cols * 4, x, 0, NULL, NULL);
    if (st != CL_SUCCESS) { qerr(err, errlen, "activation upload failed"); return 1; }
    g->set_arg(g->kn, 0, sizeof(cl_mem), &b->w);
    g->set_arg(g->kn, 1, sizeof(cl_mem), &g->x);
    g->set_arg(g->kn, 2, sizeof(cl_mem), &g->y);
    g->set_arg(g->kn, 3, sizeof(int), &b->cols);
    global[0] = (size_t)b->rows;
    st = g->ndrange(g->q, g->kn, 1, NULL, global, NULL, 0, NULL, NULL);
    if (st != CL_SUCCESS) { qerr(err, errlen, "kernel enqueue failed"); return 1; }
    st = g->read_buf(g->q, g->y, CL_TRUE, 0, (size_t)b->rows * 4, out, 0, NULL, NULL);
    if (st != CL_SUCCESS) { qerr(err, errlen, "result readback failed"); return 1; }
    return 0;
}

static qw4_gpu_buf *upload_bytes(qw4_gpu *g, const uint8_t *w, size_t bytes,
                                 int rows, int cols, char *err, size_t errlen)
{
    qw4_gpu_buf *b;
    cl_int st = 0;
    if (!g || !w || rows <= 0 || cols <= 0) { qerr(err, errlen, "bad upload arguments"); return NULL; }
    b = (qw4_gpu_buf *)calloc(1, sizeof(*b));
    if (!b) { qerr(err, errlen, "out of memory"); return NULL; }
    b->w = g->create_buffer(g->ctx, CL_MEM_READ_ONLY, bytes, NULL, &st);
    if (!b->w || st != CL_SUCCESS) { qerr(err, errlen, "clCreateBuffer failed"); free(b); return NULL; }
    st = g->write_buf(g->q, b->w, CL_TRUE, 0, bytes, w, 0, NULL, NULL);
    if (st != CL_SUCCESS) { qerr(err, errlen, "weight upload failed"); g->release_mem(b->w); free(b); return NULL; }
    b->rows = rows; b->cols = cols;
    return b;
}

static int matvec_kernel(qw4_gpu *g, qw4_gpu_buf *b, cl_kernel kn,
                         const float *x, float *out, char *err, size_t errlen)
{
    cl_int st;
    size_t global[1];
    if (!g || !b || !x || !out) { qerr(err, errlen, "bad matvec arguments"); return 1; }
    if (b->cols > g->cap_cols || b->rows > g->cap_rows) {
        if (g->x) g->release_mem(g->x);
        if (g->y) g->release_mem(g->y);
        g->x = g->create_buffer(g->ctx, CL_MEM_READ_ONLY, (size_t)b->cols * 4, NULL, &st);
        g->y = g->create_buffer(g->ctx, CL_MEM_WRITE_ONLY, (size_t)b->rows * 4, NULL, &st);
        if (!g->x || !g->y) { qerr(err, errlen, "scratch buffer allocation failed"); return 1; }
        g->cap_cols = b->cols; g->cap_rows = b->rows;
    }
    st = g->write_buf(g->q, g->x, CL_TRUE, 0, (size_t)b->cols * 4, x, 0, NULL, NULL);
    if (st != CL_SUCCESS) { qerr(err, errlen, "activation upload failed"); return 1; }
    g->set_arg(kn, 0, sizeof(cl_mem), &b->w);
    g->set_arg(kn, 1, sizeof(cl_mem), &g->x);
    g->set_arg(kn, 2, sizeof(cl_mem), &g->y);
    g->set_arg(kn, 3, sizeof(int), &b->cols);
    global[0] = (size_t)b->rows;
    st = g->ndrange(g->q, kn, 1, NULL, global, NULL, 0, NULL, NULL);
    if (st != CL_SUCCESS) { qerr(err, errlen, "kernel enqueue failed"); return 1; }
    st = g->read_buf(g->q, g->y, CL_TRUE, 0, (size_t)b->rows * 4, out, 0, NULL, NULL);
    if (st != CL_SUCCESS) { qerr(err, errlen, "result readback failed"); return 1; }
    return 0;
}

qw4_gpu_buf *qw4_gpu_upload_q4(qw4_gpu *g, const uint8_t *w, int rows, int cols,
                               char *err, size_t errlen)
{
    if (cols % 32) { qerr(err, errlen, "q4 cols must be a multiple of 32"); return NULL; }
    return upload_bytes(g, w, (size_t)rows * (cols / 32) * 20, rows, cols, err, errlen);
}

qw4_gpu_buf *qw4_gpu_upload_q8(qw4_gpu *g, const uint8_t *w, int rows, int cols,
                               char *err, size_t errlen)
{
    if (cols % 32) { qerr(err, errlen, "q8 cols must be a multiple of 32"); return NULL; }
    return upload_bytes(g, w, (size_t)rows * (cols / 32) * 36, rows, cols, err, errlen);
}

int qw4_gpu_matvec_q4(qw4_gpu *g, qw4_gpu_buf *b, const float *x, float *out,
                      char *err, size_t errlen)
{
    return matvec_kernel(g, b, g ? g->kn_q4 : NULL, x, out, err, errlen);
}

int qw4_gpu_matvec_q8(qw4_gpu *g, qw4_gpu_buf *b, const float *x, float *out,
                      char *err, size_t errlen)
{
    return matvec_kernel(g, b, g ? g->kn_q8 : NULL, x, out, err, errlen);
}

void qw4_gpu_buf_free(qw4_gpu *g, qw4_gpu_buf *b)
{
    if (!b) return;
    if (g && b->w) g->release_mem(b->w);
    free(b);
}
