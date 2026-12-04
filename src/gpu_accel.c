/* Routes large full-matrix matvecs through the optional OpenCL backend.
 *
 * This is deliberately opt-in (QW4_GPU=1). On a small integrated GPU sharing
 * host RAM it is slower than AVX2; on a discrete GPU it can be much faster.
 * Defaulting it on would silently regress the common case, and changing the
 * reduction order would change generated tokens without telling anyone.
 *
 * Uploads are lazy and keyed by the tensor's row-0 pointer plus shape, so the
 * model loader and container need no changes. Expert slices and small matrices
 * stay on the CPU: a 20 GB model's experts are numerous and tiny, and shipping
 * each slice to the device would cost more than the matvec itself.
 */
#include "qw4.h"
#include "gpu.h"
#include "gpu_accel.h"
#include <stdlib.h>
#include <string.h>

typedef struct {
    const uint8_t *p;
    uint32_t dtype;
    int rows, cols;
    qw4_gpu_buf *buf;
} gpu_entry;

static qw4_gpu *g_gpu;
static gpu_entry *g_tab;
static int g_n, g_cap, g_tried;

static gpu_entry *gpu_cached(const qw4_mat *m)
{
    qw4_gpu_buf *b = NULL;
    char err[256];
    int i;
    for (i = 0; i < g_n; i++)
        if (g_tab[i].p == m->p && g_tab[i].dtype == m->dtype &&
            g_tab[i].rows == m->rows && g_tab[i].cols == m->cols)
            return &g_tab[i];
    if (g_n == g_cap) {
        int nc = g_cap ? g_cap * 2 : 64;
        gpu_entry *t = (gpu_entry *)realloc(g_tab, (size_t)nc * sizeof(*t));
        if (!t) return NULL;
        g_tab = t; g_cap = nc;
    }
    if (m->dtype == QT_F32)
        b = qw4_gpu_upload_f32(g_gpu, (const float *)m->p, m->rows, m->cols, err, sizeof(err));
    else if (m->dtype == QT_Q4)
        b = qw4_gpu_upload_q4(g_gpu, m->p, m->rows, m->cols, err, sizeof(err));
    else if (m->dtype == QT_Q8)
        b = qw4_gpu_upload_q8(g_gpu, m->p, m->rows, m->cols, err, sizeof(err));
    if (!b) return NULL;
    g_tab[g_n].p = m->p;
    g_tab[g_n].dtype = m->dtype;
    g_tab[g_n].rows = m->rows;
    g_tab[g_n].cols = m->cols;
    g_tab[g_n].buf = b;
    return &g_tab[g_n++];
}

static int gpu_mv(float *out, const qw4_mat *m, const float *x, int row0, int row1)
{
    gpu_entry *e;
    if (!g_gpu) return 0;
    if (row0 != 0 || row1 != m->rows) return 0;   /* expert slices stay local */
    if (m->cols % 32 || m->cols <= 0 || m->rows <= 0) return 0;
    if ((long long)m->rows * m->cols < 262144) return 0;
    if (m->dtype != QT_F32 && m->dtype != QT_Q4 && m->dtype != QT_Q8) return 0;
    e = gpu_cached(m);
    if (!e) return 0;
    if (m->dtype == QT_F32) return qw4_gpu_matvec_f32(g_gpu, e->buf, x, out, NULL, 0) == 0;
    if (m->dtype == QT_Q4) return qw4_gpu_matvec_q4(g_gpu, e->buf, x, out, NULL, 0) == 0;
    return qw4_gpu_matvec_q8(g_gpu, e->buf, x, out, NULL, 0) == 0;
}

void qw4_gpu_accel_init(void)
{
    const char *want;
    char err[256];
    if (g_tried) return;
    g_tried = 1;
    want = getenv("QW4_GPU");
    if (!want || !*want || !strcmp(want, "0")) return;
    if (qw4_gpu_open(&g_gpu, err, sizeof(err)) != 0) { g_gpu = NULL; return; }
    qw4_accel_mv = gpu_mv;
    fprintf(stderr, "qw4: gpu matvec enabled on %s (%d CUs)\n",
            qw4_gpu_name(g_gpu), qw4_gpu_cus(g_gpu));
}

void qw4_gpu_accel_shutdown(void)
{
    int i;
    for (i = 0; i < g_n; i++) qw4_gpu_buf_free(g_gpu, g_tab[i].buf);
    free(g_tab);
    g_tab = NULL; g_n = g_cap = 0;
    if (g_gpu) { qw4_gpu_close(g_gpu); g_gpu = NULL; }
    qw4_accel_mv = NULL;
    g_tried = 0;
}
