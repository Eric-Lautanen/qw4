/* qw4-requant: container -> container dtype rewrite for named tensor
 * groups (the static-set sensitivity sweep). Usage:
 *
 *   qw4-requant <in.qw4> <out.qw4> [--head-q4] [--hc-q4] [--gdn-out-q4]
 *                                  [--shared-down-q4]
 *
 * Only q8 -> q4 conversions are performed; every other tensor is copied
 * byte-identical, as are the tokenizer blobs and the metadata. Rounding
 * is q8 -> f32 -> q4 via qw4out_requant_row_checked, which is NOT the
 * same rounding as q4-from-BF16 in the converters: a requantised
 * container ranks sensitivity and is itself a measurable artifact, but
 * a shipping conversion restates the winning allocation through the
 * converter (or ships the measured requant container as-is, labelled).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "qw4.h"
#include "qw4out.h"

static int want_head, want_hc, want_gdn_out, want_shared_down;

static int group_q4(const char *name, int dtype)
{
    if (dtype != QT_Q8) return 0;
    if (want_head && !strcmp(name, "output.weight")) return 1;
    if (want_hc && strstr(name, "hc_") && !strstr(name, "norm")) return 1;
    if (want_gdn_out && strstr(name, ".gdn.out.")) return 1;
    if (want_shared_down && strstr(name, "moe.shared.down")) return 1;
    return 0;
}

static int write_span(qw4out *w, const uint8_t *src, uint64_t n)
{
    uint8_t buf[8192];
    while (n) {
        size_t chunk = n > sizeof(buf) ? sizeof(buf) : (size_t)n;
        memcpy(buf, src, chunk);
        if (qw4out_write(w, buf, chunk) < 0) return -1;
        src += chunk;
        n -= chunk;
    }
    return 0;
}

int main(int argc, char **argv)
{
    const char *inpath = NULL, *outpath = NULL;
    qw4_model m;
    char err[256];
    qw4out_tensor *plan;
    qw4out *w;
    int nt = 0, i, changed = 0;
    uint32_t maxcols = 0;
    float *rowf;
    uint8_t *rowb;
    size_t rowb_cap;

    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--head-q4")) want_head = 1;
        else if (!strcmp(argv[i], "--hc-q4")) want_hc = 1;
        else if (!strcmp(argv[i], "--gdn-out-q4")) want_gdn_out = 1;
        else if (!strcmp(argv[i], "--shared-down-q4")) want_shared_down = 1;
        else if (argv[i][0] == '-') {
            fprintf(stderr, "qw4-requant: unknown option %s\n", argv[i]);
            return 2;
        } else if (!inpath) inpath = argv[i];
        else if (!outpath) outpath = argv[i];
        else { fprintf(stderr, "qw4-requant: too many paths\n"); return 2; }
    }
    if (!inpath || !outpath) {
        fprintf(stderr, "usage: qw4-requant <in.qw4> <out.qw4> "
                        "[--head-q4] [--hc-q4] [--gdn-out-q4] [--shared-down-q4]\n");
        return 2;
    }
    qw4_kernels_init();
    memset(&m, 0, sizeof(m));
    if (qw4_model_load(inpath, &m, err, sizeof(err)) != 0) {
        fprintf(stderr, "qw4-requant: %s\n", err);
        return 1;
    }
    plan = (qw4out_tensor *)calloc((size_t)m.n_tensors, sizeof(*plan));
    if (!plan) return 1;
    for (i = 0; i < m.n_tensors; i++) {
        const qw4_tensor_hdr *t = &m.tensors[i];
        qw4out_tensor *p;
        if (!strcmp(t->name, "__vocab") || !strcmp(t->name, "__merges"))
            continue;
        p = &plan[nt++];
        p->name = t->name;
        p->cols = (uint32_t)t->shape[0];
        p->rows = t->ndim >= 2 ? t->shape[1] : 1;
        p->dtype = group_q4(t->name, t->dtype) ? QT_Q4 : t->dtype;
        if (p->dtype != (int)t->dtype) changed++;
        if (p->cols > maxcols) maxcols = p->cols;
    }
    w = qw4out_open(outpath, m.meta, m.meta_len, plan, nt,
                    (uint64_t)m.vocab_blob_len, (uint64_t)m.merge_blob_len);
    if (!w) {
        fprintf(stderr, "qw4-requant: cannot open output %s\n", outpath);
        return 1;
    }
    rowf = (float *)malloc((size_t)maxcols * sizeof(float));
    rowb_cap = (size_t)qw4out_row_bytes(QT_Q4, maxcols);
    if (rowb_cap < (size_t)qw4out_row_bytes(QT_Q8, maxcols))
        rowb_cap = (size_t)qw4out_row_bytes(QT_Q8, maxcols);
    rowb = (uint8_t *)malloc(rowb_cap);
    if (!rowf || !rowb) { fprintf(stderr, "qw4-requant: oom\n"); return 1; }

    {
        int pi = 0;
        for (i = 0; i < m.n_tensors; i++) {
            const qw4_tensor_hdr *t = &m.tensors[i];
            const qw4out_tensor *p;
            if (!strcmp(t->name, "__vocab") || !strcmp(t->name, "__merges"))
                continue;
            p = &plan[pi++];
            if (qw4out_next(w) < 0) goto fail;
            fprintf(stderr, "[%d/%d] %s dt%d->dt%d\n", pi, nt, t->name,
                    t->dtype, p->dtype);
            fflush(stderr);
            if (p->dtype == (int)t->dtype) {
                if (write_span(w, m.map + t->offset, t->nbytes) < 0) goto fail;
            } else {
                qw4_mat src;
                uint64_t r, rb_out;
                memset(&src, 0, sizeof(src));
                src.p = m.map + t->offset;
                src.dtype = t->dtype;
                src.cols = (int)p->cols;
                src.rows = (int)p->rows;
                src.off = t->offset;
                rb_out = qw4out_row_bytes(p->dtype, p->cols);
                if (!rb_out) {
                    fprintf(stderr, "qw4-requant: %s cols %u not divisible\n",
                            t->name, p->cols);
                    goto fail;
                }
                for (r = 0; r < p->rows; r++) {
                    qw4_dequant_row(rowf, &src, (int)r);
                    if (qw4out_requant_row_checked(rowb, rowf,
                                                   (int)p->cols,
                                                   p->dtype) < 0) {
                        fprintf(stderr, "qw4-requant: non-finite in %s row %llu\n",
                                t->name, (unsigned long long)r);
                        goto fail;
                    }
                    if (qw4out_write(w, rowb, (size_t)rb_out) < 0) goto fail;
                }
            }
        }
    }
    if (qw4out_next(w) < 0) goto fail;
    if (write_span(w, m.vocab_blob, m.vocab_blob_len) < 0) goto fail;
    if (qw4out_next(w) < 0) goto fail;
    if (write_span(w, m.merge_blob, m.merge_blob_len) < 0) goto fail;
    if (qw4out_close(w) < 0) goto fail;
    printf("qw4-requant: %d tensors (%d requantised q8->q4), %llu bytes -> %s\n",
           nt, changed, (unsigned long long)qw4out_file_size(w), outpath);
    free(rowf);
    free(rowb);
    free(plan);
    qw4_model_free(&m);
    return 0;
fail:
    fprintf(stderr, "qw4-requant: write failed\n");
    return 1;
}
