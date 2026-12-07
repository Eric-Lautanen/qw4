/* Perplexity checker: teacher-forced mean NLL of a text file under a
 * container, so quantisation variants can be compared on quality with a
 * number instead of spot checks. Usage:
 *
 *   qw4-ppcheck <model.qw4> <text.txt> [max_tokens] [threads]
 *
 * Every token runs the full forward including the output head (unlike
 * prefill, which skips it), so this is slow by design -- it is a quality
 * gate run occasionally, not a benchmark. The first 16 scored positions
 * are dropped from the mean (no context yet). Deterministic: same
 * container + same text = same number, at any width. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "qw4.h"
#include "gpu_accel.h"

int main(int argc, char **argv)
{
    qw4_model m;
    qw4_state *st;
    qw4_tokenizer *tok = NULL;
    char err[256];
    const char *path, *textpath;
    FILE *f;
    char *text;
    long tlen, cap;
    int *ids, nids, max_tok = 512, nthreads = 8, i, scored = 0;
    int vocab;
    double nll = 0.0, t0, t1;
    FILE *pf = NULL; /* QW4_PPCHECK_PERTOKEN=<path>: per-token NLL dump */

    if (argc < 3) {
        printf("usage: qw4-ppcheck <model.qw4> <text.txt> [max_tokens] [threads]\n");
        return 2;
    }
    path = argv[1];
    textpath = argv[2];
    if (argc > 3) max_tok = atoi(argv[3]);
    if (argc > 4) nthreads = atoi(argv[4]);
    if (max_tok < 32) max_tok = 32;
    qw4_kernels_init();

    f = fopen(textpath, "rb");
    if (!f) { fprintf(stderr, "qw4-ppcheck: cannot open %s\n", textpath); return 1; }
    fseek(f, 0, SEEK_END);
    tlen = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (tlen <= 0 || tlen > (1L << 26)) { fprintf(stderr, "qw4-ppcheck: bad text size %ld\n", tlen); return 1; }
    text = (char *)malloc((size_t)tlen + 1);
    if (!text || fread(text, 1, (size_t)tlen, f) != (size_t)tlen) return 1;
    fclose(f);
    text[tlen] = '\0';

    {   /* same init order as main.c: the load initialises GPU offload */
        qw4_hw hw;
        qw4_hw_probe(&hw, path);
        qw4_gpu_accel_auto(qw4_hw_gpu_useful(&hw));
    }
    if (qw4_model_load(path, &m, err, sizeof(err)) != 0) {
        fprintf(stderr, "qw4-ppcheck: %s\n", err);
        return 1;
    }
    vocab = m.cfg.vocab > 0 ? m.cfg.vocab : 248320;
    qw4_pool_init(nthreads);
    if (m.vocab_blob && m.merge_blob)
        tok = qw4_tok_new(m.vocab_blob, m.vocab_blob_len, m.merge_blob, m.merge_blob_len);
    cap = tlen + 16;
    ids = (int *)malloc(sizeof(int) * (size_t)cap);
    if (!ids) return 1;
    if (tok) {
        nids = qw4_tok_encode(tok, text, ids, (int)cap);
        if (nids < 0) { fprintf(stderr, "qw4-ppcheck: encode overflow\n"); return 1; }
    } else {
        nids = (int)tlen;
        for (i = 0; i < nids; i++) ids[i] = (uint8_t)text[i];
    }
    if (nids > max_tok + 1) nids = max_tok + 1;

    err[0] = '\0';
    st = qw4_state_new(&m, nthreads, nids + 16, err, sizeof(err));
    if (!st) { fprintf(stderr, "qw4-ppcheck: %s\n", err); return 1; }

    { const char *pp = getenv("QW4_PPCHECK_PERTOKEN"); if (pp) pf = fopen(pp, "w"); }
    t0 = qw4_time_ms();
    for (i = 0; i + 1 < nids; i++) {
        float *lg = NULL;
        double mx, sum;
        int j, target = ids[i + 1];
        if (qw4_forward(st, ids[i], &lg) != 0 || !lg) break;
        if (i < 16) continue;   /* warm-up positions: no context yet */
        mx = -1e30;
        for (j = 0; j < vocab; j++) if ((double)lg[j] > mx) mx = lg[j];
        sum = 0.0;
        for (j = 0; j < vocab; j++) sum += exp((double)lg[j] - mx);
        {
            double tok_nll = (mx + log(sum)) - (double)lg[target];
            nll += tok_nll;
            if (pf) fprintf(pf, "%.6f\n", tok_nll);
        }
        scored++;
    }
    t1 = qw4_time_ms();
    if (pf) fclose(pf);

    printf("%s\n  text=%s tokens=%d scored=%d threads=%d\n", path, textpath,
           nids, scored, nthreads);
    if (scored > 0)
        printf("  mean NLL %.4f  perplexity %.3f\n", nll / scored,
               exp(nll / scored));
    printf("  %.1f ms (%.2f tok/s teacher-forced)\n", t1 - t0,
           scored > 0 ? 1000.0 * scored / (t1 - t0) : 0.0);
    qw4_state_free(st);
    qw4_model_free(&m);
    return scored > 0 ? 0 : 1;
}
