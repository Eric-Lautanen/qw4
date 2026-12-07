/* qw4 command line: inspect, plan, run, bench, selftest, serve, gpu. */
#define QW4_MATH_IMPL 1
#include "qw4.h"
#include "gpu.h"

#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

/* Implemented in serve.c, which is linked into this binary only -- the tools
 * must not inherit a socket dependency. */
int qw4_serve_main(int argc, char **argv);
/* Implemented in json.c, same linkage. */
int qw4_json_selftest(void);

static void usage(void)
{
    printf(
"qw4 - portable inference engine for Qwen4-35B-A3B\n"
"\n"
"usage: qw4 <command> [options]\n"
"\n"
"  info                        probe this machine and show its capabilities\n"
"  inspect <model.qw4>         print the model config and tensor directory\n"
"  plan    <model.qw4>         probe hardware and show the auto-tuned plan\n"
"      --assume k=v,...        override probe: ram=,cores=,isa=,disk=,l3=\n"
"  run     <model.qw4> [opts]  generate text\n"
"      --prompt <text>         prompt (default: \"hello\")\n"
"      --prompt-file <path>    read the prompt from a file instead; the only\n"
"                              way to test a 4K-token prompt, since argv is\n"
"                              capped at 32 KB and a real file is longer\n"
"      --tokens <n>            tokens to generate (default: 32)\n"
"      --ctx <n>               context size (default: from the plan)\n"
"      --threads <n>, -t <n>   worker threads (default: from the plan)\n"
"      --temp <f>              temperature (default: 0.7; 0 = greedy)\n"
"      --top-k <n>             default 20\n"
"      --top-p <f>             default 0.80\n"
"      --seed <n>              default 12345\n"
        "      --expert-cache <mb>     expert slabs held resident (default: from the plan)\n"
        "      --expert-slots <n>      same, in units of one expert across all layers\n"
"  bench   [model.qw4]         measure kernel throughput\n"
"  tokenize <model.qw4> <text> encode then decode a string\n"
"  selftest                    verify every assembly kernel against scalar C\n"
"  serve   [model.qw4] [opts]  run the OpenAI-compatible HTTP API\n"
"  gpu [rows] [cols] [dtype]   probe GPU matvec (f32/q4/q8, default f32)\n"
"      --port <n>              listen port (default 8080)\n"
"      --host <addr>           bind address (default 127.0.0.1)\n"
"      --ctx <n>               context size (default: from the plan)\n"
"      --threads <n>, -t <n>   worker threads (default: from the plan)\n"
"      --api-key <key>         require Authorization: Bearer <key>\n"
"      (omit the model to start empty and load it over the API)\n");
}

static const char *arg_val(int argc, char **argv, const char *key, const char *def)
{
    int i;
    for (i = 0; i < argc - 1; i++)
        if (!strcmp(argv[i], key)) return argv[i + 1];
    return def;
}

static int arg_int(int argc, char **argv, const char *key, int def)
{
    const char *v = arg_val(argc, argv, key, NULL);
    return v ? atoi(v) : def;
}

static float arg_float(int argc, char **argv, const char *key, float def)
{
    const char *v = arg_val(argc, argv, key, NULL);
    return v ? (float)atof(v) : def;
}

/* ------------------------------------------------------------------ */
static int cmd_info(void)
{
    qw4_hw hw;
    printf("qw4 %s - hardware probe\n", g_kern.isa);
    qw4_hw_probe(&hw, NULL);
    qw4_hw_print(&hw, stdout);
    return 0;
}

static void print_config(const qw4_model *m)
{
    const qw4_config *c = &m->cfg;
    printf("  hidden        %d\n", c->n_embd);
    printf("  layers        %d\n", c->n_layer);
    printf("  vocab         %d\n", c->vocab);
    printf("  gated deltanet %d v-heads / %d qk-heads x %d\n",
           c->n_gdn_v_heads, c->n_gdn_qk_heads, c->gdn_head_dim);
    printf("  sparse attn   %d q-heads / %d kv-heads x %d, rope %d, budget %d tokens\n",
           c->n_q_heads, c->n_kv_heads, c->head_dim, c->rope_dim, c->sparse_budget);
    printf("  indexer       %d heads x %d\n", c->idx_heads, c->idx_head_dim);
    printf("  moe           %d experts, top-%d + %d shared, ff %d\n",
           c->n_expert, c->n_expert_used, c->n_shared_expert, c->moe_ff);
    printf("  ngram         layer %d, %d rows per token, %llu buckets\n",
           c->ngram_layer, c->ngram_rows, (unsigned long long)m->ngram_vocab);
    printf("  gated resid   %d branches, rank %d\n", c->gr_branches, c->gr_rank);
}

static int cmd_inspect2(const char *path)
{
    qw4_model m;
    char err[256] = {0};
    int i, gdn = 0, sa = 0;
    uint64_t total = 0;
    if (qw4_model_load(path, &m, err, sizeof(err)) != 0) {
        fprintf(stderr, "qw4: %s\n", err);
        return 1;
    }
    for (i = 0; i < m.cfg.n_layer; i++) {
        if (m.layers[i].is_linear) gdn++;
        else sa++;
    }
    for (i = 0; i < m.n_tensors; i++) total += m.tensors[i].nbytes;

    printf("model: %s  (%.2f MB, %d tensors, %d gdn / %d sa layers)\n",
           path, (double)total / 1048576.0, m.n_tensors, gdn, sa);
    print_config(&m);
    if (m.vocab_blob) {
        qw4_tokenizer *t = qw4_tok_new(m.vocab_blob, m.vocab_blob_len,
                                       m.merge_blob, m.merge_blob_len);
        printf("  tokenizer     %d tokens\n", t ? qw4_tok_count(t) : -1);
        qw4_tok_free(t);
    }
    printf("  tensors:\n");
    for (i = 0; i < m.n_tensors; i++) {
        const qw4_tensor_hdr *t = &m.tensors[i];
        if (t->name[0] == '_') continue;
        printf("    %-34s dt=%u ", t->name, t->dtype);
        if (t->ndim >= 2) printf("[%llu x %llu]", (unsigned long long)t->shape[0],
                                 (unsigned long long)t->shape[1]);
        else printf("[%llu]", (unsigned long long)t->shape[0]);
        printf("  %.1f KB\n", (double)t->nbytes / 1024.0);
    }
    qw4_model_free(&m);
    return 0;
}

/* declared here, not in qw4.h, so the planner hook stays out of buffy's header */
extern int qw4_plan_assume(qw4_hw *hw, const char *spec, char *err, size_t errlen);

static int cmd_plan(int argc, char **argv)
{
    const char *path = argv[2];
    const char *assume = arg_val(argc, argv, "--assume", NULL);
    qw4_model m;
    qw4_hw hw;
    qw4_plan p;
    char err[256] = {0};
    if (qw4_model_load(path, &m, err, sizeof(err)) != 0) {
        fprintf(stderr, "qw4: %s\n", err);
        return 1;
    }
    qw4_hw_probe(&hw, path);
    if (assume) {
        char aerr[256] = {0};
        if (qw4_plan_assume(&hw, assume, aerr, sizeof(aerr)) != 0) {
            fprintf(stderr, "qw4: --assume: %s\n", aerr);
            qw4_model_free(&m);
            return 1;
        }
        printf("assumptions : %s\n", assume);
    }
    printf("hardware:\n");
    qw4_hw_print(&hw, stdout);
    qw4_plan_make(&hw, &m, (uint64_t)m.map_size, &p);
    printf("\n");
    qw4_plan_print(&p, stdout);
    qw4_model_free(&m);
    return 0;
}

/* ------------------------------------------------------------------ */
static int cmd_run(int argc, char **argv)
{
    const char *path = argv[2];
    qw4_model m;
    qw4_hw hw;
    qw4_plan plan;
    qw4_state *st = NULL;
    qw4_tokenizer *tok = NULL;
    qw4_sampler sp;
    char err[256] = {0};
    const char *prompt = arg_val(argc, argv, "--prompt", "hello");
    int ngen = arg_int(argc, argv, "--tokens", 32);
    int nthreads, nctx;
    int *ids = NULL;
    int nids, i, produced = 0;
    uint64_t rng;
    uint8_t *recent;
    double t0, t1, t2;

    /* A prompt read from a file. argv is capped near 32 KB on Windows, which is
     * ~7K tokens of English, so a real file has to come this way -- and testing
     * long context is the whole point of the flag. One allocation for the life
     * of the process: the process is the unit of work here. */
    {
        const char *pf = arg_val(argc, argv, "--prompt-file", NULL);
        if (pf) {
            static char *buf;
            FILE *f = fopen(pf, "rb");
            long n;
            if (!f) { fprintf(stderr, "qw4: cannot open prompt file %s\n", pf); return 1; }
            if (fseek(f, 0, SEEK_END) != 0 || (n = ftell(f)) < 0 || n > (32L << 20) ||
                fseek(f, 0, SEEK_SET) != 0) {
                fprintf(stderr, "qw4: %s is not a readable prompt (0 to 32 MB)\n", pf);
                fclose(f);
                return 1;
            }
            buf = (char *)malloc((size_t)n + 1);
            if (!buf) { fclose(f); fprintf(stderr, "qw4: oom\n"); return 1; }
            if (n > 0 && fread(buf, 1, (size_t)n, f) != (size_t)n) {
                fclose(f);
                fprintf(stderr, "qw4: short read on %s\n", pf);
                return 1;
            }
            buf[n] = '\0';
            fclose(f);
            prompt = buf;
        }
    }

    {   /* Unknown options were ignored in silence, which is how a stale binary
         * "measured" a flag it had never heard of: three runs of the default
         * prompt, reported as a sweep. Say it out loud instead. */
        static const char *const known[] = {
            "--prompt", "--prompt-file", "--tokens", "--ctx", "--threads", "-t",
            "--temp", "--top-k", "--top-p", "--seed", "--expert-cache",
            "--expert-slots", "--prefill-batch", "--experts-used", NULL
        };
        int k;
        for (k = 3; k < argc; k++) {
            int ok = 0, m;
            if (argv[k][0] != '-') continue;
            for (m = 0; known[m]; m++) if (!strcmp(argv[k], known[m])) { ok = 1; break; }
            if (!ok)
                fprintf(stderr, "qw4: unknown option %s ignored -- if it is a new "
                                "flag, this binary predates it\n", argv[k]);
        }
    }

    qw4_hw_probe(&hw, path);
    /* Decided before the load, because loading is what initialises the offload.
     * Same rule the plan prints below, from the same probe, so a run and its
     * plan cannot disagree about the GPU. */
    qw4_gpu_accel_auto(qw4_hw_gpu_useful(&hw));
    {   /* --experts-used N: load-time override, see container.c. Set it
         * before the load so buffers sized from cfg see the value. */
        int eu = arg_int(argc, argv, "--experts-used", 0);
        if (eu > 0) {
            char val[16], eq[40];
            snprintf(val, sizeof(val), "%d", eu);
            snprintf(eq, sizeof(eq), "QW4_EXPERTS_USED=%s", val);
#ifdef _WIN32
            _putenv(eq);
#else
            setenv("QW4_EXPERTS_USED", val, 1);
#endif
        }
    }
    if (qw4_model_load(path, &m, err, sizeof(err)) != 0) {
        fprintf(stderr, "qw4: %s\n", err);
        return 1;
    }
    qw4_plan_make(&hw, &m, (uint64_t)m.map_size, &plan);
    /* `-t` is the alias everyone reaches for; it used to be ignored silently,
     * which quietly invalidated any measurement taken with it */
    {
        const char *tv = arg_val(argc, argv, "-t", NULL);
        nthreads = arg_int(argc, argv, "--threads", tv ? atoi(tv) : plan.threads);
    }
    nctx = arg_int(argc, argv, "--ctx", plan.n_ctx);
    if (nctx > m.cfg.ctx_max) nctx = m.cfg.ctx_max;

    /* One id per context slot: the old fixed 4096 silently truncated any prompt
     * longer than that, which is exactly the prompt a long-context test wants. */
    ids = (int *)malloc((size_t)nctx * sizeof(int));
    if (!ids) { fprintf(stderr, "qw4: oom\n"); return 1; }

    printf("qw4 | %s | %d threads | ctx %d | %s\n", path, nthreads, nctx, g_kern.isa);
    qw4_pool_init(nthreads);

    st = qw4_state_new(&m, nthreads, nctx, err, sizeof(err));
    if (!st) { fprintf(stderr, "qw4: %s\n", err); return 1; }

    {   /* keep a fixed working set of experts when the weights do not fit */
        int mb = arg_int(argc, argv, "--expert-cache", plan.expert_cache_mb);
        int slots = arg_int(argc, argv, "--expert-slots", 0);
        if (!slots && mb > 0 && m.cfg.n_layer > 0)
            slots = qw4_ecache_slots_for_mb(&m.layers[0].e_gate, &m.layers[0].e_up,
                                            &m.layers[0].e_down, m.cfg.n_expert, mb);
        if (slots > 0) {
            int per = qw4_set_expert_cache(st, slots, err, sizeof(err));
            if (per > 0)
                printf("expert cache | %d of %d experts per layer (%d MB) | pread, freq+lru\n",
                       per, m.cfg.n_expert, mb);
            else
                fprintf(stderr, "qw4: expert cache disabled: %s\n", err);
        }
    }

    if (m.vocab_blob && m.merge_blob)
        tok = qw4_tok_new(m.vocab_blob, m.vocab_blob_len, m.merge_blob, m.merge_blob_len);

    if (tok) {
        nids = qw4_tok_encode(tok, prompt, ids, nctx);
    } else {
        nids = (int)strlen(prompt);
        if (nids > nctx) nids = nctx;
        for (i = 0; i < nids; i++) ids[i] = (uint8_t)prompt[i];
    }
    if (nids <= 0) { fprintf(stderr, "qw4: empty prompt\n"); return 1; }

    {   /* A prompt from a file can be a whole document; do not echo it. */
        int plen = (int)strlen(prompt);
        if (plen > 240)
            printf("prompt: %.240s... [%d chars, %d tokens]\n---\n", prompt, plen, nids);
        else
            printf("prompt: %s\n---\n", prompt);
    }
    int snap_pos = 0;
    {   /* QW4_SNAP_LOAD=<path>: restore a verified prefix snapshot and
         * prefill only the remaining tokens. On any mismatch, reset and
         * fall back to the full prefill below. */
        const char *lp = getenv("QW4_SNAP_LOAD");
        if (lp) {
            snap_pos = qw4_state_restore(st, lp, ids, nids, err, sizeof(err));
            if (snap_pos < 0) {
                fprintf(stderr, "qw4: snapshot restore failed (%s); full prefill\n", err);
                qw4_reset(st);
                snap_pos = 0;
            } else
                printf("snapshot restored: pos %d of %d prompt tokens\n", snap_pos, nids);
        }
    }
    t0 = qw4_time_ms();
    {
        /* The prompt is a batch: route it once and let each expert slab serve
         * every token that chose it. The last token runs the ordinary path so
         * the sampler has logits. */
        int pb = arg_int(argc, argv, "--prefill-batch", 64);
        int got = snap_pos;
        if (pb > 0 && nids - 1 > snap_pos) {
            int r = qw4_prefill_batch(st, ids + snap_pos, nids - 1 - snap_pos, pb);
            if (r > 0) got = snap_pos + r;
        }
        for (i = got; i < nids; i++) {
            float *lg = NULL;
            /* Only the final prompt token is sampled, so every earlier one runs
             * the stack without the 545 MB output head. */
            int rc = (i + 1 < nids) ? qw4_forward_prefill(st, ids[i] % m.cfg.vocab)
                                    : qw4_forward(st, ids[i] % m.cfg.vocab, &lg);
            if (rc != 0) { fprintf(stderr, "qw4: forward failed (%d)\n", rc); return 1; }
        }
    }
    t1 = qw4_time_ms();
    {   /* QW4_SNAP_SAVE=<path>: snapshot after prefill, before generation */
        const char *sp2 = getenv("QW4_SNAP_SAVE");
        if (sp2) {
            if (qw4_state_snapshot(st, sp2, err, sizeof(err)) != 0) {
                fprintf(stderr, "qw4: snapshot save failed (%s)\n", err);
                return 1;
            }
            printf("snapshot saved: pos %d -> %s\n", qw4_pos(st), sp2);
        }
    }

    qw4_sampler_default(&sp, 1);
    sp.temp = arg_float(argc, argv, "--temp", 0.7f);
    sp.top_k = arg_int(argc, argv, "--top-k", 20);
    sp.top_p = arg_float(argc, argv, "--top-p", 0.80f);
    sp.seed = (uint64_t)arg_int(argc, argv, "--seed", 12345);
    rng = sp.seed;
    recent = (uint8_t *)calloc((size_t)m.cfg.vocab, 1);
    if (!recent) { fprintf(stderr, "qw4: oom\n"); return 1; }
    FILE *dumpf = NULL;
    {   /* QW4_DUMP_TOKENS=<path>: exact id sequence (prompt count first,
         * then prompt ids, then generated ids) for offline draft
         * acceptance simulation. Measurement only. */
        const char *dp = getenv("QW4_DUMP_TOKENS");
        if (dp) {
            dumpf = fopen(dp, "w");
            if (dumpf) {
                int di;
                fprintf(dumpf, "%d\n", nids);
                for (di = 0; di < nids; di++) fprintf(dumpf, "%d\n", ids[di]);
            }
        }
    }

    for (i = 0; i < ngen; i++) {
        float *lg = NULL;
        int next;
        if (recent) memset(recent, 0, (size_t)m.cfg.vocab);
        next = qw4_sample(&sp, qw4_logits(st), m.cfg.vocab, NULL, &rng);
        if (tok) {
            int one = next;
            char buf[64];
            int n = qw4_tok_decode(tok, &one, 1, buf, sizeof(buf));
            if (n > 0) { fwrite(buf, 1, (size_t)n, stdout); fflush(stdout); }
        } else {
            putchar(next & 0xFF);
            fflush(stdout);
        }
        produced++;
        if (dumpf) fprintf(dumpf, "%d\n", next);
        if (next == (int)m.token_eos) break;
        if (qw4_forward(st, next, &lg) != 0) break;
    }
    t2 = qw4_time_ms();

    printf("\n---\n");
    printf("prefill: %d tokens in %.1f ms (%.1f tok/s)\n", nids, t1 - t0,
           nids * 1000.0 / (t1 - t0 > 0.001 ? t1 - t0 : 0.001));
    printf("decode : %d tokens in %.1f ms (%.2f tok/s)\n", produced, t2 - t1,
           produced * 1000.0 / (t2 - t1 > 0.001 ? t2 - t1 : 0.001));
    printf("kv     : %.1f MB allocated\n", qw4_kv_bytes(st) / 1048576.0);

    free(recent);
    qw4_tok_free(tok);
    {
        uint64_t h = 0, mi = 0, br = 0;
        int sl = 0;
        qw4_expert_cache_stats(st, &h, &mi, &br, &sl);
        if (sl > 0)
            printf("expert cache | hit %5.1f%% of %llu lookups | %.2f GB read | %d slots\n",
                   100.0 * (double)h / (double)(h + mi ? h + mi : 1),
                   (unsigned long long)(h + mi), br / 1073741824.0, sl);
    }
    if (dumpf) fclose(dumpf);
    qw4_state_free(st);
    qw4_model_free(&m);
    qw4_pool_shutdown();
    return 0;
}

/* ------------------------------------------------------------------ */
static int cmd_bench(int argc, char **argv)
{
    const char *path = argc > 2 ? argv[2] : NULL;
    int rows = 5120, cols = 2048, streaming = 0, th = 0, nt, noisy = 0;
    float *w, *x, *out, wmin = 1e30f, wmax = -1e30f;
    qw4_mat mf, mq8, mq4;
    uint8_t *q8, *q4;
    int i, r;
    float acc = 0.0f;
    qw4_hw hw;

    /* --large is a streaming bench: a working set bigger than L3, which is the
     * DRAM regime real inference runs in. The default stays L3-resident so the
     * published compute-path baseline remains comparable. */
    for (i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--large")) { streaming = 1; rows = 32768; }
        if (!strcmp(argv[i], "--rows") && i + 1 < argc) {
            int rr = atoi(argv[i + 1]);
            if (rr >= 256 && rr <= 1048576) { rows = rr; streaming = 1; }
        }
        if (!strcmp(argv[i], "--threads") && i + 1 < argc) th = atoi(argv[i + 1]);
    }
    w = (float *)malloc((size_t)rows * cols * 4);
    x = (float *)malloc((size_t)cols * 4);
    out = (float *)malloc((size_t)rows * 4);

#if defined(QW4_HAVE_ASM_X86)
    /* `bench --avx512` swaps in the 512-bit kernels so the two paths can be
     * compared with identical threading and identical data. Guarded: on a
     * build that does not link the x86 asm these symbols do not exist. */
    for (i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--avx512")) {
            g_kern.dot_f32 = qw4_dot_f32_avx512;
            g_kern.dot_q8 = qw4_dot_q8_avx512;
            g_kern.dot_q4 = qw4_dot_q4_avx512;
            g_kern.isa = "avx512";
        }
    }
#endif
    (void)path;

    qw4_hw_probe(&hw, NULL);
    nt = th > 0 ? th : (hw.n_physical > 0 ? hw.n_physical : hw.n_logical);
    qw4_pool_init(nt);

    if (!w || !x || !out) return 1;
    {
        uint64_t s = 12345;
        for (i = 0; i < cols; i++) x[i] = 0.001f * (float)(i % 97);
        for (i = 0; i < rows * cols; i++) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            w[i] = ((float)((s >> 33) & 0xFFFF) / 32768.0f - 1.0f) * 0.05f;
            if (w[i] < wmin) wmin = w[i];
            if (w[i] > wmax) wmax = w[i];
        }
    }
    q8 = (uint8_t *)malloc((size_t)rows * (cols / 32) * QT_Q8_BYTES);
    q4 = (uint8_t *)malloc((size_t)rows * (cols / 32) * QT_Q4_BYTES);
    if (!q8 || !q4) return 1;
    /* A uniform buffer can be backed by one physical page; then a 256 MB
     * "working set" is really an L3-resident page. Refuse that measurement. */
    if (wmax - wmin < 0.01f) {
        fprintf(stderr, "qw4: bench fill is uniform: working set would not be real\n");
        return 1;
    }
    for (r = 0; r < rows; r++) {
        const float *row = w + (size_t)r * cols;
        uint8_t *d8 = q8 + (size_t)r * (cols / 32) * QT_Q8_BYTES;
        uint8_t *d4 = q4 + (size_t)r * (cols / 32) * QT_Q4_BYTES;
        int b, j;
        for (b = 0; b < cols / 32; b++) {
            float amax = 0.0f, d;
            for (j = 0; j < 32; j++) {
                float v = row[b * 32 + j];
                if (v < 0) v = -v;
                if (v > amax) amax = v;
            }
            d = amax / 127.0f;
            if (d == 0.0f) d = 1e-8f;
            memcpy(d8 + (size_t)b * QT_Q8_BYTES, &d, 4);
            for (j = 0; j < 32; j++) {
                int q = (int)(row[b * 32 + j] / d + (row[b * 32 + j] >= 0 ? 0.5f : -0.5f));
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                ((int8_t *)(d8 + (size_t)b * QT_Q8_BYTES + 4))[j] = (int8_t)q;
            }
            {
                float dq = amax / 7.0f;
                if (dq == 0.0f) dq = 1e-8f;
                memcpy(d4 + (size_t)b * QT_Q4_BYTES, &dq, 4);
                for (j = 0; j < 16; j++) {
                    int lo = (int)(row[b * 32 + j] / dq + 0.5f);
                    int hi = (int)(row[b * 32 + j + 16] / dq + 0.5f);
                    if (lo > 7) lo = 7; if (lo < -8) lo = -8;
                    if (hi > 7) hi = 7; if (hi < -8) hi = -8;
                    (d4 + (size_t)b * QT_Q4_BYTES + 4)[j] =
                        (uint8_t)((lo + 8) | ((hi + 8) << 4));
                }
            }
        }
    }
    mf.p = (const uint8_t *)w; mf.dtype = QT_F32; mf.rows = rows; mf.cols = cols;
    mq8.p = q8; mq8.dtype = QT_Q8; mq8.rows = rows; mq8.cols = cols;
    mq4.p = q4; mq4.dtype = QT_Q4; mq4.rows = rows; mq4.cols = cols;

    /* Touch every page of every matrix before timing. The LCG fill faults the
     * pages once, but a 256 MB set can be evicted again before the first batch. */
    {
        volatile uint8_t sink = 0;
        size_t n, j;
        for (n = (size_t)rows * cols * 4u, j = 0; j < n; j += 4096u) sink ^= ((uint8_t *)w)[j];
        for (n = (size_t)rows * (cols / 32) * QT_Q8_BYTES, j = 0; j < n; j += 4096u) sink ^= q8[j];
        for (n = (size_t)rows * (cols / 32) * QT_Q4_BYTES, j = 0; j < n; j += 4096u) sink ^= q4[j];
        (void)sink;
    }

    if (streaming)
        printf("streaming >L3: f32 %.0f MB  q8 %.0f MB  q4 %.0f MB  (L3 %.0f MB, %d threads)\n",
               (double)rows * cols * 4.0 / 1e6,
               (double)rows * (cols / 32) * QT_Q8_BYTES / 1e6,
               (double)rows * (cols / 32) * QT_Q4_BYTES / 1e6,
               (double)hw.l3_kb / 1024.0, nt);
    printf("matvec %dx%d (%s)\n", rows, cols, g_kern.isa);
    {
        struct { const char *n; qw4_mat *m; } cases[3] = {
            {"q4", &mq4}, {"q8", &mq8}, {"f32", &mf}
        };
        int c;
        for (c = 0; c < 3; c++) {
            double batch[3], t0, t1, best, lo;
            int it, reps = 1, bi;
            /* Warm-up: fault in the pages and prime the branch predictors. */
            qw4_matvec(out, cases[c].m, x);
            /* Size the batch so one timed block runs for ~100 ms. A single
             * 0.4 ms matvec is dominated by scheduling noise and frequency
             * scaling; measuring a block and dividing makes the number stable
             * enough to gate a change on. */
            t0 = qw4_time_ms();
            qw4_matvec(out, cases[c].m, x);
            t1 = qw4_time_ms();
            if (t1 > t0) reps = (int)(100.0 / (t1 - t0));
            if (reps < 8) reps = 8;
            if (reps > 20000) reps = 20000;
            for (bi = 0; bi < 3; bi++) {
                t0 = qw4_time_ms();
                for (it = 0; it < reps; it++) qw4_matvec(out, cases[c].m, x);
                t1 = qw4_time_ms();
                batch[bi] = (t1 - t0) / (double)reps;
            }
            /* Median of three batches, plus the min. A >10% spread means the
             * machine was busy: those numbers are not a measurement. */
            {
                double mid = batch[1], hi = batch[2], t;
                lo = batch[0];
                if (lo > mid) { t = lo; lo = mid; mid = t; }
                if (mid > hi) { mid = hi; }
                if (lo > mid) { mid = lo; }
                best = mid;
                if ((mid - lo) / mid > 0.10) noisy = 1;
            }
            acc += out[0];
            {
                /* Bytes actually touched per row. Q4 packs 32 values into 20
                 * bytes (0.625 B/elem) and Q8 into 36 (1.125 B/elem); using a
                 * flat 1 B for both overstates q4 by 1.6x. */
                double bprow = cases[c].m->dtype == QT_F32 ? 4.0 :
                               cases[c].m->dtype == QT_Q8  ? (double)QT_Q8_BYTES / QT_Q8_BLOCK :
                               cases[c].m->dtype == QT_Q4  ? (double)QT_Q4_BYTES / QT_Q4_BLOCK : 4.0;
                printf("  %-3s  %7.2f ms   %6.1f GFLOP/s   %6.1f GB/s   (%d reps)",
                       cases[c].n, best,
                       2.0 * rows * cols / 1e9 / (best / 1000.0),
                       (double)cases[c].m->rows * cols * bprow / 1e9 / (best / 1000.0), reps);
                if (streaming) printf("   min %7.2f ms", lo);
                printf("\n");
            }
        }
    }
    if (noisy)
        fprintf(stderr, "qw4: bench min/median spread >10%%: machine was busy, numbers are not measurements\n");
    printf("(checksum %g)\n", acc);
    free(w); free(x); free(out); free(q8); free(q4);
    qw4_pool_shutdown();
    return 0;
}

/* ------------------------------------------------------------------ */
/* Pack f32 test data into the container's q4/q8 block layout so the GPU
 * kernels are checked against the same bytes the inference engine reads. */
static void gpu_pack_q4(uint8_t *dst, const float *w, int rows, int cols)
{
    int r, b, i;
    for (r = 0; r < rows; r++)
        for (b = 0; b < cols / 32; b++) {
            const float *v = w + (size_t)r * cols + b * 32;
            uint8_t *blk = dst + ((size_t)r * (cols / 32) + b) * 20;
            float amax = 0.0f, d;
            for (i = 0; i < 32; i++) if (fabsf(v[i]) > amax) amax = fabsf(v[i]);
            d = amax / 7.0f; if (d == 0.0f) d = 1e-8f;
            memcpy(blk, &d, 4);
            for (i = 0; i < 16; i++) {
                int lo = (int)(v[i] / d + (v[i] >= 0 ? 0.5f : -0.5f)) + 8;
                int hi = (int)(v[i+16] / d + (v[i+16] >= 0 ? 0.5f : -0.5f)) + 8;
                if (lo < 0) lo = 0; if (lo > 15) lo = 15;
                if (hi < 0) hi = 0; if (hi > 15) hi = 15;
                blk[4 + i] = (uint8_t)(lo | (hi << 4));
            }
        }
}

static void gpu_pack_q8(uint8_t *dst, const float *w, int rows, int cols)
{
    int r, b, i;
    for (r = 0; r < rows; r++)
        for (b = 0; b < cols / 32; b++) {
            const float *v = w + (size_t)r * cols + b * 32;
            uint8_t *blk = dst + ((size_t)r * (cols / 32) + b) * 36;
            float amax = 0.0f, d;
            for (i = 0; i < 32; i++) if (fabsf(v[i]) > amax) amax = fabsf(v[i]);
            d = amax / 127.0f; if (d == 0.0f) d = 1e-8f;
            memcpy(blk, &d, 4);
            for (i = 0; i < 32; i++) {
                int q = (int)(v[i] / d + (v[i] >= 0 ? 0.5f : -0.5f));
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                blk[4 + i] = (uint8_t)(int8_t)q;
            }
        }
}

/* Optional GPU probe. It is a check, not an inference path: it proves the
 * runtime-loaded backend exists and that its numbers match the CPU reference.
 * No model is touched, and absence of OpenCL is a normal result. */
static int cmd_gpu(int argc, char **argv)
{
    qw4_gpu *g = NULL;
    qw4_gpu_buf *b;
    char err[512] = {0};
    int rows = argc > 2 ? atoi(argv[2]) : 5120;
    int cols = argc > 3 ? atoi(argv[3]) : 2048;
    const char *dt = argc > 4 ? argv[4] : "f32";
    int is_q4 = !strcmp(dt, "q4"), is_q8 = !strcmp(dt, "q8");
    int i, j, rc;
    double diff = 0.0, t0, tg, tc;
    float *w, *x, *yg, *yc, *row = NULL;
    uint8_t *qw = NULL;

    if (rows < 32 || rows > 65536 || cols < 32 || cols > 8192 || cols % 32) {
        fprintf(stderr, "qw4: gpu: use 32..65536 rows and 32..8192 cols (multiple of 32)\n");
        return 1;
    }
    rc = qw4_gpu_open(&g, err, sizeof(err));
    if (rc == 1) { printf("gpu: unavailable (%s)\n", err); return 0; }
    if (rc != 0) { fprintf(stderr, "qw4: gpu: %s\n", err); return 1; }
    printf("gpu: %s (%d compute units)\n", qw4_gpu_name(g), qw4_gpu_cus(g));
    w = (float *)malloc((size_t)rows * cols * 4);
    x = (float *)malloc((size_t)cols * 4);
    yg = (float *)malloc((size_t)rows * 4);
    yc = (float *)malloc((size_t)rows * 4);
    if (!w || !x || !yg || !yc) { fprintf(stderr, "qw4: gpu: oom\n"); return 1; }
    for (j = 0; j < cols; j++) x[j] = (float)(j % 13) * 0.01f - 0.06f;
    for (i = 0; i < rows * cols; i++) w[i] = (float)((i * 37) % 101) * 0.0001f - 0.005f;
    if (is_q4 || is_q8) {
        qw = (uint8_t *)malloc((size_t)rows * (cols / 32) * (is_q4 ? 20 : 36));
        row = (float *)malloc((size_t)cols * 4);
        if (!qw || !row) { fprintf(stderr, "qw4: gpu: oom\n"); return 1; }
        if (is_q4) gpu_pack_q4(qw, w, rows, cols); else gpu_pack_q8(qw, w, rows, cols);
        b = is_q4 ? qw4_gpu_upload_q4(g, qw, rows, cols, err, sizeof(err))
                  : qw4_gpu_upload_q8(g, qw, rows, cols, err, sizeof(err));
    } else {
        b = qw4_gpu_upload_f32(g, w, rows, cols, err, sizeof(err));
    }
    if (!b) { fprintf(stderr, "qw4: gpu: %s\n", err); return 1; }
    rc = is_q4 ? qw4_gpu_matvec_q4(g, b, x, yg, err, sizeof(err))
         : is_q8 ? qw4_gpu_matvec_q8(g, b, x, yg, err, sizeof(err))
                 : qw4_gpu_matvec_f32(g, b, x, yg, err, sizeof(err));
    if (rc != 0) { fprintf(stderr, "qw4: gpu: %s\n", err); return 1; }
    {
        qw4_mat qm;
        qm.p = qw ? (const uint8_t *)qw : (const uint8_t *)w;
        qm.dtype = is_q4 ? QT_Q4 : is_q8 ? QT_Q8 : QT_F32;
        qm.rows = rows; qm.cols = cols; qm.off = 0;
        for (i = 0; i < rows; i++) {
            float s = 0.0f;
            if (qw) {
                qw4_dequant_row(row, &qm, i);
                for (j = 0; j < cols; j++) s += row[j] * x[j];
            } else {
                for (j = 0; j < cols; j++) s += w[(size_t)i * cols + j] * x[j];
            }
            yc[i] = s;
            if (fabs((double)yg[i] - (double)s) > diff) diff = fabs((double)yg[i] - (double)s);
        }
    }
    t0 = qw4_time_ms();
    for (j = 0; j < 10; j++) {
        rc = is_q4 ? qw4_gpu_matvec_q4(g, b, x, yg, err, sizeof(err))
             : is_q8 ? qw4_gpu_matvec_q8(g, b, x, yg, err, sizeof(err))
                     : qw4_gpu_matvec_f32(g, b, x, yg, err, sizeof(err));
    }
    tg = (qw4_time_ms() - t0) / 10.0;
    t0 = qw4_time_ms();
    for (j = 0; j < 10; j++)
        for (i = 0; i < rows; i++) {
            float s = 0.0f; int k;
            for (k = 0; k < cols; k++) s += w[(size_t)i * cols + k] * x[k];
            yc[i] = s;
        }
    tc = (qw4_time_ms() - t0) / 10.0;
    printf("  matvec %dx%d %-3s: max diff %.3g  gpu %.2f ms  cpu scalar %.2f ms\n",
           rows, cols, dt, diff, tg, tc);
    printf("  note: this is a correctness probe; throughput on an integrated GPU\n"
           "        sharing host RAM is not a tokens/second measurement.\n");
    qw4_gpu_buf_free(g, b);
    qw4_gpu_close(g);
    free(w); free(x); free(yg); free(yc); free(qw); free(row);
    return diff > 1e-3;
}

/* ------------------------------------------------------------------ */
static uint64_t s_rng = 0x12345678ULL;
static float rnd(void)
{
    s_rng = s_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return ((float)((s_rng >> 33) & 0xFFFF) / 32768.0f - 1.0f);
}

static int cmp_dot(const char *name, float got, float want, float scale_eps)
{
    float tol = 1e-4f * (scale_eps > 0 ? scale_eps : 1.0f);
    float diff = got - want;
    if (diff < 0) diff = -diff;
    if (diff > tol) {
        printf("  FAIL %-14s got %.8f want %.8f (diff %.3e)\n", name, got, want, diff);
        return 1;
    }
    printf("  ok   %-14s %.8f\n", name, got);
    return 0;
}

static int cmd_selftest(void)
{
    int fails = 0, n = 1024, i, r;
    float *a, *b, *w, *ref, *out;
    uint8_t *q8, *q4;
    printf("kernel selftest (%s vs scalar C)\n", g_kern.isa);
    a = (float *)malloc((size_t)n * 4);
    b = (float *)malloc((size_t)n * 4);
    w = (float *)malloc((size_t)n * 4);
    ref = (float *)malloc((size_t)n * 4);
    out = (float *)malloc((size_t)n * 4);
    q8 = (uint8_t *)malloc((size_t)(n / 32) * QT_Q8_BYTES);
    q4 = (uint8_t *)malloc((size_t)(n / 32) * QT_Q4_BYTES);
    if (!a || !b || !w || !ref || !out || !q8 || !q4) return 1;

    for (i = 0; i < n; i++) { a[i] = rnd(); b[i] = rnd(); w[i] = 0.5f + 0.5f * rnd(); }
    fails += cmp_dot("dot_f32", g_kern.dot_f32(a, b, n), qw4_dot_f32_scalar(a, b, n), 256.0f);

    for (i = 0; i < n / 32; i++) {
        float amax = 0.0f, d;
        for (r = 0; r < 32; r++) {
            float v = b[i * 32 + r];
            if (v < 0) v = -v;
            if (v > amax) amax = v;
        }
        d = amax / 127.0f;
        memcpy(q8 + (size_t)i * QT_Q8_BYTES, &d, 4);
        for (r = 0; r < 32; r++)
            ((int8_t *)(q8 + (size_t)i * QT_Q8_BYTES + 4))[r] =
                (int8_t)(b[i * 32 + r] / d + (b[i * 32 + r] >= 0 ? 0.5f : -0.5f));
        {
            float dq = amax / 7.0f, *bb = b;
            memcpy(q4 + (size_t)i * QT_Q4_BYTES, &dq, 4);
            for (r = 0; r < 16; r++) {
                int lo = (int)(bb[i * 32 + r] / dq + 0.5f);
                int hi = (int)(bb[i * 32 + r + 16] / dq + 0.5f);
                if (lo > 7) lo = 7; if (lo < -8) lo = -8;
                if (hi > 7) hi = 7; if (hi < -8) hi = -8;
                (q4 + (size_t)i * QT_Q4_BYTES + 4)[r] = (uint8_t)((lo + 8) | ((hi + 8) << 4));
            }
        }
    }
    fails += cmp_dot("dot_q8", g_kern.dot_q8(a, q8, n), qw4_dot_q8_scalar(a, q8, n), 64.0f);
    fails += cmp_dot("dot_q4", g_kern.dot_q4(a, q4, n), qw4_dot_q4_scalar(a, q4, n), 64.0f);

    {
        static const int lens[] = { 1, 3, 7, 8, 15, 16, 17, 31, 64, 100, 1024 };
        int li, bad = 0;
        float worst = 0.0f;
        for (li = 0; li < (int)(sizeof(lens) / sizeof(lens[0])); li++) {
            int m = lens[li];
            g_kern.rmsnorm(out, a, w, m, 1e-6f);
            qw4_rmsnorm_scalar(ref, a, w, m, 1e-6f);
            for (i = 0; i < m; i++) {
                float d = out[i] - ref[i];
                if (d < 0) d = -d;
                if (d > worst) worst = d;
                if (d > 1e-4f) bad++;
            }
        }
        if (bad) { printf("  FAIL rmsnorm (%d lanes off, max diff %.3e)\n", bad, worst); fails++; }
        else printf("  ok   %-14s max diff %.3e across %d lengths\n", "rmsnorm", worst, 11);
    }

    memcpy(out, a, (size_t)n * 4);
    g_kern.vec_add(out, b, n);
    for (i = 0; i < n; i++) ref[i] = a[i] + b[i];
    {
        float md = 0.0f;
        for (i = 0; i < n; i++) { float d = out[i] - ref[i]; if (d < 0) d = -d; if (d > md) md = d; }
        if (md > 1e-6f) { printf("  FAIL vec_add max diff %.3e\n", md); fails++; }
        else printf("  ok   %-14s max diff %.3e\n", "vec_add", md);
    }

    memcpy(out, a, (size_t)n * 4);
    g_kern.vec_scale(out, 2.5f, n);
    {
        float md = 0.0f;
        for (i = 0; i < n; i++) { float d = out[i] - 2.5f * a[i]; if (d < 0) d = -d; if (d > md) md = d; }
        if (md > 1e-5f) { printf("  FAIL vec_scale max diff %.3e\n", md); fails++; }
        else printf("  ok   %-14s max diff %.3e\n", "vec_scale", md);
    }

    /* fractional tail lengths exercise the scalar epilogues */
    for (r = 1; r < 40; r += 7) {
        float g = g_kern.dot_f32(a, b, r), e = qw4_dot_f32_scalar(a, b, r);
        float d = g - e;
        if (d < 0) d = -d;
        if (d > 1e-4f) { printf("  FAIL dot_f32 tail n=%d\n", r); fails++; }
    }
    printf("%s\n", fails ? "SELFTEST FAILED" : "all kernels match scalar reference");

    free(a); free(b); free(w); free(ref); free(out); free(q8); free(q4);
#if defined(QW4_HAVE_ASM_X86)
    {   /* AVX-512 path, exercised directly: the dispatcher chooses it at runtime */
        static const int lens512[] = { 32, 64, 96, 128, 1024 };
        int li, bad = 0;
        float worst = 0.0f;
        for (li = 0; li < (int)(sizeof(lens512) / sizeof(lens512[0])); li++) {
            int m = lens512[li], nb = m / 32, b, j;
            uint8_t *q8 = (uint8_t *)malloc((size_t)nb * 36);
            uint8_t *q4 = (uint8_t *)malloc((size_t)nb * 20);
            float *x = (float *)malloc((size_t)m * 4);
            float df, dq;
            for (j = 0; j < m; j++) x[j] = 0.25f * (float)((j % 19) - 9);
            for (b = 0; b < nb; b++) {
                float d = 0.01f * (float)(b + 1);
                memcpy(q8 + (size_t)b * 36, &d, 4);
                memcpy(q4 + (size_t)b * 20, &d, 4);
                for (j = 0; j < 32; j++) {
                    q8[(size_t)b * 36 + 4 + j] = (uint8_t)(int8_t)((j * 7 + b) % 200 - 100);
                    if (j < 16)
                        q4[(size_t)b * 20 + 4 + j] =
                            (uint8_t)(((j * 3 + b) & 0x0F) | (((j * 5 + 1) & 0x0F) << 4));
                }
            }
            df = qw4_dot_f32_avx512(x, x, m) - qw4_dot_f32_scalar(x, x, m);
            if (df < 0) df = -df;
            if (df > worst) worst = df;
            if (df > 1e-3f) bad++;
            dq = qw4_dot_q8_avx512(x, q8, m) - qw4_dot_q8_scalar(x, q8, m);
            if (dq < 0) dq = -dq;
            if (dq > worst) worst = dq;
            if (dq > 1e-3f) bad++;
            dq = qw4_dot_q4_avx512(x, q4, m) - qw4_dot_q4_scalar(x, q4, m);
            if (dq < 0) dq = -dq;
            if (dq > worst) worst = dq;
            if (dq > 1e-3f) bad++;
            free(q8); free(q4); free(x);
        }
        if (bad) { printf("  FAIL avx512 (%d mismatches, max diff %.3e)\n", bad, worst); fails++; }
        else printf("  ok   %-14s max diff %.3e across 5 lengths\n", "avx512 dots", worst);
    }
#endif

    /* The JSON parser is new code with a segfault in its history, and it sits
     * in front of every HTTP request. It gets the same treatment as a kernel:
     * prove it, do not assume it. */
    {
        int jf = qw4_json_selftest();
        if (jf) { printf("  FAIL json (%d)\n", jf); fails++; }
        else printf("  ok   %-14s parse, escapes, rejects, depth, roundtrip\n", "json");
    }

    /* Every tier the dispatcher can select is compared against the scalar
     * reference, so a machine that lands on the wrong rung finds out rather
     * than producing quietly wrong numbers. */
    fails += qw4_selftest_tiers();

    /* The hyper-connection fast path against a plain-loop reference. */
    fails += qw4_hc_selftest();

    /* The prefill byte column and its rate must share a byte base, or the pair
     * reads as one number in two units - which is how "96.9 MB/token, 1.69
     * GiB/s" passed review. Read as decimal MB the same column implies 1.78
     * GiB/s, and that has to be rejected. */
    if (qw4_moe_units_ok(96.9, 55.8, 1.696) &&
        !qw4_moe_units_ok(101.6, 55.8, 1.696))
        printf("  ok   %-14s 96.9 MiB/token at 55.8 ms/token is 1.70 GiB/s\n",
               "moe units");
    else { printf("  FAIL moe units\n"); fails++; }

    return fails ? 1 : 0;
}

/* ------------------------------------------------------------------ */
static int cmd_tokenize(const char *path, const char *text)
{
    qw4_model m;
    char err[256] = {0};
    qw4_tokenizer *t;
    int ids[4096], n, i;
    char buf[8192];
    int bn;
    if (qw4_model_load(path, &m, err, sizeof(err)) != 0) {
        fprintf(stderr, "qw4: %s\n", err);
        return 1;
    }
    if (!m.vocab_blob) { fprintf(stderr, "qw4: model has no tokenizer\n"); return 1; }
    t = qw4_tok_new(m.vocab_blob, m.vocab_blob_len, m.merge_blob, m.merge_blob_len);
    if (!t) { fprintf(stderr, "qw4: bad tokenizer blobs\n"); return 1; }
    n = qw4_tok_encode(t, text, ids, 4096);
    printf("tokens (%d):", n);
    for (i = 0; i < n; i++) printf(" %d", ids[i]);
    printf("\n");
    bn = qw4_tok_decode(t, ids, n, buf, sizeof(buf));
    printf("roundtrip (%d bytes): %.*s\n", bn, bn, buf);
    qw4_tok_free(t);
    qw4_model_free(&m);
    return 0;
}

int main(int argc, char **argv)
{
    const char *cmd;
    setvbuf(stdout, NULL, _IONBF, 0);
    qw4_kernels_init();
    if (argc < 2) { usage(); return 1; }
    cmd = argv[1];

    if (!strcmp(cmd, "info")) return cmd_info();
    if (!strcmp(cmd, "selftest")) return cmd_selftest();
    if (!strcmp(cmd, "bench")) return cmd_bench(argc, argv);
    if (!strcmp(cmd, "serve")) return qw4_serve_main(argc, argv);
    if (!strcmp(cmd, "gpu")) return cmd_gpu(argc, argv);
    if (!strcmp(cmd, "-h") || !strcmp(cmd, "--help") || !strcmp(cmd, "help")) { usage(); return 0; }
    if (argc < 3) { usage(); return 1; }
    if (!strcmp(cmd, "inspect")) return cmd_inspect2(argv[2]);
    if (!strcmp(cmd, "plan")) return cmd_plan(argc, argv);
    if (!strcmp(cmd, "run")) return cmd_run(argc, argv);
    if (!strcmp(cmd, "tokenize") && argc > 3) return cmd_tokenize(argv[2], argv[3]);

    usage();
    return 1;
}
