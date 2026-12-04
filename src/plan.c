/* Planner: turn a hardware probe into concrete runtime parameters.
 * This is the "auto adjust" brain: threads, context, quantisation preference,
 * whether the n-gram table is resident, prefetch distance, KV precision. */
#include "qw4.h"
#include <string.h>
#include <stdlib.h>
#include <stdarg.h>

static int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

static void note(qw4_plan *p, const char *fmt, ...)
{
    size_t len = strlen(p->notes);
    va_list ap;
    if (len >= sizeof(p->notes) - 2) return;
    va_start(ap, fmt);
    vsnprintf(p->notes + len, sizeof(p->notes) - len, fmt, ap);
    va_end(ap);
    len = strlen(p->notes);
    if (len < sizeof(p->notes) - 1) { p->notes[len] = '\n'; p->notes[len + 1] = 0; }
}

void qw4_plan_make(const qw4_hw *hw, const qw4_model *m, uint64_t file_bytes, qw4_plan *p)
{
    uint64_t bytes_per_param;
    uint64_t weights_mb, avail_mb, ctx_budget_mb;
    int threads;

    memset(p, 0, sizeof(*p));
    if (!m) return;

    /* --- threads: physical cores ---
     * SMT siblings do not help a bandwidth-bound matvec and they halve the
     * private cache per thread, so the default is one thread per physical core.
     * A caller can still override with --threads. */
    threads = hw->n_physical > 0 ? hw->n_physical : hw->n_logical;
    threads = clampi(threads, 1, 64);
    if (hw->ram_total_mb < 4096) threads = clampi(threads, 1, 4);
    p->threads = threads;

    /* --- weight residency ---
     * Weights are always memory mapped: a private copy would double the RAM
     * footprint for no gain, and mmap at least lets the page cache evict.
     * What changes is whether that mapping can hold, and the note has to say
     * which case we are in -- the failure mode below is a stall per token, and
     * a user who is not told that will assume the engine is broken. */
    bytes_per_param = m->tok_embd.dtype == QT_F32 ? 4 :
                      m->tok_embd.dtype == QT_Q8 ? 1 : 1;
    if (m->tok_embd.dtype == QT_Q4) bytes_per_param = 1; /* 0.5B/elem + scales */
    weights_mb = (uint64_t)((double)file_bytes / (1024.0 * 1024.0));

    avail_mb = hw->ram_avail_mb ? hw->ram_avail_mb : hw->ram_total_mb / 2;
    /* keep 25% of RAM free for activations, page cache and the OS */
    if (avail_mb > 2048) avail_mb = avail_mb - avail_mb / 4;

    p->mmap_weights = 1;
    if (weights_mb > avail_mb) {
        if (hw->disk_read_mbps >= 200) {
            note(p, "model (%.1f GB) exceeds free RAM: mapped and streamed from a fast "
                    "device (~%llu MB/s)", weights_mb / 1024.0,
                 (unsigned long long)hw->disk_read_mbps);
        } else if (hw->disk_read_mbps) {
            note(p, "model (%.1f GB) exceeds free RAM and storage is slow (~%llu MB/s): "
                    "expect a stall per token; an expert cache is sized below to keep "
                    "the hot set resident", weights_mb / 1024.0,
                 (unsigned long long)hw->disk_read_mbps);
        } else {
            note(p, "model (%.1f GB) exceeds free RAM; storage speed unknown (probe file "
                    "too small to measure) so residency cannot be predicted",
                 weights_mb / 1024.0);
        }
    }

    /* --- quantisation preference when the user hands us f32 weights --- */
    if (m->tok_embd.dtype == QT_F32) {
        if (weights_mb * 4 > avail_mb) {
            p->prefer_dtype = QT_Q4;
            note(p, "f32 weights will not fit: convert to q4 (roughly 4.5x smaller)");
        } else if (weights_mb * 2 > avail_mb) {
            p->prefer_dtype = QT_Q8;
            note(p, "f32 weights tight: convert to q8 (roughly 3.5x smaller)");
        } else {
            p->prefer_dtype = QT_F32;
        }
    } else {
        p->prefer_dtype = m->tok_embd.dtype;
    }

    /* --- context: derived from KV bytes per token and spare RAM --- */
    {
        double kv_per_token = 0.0;
        int i;
        for (i = 0; i < m->cfg.n_layer; i++) {
            if (m->layers[i].is_linear) continue;
            kv_per_token += 2.0 * m->cfg.n_kv_heads * m->cfg.head_dim * 4.0;
            kv_per_token += 1.0 * m->cfg.idx_head_dim * 4.0;   /* indexer key */
        }
        if (kv_per_token < 1.0) kv_per_token = 1.0;
        ctx_budget_mb = (uint64_t)(avail_mb / 5);
        {
            double max_ctx = (double)ctx_budget_mb * 1024.0 * 1024.0 / kv_per_token;
            int ctx = (int)(max_ctx > 1e6 ? 1e6 : max_ctx);
            if (ctx > 4096) ctx &= ~2047;                   /* 2K granularity */
            if (ctx < 2048) ctx = 2048;
            if (ctx > m->cfg.ctx_max) ctx = m->cfg.ctx_max;
            p->n_ctx = ctx;
            p->kv_f16 = (bytes_per_param < 4 && ctx >= 65536) ? 1 : 0;
            if (p->kv_f16) note(p, "kv cache stored as f16 to stretch the context to %d tokens", ctx);
            note(p, "kv cache costs %.2f KB per token, context set to %d tokens",
                 kv_per_token / 1024.0, ctx);
        }
    }

    /* --- n-gram table: 20B params, so only resident when it clearly fits --- */
    p->use_ngram = 1;
    if (m->ngram.rows > 0) {
        uint64_t ng_bytes = (uint64_t)m->ngram.rows * (uint64_t)m->ngram.cols *
                            (m->ngram.dtype == QT_F16 ? 2 : 4);
        if (ng_bytes > (uint64_t)avail_mb * 1024 * 1024 / 2) {
            p->use_ngram = 0;
            note(p, "n-gram table needs %.1f GB: disabled on this machine", ng_bytes / 1073741824.0);
        }
    }

    /* --- prefetch / cache tuning from measured cache + bandwidth --- */
    p->prefetch_rows = 2;
    if (hw->l2_kb >= 1024) p->prefetch_rows = 4;
    if (hw->l3_kb >= 16384) p->prefetch_rows = 8;
    if (hw->ram_total_mb >= 32768 && p->threads >= 8) p->prefetch_rows = 12;

    p->expert_cache_mb = 0;
    if (m->cfg.n_expert > 8 && file_bytes > 0) {
        uint64_t model_mb = file_bytes >> 20;
        uint64_t free_mb = hw->ram_avail_mb;
        if (model_mb > free_mb && free_mb > 1024) {
            /* The model does not fit. Mapping it and letting the page cache
             * decide is the worst policy available: every token routes to a
             * fresh random set of experts, pages are evicted before reuse and
             * the faults happen one at a time. Hold a fixed working set of
             * expert slabs in a private arena instead and fill it by pread. */
            uint64_t budget = (free_mb * 55) / 100;
            if (budget > 4096) budget = 4096;
            p->expert_cache_mb = (int)budget;
            note(p, "model needs %llu MB, only %llu MB ram free: %d MB expert cache",
                 (unsigned long long)model_mb, (unsigned long long)free_mb, p->expert_cache_mb);
        }
    }

    if (hw->gpu_present) {
        note(p, "gpu detected (%s); this build has CPU kernels only, so weights stay in "
                "host memory and the planner only uses the gpu name for reporting",
             hw->gpu_name[0] ? hw->gpu_name : "accelerator");
    }
    /* report what the dispatcher actually selected, not what the cpu could do */
    note(p, "kernels: %s", g_kern.isa);
}

void qw4_plan_print(const qw4_plan *p, FILE *f)
{
    fprintf(f, "plan:\n");
    fprintf(f, "  threads      : %d\n", p->threads);
    fprintf(f, "  context      : %d tokens%s\n", p->n_ctx, p->kv_f16 ? " (f16 kv)" : "");
    fprintf(f, "  weights      : %s\n", p->mmap_weights ? "mmap" : "read into ram");
    fprintf(f, "  preferred qt : %s\n", p->prefer_dtype == QT_Q4 ? "q4" :
                                         p->prefer_dtype == QT_Q8 ? "q8" : "f32");
    fprintf(f, "  ngram table  : %s\n", p->use_ngram ? "on" : "off");
    fprintf(f, "  expert cache : %d MB\n", p->expert_cache_mb);
    fprintf(f, "  prefetch     : %d rows\n", p->prefetch_rows);
    if (p->notes[0]) fprintf(f, "  decisions:\n    %s", p->notes);
}

/* Testability hook (R4): override the probe with explicit hardware facts so
 * the slow-machine path can be exercised on a fast one. Unknown keys are an
 * error, not a silently ignored tuning hint. */
int qw4_plan_assume(qw4_hw *hw, const char *spec, char *err, size_t errlen)
{
    const char *p = spec;
    if (err && errlen) err[0] = 0;
    if (!spec || !*spec) return 0;
    while (*p) {
        char key[32], val[64];
        const char *comma = strchr(p, ',');
        size_t len = comma ? (size_t)(comma - p) : strlen(p);
        char *eq;
        if (len == 0 || len >= sizeof(key)) goto bad;
        memcpy(key, p, len); key[len] = 0;
        p += len;
        if (*p == ',') p++;
        eq = strchr(key, '=');
        if (!eq) goto bad;
        *eq = 0;
        snprintf(val, sizeof(val), "%s", eq + 1);
        if (!strcmp(key, "ram")) {
            unsigned long v = strtoul(val, NULL, 10);
            if (!v || v > 1048576UL) goto bad;
            hw->ram_total_mb = (uint64_t)v;
            hw->ram_avail_mb = (uint64_t)v - (uint64_t)v / 4;
        } else if (!strcmp(key, "cores")) {
            int v = atoi(val);
            if (v < 1 || v > 256) goto bad;
            hw->n_physical = v;
            hw->n_logical = v > 128 ? 256 : v * 2;
        } else if (!strcmp(key, "isa")) {
            if (qw4_kernels_select(val) != 0) goto bad;
            if (!strcmp(val, "scalar")) {
                hw->has_avx2 = hw->has_fma = 0;
                hw->has_avx512f = hw->has_avx512bw = 0;
                hw->has_avx512_vnni = hw->has_neon = hw->has_sve = 0;
            }
        } else if (!strcmp(key, "disk")) {
            hw->disk_read_mbps = strtoul(val, NULL, 10);
        } else if (!strcmp(key, "l3")) {
            int v = atoi(val);
            if (v < 0 || v > 1048576) goto bad;
            hw->l3_kb = v;
        } else {
            goto bad;
        }
    }
    return 0;
bad:
    if (err && errlen)
        snprintf(err, errlen, "bad --assume spec '%s'; use ram=,cores=,isa=,disk=,l3=", spec);
    return 1;
}
