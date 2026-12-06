/* Planner: turn a hardware probe into concrete runtime parameters.
 * This is the "auto adjust" brain: threads, context, quantisation preference,
 * whether the n-gram table is resident, KV precision. Prefetch distance is not
 * a plan knob: the kernels own it as a fixed 384-512 B lead (see the PRECONDITION
 * note in kernels_x86_64.S), because a per-call argument buys nothing measurable.
 */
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

    /* --- threads: physical cores plus half the SMT siblings ---
     * Measured on the 8840HS (8C/16T) with blocked row partitioning: 12
     * threads beat 8 interleaved on warm decode (+4.5%), on the L3-resident
     * bench q4 (+15-20%) and on streaming bench q4 (+20%), while all 16
     * logical threads lose to 8 on decode (-11%). The extra siblings add
     * memory-level parallelism the blocked streams can use; the rest is
     * oversubscription. physical*3/2 capped at logical gives 12 here and
     * exactly physical on a machine without SMT. A caller can still
     * override with --threads. */
    threads = hw->n_physical > 0 ? hw->n_physical + hw->n_physical / 2
                                 : hw->n_logical;
    if (hw->n_logical > 0 && threads > hw->n_logical) threads = hw->n_logical;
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
            /* The arena is off by default because it measured slower than the
             * page cache on this machine's SSD. At this speed the trade is
             * different, but a switch here would be a guess: recommend a size
             * from RAM instead, and say what it is for. */
            uint64_t rec = avail_mb / 4;
            if (rec > 8192) rec = 8192;
            note(p, "model (%.1f GB) exceeds free RAM and storage is slow (~%llu MB/s): "
                    "expect a stall per token; try --expert-cache %llu to hold the hot "
                    "set in an arena instead of the page cache", weights_mb / 1024.0,
                 (unsigned long long)hw->disk_read_mbps, (unsigned long long)rec);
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

    /* Prefetch distance lives in the kernel, not here. It was computed from
     * l2_kb/l3_kb into prefetch_rows for a year and read by nothing - a fake
     * decision (R4), so it is gone. The kernels carry a fixed 384 B (q4) / 512 B
     * (q8) lead, measured on the real model at +3.6% decode. */

    /* Expert arena: off by default, and that is a measurement, not a guess.
     * On a 15.6 GB machine with a 49 GB model, eight rounds interleaved (16
     * tokens, ctx 128, 8 threads, same prompt) gave 3.81-3.98 tok/s with the
     * weights mapped by the OS and 2.93-3.04 tok/s with a 2 GB arena filled by
     * pread - a 25% loss. pread copies the slab (drive -> page cache -> arena)
     * and the arena's gigabytes are taken away from the page cache that was
     * mapping the same pages for free, and about half the routed slabs still
     * have to be read (52.9% hit, counted honestly: a prefetched slab is a
     * miss, not a hit).
     *
     * Keep it reachable: --expert-cache <mb> exists for machines where the page
     * cache is the problem (cold file, hostile reclaim policy), where the arena
     * turns a 0.67 tok/s first run into 2.7. */
    p->expert_cache_mb = 0;

    /* --- GPU: decide, and say which way ---
     * The offload exists (gpu_accel.c over gpu_opencl.c) and is safe to leave
     * available: it uploads lazily and falls back to the CPU per matrix when the
     * driver refuses. What it is not is measured on any machine in this tree, so
     * the planner decides from one hardware fact it can check -- whether the
     * device has memory of its own -- and prints the reason either way. */
    p->use_gpu = 0;
    if (hw->gpu_present) {
        const char *name = hw->gpu_name[0] ? hw->gpu_name : "accelerator";
        if (!hw->gpu_vram_mb) {
            note(p, "gpu %s: device memory unknown, so the offload stays off "
                    "(QW4_GPU=1 forces it)", name);
        } else if (qw4_hw_gpu_useful(hw)) {
            p->use_gpu = 1;
            note(p, "gpu %s with %llu MB of its own memory: dense matvecs offloaded "
                    "(QW4_GPU=0 stays on the CPU); unmeasured path, so compare before "
                    "trusting it", name, (unsigned long long)hw->gpu_vram_mb);
        } else {
            note(p, "gpu %s has %llu MB of device memory: integrated-class, which the "
                    "backend notes is slower than AVX2, so compute stays on the CPU",
                 name, (unsigned long long)hw->gpu_vram_mb);
        }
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
    fprintf(f, "  gpu offload  : %s\n", p->use_gpu ? "on (auto)" : "off");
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
        } else if (!strcmp(key, "gpu")) {
            if (!strcmp(val, "none")) {
                hw->gpu_present = 0;
                hw->gpu_vram_mb = 0;
            } else {
                int v = atoi(val);
                if (v < 0 || v > 1048576) goto bad;
                hw->gpu_present = 1;
                hw->gpu_vram_mb = (uint64_t)v;
            }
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
