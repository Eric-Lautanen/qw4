/* GGUF reader / mapping auditor for QW4.
 *
 * Why this exists before the writer: the released Qwen4 GGUF is 36 GB, and a
 * converter that discovers a missing tensor after rewriting 36 GB is a wasted
 * hour. This tool reads only the header (a few MB at the front of the file), so
 * it can validate an in-progress download, print the exact tensor inventory,
 * and refuse -- by name -- anything the engine cannot represent yet: the
 * hyper-connection stack, the per-layer embedding table and the fused QKV
 * layout are all structural, not renames.
 *
 * Modes:
 *   qw4-convert --list  <file.gguf>   inventory + destination of every tensor
 *   qw4-convert --check <file.gguf>   exit 1 unless every tensor maps
 *   qw4-convert <in.gguf> <out.qw4>   reserved: the writer lands with the
 *                                     model.c work (run under mode 3 and the
 *                                     missing tensors are named, not guessed)
 *
 * The parser follows gguf v2/v3: magic "GGUF", u32 version, u64 n_tensors,
 * u64 n_kv, then key/value pairs, then the tensor table (name, u32 n_dims,
 * u64 dims[], u32 type, u64 offset).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>

#define MAX_T 1024
#define MAX_NAME 96

enum { M_MAP = 0, M_SPLIT, M_CONCAT, M_REFUSE };

typedef struct {
    char     name[MAX_NAME];
    uint32_t ndim;
    uint64_t ne[4];
    uint32_t type;
    uint64_t off;
} ginfo;

static ginfo g_t[MAX_T];
static int   g_nt;

/* ---------------------------------------------------------------- */
/* readers                                                          */
/* ---------------------------------------------------------------- */
typedef struct { FILE *f; int bad; } rd;

static uint32_t r_u32(rd *r)
{
    uint8_t b[4] = {0, 0, 0, 0};
    if (fread(b, 1, 4, r->f) != 4) { r->bad = 1; return 0; }
    return (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
}

static uint64_t r_u64(rd *r)
{
    uint64_t lo = r_u32(r), hi = r_u32(r);
    return lo | (hi << 32);
}

/* read a gguf string, keep at most cap-1 bytes, always consume all n */
static void r_str(rd *r, char *dst, size_t cap)
{
    uint64_t n = r_u64(r);
    size_t keep = 0;
    if (r->bad) return;
    if (dst && cap > 1) keep = n < cap - 1 ? (size_t)n : cap - 1;
    if (keep) {
        if (fread(dst, 1, keep, r->f) != keep) r->bad = 1;
        dst[keep] = 0;
    }
    if (n > keep) {
        if (fseek(r->f, (long)(n - keep), SEEK_CUR) != 0) r->bad = 1;
    }
}

static void skip_val(rd *r, uint32_t type);

static void skip_array(rd *r)
{
    uint32_t at = r_u32(r);
    uint64_t n = r_u64(r);
    uint64_t i;
    if (r->bad) return;
    if (at == 8) {                      /* array of strings */
        for (i = 0; i < n && !r->bad; i++) r_str(r, NULL, 0);
        return;
    }
    {
        size_t esz = 4;
        switch (at) {
        case 0: case 1: case 7: esz = 1; break;
        case 2: case 3: esz = 2; break;
        case 10: case 11: case 12: esz = 8; break;
        default: esz = 4; break;
        }
        if (fseek(r->f, (long)(n * esz), SEEK_CUR) != 0) r->bad = 1;
    }
}

static void skip_val(rd *r, uint32_t type)
{
    switch (type) {
    case 0: case 1: case 7: if (fseek(r->f, 1, SEEK_CUR)) r->bad = 1; break;
    case 2: case 3:         if (fseek(r->f, 2, SEEK_CUR)) r->bad = 1; break;
    case 4: case 5: case 6: if (fseek(r->f, 4, SEEK_CUR)) r->bad = 1; break;
    case 10: case 11: case 12: if (fseek(r->f, 8, SEEK_CUR)) r->bad = 1; break;
    case 8: r_str(r, NULL, 0); break;
    case 9: skip_array(r); break;
    default: r->bad = 1; break;
    }
}

/* ---------------------------------------------------------------- */
/* ggml storage types                                               */
/* ---------------------------------------------------------------- */
typedef struct { const char *nm; uint32_t block; uint32_t bytes; } gtype;

static const gtype g_types[] = {
    { "F32",    1,   4 }, { "F16",    1,   2 }, { "Q4_0",  32,  18 },
    { "Q4_1",  32,  20 }, { "Q5_0",  32,  22 }, { "Q5_1",  32,  24 },
    { "Q8_0",  32,  34 }, { "Q8_1",  32,  36 }, { "Q2_K", 256,  84 },
    { "Q3_K", 256, 110 }, { "Q4_K", 256, 144 }, { "Q5_K", 256, 176 },
    { "Q6_K", 256, 210 }, { "Q8_K", 256, 292 }, { "IQ4_NL", 32, 18 },
    { "BF16",   1,   2 }, { "IQ2_XXS", 256, 66 }
};

static const gtype *type_of(uint32_t t)
{
    /* index table only covers the ids we expect; anything else is reported raw */
    static const struct { uint32_t id; int idx; } map[] = {
        {0,0},{1,1},{2,2},{3,3},{6,4},{7,5},{8,6},{9,7},{10,8},{11,9},
        {12,10},{13,11},{14,12},{15,13},{28,14},{30,15},{18,16}
    };
    size_t i;
    for (i = 0; i < sizeof(map) / sizeof(map[0]); i++)
        if (map[i].id == t) return &g_types[map[i].idx];
    return NULL;
}

static uint64_t tensor_bytes(const ginfo *t)
{
    const gtype *g = type_of(t->type);
    uint64_t n = 1, i;
    if (!g) return 0;
    for (i = 0; i < t->ndim; i++) n *= t->ne[i];
    return (n / g->block) * g->bytes;
}

/* ---------------------------------------------------------------- */
/* mapping: gguf tensor -> container tensor(s)                       */
/* ---------------------------------------------------------------- */
#define DSTBUF 160

static int map_name(const char *nm, char *dst, size_t dstlen, const char **why)
{
    int layer = -1;
    const char *suf = nm;

    if (!strncmp(nm, "blk.", 4)) {
        layer = atoi(nm + 4);
        suf = strchr(nm + 4, '.');
        if (!suf) { *why = "unparsable block name"; return M_REFUSE; }
        suf++;
    } else if (!strcmp(nm, "token_embd.weight")) {
        snprintf(dst, dstlen, "token_embd.weight");
        return M_MAP;
    } else if (!strcmp(nm, "output.weight")) {
        snprintf(dst, dstlen, "output.weight");
        return M_MAP;
    } else if (!strcmp(nm, "per_layer_token_embd.weight")) {
        *why = "PLE table: per-layer embedding, streamed from its own file";
        return M_REFUSE;
    } else if (!strncmp(nm, "output_hc_", 10)) {
        *why = "hyper-connection output mixer (residual is 4x hidden)";
        return M_REFUSE;
    } else {
        *why = "unknown top-level tensor";
        return M_REFUSE;
    }

    if (!strcmp(suf, "ffn_gate_inp.weight")) {
        snprintf(dst, dstlen, "blk.%d.moe.router.weight", layer);
        return M_MAP;
    }
    if (!strcmp(suf, "ffn_gate_exps.weight")) {
        snprintf(dst, dstlen, "blk.%d.moe.exp.gate", layer);
        return M_MAP;
    }
    if (!strcmp(suf, "ffn_up_exps.weight")) {
        snprintf(dst, dstlen, "blk.%d.moe.exp.up", layer);
        return M_MAP;
    }
    if (!strcmp(suf, "ffn_down_exps.weight")) {
        snprintf(dst, dstlen, "blk.%d.moe.exp.down", layer);
        return M_MAP;
    }
    if (!strcmp(suf, "ffn_gate_shexp.weight")) {
        snprintf(dst, dstlen, "blk.%d.moe.shared.gate", layer);
        return M_MAP;
    }
    if (!strcmp(suf, "ffn_up_shexp.weight")) {
        snprintf(dst, dstlen, "blk.%d.moe.shared.up", layer);
        return M_MAP;
    }
    if (!strcmp(suf, "ffn_down_shexp.weight")) {
        snprintf(dst, dstlen, "blk.%d.moe.shared.down", layer);
        return M_MAP;
    }
    if (!strcmp(suf, "ffn_gate_inp_shexp.weight")) {
        *why = "shared-expert scalar gate: the MoE path has no gate for it";
        return M_REFUSE;
    }
    if (!strncmp(suf, "hc_", 3)) {
        *why = "hyper-connection stack (4 branches, rank 256)";
        return M_REFUSE;
    }
    if (!strcmp(suf, "ssm_out.weight")) {
        snprintf(dst, dstlen, "blk.%d.gdn.out.weight", layer);
        return M_MAP;
    }
    if (!strcmp(suf, "ssm_conv1d.weight")) {
        snprintf(dst, dstlen, "blk.%d.gdn.conv.weight", layer);
        return M_MAP;
    }
    if (!strcmp(suf, "ssm_a")) {
        snprintf(dst, dstlen, "blk.%d.gdn.a_log", layer);
        return M_MAP;
    }
    if (!strcmp(suf, "ssm_dt.bias")) {
        snprintf(dst, dstlen, "blk.%d.gdn.dt.bias", layer);
        return M_MAP;
    }
    if (!strcmp(suf, "ssm_norm.weight")) {
        *why = "per-head GDN norm: gdn_forward has no norm stage";
        return M_REFUSE;
    }
    if (!strcmp(suf, "ssm_beta_alpha.weight")) {
        snprintf(dst, dstlen, "blk.%d.gdn.a.weight + blk.%d.gdn.b.weight (32 cols each)", layer, layer);
        return M_SPLIT;
    }
    if (!strcmp(suf, "attn_qkv_gate.weight")) {
        snprintf(dst, dstlen, "blk.%d.gdn.qk.weight + .v.weight + .z.weight (4096 rows each)", layer);
        return M_SPLIT;
    }
    if (!strcmp(suf, "attn_q.weight")) {
        snprintf(dst, dstlen, "blk.%d.sa.q.weight", layer);
        return M_MAP;
    }
    if (!strcmp(suf, "attn_k.weight") || !strcmp(suf, "attn_v.weight")) {
        snprintf(dst, dstlen, "blk.%d.sa.kv.weight (k|v concatenated)", layer);
        return M_CONCAT;
    }
    if (!strcmp(suf, "attn_output.weight")) {
        snprintf(dst, dstlen, "blk.%d.sa.o.weight", layer);
        return M_MAP;
    }
    if (!strcmp(suf, "indexer.q_proj.weight")) {
        snprintf(dst, dstlen, "blk.%d.sa.idx.q.weight", layer);
        return M_MAP;
    }
    if (!strcmp(suf, "indexer.k_proj.weight")) {
        snprintf(dst, dstlen, "blk.%d.sa.idx.k.weight", layer);
        return M_MAP;
    }
    if (!strncmp(suf, "indexer.", 8) &&
        (!strcmp(suf + 8, "k_norm.weight") || !strcmp(suf + 8, "q_norm.weight"))) {
        *why = "indexer key norm: sa_forward keeps no normalised index key";
        return M_REFUSE;
    }
    if (!strcmp(suf, "attn_q_norm.weight") || !strcmp(suf, "attn_k_norm.weight") ||
        !strcmp(suf, "q_norm.weight") || !strcmp(suf, "k_norm.weight")) {
        *why = "per-head q/k norm (256 wide): sa_forward has no qk norm stage";
        return M_REFUSE;
    }
    if (!strncmp(suf, "ple_", 4)) {
        *why = "PLE branch tensors (block 1 only)";
        return M_REFUSE;
    }
    if (!strcmp(suf, "attn_norm.weight") || !strcmp(suf, "ffn_norm.weight")) {
        *why = "unexpected: hc_*_norm replaces these in the released model";
        return M_REFUSE;
    }
    *why = "unmapped tensor";
    return M_REFUSE;
}

/* ---------------------------------------------------------------- */
/* metadata we care about                                           */
/* ---------------------------------------------------------------- */
typedef struct {
    char arch[32];
    int64_t n_layer, n_embd, n_expert, n_expert_used, moe_ff, hc, hc_rank;
    int64_t vocab, ctx, ple_ngram, ple_heads, compress;
    double  rope_base, eps;
} meta;

static void read_header(rd *r, meta *mt)
{
    uint32_t ver = r_u32(r);
    uint64_t nt = r_u64(r), nkv = r_u64(r), i;
    char key[128];

    memset(mt, 0, sizeof(*mt));
    printf("gguf version %" PRIu32 ", tensors %" PRIu64 ", kv pairs %" PRIu64 "\n",
           ver, nt, nkv);
    if (ver < 2 || ver > 3) { printf("unsupported gguf version\n"); r->bad = 1; }

    for (i = 0; i < nkv && !r->bad; i++) {
        uint32_t vt;
        r_str(r, key, sizeof(key));
        vt = r_u32(r);
        if (vt == 8 && !strcmp(key, "general.architecture")) {
            /* read straight into the field: copying through a 256 byte buffer
             * made the compiler (correctly) warn about truncation here. */
            r_str(r, mt->arch, sizeof(mt->arch));
        } else if (vt == 4 || vt == 5 || vt == 10 || vt == 11) {
            /* width is part of the type: v2/v3 writers store almost all of
             * these as u32, so reading 8 bytes here would desynchronise the
             * whole table. Sign-extend the i32 case instead. */
            int64_t v;
            if (vt == 4)      v = (int64_t)r_u32(r);
            else if (vt == 5) v = (int64_t)(int32_t)r_u32(r);
            else              v = (int64_t)r_u64(r);
            if (!strcmp(key, "qwen4exp.block_count")) mt->n_layer = v;
            else if (!strcmp(key, "qwen4exp.embedding_length")) mt->n_embd = v;
            else if (!strcmp(key, "qwen4exp.expert_count")) mt->n_expert = v;
            else if (!strcmp(key, "qwen4exp.expert_used_count")) mt->n_expert_used = v;
            else if (!strcmp(key, "qwen4exp.expert_feed_forward_length")) mt->moe_ff = v;
            else if (!strcmp(key, "qwen4exp.hyper_connection.count")) mt->hc = v;
            else if (!strcmp(key, "qwen4exp.hyper_connection.low_rank")) mt->hc_rank = v;
            else if (!strcmp(key, "qwen4exp.context_length")) mt->ctx = v;
            else if (!strcmp(key, "qwen4exp.attention.full_attention_interval")) mt->compress = v;
            else if (!strcmp(key, "qwen4exp.ple.ngram_size")) mt->ple_ngram = v;
            else if (!strcmp(key, "qwen4exp.ple.heads_per_ngram")) mt->ple_heads = v;
        } else if (vt == 6) {
            uint8_t b[4];
            float f;
            if (fread(b, 1, 4, r->f) != 4) { r->bad = 1; break; }
            memcpy(&f, b, 4);
            if (!strcmp(key, "qwen4exp.rope.freq_base")) mt->rope_base = (double)f;
            if (!strcmp(key, "qwen4exp.attention.layer_norm_rms_epsilon")) mt->eps = (double)f;
        } else {
            skip_val(r, vt);
        }
    }

    g_nt = 0;
    for (i = 0; i < nt && !r->bad && g_nt < MAX_T; i++) {
        ginfo *t = &g_t[g_nt++];
        uint32_t d;
        r_str(r, t->name, sizeof(t->name));
        t->ndim = r_u32(r);
        if (t->ndim > 4) { printf("tensor %s: %" PRIu32 " dims, skipping\n", t->name, t->ndim); r->bad = 1; break; }
        for (d = 0; d < t->ndim; d++) t->ne[d] = r_u64(r);
        for (d = t->ndim; d < 4; d++) t->ne[d] = 1;
        t->type = r_u32(r);
        t->off = r_u64(r);
    }
    if ((uint64_t)g_nt < nt) printf("note: table truncated at %d tensors\n", g_nt);
}

static void print_meta(const meta *mt)
{
    printf("arch %s: layers %" PRId64 ", hidden %" PRId64 ", experts %" PRId64
           " (top %" PRId64 "), moe_ff %" PRId64 "\n",
           mt->arch[0] ? mt->arch : "?", mt->n_layer, mt->n_embd, mt->n_expert,
           mt->n_expert_used, mt->moe_ff);
    printf("           hyper-connections %" PRId64 " x rank %" PRId64
           ", rope base %.0f, rms eps %.3g\n", mt->hc, mt->hc_rank, mt->rope_base, mt->eps);
    printf("           ple ngram %" PRId64 " x %" PRId64 " heads, ctx %" PRId64 "\n",
           mt->ple_ngram, mt->ple_heads, mt->ctx);
}

int main(int argc, char **argv)
{
    rd r;
    meta mt;
    int list = 0, check = 0, i, refused = 0, mapped = 0, special = 0;
    uint64_t bytes = 0, b_ref = 0;
    const char *path;

    if (argc < 2) {
        printf("usage: qw4-convert --list|--check <file.gguf> [out.qw4]\n");
        return 2;
    }
    if (!strcmp(argv[1], "--list")) { list = 1; path = argv[2]; }
    else if (!strcmp(argv[1], "--check")) { check = 1; path = argv[2]; }
    else if (argc >= 3 && argv[1][0] != '-') {
        printf("writer not implemented yet: the hyper-connection and PLE paths\n"
               "must land in model.c first, or the output would be unloadable.\n"
               "run --check on this file to see exactly which tensors are missing.\n");
        return 2;
    } else { printf("usage: qw4-convert --list|--check <file.gguf>\n"); return 2; }
    if (argc < 3) { printf("missing file argument\n"); return 2; }

    memset(&r, 0, sizeof(r));
    r.f = fopen(path, "rb");
    if (!r.f) { printf("cannot open %s\n", path); return 1; }
    {
        char magic[4];
        if (fread(magic, 1, 4, r.f) != 4 || memcmp(magic, "GGUF", 4) != 0) {
            printf("%s: not a gguf file\n", path);
            fclose(r.f);
            return 1;
        }
    }

    read_header(&r, &mt);
    fclose(r.f);
    if (r.bad) { printf("parse failed (truncated header?)\n"); return 1; }

    print_meta(&mt);
    printf("\n%-44s %-22s %-6s %s\n", "gguf tensor", "dims", "type", "destination / refusal");
    for (i = 0; i < g_nt; i++) {
        char dst[DSTBUF] = "";
        char dims[64];
        const char *why = "";
        const gtype *g = type_of(g_t[i].type);
        int st = map_name(g_t[i].name, dst, sizeof(dst), &why);
        uint64_t nb = tensor_bytes(&g_t[i]);

        if (g_t[i].ndim == 3)
            snprintf(dims, sizeof(dims), "%" PRIu64 "x%" PRIu64 "x%" PRIu64,
                     g_t[i].ne[0], g_t[i].ne[1], g_t[i].ne[2]);
        else if (g_t[i].ndim == 2)
            snprintf(dims, sizeof(dims), "%" PRIu64 "x%" PRIu64, g_t[i].ne[0], g_t[i].ne[1]);
        else
            snprintf(dims, sizeof(dims), "%" PRIu64, g_t[i].ne[0]);

        bytes += nb;
        if (st == M_REFUSE) { refused++; b_ref += nb; } else mapped++;
        if (st == M_SPLIT || st == M_CONCAT) special++;

        if (list)
            printf("%-44s %-22s %-6s %s\n", g_t[i].name, dims,
                   g ? g->nm : "?", st == M_REFUSE ? why : dst);
    }

    printf("\ntensors %d: %d map 1:1, %d need splitting or concatenation, %d refused\n",
           g_nt, mapped - special, special, refused);
    printf("tensor bytes %.3f GB; refused %.3f GB (%.1f%%)\n",
           (double)bytes / 1e9, (double)b_ref / 1e9, bytes ? 100.0 * (double)b_ref / (double)bytes : 0.0);
    if (refused) {
        printf("\nrefused tensors by reason (the engine cannot represent these yet):\n");
        {
            const char *seen[16];
            int ns = 0, k, j;
            for (i = 0; i < g_nt; i++) {
                char dst[DSTBUF];
                const char *why = "";
                if (map_name(g_t[i].name, dst, sizeof(dst), &why) != M_REFUSE) continue;
                for (k = 0; k < ns; k++) if (seen[k] == why) break;
                if (k < ns) continue;
                if (ns < 16) seen[ns++] = why;
                printf("  %s\n", why);
                for (j = 0; j < 3 && i + j < g_nt; j++)
                    if (map_name(g_t[i + j].name, dst, sizeof(dst), &why) == M_REFUSE)
                        printf("      e.g. %s\n", g_t[i + j].name);
            }
        }
    }
    if (check && refused) return 1;
    return 0;
}
