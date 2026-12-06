/* Byte level BPE tokenizer, driven by the blobs stored in the container.
 *
 * Blob layouts, both little endian u32:
 *   vocab : count, then per id: length, bytes            (raw UTF-8; decode copies them out)
 *   merges: count, then per merge, in rank order:
 *             left length, left bytes, right length, right bytes
 * A merge used to be stored as one string "left right" split at the first
 * space byte. That cannot represent this vocabulary: 105252 of the 247587
 * Qwen4 merges have a left piece that begins with a space once the byte
 * level escapes are decoded, and for those the split lands at index 0. The
 * pair record costs 4 bytes per merge (about 1 MB) and has no separator to
 * confuse, so the format no longer depends on the pieces being space free. */
#define QW4_MATH_IMPL 1
#include "qw4.h"
#include <stdlib.h>
#include <string.h>

typedef struct {
    char *bytes;
    int   len;
} tok_entry;

struct qw4_tokenizer {
    tok_entry *tokens;
    int n_tokens;
    /* merges */
    char *merge_text;      /* concatenated "left right" strings */
    uint32_t *merge_off;
    uint32_t *merge_len;
    uint32_t *merge_rlen;
    uint32_t *merge_rank;
    int n_merges;
    /* hash: key -> merge index (open addressing) */
    uint32_t *ht_key;
    uint32_t *ht_val;
    uint32_t ht_mask;
};

static uint32_t hash_bytes(const char *s, int n)
{
    uint32_t h = 2166136261u;
    int i;
    for (i = 0; i < n; i++) { h ^= (uint8_t)s[i]; h *= 16777619u; }
    return h ? h : 1u;
}

static uint32_t ht_lookup(const qw4_tokenizer *t, const char *l, int ll, const char *r, int rl)
{
    uint32_t key = hash_bytes(l, ll) * 2654435761u ^ hash_bytes(r, rl);
    uint32_t i;
    if (!t->ht_mask) return 0;
    for (i = 0; i < t->ht_mask + 1; i++) {
        uint32_t slot = (key + i * (i + 1) / 2) & t->ht_mask;
        if (!t->ht_key[slot]) return 0xFFFFFFFFu;
        if (t->ht_key[slot] == key) {
            uint32_t mi = t->ht_val[slot];
            const char *mt = t->merge_text + t->merge_off[mi];
            if ((uint32_t)ll == t->merge_len[mi] && (uint32_t)rl == t->merge_rlen[mi] &&
                !memcmp(mt, l, (size_t)ll) && !memcmp(mt + ll, r, (size_t)rl))
                return mi;
        }
    }
    return 0xFFFFFFFFu;
}

qw4_tokenizer *qw4_tok_new(const uint8_t *vocab, size_t vocab_len,
                           const uint8_t *merges, size_t merges_len)
{
    qw4_tokenizer *t;
    uint32_t n, i, off, total = 0;
    if (!vocab || vocab_len < 4 || !merges || merges_len < 4) return NULL;
    t = (qw4_tokenizer *)calloc(1, sizeof(*t));
    if (!t) return NULL;

    memcpy(&n, vocab, 4);
    if (n == 0 || n > 4000000u) { free(t); return NULL; }
    t->n_tokens = (int)n;
    t->tokens = (tok_entry *)calloc(n, sizeof(tok_entry));
    off = 4;
    for (i = 0; i < n; i++) {
        uint32_t len;
        if (off + 4 > vocab_len) { qw4_tok_free(t); return NULL; }
        memcpy(&len, vocab + off, 4);
        off += 4;
        if (off + len > vocab_len) { qw4_tok_free(t); return NULL; }
        t->tokens[i].bytes = (char *)(vocab + off);
        t->tokens[i].len = (int)len;
        off += len;
        total += len;
    }
    (void)total;

    memcpy(&n, merges, 4);
    if (n > 40000000u) { qw4_tok_free(t); return NULL; }
    t->n_merges = (int)n;
    {
        size_t blob = 0;
        uint32_t p = 4;
        for (i = 0; i < n; i++) {
            uint32_t ll, rl;
            if ((size_t)p + 4 > merges_len) { qw4_tok_free(t); return NULL; }
            memcpy(&ll, merges + p, 4);
            if ((size_t)p + 8 + (size_t)ll > merges_len) { qw4_tok_free(t); return NULL; }
            memcpy(&rl, merges + p + 4 + ll, 4);
            if ((size_t)p + 8 + (size_t)ll + (size_t)rl > merges_len) {
                qw4_tok_free(t); return NULL;
            }
            blob += (size_t)ll + (size_t)rl;
            p += 8 + ll + rl;
        }
        t->merge_text = (char *)malloc(blob ? blob : 1);
        t->merge_off = (uint32_t *)calloc(n ? n : 1, sizeof(uint32_t));
        t->merge_len = (uint32_t *)calloc(n ? n : 1, sizeof(uint32_t));
        t->merge_rlen = (uint32_t *)calloc(n ? n : 1, sizeof(uint32_t));
        t->merge_rank = (uint32_t *)calloc(n ? n : 1, sizeof(uint32_t));
        if (!t->merge_text || !t->merge_off || !t->merge_len || !t->merge_rlen ||
            !t->merge_rank) {
            qw4_tok_free(t); return NULL;
        }
        p = 4;
        blob = 0;
        for (i = 0; i < n; i++) {
            uint32_t ll, rl;
            memcpy(&ll, merges + p, 4);
            memcpy(&rl, merges + p + 4 + ll, 4);
            memcpy(t->merge_text + blob, merges + p + 4, ll);
            memcpy(t->merge_text + blob + ll, merges + p + 8 + ll, rl);
            t->merge_off[i] = (uint32_t)blob;
            t->merge_len[i] = ll;
            t->merge_rlen[i] = rl;
            t->merge_rank[i] = i;
            blob += (size_t)ll + (size_t)rl;
            p += 8 + ll + rl;
        }
    }
    /* hash table sized to power of two >= 2*n */
    {
        uint32_t cap = 16;
        while (cap < (uint32_t)t->n_merges * 2u + 4u) cap <<= 1;
        t->ht_key = (uint32_t *)calloc(cap, sizeof(uint32_t));
        t->ht_val = (uint32_t *)calloc(cap, sizeof(uint32_t));
        if (!t->ht_key || !t->ht_val) { qw4_tok_free(t); return NULL; }
        t->ht_mask = cap - 1;
        for (i = 0; i < (uint32_t)t->n_merges; i++) {
            const char *mt = t->merge_text + t->merge_off[i];
            uint32_t ll = t->merge_len[i], rl = t->merge_rlen[i];
            uint32_t key, j;
            key = hash_bytes(mt, (int)ll) * 2654435761u ^
                  hash_bytes(mt + ll, (int)rl);
            for (j = 0; j < cap; j++) {
                uint32_t slot = (key + j * (j + 1) / 2) & t->ht_mask;
                if (!t->ht_key[slot]) { t->ht_key[slot] = key; t->ht_val[slot] = i; break; }
            }
        }
    }
    return t;
}

void qw4_tok_free(qw4_tokenizer *t)
{
    if (!t) return;
    free(t->tokens);
    free(t->merge_text);
    free(t->merge_off);
    free(t->merge_len);
    free(t->merge_rlen);
    free(t->merge_rank);
    free(t->ht_key);
    free(t->ht_val);
    free(t);
}

int qw4_tok_count(const qw4_tokenizer *t) { return t ? t->n_tokens : 0; }

/* symbols are (start,len) slices of the input */
int qw4_tok_encode(const qw4_tokenizer *t, const char *text, int *out, int out_cap)
{
    int len = (int)strlen(text);
    int *sstart, *slen, ns, i, nout = 0;
    if (!t || !text || len <= 0) return 0;

    sstart = (int *)malloc(sizeof(int) * (size_t)len);
    slen = (int *)malloc(sizeof(int) * (size_t)len);
    if (!sstart || !slen) { free(sstart); free(slen); return -1; }
    for (i = 0; i < len; i++) { sstart[i] = i; slen[i] = 1; }
    ns = len;

    for (;;) {
        uint32_t best = 0xFFFFFFFFu;
        int best_i = -1;
        for (i = 0; i + 1 < ns; i++) {
            uint32_t m = ht_lookup(t, text + sstart[i], slen[i],
                                   text + sstart[i + 1], slen[i + 1]);
            if (m < best) { best = m; best_i = i; }
        }
        if (best_i < 0) break;
        sstart[best_i + 1] = sstart[best_i];
        slen[best_i + 1] = slen[best_i] + slen[best_i + 1];
        /* remove symbol best_i */
        memmove(&sstart[best_i], &sstart[best_i + 1], sizeof(int) * (size_t)(ns - best_i - 1));
        memmove(&slen[best_i], &slen[best_i + 1], sizeof(int) * (size_t)(ns - best_i - 1));
        ns--;
        if (ns <= 1) break;
    }

    for (i = 0; i < ns && nout < out_cap; i++) {
        int j;
        for (j = 0; j < t->n_tokens; j++) {
            if (t->tokens[j].len == slen[i] &&
                !memcmp(t->tokens[j].bytes, text + sstart[i], (size_t)slen[i])) {
                out[nout++] = j;
                break;
            }
        }
        if (j == t->n_tokens) {
            /* byte fallback: emit each byte if the vocab has single bytes */
            int k;
            for (k = 0; k < slen[i] && nout < out_cap; k++) {
                int b;
                for (b = 0; b < t->n_tokens; b++)
                    if (t->tokens[b].len == 1 &&
                        (uint8_t)t->tokens[b].bytes[0] == (uint8_t)text[sstart[i] + k]) {
                        out[nout++] = b;
                        break;
                    }
            }
        }
    }
    free(sstart);
    free(slen);
    return nout;
}

int qw4_tok_decode(const qw4_tokenizer *t, const int *ids, int n, char *out, int out_cap)
{
    int i, w = 0;
    if (!t) return -1;
    for (i = 0; i < n; i++) {
        int id = ids[i];
        if (id < 0 || id >= t->n_tokens) continue;
        if (w + t->tokens[id].len > out_cap) break;
        memcpy(out + w, t->tokens[id].bytes, (size_t)t->tokens[id].len);
        w += t->tokens[id].len;
    }
    return w;
}
