/* qw4-tok: emit the __vocab and __merges blobs from a Qwen4 HF tree.
 *
 *   qw4-tok <hfdir> <vocab.bin> <merges.bin> [--vocab N] [--check]
 *
 * The HF release does not ship the two arrays the engine wants. It ships a
 * tiktoken vocabulary (tiktoken.model, consumed by tokenization_qwen4.py) and a
 * conventional mirror of it under tokenizer-compat/ (vocab.json + merges.txt).
 * The mirror is what a libc-only converter can read, so that is the source; the
 * --check mode proves the emitted blobs encode the sample prompt printed in the
 * model card to the exact ids the card shows.
 *
 * Two transforms are not optional:
 *   - vocab.json keys are byte level escapes (a space is U+0120). The engine
 *     decodes by copying token bytes straight out, so the escapes have to be
 *     turned back into raw bytes here.
 *   - merges.txt pieces are byte level for the same reason, and 105252 of the
 *     247587 merges begin with a space. That is why the container stores a
 *     merge as a pair (left length, left, right length, right) instead of one
 *     space separated string: the split point would otherwise land at index 0.
 * Added tokens (im_start, im_end, the audio and box markers) are not in
 * vocab.json; they come from added_tokens_decoder in tokenizer_config.json and
 * are stored as literal bytes, because they are matched as text and not as byte
 * level pieces. The count is padded to vocab_size with empty entries so that
 * every id the sampler can emit has a slot.
 */
#include "qw4.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { char *p; size_t n; } buf_t;
typedef struct { char *bytes; uint32_t len; uint32_t id; } piece;

static int fail(const char *msg)
{
    fprintf(stderr, "qw4-tok: %s\n", msg);
    return -1;
}

static int read_all(const char *path, buf_t *out)
{
    FILE *f = fopen(path, "rb");
    long long sz;
    if (!f) { fprintf(stderr, "qw4-tok: cannot open %s\n", path); return -1; }
    if (fseeko(f, 0, SEEK_END) != 0) { fclose(f); return fail("seek"); }
    sz = (long long)ftello(f);
    if (sz < 0) { fclose(f); return fail("tell"); }
    if (fseeko(f, 0, SEEK_SET) != 0) { fclose(f); return fail("seek"); }
    out->p = (char *)malloc((size_t)sz + 1);
    if (!out->p) { fclose(f); return fail("out of memory"); }
    if (fread(out->p, 1, (size_t)sz, f) != (size_t)sz) {
        fclose(f); free(out->p); return fail("short read");
    }
    out->p[sz] = '\0';
    out->n = (size_t)sz;
    fclose(f);
    return 0;
}

/* ---------------- byte level escapes ---------------- */

/* GPT-2 style: printable codepoints keep their value, the rest are handed
 * 256, 257, ... in byte order. 323 is the largest codepoint it can produce. */
static int g_cp2byte[1024];

static void build_byte_map(void)
{
    int seen[256], cp, b, n = 0, i;
    for (i = 0; i < 1024; i++) g_cp2byte[i] = -1;
    memset(seen, 0, sizeof(seen));
    for (cp = 33; cp <= 126; cp++) { seen[cp] = 1; g_cp2byte[cp] = cp; }
    for (cp = 161; cp <= 172; cp++) { seen[cp] = 1; g_cp2byte[cp] = cp; }
    for (cp = 174; cp <= 255; cp++) { seen[cp] = 1; g_cp2byte[cp] = cp; }
    for (b = 0; b < 256; b++) if (!seen[b]) g_cp2byte[256 + n++] = b;
}

static uint32_t u8_next(const unsigned char **pp, const unsigned char *end)
{
    const unsigned char *p = *pp;
    uint32_t cp;
    if (p >= end) return 0;
    if (p[0] < 0x80) { *pp = p + 1; return p[0]; }
    if ((p[0] & 0xE0) == 0xC0 && p + 1 < end) {
        cp = ((uint32_t)(p[0] & 0x1F) << 6) | (uint32_t)(p[1] & 0x3F);
        *pp = p + 2;
        return cp;
    }
    if ((p[0] & 0xF0) == 0xE0 && p + 2 < end) {
        cp = ((uint32_t)(p[0] & 0x0F) << 12) | ((uint32_t)(p[1] & 0x3F) << 6) |
             (uint32_t)(p[2] & 0x3F);
        *pp = p + 3;
        return cp;
    }
    if ((p[0] & 0xF8) == 0xF0 && p + 3 < end) {
        cp = ((uint32_t)(p[0] & 0x07) << 18) | ((uint32_t)(p[1] & 0x3F) << 12) |
             ((uint32_t)(p[2] & 0x3F) << 6) | (uint32_t)(p[3] & 0x3F);
        *pp = p + 4;
        return cp;
    }
    *pp = p + 1;
    return p[0];
}

static size_t u8_put(uint32_t cp, char *out)
{
    if (cp < 0x80) { out[0] = (char)cp; return 1; }
    if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    out[0] = (char)(0xF0 | (cp >> 18));
    out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (char)(0x80 | (cp & 0x3F));
    return 4;
}

/* byte level piece -> raw bytes; an unmapped codepoint is kept as UTF-8 so a
 * surprise costs nothing instead of silently dropping text */
static size_t unescape_bl(const char *s, size_t n, char *out, size_t cap)
{
    const unsigned char *p = (const unsigned char *)s, *end = p + n;
    size_t w = 0;
    while (p < end) {
        uint32_t cp = u8_next(&p, end);
        int b = cp < 1024 ? g_cp2byte[cp] : -1;
        if (b >= 0) {
            if (w < cap) out[w++] = (char)b;
        } else {
            char tmp[4];
            size_t k = u8_put(cp, tmp), i;
            for (i = 0; i < k; i++) if (w < cap) out[w++] = tmp[i];
        }
    }
    return w;
}

/* ---------------- minimal JSON ---------------- */

static void js_ws(const char **pp)
{
    while (**pp == ' ' || **pp == '\n' || **pp == '\t' || **pp == '\r') (*pp)++;
}

static int js_str(const char **pp, char **out, size_t *outn)
{
    const char *p;
    char *b;
    size_t cap, w = 0;
    js_ws(pp);
    if (**pp != '"') return -1;
    p = *pp + 1;
    cap = strlen(p) + 1;
    b = (char *)malloc(cap);
    if (!b) return -1;
    while (*p && *p != '"') {
        if (*p == '\\') {
            p++;
            switch (*p) {
            case 'n': b[w++] = '\n'; p++; break;
            case 't': b[w++] = '\t'; p++; break;
            case 'r': b[w++] = '\r'; p++; break;
            case 'b': b[w++] = '\b'; p++; break;
            case 'f': b[w++] = '\f'; p++; break;
            case '/': b[w++] = '/'; p++; break;
            case '"': b[w++] = '"'; p++; break;
            case '\\': b[w++] = '\\'; p++; break;
            case 'u': {
                unsigned v = 0, lo = 0;
                int i;
                p++;
                for (i = 0; i < 4 && *p; i++, p++) {
                    char c = *p;
                    v <<= 4;
                    if (c >= '0' && c <= '9') v |= (unsigned)(c - '0');
                    else if (c >= 'a' && c <= 'f') v |= (unsigned)(c - 'a' + 10);
                    else if (c >= 'A' && c <= 'F') v |= (unsigned)(c - 'A' + 10);
                }
                if (v >= 0xD800 && v < 0xDC00 && p[0] == '\\' && p[1] == 'u') {
                    p += 2;
                    for (i = 0; i < 4 && *p; i++, p++) {
                        char c = *p;
                        lo <<= 4;
                        if (c >= '0' && c <= '9') lo |= (unsigned)(c - '0');
                        else if (c >= 'a' && c <= 'f') lo |= (unsigned)(c - 'a' + 10);
                        else if (c >= 'A' && c <= 'F') lo |= (unsigned)(c - 'A' + 10);
                    }
                    v = 0x10000 + ((v - 0xD800) << 10) + (lo - 0xDC00);
                }
                w += u8_put(v, b + w);
                break;
            }
            default: b[w++] = *p ? *p++ : '\\'; break;
            }
        } else {
            b[w++] = *p++;
        }
    }
    if (*p != '"') { free(b); return -1; }
    *pp = p + 1;
    *out = b;
    *outn = w;
    return 0;
}

static int js_skip(const char **pp)
{
    js_ws(pp);
    if (**pp == '"') {
        char *s;
        size_t n;
        if (js_str(pp, &s, &n) != 0) return -1;
        free(s);
        return 0;
    }
    if (**pp == '{' || **pp == '[') {
        char open = **pp, close = open == '{' ? '}' : ']';
        (*pp)++;
        for (;;) {
            js_ws(pp);
            if (**pp == close) { (*pp)++; return 0; }
            if (open == '{') {
                char *k;
                size_t kn;
                if (js_str(pp, &k, &kn) != 0) return -1;
                free(k);
                js_ws(pp);
                if (**pp != ':') return -1;
                (*pp)++;
            }
            if (js_skip(pp) != 0) return -1;
            js_ws(pp);
            if (**pp == ',') { (*pp)++; continue; }
            if (**pp == close) { (*pp)++; return 0; }
            return -1;
        }
    }
    while (**pp && **pp != ',' && **pp != '}' && **pp != ']' && **pp != ' ' &&
           **pp != '\n' && **pp != '\r' && **pp != '\t') (*pp)++;
    return 0;
}

/* ---------------- parsed tables ---------------- */

static piece *g_piece;
static int g_npiece, g_cappiece;

static int piece_add(uint32_t id, const char *bytes, uint32_t len)
{
    if (g_npiece == g_cappiece) {
        int cap = g_cappiece ? g_cappiece * 2 : 4096;
        piece *np = (piece *)realloc(g_piece, (size_t)cap * sizeof(piece));
        if (!np) return fail("out of memory");
        g_piece = np;
        g_cappiece = cap;
    }
    g_piece[g_npiece].id = id;
    g_piece[g_npiece].bytes = (char *)malloc(len ? len : 1);
    if (!g_piece[g_npiece].bytes) return fail("out of memory");
    if (len) memcpy(g_piece[g_npiece].bytes, bytes, len);
    g_piece[g_npiece].len = len;
    g_npiece++;
    return 0;
}

/* vocab.json is one object, token text -> id, ids dense from 0 */
static int parse_vocab(const char *js, uint32_t *maxid)
{
    const char *p = js;
    char *tok;
    size_t toklen;
    char *raw;
    int n = 0;
    js_ws(&p);
    if (*p != '{') return fail("vocab.json: expected an object");
    p++;
    for (;;) {
        long id;
        js_ws(&p);
        if (*p == '}') { p++; break; }
        if (js_str(&p, &tok, &toklen) != 0) return fail("vocab.json: bad key");
        js_ws(&p);
        if (*p != ':') { free(tok); return fail("vocab.json: expected colon"); }
        p++;
        js_ws(&p);
        {
            char *endp = NULL;
            id = strtol(p, &endp, 10);
            if (!endp || endp == p) { free(tok); return fail("vocab.json: bad id"); }
            p = endp;
        }
        if (id < 0 || id > 4000000) { free(tok); return fail("vocab.json: bad id"); }
        raw = (char *)malloc(toklen + 1);
        if (!raw) { free(tok); return fail("out of memory"); }
        toklen = unescape_bl(tok, toklen, raw, toklen);
        free(tok);
        if (piece_add((uint32_t)id, raw, (uint32_t)toklen) != 0) { free(raw); return -1; }
        free(raw);
        n++;
        if ((uint32_t)id > *maxid) *maxid = (uint32_t)id;
        js_ws(&p);
        if (*p == ',') { p++; continue; }
        if (*p == '}') { p++; break; }
        return fail("vocab.json: expected comma or brace");
    }
    printf("vocab.json: %d entries, max id %u\n", n, *maxid);
    return 0;
}

/* added_tokens_decoder: "248045": {"content": "<|im_start|>", ...} */
static int parse_added(const char *js, uint32_t *maxid)
{
    const char *p = strstr(js, "\"added_tokens_decoder\"");
    int n = 0;
    if (!p) { printf("added_tokens_decoder: absent\n"); return 0; }
    p += strlen("\"added_tokens_decoder\"");
    js_ws(&p);
    if (*p != ':') return fail("tokenizer_config: expected colon");
    p++;
    js_ws(&p);
    if (*p != '{') return fail("tokenizer_config: expected object");
    p++;
    for (;;) {
        char *key, *content = NULL;
        size_t kn, vn = 0;
        long id;
        js_ws(&p);
        if (*p == '}') { p++; break; }
        if (js_str(&p, &key, &kn) != 0) return fail("tokenizer_config: bad id key");
        id = strtol(key, NULL, 10);
        free(key);
        js_ws(&p);
        if (*p != ':') return fail("tokenizer_config: expected colon");
        p++;
        js_ws(&p);
        if (*p != '{') return fail("tokenizer_config: expected object");
        p++;
        for (;;) {
            char *name;
            size_t nn;
            js_ws(&p);
            if (*p == '}') { p++; break; }
            if (js_str(&p, &name, &nn) != 0) return fail("tokenizer_config: bad field");
            js_ws(&p);
            if (*p != ':') { free(name); return fail("tokenizer_config: expected colon"); }
            p++;
            if (nn == 7 && !memcmp(name, "content", 7)) {
                if (js_str(&p, &content, &vn) != 0) { free(name); return fail("tokenizer_config: bad content"); }
            } else {
                if (js_skip(&p) != 0) { free(name); return fail("tokenizer_config: bad value"); }
            }
            free(name);
            js_ws(&p);
            if (*p == ',') { p++; continue; }
            if (*p == '}') { p++; break; }
            return fail("tokenizer_config: expected comma or brace");
        }
        if (!content) return fail("tokenizer_config: added token without content");
        if (id < 0 || id > 4000000) { free(content); return fail("tokenizer_config: bad id"); }
        if (piece_add((uint32_t)id, content, (uint32_t)vn) != 0) { free(content); return -1; }
        if ((uint32_t)id > *maxid) *maxid = (uint32_t)id;
        free(content);
        n++;
        js_ws(&p);
        if (*p == ',') { p++; continue; }
        if (*p == '}') { p++; break; }
        return fail("tokenizer_config: expected comma or brace");
    }
    printf("added_tokens_decoder: %d entries\n", n);
    return 0;
}

static int cfg_vocab_size(const char *js)
{
    const char *p = strstr(js, "\"vocab_size\"");
    if (!p) return 0;
    p += strlen("\"vocab_size\"");
    js_ws(&p);
    if (*p != ':') return 0;
    p++;
    return (int)strtol(p, NULL, 10);
}

/* read a whole file and print offsets; used for merge lines so the file is read
 * once into memory instead of line by line through a buffer */
int main(int argc, char **argv)
{
    const char *dir = NULL, *vout = NULL, *mout = NULL;
    int want_vocab = 0, check = 0, i, rc = 1;
    char path[1024];
    buf_t vjs = {0}, tcfg = {0}, mfile = {0}, cjs = {0};
    uint32_t maxid = 0, nvocab = 0, nmerges = 0;
    char **tab = NULL;
    uint32_t *tlen = NULL;
    FILE *f = NULL;

    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--check")) check = 1;
        else if (!strcmp(argv[i], "--vocab") && i + 1 < argc) want_vocab = atoi(argv[++i]);
        else if (argv[i][0] == '-') { fprintf(stderr, "qw4-tok: unknown flag %s\n", argv[i]); return 2; }
        else if (!dir) dir = argv[i];
        else if (!vout) vout = argv[i];
        else if (!mout) mout = argv[i];
        else { fprintf(stderr, "qw4-tok: too many arguments\n"); return 2; }
    }
    if (!dir || !vout || !mout) {
        fprintf(stderr, "usage: qw4-tok <hfdir> <vocab.bin> <merges.bin> [--vocab N] [--check]\n");
        return 2;
    }

    build_byte_map();

    snprintf(path, sizeof(path), "%s/tokenizer-compat/vocab.json", dir);
    if (read_all(path, &vjs) != 0) goto done;
    snprintf(path, sizeof(path), "%s/tokenizer_config.json", dir);
    if (read_all(path, &tcfg) != 0) goto done;
    snprintf(path, sizeof(path), "%s/tokenizer-compat/merges.txt", dir);
    if (read_all(path, &mfile) != 0) goto done;
    snprintf(path, sizeof(path), "%s/config.json", dir);
    if (read_all(path, &cjs) == 0) {
        int v = cfg_vocab_size(cjs.p);
        if (v > 0) want_vocab = want_vocab ? want_vocab : v;
    }

    if (parse_vocab(vjs.p, &maxid) != 0) goto done;
    if (parse_added(tcfg.p, &maxid) != 0) goto done;
    if (want_vocab < (int)maxid + 1) want_vocab = (int)maxid + 1;
    nvocab = (uint32_t)want_vocab;

    tab = (char **)calloc(nvocab ? nvocab : 1, sizeof(char *));
    tlen = (uint32_t *)calloc(nvocab ? nvocab : 1, sizeof(uint32_t));
    if (!tab || !tlen) { fail("out of memory"); goto done; }
    for (i = 0; i < g_npiece; i++) {
        if (g_piece[i].id >= nvocab) { fail("piece id beyond vocab count"); goto done; }
        if (tab[g_piece[i].id]) { fail("duplicate token id"); goto done; }
        tab[g_piece[i].id] = g_piece[i].bytes;
        tlen[g_piece[i].id] = g_piece[i].len;
    }

    f = fopen(vout, "wb");
    if (!f) { fprintf(stderr, "qw4-tok: cannot create %s\n", vout); goto done; }
    fwrite(&nvocab, 4, 1, f);
    for (i = 0; i < (int)nvocab; i++) {
        uint32_t l = tlen[i];
        fwrite(&l, 4, 1, f);
        if (l) fwrite(tab[i], 1, l, f);
    }
    if (fclose(f) != 0) { f = NULL; fail("write"); goto done; }
    f = NULL;
    printf("wrote %s: %u entries\n", vout, nvocab);

    f = fopen(mout, "wb");
    if (!f) { fprintf(stderr, "qw4-tok: cannot create %s\n", mout); goto done; }
    {
        uint32_t zero = 0;
        size_t p = 0;
        uint32_t nzero = 0;
        /* count is rewritten once the lines have been walked */
        fwrite(&zero, 4, 1, f);
        while (p < mfile.n) {
            size_t e = p, le;
            size_t sp = (size_t)-1;
            char *l, *r;
            size_t ll, rl;
            while (e < mfile.n && mfile.p[e] != '\n') e++;
            le = e;                              /* the file is CRLF: strip the CR
                                                  * from the length, not just from
                                                  * the bytes, or it lands inside
                                                  * the right piece */
            if (le > p && mfile.p[le - 1] == '\r') le--;
            if (le > p) {
                size_t k;
                for (k = p; k < le; k++) if (mfile.p[k] == ' ') { sp = k; break; }
                if (sp == (size_t)-1) { fail("merges.txt: line without a separator"); goto done; }
                l = (char *)malloc(sp - p + 1);
                r = (char *)malloc(le - sp);
                if (!l || !r) { free(l); free(r); fail("out of memory"); goto done; }
                ll = unescape_bl(mfile.p + p, sp - p, l, sp - p);
                rl = unescape_bl(mfile.p + sp + 1, le - sp - 1, r, le - sp - 1);
                if (ll == 0 || rl == 0) nzero++;
                fwrite(&ll, 4, 1, f);
                if (ll) fwrite(l, 1, ll, f);
                fwrite(&rl, 4, 1, f);
                if (rl) fwrite(r, 1, rl, f);
                free(l);
                free(r);
                nmerges++;
            }
            p = e + 1;
        }
        if (nzero) { fail("merges.txt: an empty piece"); goto done; }
        {
            long back = (long)fseeko(f, 0, SEEK_SET);
            if (back != 0) { fail("seek"); goto done; }
            fwrite(&nmerges, 4, 1, f);
        }
    }
    if (fclose(f) != 0) { f = NULL; fail("write"); goto done; }
    f = NULL;
    printf("wrote %s: %u merges\n", mout, nmerges);

    if (check) {
        buf_t vb = {0}, mb = {0};
        qw4_tokenizer *t;
        static const struct { const char *text; int ids[16]; int n; } probe[] = {
            { "system", { 8678 }, 1 },
            { "\n", { 198 }, 1 },
            { "Write a Python function to merge two sorted linked lists.",
              { 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13 }, 11 },
        };
        int bad = 0;
        if (read_all(vout, &vb) != 0 || read_all(mout, &mb) != 0) goto done;
        t = qw4_tok_new((const uint8_t *)vb.p, vb.n, (const uint8_t *)mb.p, mb.n);
        if (!t) { fail("--check: the engine rejects the emitted blobs"); free(vb.p); free(mb.p); goto done; }
        printf("--check: engine sees %d tokens\n", qw4_tok_count(t));
        for (i = 0; i < (int)(sizeof(probe) / sizeof(probe[0])); i++) {
            int ids[64], n = qw4_tok_encode(t, probe[i].text, ids, 64), k;
            int ok = (n == probe[i].n);
            for (k = 0; k < n && k < probe[i].n; k++) if (ids[k] != probe[i].ids[k]) ok = 0;
            printf("  %-58.58s %s\n", probe[i].text, ok ? "ok" : "MISMATCH");
            if (!ok) {
                bad++;
                printf("    got     :");
                for (k = 0; k < n; k++) printf(" %d", ids[k]);
                printf("\n    expected:");
                for (k = 0; k < probe[i].n; k++) printf(" %d", probe[i].ids[k]);
                printf("\n");
            }
        }
        {
            char out[64];
            int n = qw4_tok_decode(t, (const int[]){ 8678 }, 1, out, sizeof(out));
            out[n > 0 ? n : 0] = '\0';
            printf("  decode 8678 -> \"%s\" %s\n", out, strcmp(out, "system") ? "MISMATCH" : "ok");
            if (strcmp(out, "system")) bad++;
        }
        qw4_tok_free(t);
        free(vb.p);
        free(mb.p);
        if (bad) { fail("--check: tokenization does not match the model card"); goto done; }
        printf("--check: PASS\n");
    }

    rc = 0;
done:
    if (f) fclose(f);
    free(vjs.p);
    free(tcfg.p);
    free(mfile.p);
    free(cjs.p);
    free(tab);
    free(tlen);
    for (i = 0; i < g_npiece; i++) free(g_piece[i].bytes);
    free(g_piece);
    return rc;
}
