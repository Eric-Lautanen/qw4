/* Minimal JSON parser and writer. See json.h for the documented subset. */
#include "json.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

/* ---------------- arena ---------------- */

typedef struct jblk {
    struct jblk *next;
    size_t       cap, used;
    char         data[];
} jblk;

struct json_doc {
    jblk     *blocks;
    json_val *root;
};

static void *ja_alloc(json_doc *d, size_t n)
{
    jblk *b;
    void *p;
    /* 16 keeps doubles and pointers aligned inside the arena. */
    n = (n + 15u) & ~(size_t)15u;
    b = d->blocks;
    if (!b || b->cap - b->used < n) {
        size_t cap = n > 4096 ? n : 4096;
        jblk *nb = (jblk *)malloc(sizeof(jblk) + cap);
        if (!nb) return NULL;
        nb->next = d->blocks;
        nb->cap = cap;
        nb->used = 0;
        d->blocks = nb;
        b = nb;
    }
    p = b->data + b->used;
    b->used += n;
    return p;
}

/* ---------------- parser ---------------- */

typedef struct {
    const char *p, *end, *begin;
    json_doc   *doc;
    int         depth;
    char       *err;
    size_t      errlen;
    int         failed;
} P;

static void fail(P *ps, const char *msg)
{
    if (ps->failed) return;
    ps->failed = 1;
    if (ps->err && ps->errlen)
        snprintf(ps->err, ps->errlen, "json: %s at byte %ld", msg,
                 (long)(ps->p - ps->begin));
}

static void skip_ws(P *ps)
{
    while (ps->p < ps->end) {
        char c = *ps->p;
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ps->p++;
        else break;
    }
}

static int hex4(P *ps, unsigned *out)
{
    unsigned v = 0;
    int i;
    if (ps->end - ps->p < 4) { fail(ps, "truncated \\u escape"); return -1; }
    for (i = 0; i < 4; i++) {
        char c = ps->p[i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (unsigned)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (unsigned)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (unsigned)(c - 'A' + 10);
        else { fail(ps, "bad hex in \\u escape"); return -1; }
    }
    ps->p += 4;
    *out = v;
    return 0;
}

static size_t utf8_put(char *dst, unsigned cp)
{
    if (cp < 0x80) { dst[0] = (char)cp; return 1; }
    if (cp < 0x800) {
        dst[0] = (char)(0xC0 | (cp >> 6));
        dst[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        dst[0] = (char)(0xE0 | (cp >> 12));
        dst[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        dst[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    dst[0] = (char)(0xF0 | (cp >> 18));
    dst[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    dst[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
    dst[3] = (char)(0x80 | (cp & 0x3F));
    return 4;
}

/* Returns arena string; *len_out set. NULL on failure. */
static char *parse_string(P *ps, int *len_out)
{
    const char *start;
    char *out;
    size_t cap, n = 0;

    if (ps->p >= ps->end || *ps->p != '"') { fail(ps, "expected string"); return NULL; }
    ps->p++;
    start = ps->p;
    /* Fast path: no escapes. Length is bounded by the remaining input. */
    while (ps->p < ps->end && *ps->p != '"') {
        if (*ps->p == '\\') break;
        if ((unsigned char)*ps->p < 0x20) { fail(ps, "raw control char in string"); return NULL; }
        ps->p++;
    }
    if (ps->p < ps->end && *ps->p == '"') {
        size_t len = (size_t)(ps->p - start);
        out = (char *)ja_alloc(ps->doc, len + 1);
        if (!out) { fail(ps, "out of memory"); return NULL; }
        memcpy(out, start, len);
        out[len] = '\0';
        ps->p++;
        *len_out = (int)len;
        return out;
    }

    /* Slow path: unescape into a scratch buffer sized for the worst case.
     * \uXXXX (6 bytes) can expand to 4 UTF-8 bytes, so the input length is
     * always an upper bound -- except for surrogate pairs, which shrink. */
    cap = (size_t)(ps->end - start) + 1;
    out = (char *)ja_alloc(ps->doc, cap);
    if (!out) { fail(ps, "out of memory"); return NULL; }
    ps->p = start;
    while (ps->p < ps->end) {
        char c = *ps->p;
        if (c == '"') { ps->p++; out[n] = '\0'; *len_out = (int)n; return out; }
        if (c != '\\') {
            if ((unsigned char)c < 0x20) { fail(ps, "raw control char in string"); return NULL; }
            out[n++] = c;
            ps->p++;
            continue;
        }
        ps->p++;
        if (ps->p >= ps->end) { fail(ps, "truncated escape"); return NULL; }
        c = *ps->p++;
        switch (c) {
        case '"':  out[n++] = '"';  break;
        case '\\': out[n++] = '\\'; break;
        case '/':  out[n++] = '/';  break;
        case 'b':  out[n++] = '\b'; break;
        case 'f':  out[n++] = '\f'; break;
        case 'n':  out[n++] = '\n'; break;
        case 'r':  out[n++] = '\r'; break;
        case 't':  out[n++] = '\t'; break;
        case 'u': {
            unsigned cp, lo;
            if (hex4(ps, &cp)) return NULL;
            if (cp >= 0xD800 && cp <= 0xDBFF) {
                /* high surrogate: a low surrogate must follow, else U+FFFD */
                if (ps->end - ps->p >= 6 && ps->p[0] == '\\' && ps->p[1] == 'u') {
                    ps->p += 2;
                    if (hex4(ps, &lo)) return NULL;
                    if (lo >= 0xDC00 && lo <= 0xDFFF)
                        cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                    else
                        cp = 0xFFFDu;
                } else {
                    cp = 0xFFFDu;
                }
            } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                cp = 0xFFFDu;      /* lone low surrogate */
            }
            n += utf8_put(out + n, cp);
            break;
        }
        default:
            fail(ps, "unknown escape");
            return NULL;
        }
    }
    fail(ps, "unterminated string");
    return NULL;
}

static json_val *parse_value(P *ps);

static json_val *new_val(P *ps, json_type t)
{
    json_val *v = (json_val *)ja_alloc(ps->doc, sizeof(json_val));
    if (!v) { fail(ps, "out of memory"); return NULL; }
    memset(v, 0, sizeof(*v));
    v->type = t;
    return v;
}

static int grow(void **arr, int *cap, int need, size_t elem)
{
    void *np;
    int ncap;
    if (need <= *cap) return 0;
    ncap = *cap ? *cap * 2 : 8;
    while (ncap < need) ncap *= 2;
    np = realloc(*arr, (size_t)ncap * elem);
    if (!np) return -1;
    *arr = np;
    *cap = ncap;
    return 0;
}

/* An object has three parallel arrays (keys, key lengths, values) that must
 * stay the same length. Growing them one at a time through grow() is a trap:
 * the first call raises *cap, the second then sees need <= *cap and returns
 * success WITHOUT allocating, leaving a NULL array to be indexed. That bug was
 * a segfault on the very first object with a key. So all three grow together. */
static int grow_obj(json_val *v, int *cap, int need)
{
    int ncap, i;
    char **k;
    int *l;
    json_val **vv;
    if (need <= *cap) return 0;
    ncap = *cap ? *cap * 2 : 8;
    while (ncap < need) ncap *= 2;
    k = (char **)realloc(v->keys, (size_t)ncap * sizeof(char *));
    if (!k) return -1;
    v->keys = k;
    l = (int *)realloc(v->key_lens, (size_t)ncap * sizeof(int));
    if (!l) return -1;
    v->key_lens = l;
    vv = (json_val **)realloc(v->vals, (size_t)ncap * sizeof(json_val *));
    if (!vv) return -1;
    v->vals = vv;
    for (i = *cap; i < ncap; i++) { v->keys[i] = NULL; v->key_lens[i] = 0; v->vals[i] = NULL; }
    *cap = ncap;
    return 0;
}

static json_val *parse_array(P *ps)
{
    json_val *v = new_val(ps, JSON_ARR);
    int cap = 0;
    if (!v) return NULL;
    ps->p++;                       /* '[' */
    skip_ws(ps);
    if (ps->p < ps->end && *ps->p == ']') { ps->p++; return v; }
    for (;;) {
        json_val *item;
        skip_ws(ps);
        item = parse_value(ps);
        if (!item) return NULL;
        if (grow((void **)&v->items, &cap, v->n_items + 1, sizeof(json_val *))) {
            fail(ps, "out of memory"); return NULL;
        }
        v->items[v->n_items++] = item;
        skip_ws(ps);
        if (ps->p < ps->end && *ps->p == ',') { ps->p++; continue; }
        if (ps->p < ps->end && *ps->p == ']') { ps->p++; return v; }
        fail(ps, "expected , or ] in array");
        return NULL;
    }
}

static json_val *parse_object(P *ps)
{
    json_val *v = new_val(ps, JSON_OBJ);
    int cap = 0;
    if (!v) return NULL;
    ps->p++;                       /* '{' */
    skip_ws(ps);
    if (ps->p < ps->end && *ps->p == '}') { ps->p++; return v; }
    for (;;) {
        char *k;
        int klen;
        json_val *item;
        skip_ws(ps);
        k = parse_string(ps, &klen);
        if (!k) return NULL;
        skip_ws(ps);
        if (ps->p >= ps->end || *ps->p != ':') { fail(ps, "expected : after key"); return NULL; }
        ps->p++;
        item = parse_value(ps);
        if (!item) return NULL;
        if (grow_obj(v, &cap, v->n_pairs + 1)) {
            fail(ps, "out of memory"); return NULL;
        }
        v->keys[v->n_pairs] = k;
        v->key_lens[v->n_pairs] = klen;
        v->vals[v->n_pairs] = item;
        v->n_pairs++;
        skip_ws(ps);
        if (ps->p < ps->end && *ps->p == ',') { ps->p++; continue; }
        if (ps->p < ps->end && *ps->p == '}') { ps->p++; return v; }
        fail(ps, "expected , or } in object");
        return NULL;
    }
}

static json_val *parse_number(P *ps)
{
    const char *start = ps->p;
    char tmp[80];
    size_t n;
    json_val *v;

    if (ps->p < ps->end && *ps->p == '-') ps->p++;
    if (ps->p >= ps->end) { fail(ps, "truncated number"); return NULL; }
    if (*ps->p == '0') {
        ps->p++;
    } else if (*ps->p >= '1' && *ps->p <= '9') {
        while (ps->p < ps->end && *ps->p >= '0' && *ps->p <= '9') ps->p++;
    } else {
        fail(ps, "bad number"); return NULL;
    }
    if (ps->p < ps->end && *ps->p == '.') {
        ps->p++;
        if (ps->p >= ps->end || *ps->p < '0' || *ps->p > '9') { fail(ps, "bad fraction"); return NULL; }
        while (ps->p < ps->end && *ps->p >= '0' && *ps->p <= '9') ps->p++;
    }
    if (ps->p < ps->end && (*ps->p == 'e' || *ps->p == 'E')) {
        ps->p++;
        if (ps->p < ps->end && (*ps->p == '+' || *ps->p == '-')) ps->p++;
        if (ps->p >= ps->end || *ps->p < '0' || *ps->p > '9') { fail(ps, "bad exponent"); return NULL; }
        while (ps->p < ps->end && *ps->p >= '0' && *ps->p <= '9') ps->p++;
    }
    n = (size_t)(ps->p - start);
    if (n >= sizeof(tmp)) { fail(ps, "number too long"); return NULL; }
    memcpy(tmp, start, n);
    tmp[n] = '\0';
    v = new_val(ps, JSON_NUM);
    if (!v) return NULL;
    /* strtod honours LC_NUMERIC. We never call setlocale, so the program is in
     * the "C" locale and '.' is the separator. If a future caller changes that,
     * this is the line that breaks. */
    v->num = strtod(tmp, NULL);
    return v;
}

static int match_lit(P *ps, const char *lit)
{
    size_t n = strlen(lit);
    if ((size_t)(ps->end - ps->p) < n) return 0;
    if (memcmp(ps->p, lit, n) != 0) return 0;
    ps->p += n;
    return 1;
}

static json_val *parse_value(P *ps)
{
    json_val *v;
    skip_ws(ps);
    if (ps->p >= ps->end) { fail(ps, "unexpected end of input"); return NULL; }
    if (++ps->depth > JSON_MAX_DEPTH) { fail(ps, "nesting too deep"); return NULL; }

    switch (*ps->p) {
    case '{': v = parse_object(ps); break;
    case '[': v = parse_array(ps);  break;
    case '"': {
        int len;
        char *s = parse_string(ps, &len);
        if (!s) return NULL;
        v = new_val(ps, JSON_STR);
        if (v) { v->s = s; v->n = len; }
        break;
    }
    case 't': v = match_lit(ps, "true")  ? new_val(ps, JSON_TRUE)  : (fail(ps, "bad literal"), (json_val *)NULL); break;
    case 'f': v = match_lit(ps, "false") ? new_val(ps, JSON_FALSE) : (fail(ps, "bad literal"), (json_val *)NULL); break;
    case 'n': v = match_lit(ps, "null")  ? new_val(ps, JSON_NULL)  : (fail(ps, "bad literal"), (json_val *)NULL); break;
    default:
        v = parse_number(ps);
        break;
    }
    ps->depth--;
    return v;
}

json_doc *json_parse(const char *s, size_t len, char *err, size_t errlen)
{
    P ps;
    json_doc *d;
    json_val *root;

    if (err && errlen) err[0] = '\0';
    d = (json_doc *)calloc(1, sizeof(*d));
    if (!d) { if (err && errlen) snprintf(err, errlen, "json: out of memory"); return NULL; }

    memset(&ps, 0, sizeof(ps));
    ps.p = ps.begin = s;
    ps.end = s + len;
    ps.doc = d;
    ps.err = err;
    ps.errlen = errlen;

    root = parse_value(&ps);
    if (!root) { json_free(d); return NULL; }
    skip_ws(&ps);
    if (ps.p != ps.end) {
        fail(&ps, "trailing garbage after value");
        json_free(d);
        return NULL;
    }
    d->root = root;
    return d;
}

void json_free(json_doc *d)
{
    jblk *b;
    if (!d) return;
    b = d->blocks;
    while (b) { jblk *n = b->next; free(b); b = n; }
    free(d);
}

json_val *json_root(const json_doc *d) { return d ? d->root : NULL; }

/* ---------------- accessors ---------------- */

json_val *json_get(const json_val *obj, const char *key)
{
    int i;
    size_t n;
    if (!obj || obj->type != JSON_OBJ || !key) return NULL;
    n = strlen(key);
    for (i = 0; i < obj->n_pairs; i++) {
        if ((size_t)obj->key_lens[i] == n && memcmp(obj->keys[i], key, n) == 0)
            return obj->vals[i];      /* first wins, as documented */
    }
    return NULL;
}

int json_len(const json_val *v)
{
    if (!v) return 0;
    if (v->type == JSON_ARR) return v->n_items;
    if (v->type == JSON_OBJ) return v->n_pairs;
    return 0;
}

const char *json_str(const json_val *v, const char *def)
{
    if (!v || v->type != JSON_STR) return def;
    return v->s;
}

double json_num(const json_val *v, double def)
{
    if (!v || v->type != JSON_NUM) return def;
    return v->num;
}

int json_int(const json_val *v, int def)
{
    if (!v || v->type != JSON_NUM) return def;
    return (int)v->num;
}

int json_bool(const json_val *v, int def)
{
    if (!v) return def;
    if (v->type == JSON_TRUE) return 1;
    if (v->type == JSON_FALSE) return 0;
    return def;
}

/* ---------------- writer ---------------- */

void json_buf_init(json_buf *b)
{
    memset(b, 0, sizeof(*b));
}

void json_buf_free(json_buf *b)
{
    free(b->p);
    b->p = NULL;
    b->len = b->cap = 0;
}

char *json_buf_take(json_buf *b, size_t *len_out)
{
    char *p = b->p;
    if (len_out) *len_out = b->len;
    b->p = NULL;
    b->len = b->cap = 0;
    return p;
}

static void put(json_buf *b, const char *s, size_t n)
{
    if (b->oom) return;
    if (b->len + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap : 256;
        char *np;
        while (cap < b->len + n + 1) cap *= 2;
        np = (char *)realloc(b->p, cap);
        if (!np) { b->oom = 1; return; }
        b->p = np;
        b->cap = cap;
    }
    memcpy(b->p + b->len, s, n);
    b->len += n;
    b->p[b->len] = '\0';
}

static void putc1(json_buf *b, char c) { put(b, &c, 1); }
static void strn_raw(json_buf *b, const char *s, size_t n);

static void sep(json_buf *b)
{
    if (b->depth > 0 && b->depth <= JSON_MAX_DEPTH) {
        if (b->need_comma[b->depth - 1]) putc1(b, ',');
        b->need_comma[b->depth - 1] = 1;
    }
}

void json_put_raw(json_buf *b, const char *s, size_t n) { sep(b); put(b, s, n); }

void json_obj_open(json_buf *b)
{
    sep(b);
    putc1(b, '{');
    if (b->depth < JSON_MAX_DEPTH) { b->need_comma[b->depth] = 0; b->depth++; }
    else b->oom = 1;
}

void json_obj_close(json_buf *b)
{
    if (b->depth > 0) b->depth--;
    putc1(b, '}');
}

void json_arr_open(json_buf *b)
{
    sep(b);
    putc1(b, '[');
    if (b->depth < JSON_MAX_DEPTH) { b->need_comma[b->depth] = 0; b->depth++; }
    else b->oom = 1;
}

void json_arr_close(json_buf *b)
{
    if (b->depth > 0) b->depth--;
    putc1(b, ']');
}

void json_keyn(json_buf *b, const char *k, size_t n)
{
    sep(b);
    strn_raw(b, k, n);
    putc1(b, ':');
    /* the value that follows must not emit another comma */
    if (b->depth > 0) b->need_comma[b->depth - 1] = 0;
}

void json_key(json_buf *b, const char *k) { json_keyn(b, k, strlen(k)); }

/* Writes a quoted string without touching the comma state. Everything that
 * wants a separator calls sep() itself, so the two concerns cannot collide. */
static void strn_raw(json_buf *b, const char *s, size_t n)
{
    static const char hex[] = "0123456789abcdef";
    size_t i, run = 0;
    putc1(b, '"');
    for (i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        const char *esc = NULL;
        char ubuf[7];
        if (c >= 0x20 && c != '"' && c != '\\') continue;
        if (run < i) put(b, s + run, i - run);
        run = i + 1;
        switch (c) {
        case '"':  esc = "\\\""; break;
        case '\\': esc = "\\\\"; break;
        case '\b': esc = "\\b";  break;
        case '\f': esc = "\\f";  break;
        case '\n': esc = "\\n";  break;
        case '\r': esc = "\\r";  break;
        case '\t': esc = "\\t";  break;
        default:
            ubuf[0] = '\\'; ubuf[1] = 'u'; ubuf[2] = '0'; ubuf[3] = '0';
            ubuf[4] = hex[(c >> 4) & 0xF];
            ubuf[5] = hex[c & 0xF];
            ubuf[6] = '\0';
            esc = ubuf;
            break;
        }
        put(b, esc, strlen(esc));
    }
    if (run < n) put(b, s + run, n - run);
    putc1(b, '"');
}

void json_put_strn(json_buf *b, const char *s, size_t n) { sep(b); strn_raw(b, s, n); }
void json_put_str(json_buf *b, const char *s) { json_put_strn(b, s, strlen(s)); }

void json_put_int(json_buf *b, long long v)
{
    char tmp[32];
    int n = snprintf(tmp, sizeof(tmp), "%lld", v);
    sep(b);
    put(b, tmp, (size_t)n);
}

void json_put_num(json_buf *b, double v)
{
    char tmp[48];
    int n;
    sep(b);
    if (!isfinite(v)) { put(b, "null", 4); return; }   /* JSON has no NaN/inf */

    /* Shortest form that round-trips. Plain "%.6f" is prettier but turns
     * 1e-7 into "0", which is a silently wrong answer for a temperature or a
     * logprob -- exactly the class of bug this project keeps finding. So print
     * %.6f, read it back, and fall back to %.17g when that loses the value. */
    n = snprintf(tmp, sizeof(tmp), "%.6f", v);
    if (strtod(tmp, NULL) != v)
        n = snprintf(tmp, sizeof(tmp), "%.17g", v);

    if (strchr(tmp, '.')) {
        while (n > 1 && tmp[n - 1] == '0') tmp[--n] = '\0';
        if (n > 1 && tmp[n - 1] == '.') tmp[--n] = '\0';
    }
    put(b, tmp, (size_t)n);
}

void json_put_bool(json_buf *b, int v)
{
    sep(b);
    if (v) put(b, "true", 4); else put(b, "false", 5);
}

void json_put_null(json_buf *b) { sep(b); put(b, "null", 4); }

/* ---------------- self test ---------------- */

/* Returns the number of failures. Called from `qw4 selftest`, next to the
 * kernel checks: this parser is in front of every HTTP request and had a
 * segfault on its first real input, so it gets proven rather than assumed. */
int qw4_json_selftest(void);

int qw4_json_selftest(void)
{
    char err[256];
    int fails = 0;

    /* 1. basic shapes and accessors */
    {
        static const char src[] = "{\"a\":1,\"b\":[1,2,3],\"c\":{\"d\":true,\"e\":null},\"f\":\"hi\"}";
        json_doc *d = json_parse(src, sizeof(src) - 1, err, sizeof(err));
        json_val *r, *b;
        if (!d) { printf("    json: %s\n", err); return 1; }
        r = json_root(d);
        b = json_get(r, "b");
        if (json_int(json_get(r, "a"), -1) != 1) fails++;
        if (json_len(b) != 3) fails++;
        if (json_int(b->items[2], -1) != 3) fails++;
        if (json_bool(json_get(json_get(r, "c"), "d"), 0) != 1) fails++;
        if (json_get(json_get(r, "c"), "e")->type != JSON_NULL) fails++;
        if (strcmp(json_str(json_get(r, "f"), ""), "hi") != 0) fails++;
        if (json_get(r, "missing") != NULL) fails++;
        json_free(d);
    }

    /* 2. escapes, including a UTF-8 sequence and a surrogate pair */
    {
        static const char src[] = "[\"a\\\"b\\\\c\\nd\",\"\\u00e9\",\"\\ud83d\\ude00\"]";
        json_doc *d = json_parse(src, sizeof(src) - 1, err, sizeof(err));
        if (!d) { printf("    json: %s\n", err); return fails + 1; }
        if (strcmp(json_root(d)->items[0]->s, "a\"b\\c\nd") != 0) fails++;
        if (json_root(d)->items[1]->n != 2) fails++;              /* C3 A9 */
        if (json_root(d)->items[2]->n != 4) fails++;              /* F0 9F 98 80 */
        json_free(d);
    }

    /* 3. malformed input must be refused, not half-parsed */
    {
        static const char *bad[] = {
            "{\"a\":}", "{\"a\" 1}", "[1,2", "{\"a\":1} x", "tru", "01", "1.",
            "\"open", "{\"a\":\"\\q\"}", "", "[", "{\"a\":1,}",
        };
        size_t i;
        for (i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
            json_doc *d = json_parse(bad[i], strlen(bad[i]), err, sizeof(err));
            if (d) { fails++; json_free(d); }
        }
    }

    /* 4. a nesting bomb must be refused, not overflow the stack */
    {
        char deep[512];
        json_doc *d;
        int i;
        for (i = 0; i < 200; i++) deep[i] = '[';
        for (i = 0; i < 200; i++) deep[200 + i] = ']';
        deep[400] = '\0';
        d = json_parse(deep, 400, err, sizeof(err));
        if (d) { fails++; json_free(d); }
    }

    /* 5. writer -> parser round trip, including a value that %.6f would lose */
    {
        json_buf b;
        json_doc *d;
        json_buf_init(&b);
        json_obj_open(&b);
        json_key(&b, "model"); json_put_str(&b, "qw4");
        json_key(&b, "n");     json_put_int(&b, -42);
        json_key(&b, "t");     json_put_num(&b, 0.7);
        json_key(&b, "tiny");  json_put_num(&b, 1e-7);
        json_key(&b, "arr");
        json_arr_open(&b);
        json_put_int(&b, 1);
        json_put_str(&b, "two\nline");
        json_obj_open(&b); json_key(&b, "k"); json_put_null(&b); json_obj_close(&b);
        json_arr_close(&b);
        json_obj_close(&b);
        if (b.oom) fails++;
        else {
            d = json_parse(b.p, b.len, err, sizeof(err));
            if (!d) { printf("    json: %s\n", err); fails++; }
            else {
                if (strcmp(json_str(json_get(json_root(d), "model"), ""), "qw4") != 0) fails++;
                if (json_int(json_get(json_root(d), "n"), 0) != -42) fails++;
                if (json_num(json_get(json_root(d), "t"), 0) != 0.7) fails++;
                /* must not collapse to 0 the way a plain %.6f would */
                if (json_num(json_get(json_root(d), "tiny"), 0) != 1e-7) fails++;
                if (json_len(json_get(json_root(d), "arr")) != 3) fails++;
                if (strcmp(json_get(json_root(d), "arr")->items[1]->s, "two\nline") != 0) fails++;
                json_free(d);
            }
        }
        json_buf_free(&b);
    }

    return fails;
}
