/* Minimal JSON for the HTTP harness: a parser and a streaming writer.
 *
 * Deliberately a subset, and the subset is documented because a parser that
 * quietly accepts more than it advertises is how two systems drift apart:
 *
 *   - depth limited to JSON_MAX_DEPTH, so a hostile body cannot recurse the
 *     stack into a segfault. This is the one thing a hand-rolled parser must
 *     get right; everything else fails loudly instead of corrupting memory.
 *   - numbers become double. That loses integers above 2^53. Nothing in the
 *     OpenAI schema is that large (token ids, counts, temperatures), so the
 *     loss is theoretical; a bignum path would be dead code.
 *   - strings are decoded to UTF-8, \uXXXX surrogate pairs included, and are
 *     NUL terminated for the caller's convenience even though JSON allows
 *     embedded NULs.
 *   - duplicate object keys: the first one wins on lookup. The spec leaves
 *     this undefined; picking one and saying so beats picking one silently.
 *
 * Every value in a document lives in the document's arena, so freeing the
 * document is one call and no error path can leak a partial tree.
 */
#ifndef QW4_JSON_H
#define QW4_JSON_H

#include <stddef.h>

#define JSON_MAX_DEPTH 64

typedef enum {
    JSON_NULL, JSON_FALSE, JSON_TRUE, JSON_NUM, JSON_STR, JSON_ARR, JSON_OBJ
} json_type;

typedef struct json_val json_val;

struct json_val {
    json_type type;
    double    num;              /* JSON_NUM */
    char     *s;                /* JSON_STR: NUL terminated */
    int       n;                /* JSON_STR: byte length (may contain NULs) */
    json_val **items;           /* JSON_ARR */
    int       n_items;
    char    **keys;             /* JSON_OBJ */
    int      *key_lens;
    json_val **vals;
    int       n_pairs;
};

typedef struct json_doc json_doc;

/* Parse `len` bytes at `s`. Returns NULL and fills `err` on failure. */
json_doc *json_parse(const char *s, size_t len, char *err, size_t errlen);
void      json_free(json_doc *d);

json_val *json_root(const json_doc *d);

/* Object/array access. All return NULL/0 when the shape is wrong, so callers
 * can chain without checking types. */
json_val *json_get(const json_val *obj, const char *key);
int       json_len(const json_val *v);

/* Typed accessors with defaults -- the harness reads almost everything with
 * these, because a missing optional field must not be an error. */
const char *json_str(const json_val *v, const char *def);
double      json_num(const json_val *v, double def);
int         json_int(const json_val *v, int def);
int         json_bool(const json_val *v, int def);

/* ---- writer ---------------------------------------------------------- */

typedef struct {
    char  *p;
    size_t len, cap;
    int    oom;
    int    depth;
    int    need_comma[JSON_MAX_DEPTH];
} json_buf;

void json_buf_init(json_buf *b);
void json_buf_free(json_buf *b);
/* detach the buffer; caller frees. Length is written to *len_out. */
char *json_buf_take(json_buf *b, size_t *len_out);

void json_obj_open(json_buf *b);
void json_obj_close(json_buf *b);
void json_arr_open(json_buf *b);
void json_arr_close(json_buf *b);
void json_key(json_buf *b, const char *k);
void json_keyn(json_buf *b, const char *k, size_t n);
void json_put_str(json_buf *b, const char *s);     /* escaped, quoted */
void json_put_strn(json_buf *b, const char *s, size_t n);
void json_put_int(json_buf *b, long long v);
void json_put_num(json_buf *b, double v);
void json_put_bool(json_buf *b, int v);
void json_put_null(json_buf *b);
void json_put_raw(json_buf *b, const char *s, size_t n);  /* no escaping */

/* Run the parser/writer test battery. Returns the number of failures; called
 * from `qw4 selftest`. */
int qw4_json_selftest(void);

#endif /* QW4_JSON_H */
