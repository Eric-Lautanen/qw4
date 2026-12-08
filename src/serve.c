/* OpenAI-compatible HTTP harness.
 *
 * Why this file is C and not assembly: AGENTS.md R2's assembly mandate covers
 * the per-token hot path. HTTP parsing, JSON and socket writes run once per
 * request, not once per token, and hand-writing them in asm would buy nothing
 * and cost correctness. R2 exempts I/O and serving explicitly.
 *
 * Concurrency model, and the reason for it: there is exactly one qw4_state and
 * therefore one KV cache. Two concurrent completions sharing it would interleave
 * into one history and produce fluent garbage -- the worst possible failure for
 * a language model, because it looks like a model problem. So generation is
 * serialised behind one lock. The server is still responsive: the accept loop
 * keeps running, SSE streams while generating, and a request that arrives during
 * generation waits on the lock rather than corrupting state. Real concurrency
 * would mean N states with N caches, which at 35B is a memory decision, not a
 * threading one.
 */
#include "qw4.h"
#include "json.h"
#include "http.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <math.h>
#include <time.h>

#ifdef _WIN32
#  include <windows.h>
#else
#  include <pthread.h>
#  include <unistd.h>
#endif

/* ---------------- platform shim ---------------- */

#ifdef _WIN32
typedef CRITICAL_SECTION qlock;
static void lock_init(qlock *l) { InitializeCriticalSection(l); }
static void lock_take(qlock *l) { EnterCriticalSection(l); }
static void lock_give(qlock *l) { LeaveCriticalSection(l); }
static void lock_done(qlock *l) { DeleteCriticalSection(l); }
#else
typedef pthread_mutex_t qlock;
static void lock_init(qlock *l) { pthread_mutex_init(l, NULL); }
static void lock_take(qlock *l) { pthread_mutex_lock(l); }
static void lock_give(qlock *l) { pthread_mutex_unlock(l); }
static void lock_done(qlock *l) { pthread_mutex_destroy(l); }
#endif

typedef void (*thread_fn)(void *);

#ifdef _WIN32
typedef struct { thread_fn fn; void *arg; } thread_start;
static DWORD WINAPI thread_tramp(LPVOID p)
{
    thread_start ts = *(thread_start *)p;
    free(p);
    ts.fn(ts.arg);
    return 0;
}
static int thread_spawn(thread_fn fn, void *arg)
{
    thread_start *ts = (thread_start *)malloc(sizeof(*ts));
    HANDLE h;
    if (!ts) return -1;
    ts->fn = fn; ts->arg = arg;
    h = CreateThread(NULL, 0, thread_tramp, ts, 0, NULL);
    if (!h) { free(ts); return -1; }
    CloseHandle(h);
    return 0;
}
#else
typedef struct { thread_fn fn; void *arg; } thread_start;
static void *thread_tramp(void *p)
{
    thread_start ts = *(thread_start *)p;
    free(p);
    ts.fn(ts.arg);
    return NULL;
}
static int thread_spawn(thread_fn fn, void *arg)
{
    thread_start *ts = (thread_start *)malloc(sizeof(*ts));
    pthread_t th;
    if (!ts) return -1;
    ts->fn = fn; ts->arg = arg;
    if (pthread_create(&th, NULL, thread_tramp, ts) != 0) { free(ts); return -1; }
    pthread_detach(th);
    return 0;
}
#endif

/* ---------------- string builder ---------------- */

typedef struct { char *p; size_t len, cap; int oom; } sbuf;

static void sb_reserve(sbuf *b, size_t extra)
{
    if (b->oom) return;
    if (b->len + extra + 1 > b->cap) {
        size_t cap = b->cap ? b->cap : 512;
        char *np;
        while (cap < b->len + extra + 1) cap *= 2;
        np = (char *)realloc(b->p, cap);
        if (!np) { b->oom = 1; return; }
        b->p = np;
        b->cap = cap;
    }
}

static void sb_put(sbuf *b, const char *s, size_t n)
{
    sb_reserve(b, n);
    if (b->oom) return;
    memcpy(b->p + b->len, s, n);
    b->len += n;
    b->p[b->len] = '\0';
}

static void sb_puts(sbuf *b, const char *s) { sb_put(b, s, strlen(s)); }

static void sb_free(sbuf *b) { free(b->p); b->p = NULL; b->len = b->cap = 0; }

/* ---------------- server state ---------------- */

enum { SLOT_EMPTY = 0, SLOT_LOADING, SLOT_READY, SLOT_FAILED };

typedef struct {
    qw4_model      model;
    qw4_state     *state;
    qw4_tokenizer *tok;
    int            state_kind;      /* SLOT_* */
    char           id[96];
    char           path[1024];
    char           last_error[512];
    int            n_threads, n_ctx;
    uint64_t       loaded_at;
    uint64_t       load_ms;
    uint8_t       *snap;        /* prompt-end snapshot (mem format), or NULL */
    size_t         snap_len;
    int           *snap_ids;    /* prompt ids the snapshot was taken at */
    int            snap_pos;
} slot;

typedef struct {
    slot      S;
    qlock     gen;                  /* serialises generation and load/unload */
    char      api_key[160];
    int       port;
    char      host[64];
    int       preload;
    int       load_threads, load_ctx; /* CLI --threads/--ctx for the initial load */
    uint64_t  started_at;

    /* counters, guarded by gen */
    uint64_t  n_requests, n_failed;
    uint64_t  n_prompt_tokens, n_out_tokens;
    double    total_prefill_ms, total_decode_ms;
} server;

static server g_sv;
static volatile int g_stop;

static uint64_t now_sec(void) { return (uint64_t)time(NULL); }

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
static uint64_t next_rand(void)
{
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/* ---------------- responses ---------------- */

static void send_json(qw4_conn *c, int code, const char *body, size_t len)
{
    qw4_http_respond(c, code, NULL, "application/json", body, len);
}

static void send_error(qw4_conn *c, int code, const char *type, const char *msg)
{
    json_buf b;
    json_buf_init(&b);
    json_obj_open(&b);
    json_key(&b, "error");
    json_obj_open(&b);
    json_key(&b, "message");
    json_put_str(&b, msg);
    json_key(&b, "type");
    json_put_str(&b, type);
    json_key(&b, "param");
    json_put_null(&b);
    json_key(&b, "code");
    json_put_null(&b);
    json_obj_close(&b);
    json_obj_close(&b);
    if (b.oom) { json_buf_free(&b); qw4_http_respond(c, 500, NULL, "application/json", "{\"error\":\"oom\"}", 17); return; }
    send_json(c, code, b.p, b.len);
    json_buf_free(&b);
}

/* ---------------- slot lifecycle ---------------- */

static void slot_clear(slot *S)
{
    if (S->state) { qw4_state_free(S->state); S->state = NULL; }
    if (S->tok) { qw4_tok_free(S->tok); S->tok = NULL; }
    free(S->snap); S->snap = NULL; S->snap_len = 0;
    free(S->snap_ids); S->snap_ids = NULL; S->snap_pos = 0;
    if (S->state_kind != SLOT_EMPTY) qw4_model_free(&S->model);
    S->state_kind = SLOT_EMPTY;
    S->id[0] = '\0';
    S->path[0] = '\0';
}

/* Load a model into the slot. Caller must hold gen. Returns 0 on success. */
static int slot_load(slot *S, const char *path, const char *id,
                     int threads, int ctx, int expert_mb,
                     char *err, size_t errlen)
{
    qw4_hw hw;
    qw4_plan plan;
    double t0;

    if (S->state_kind != SLOT_EMPTY) slot_clear(S);
    memset(&S->model, 0, sizeof(S->model));
    S->state_kind = SLOT_LOADING;
    t0 = qw4_time_ms();

    if (qw4_model_load(path, &S->model, err, errlen) != 0) {
        S->state_kind = SLOT_EMPTY;
        snprintf(S->last_error, sizeof(S->last_error), "%s", err);
        return -1;
    }

    qw4_hw_probe(&hw, path);
    qw4_plan_make(&hw, &S->model, (uint64_t)S->model.map_size, &plan);

    S->n_threads = threads > 0 ? threads : plan.threads;
    S->n_ctx = ctx > 0 ? ctx : plan.n_ctx;
    if (S->n_ctx > S->model.cfg.ctx_max) S->n_ctx = S->model.cfg.ctx_max;

    /* The pool is process-global and one-shot; restart it when the thread
     * count changes so a reload cannot leave the old width running.
     * qw4_pool_init returns the thread count it settled on (it clamps at 256
     * and returns the existing count if already started), NOT 0 -- an init
     * function returning a count is a trap, and checking != 0 here would
     * report every successful start as a failure. */
    qw4_pool_shutdown();
    {
        int got = qw4_pool_init(S->n_threads);
        if (got <= 0) {
            snprintf(err, errlen, "thread pool init failed for %d threads", S->n_threads);
            qw4_model_free(&S->model);
            S->state_kind = SLOT_EMPTY;
            return -1;
        }
        S->n_threads = got;
    }

    S->state = qw4_state_new(&S->model, S->n_threads, S->n_ctx, err, errlen);
    if (!S->state) {
        qw4_model_free(&S->model);
        S->state_kind = SLOT_EMPTY;
        return -1;
    }

    if (expert_mb > 0 && S->model.cfg.n_layer > 0) {
        int slots = qw4_ecache_slots_for_mb(&S->model.layers[0].e_gate,
                                            &S->model.layers[0].e_up,
                                            &S->model.layers[0].e_down,
                                            S->model.cfg.n_expert, expert_mb);
        if (slots > 0) {
            char cerr[256];
            int per = qw4_set_expert_cache(S->state, slots, cerr, sizeof(cerr));
            if (per <= 0) fprintf(stderr, "qw4 serve: expert cache disabled: %s\n", cerr);
        }
    }

    if (S->model.vocab_blob && S->model.merge_blob)
        S->tok = qw4_tok_new(S->model.vocab_blob, S->model.vocab_blob_len,
                             S->model.merge_blob, S->model.merge_blob_len);

    snprintf(S->id, sizeof(S->id), "%s", (id && *id) ? id : "qw4");
    snprintf(S->path, sizeof(S->path), "%s", path);
    S->state_kind = SLOT_READY;
    S->loaded_at = now_sec();
    S->load_ms = (uint64_t)(qw4_time_ms() - t0);
    S->last_error[0] = '\0';
    return 0;
}

/* ---------------- prompt assembly ---------------- */

/* ChatML. The special ids come from the container rather than being encoded as
 * text: <|im_start|> may or may not be an atomic token in the vocab, and a
 * prompt built from the wrong token boundaries degrades quality silently. When
 * the container has no special ids (the toy fixture), fall back to literal text
 * so the harness is still testable. */
static int build_chat_prompt(slot *S, const json_val *messages, int *out, int cap,
                             char *err, size_t errlen)
{
    int n = 0, i;
    const qw4_model *m = &S->model;

    if (!messages || messages->type != JSON_ARR || messages->n_items == 0) {
        snprintf(err, errlen, "'messages' must be a non-empty array");
        return -1;
    }

    for (i = 0; i < messages->n_items; i++) {
        const json_val *msg = messages->items[i];
        const char *role = json_str(json_get(msg, "role"), "user");
        const json_val *content = json_get(msg, "content");
        sbuf text;
        memset(&text, 0, sizeof(text));

        if (content && content->type == JSON_ARR) {
            int k;
            for (k = 0; k < content->n_items; k++) {
                const json_val *part = content->items[k];
                const char *type = json_str(json_get(part, "type"), "text");
                if (strcmp(type, "text") != 0) {
                    snprintf(err, errlen,
                             "content part type '%s' is not supported: this engine has no vision encoder",
                             type);
                    sb_free(&text);
                    return -1;
                }
                sb_puts(&text, json_str(json_get(part, "text"), ""));
            }
        } else {
            sb_puts(&text, json_str(content, ""));
        }
        if (text.oom) { sb_free(&text); snprintf(err, errlen, "out of memory"); return -1; }

        if (m->token_im_start && n < cap) out[n++] = (int)m->token_im_start;
        else {
            int w = qw4_tok_encode(S->tok, "<|im_start|>", out + n, cap - n);
            if (w > 0) n += w;
        }
        {
            int w = qw4_tok_encode(S->tok, role, out + n, cap - n);
            if (w > 0) n += w;
            w = qw4_tok_encode(S->tok, "\n", out + n, cap - n);
            if (w > 0) n += w;
            if (text.len) {
                w = qw4_tok_encode(S->tok, text.p, out + n, cap - n);
                if (w > 0) n += w;
            }
        }
        if (m->token_im_end && n < cap) out[n++] = (int)m->token_im_end;
        else {
            int w = qw4_tok_encode(S->tok, "<|im_end|>", out + n, cap - n);
            if (w > 0) n += w;
        }
        {
            int w = qw4_tok_encode(S->tok, "\n", out + n, cap - n);
            if (w > 0) n += w;
        }
        sb_free(&text);
        if (n >= cap - 8) { snprintf(err, errlen, "prompt exceeds context (%d tokens)", cap); return -1; }
    }

    if (m->token_im_start && n < cap) out[n++] = (int)m->token_im_start;
    else {
        int w = qw4_tok_encode(S->tok, "<|im_start|>", out + n, cap - n);
        if (w > 0) n += w;
    }
    {
        int w = qw4_tok_encode(S->tok, "assistant\n", out + n, cap - n);
        if (w > 0) n += w;
    }
    return n;
}

/* ---------------- generation ---------------- */

typedef struct {
    int   *ids;
    int    n_ids;
    int    max_tokens;
    qw4_sampler sp;
    int    stream;
    const char *model_id;
    const char *cid;
    int    is_chat;
    const char *stop[8];
    int    n_stop;
    size_t stop_max;
    /* out */
    int    n_prompt, n_out;
    const char *finish;
    double prefill_ms, decode_ms;
} genjob;

/* Length of the longest prefix that ends on a complete UTF-8 boundary. A token
 * can split a multi-byte character, and a client that assumes every SSE delta
 * is valid UTF-8 will show a replacement glyph for the rest of the stream. */
static size_t utf8_safe_len(const char *p, size_t n)
{
    size_t i = 0;
    while (i < n) {
        unsigned char c = (unsigned char)p[i];
        size_t need;
        if (c < 0x80) need = 1;
        else if ((c >> 5) == 0x06) need = 2;
        else if ((c >> 4) == 0x0E) need = 3;
        else if ((c >> 3) == 0x1E) need = 4;
        else need = 1;                       /* invalid lead byte: pass it through */
        if (i + need > n) break;
        i += need;
    }
    return i;
}

static void emit_chunk(qw4_conn *c, genjob *j, const char *text, size_t n,
                       const char *finish)
{
    json_buf b;
    json_buf_init(&b);
    json_obj_open(&b);
    json_key(&b, "id");       json_put_str(&b, j->cid);
    json_key(&b, "object");
    json_put_str(&b, j->is_chat ? "chat.completion.chunk" : "text_completion");
    json_key(&b, "created");  json_put_int(&b, (long long)now_sec());
    json_key(&b, "model");    json_put_str(&b, j->model_id);
    json_key(&b, "choices");
    json_arr_open(&b);
    json_obj_open(&b);
    json_key(&b, "index");    json_put_int(&b, 0);
    if (j->is_chat) {
        json_key(&b, "delta");
        json_obj_open(&b);
        if (text && n) {
            json_key(&b, "content");
            json_put_strn(&b, text, n);
        }
        json_obj_close(&b);
    } else {
        json_key(&b, "text");
        if (text && n) json_put_strn(&b, text, n); else json_put_str(&b, "");
    }
    json_key(&b, "finish_reason");
    if (finish) json_put_str(&b, finish); else json_put_null(&b);
    json_obj_close(&b);
    json_arr_close(&b);
    json_obj_close(&b);
    if (!b.oom) qw4_http_sse(c, b.p, b.len);
    json_buf_free(&b);
}

static void emit_role(qw4_conn *c, genjob *j)
{
    json_buf b;
    json_buf_init(&b);
    json_obj_open(&b);
    json_key(&b, "id");       json_put_str(&b, j->cid);
    json_key(&b, "object");   json_put_str(&b, "chat.completion.chunk");
    json_key(&b, "created");  json_put_int(&b, (long long)now_sec());
    json_key(&b, "model");    json_put_str(&b, j->model_id);
    json_key(&b, "choices");
    json_arr_open(&b);
    json_obj_open(&b);
    json_key(&b, "index");    json_put_int(&b, 0);
    json_key(&b, "delta");
    json_obj_open(&b);
    json_key(&b, "role");     json_put_str(&b, "assistant");
    json_key(&b, "content");  json_put_str(&b, "");
    json_obj_close(&b);
    json_key(&b, "finish_reason"); json_put_null(&b);
    json_obj_close(&b);
    json_arr_close(&b);
    json_obj_close(&b);
    if (!b.oom) qw4_http_sse(c, b.p, b.len);
    json_buf_free(&b);
}

static void emit_usage(qw4_conn *c, genjob *j, const char *model)
{
    json_buf b;
    json_buf_init(&b);
    json_obj_open(&b);
    json_key(&b, "id");       json_put_str(&b, j->cid);
    json_key(&b, "object");   json_put_str(&b, "chat.completion.chunk");
    json_key(&b, "created");  json_put_int(&b, (long long)now_sec());
    json_key(&b, "model");    json_put_str(&b, model);
    json_key(&b, "choices");
    json_arr_open(&b);
    json_arr_close(&b);
    json_key(&b, "usage");
    json_obj_open(&b);
    json_key(&b, "prompt_tokens");     json_put_int(&b, j->n_prompt);
    json_key(&b, "completion_tokens"); json_put_int(&b, j->n_out);
    json_key(&b, "total_tokens");      json_put_int(&b, j->n_prompt + j->n_out);
    json_obj_close(&b);
    json_obj_close(&b);
    if (!b.oom) qw4_http_sse(c, b.p, b.len);
    json_buf_free(&b);
}

/* Run the model. When c is NULL nothing is emitted and the text accumulates in
 * *out_text (non-streaming path). Returns 0 on success. Caller holds gen. */
static int gen_run(slot *S, genjob *j, qw4_conn *c, sbuf *out_text)
{
    int i, produced = 0;
    uint64_t rng = j->sp.seed ? j->sp.seed : next_rand();
    uint8_t *recent = NULL;
    sbuf acc;
    size_t emitted = 0;
    double t0, t1, t2;
    int stop_hit = 0;

    memset(&acc, 0, sizeof(acc));
    if (j->n_ids <= 0) return -1;
    if (j->n_ids >= S->n_ctx) return -1;
    if (j->max_tokens > S->n_ctx - j->n_ids) j->max_tokens = S->n_ctx - j->n_ids;
    if (j->max_tokens < 1) j->max_tokens = 1;

    /* Prefix reuse, in order: (1) prompt-end snapshot from the previous
     * request (restore + forward only the suffix; the GDN recurrence
     * cannot be truncated, so this fires only when the new prompt
     * extends the snapshot exactly); (2) live-state hist match;
     * (3) reset + full prefill. All paths are exact. */
    int start = 0;
    if (S->snap && S->snap_ids && S->snap_pos > 0 && S->snap_pos < j->n_ids &&
        memcmp(j->ids, S->snap_ids, (size_t)S->snap_pos * sizeof(int)) == 0) {
        int rp = qw4_state_restore_mem(S->state, S->snap, S->snap_len,
                                       S->snap_ids, S->snap_pos, NULL, 0);
        if (rp == S->snap_pos) start = rp;
        else qw4_reset(S->state);
    }
    if (start == 0) {
        const int *hist = qw4_state_hist(S->state);
        int spos = qw4_pos(S->state);
        if (hist && spos > 0 && spos < j->n_ids &&
            memcmp(hist, j->ids, (size_t)spos * sizeof(int)) == 0)
            start = spos;
    }
    if (start == 0 && qw4_reset(S->state) != 0) return -1;

    if (j->sp.presence_penalty > 0.0f) {
        recent = (uint8_t *)calloc((size_t)S->model.cfg.vocab, 1);
        if (!recent) return -1;
    }

    if (recent && start > 0) {
        int ri;
        for (ri = 0; ri < start; ri++) {
            int t = j->ids[ri];
            if (t < 0 || t >= S->model.cfg.vocab) t = 0;
            recent[t] = 1;
        }
    }
    if (c && j->stream && j->is_chat) emit_role(c, j);

    t0 = qw4_time_ms();
    for (i = start; i < j->n_ids; i++) {
        float *lg = NULL;
        int tok = j->ids[i];
        if (tok < 0 || tok >= S->model.cfg.vocab) tok = 0;
        /* The head is only needed for the token the sampler sees. */
        if (((i + 1 < j->n_ids) ? qw4_forward_prefill(S->state, tok)
                                : qw4_forward(S->state, tok, &lg)) != 0) {
            free(recent);
            sb_free(&acc);
            return -1;
        }
        if (recent) recent[tok] = 1;
    }
    t1 = qw4_time_ms();

    {   /* prompt-end snapshot for the next request's prefix reuse */
        uint8_t *nb = NULL;
        size_t nl = 0;
        int src = qw4_state_snapshot_mem(S->state, &nb, &nl);
        if (src == 0) {
            int *nids = (int *)malloc((size_t)j->n_ids * sizeof(int));
            if (nids) {
                memcpy(nids, j->ids, (size_t)j->n_ids * sizeof(int));
                free(S->snap);
                free(S->snap_ids);
                S->snap = nb;
                S->snap_len = nl;
                S->snap_ids = nids;
                S->snap_pos = j->n_ids;
            } else
                free(nb);
        }
    }

    for (i = 0; i < j->max_tokens; i++) {
        float *lg = qw4_logits(S->state);
        int next;
        char piece[256];
        int pn = 0;

        if (!lg) break;
        next = qw4_sample(&j->sp, lg, S->model.cfg.vocab, recent, &rng);
        if (next < 0) next = 0;

        if (next == (int)S->model.token_eos || next == (int)S->model.token_im_end) {
            j->finish = "stop";
            stop_hit = 1;
            break;
        }

        if (S->tok) {
            int one = next;
            pn = qw4_tok_decode(S->tok, &one, 1, piece, sizeof(piece));
            if (pn < 0) pn = 0;
        } else {
            piece[0] = (char)(next & 0xFF);
            pn = 1;
        }
        if (pn > 0) {
            sb_put(&acc, piece, (size_t)pn);
            if (acc.oom) break;
        }
        produced++;
        j->n_out = produced;
        if (recent) recent[next] = 1;

        /* Stop-sequence handling. Everything after the match is discarded, so
         * the tail must be held back until it cannot become a stop string.
         * Without this the client sees the first half of the stop sequence. */
        if (j->n_stop > 0) {
            size_t k, found = (size_t)-1;
            for (k = 0; k < (size_t)j->n_stop; k++) {
                const char *s = strstr(acc.p ? acc.p : "", j->stop[k]);
                if (s) {
                    size_t at = (size_t)(s - acc.p);
                    if (at < found) found = at;
                }
            }
            if (found != (size_t)-1) {
                if (c && j->stream) {
                    size_t cut = found > emitted ? found : emitted;
                    if (found > emitted) {
                        size_t n = utf8_safe_len(acc.p + emitted, cut - emitted);
                        if (n) emit_chunk(c, j, acc.p + emitted, n, NULL);
                        emitted += n;
                    }
                }
                acc.len = found;
                if (acc.p) acc.p[found] = '\0';
                j->finish = "stop";
                stop_hit = 1;
                break;
            }
        }

        if (c && j->stream) {
            size_t avail = acc.len;
            if (j->stop_max > 0 && avail > j->stop_max - 1) avail -= (j->stop_max - 1);
            else avail = 0;
            if (avail > emitted) {
                size_t n = utf8_safe_len(acc.p + emitted, avail - emitted);
                if (n) { emit_chunk(c, j, acc.p + emitted, n, NULL); emitted += n; }
            }
        }

        if (qw4_forward(S->state, next, NULL) != 0) break;
    }
    t2 = qw4_time_ms();

    if (!j->finish) j->finish = stop_hit ? "stop" : "length";

    if (c && j->stream) {
        if (acc.len > emitted) {
            size_t n = utf8_safe_len(acc.p + emitted, acc.len - emitted);
            if (n) { emit_chunk(c, j, acc.p + emitted, n, NULL); emitted += n; }
        }
        emit_chunk(c, j, NULL, 0, j->finish);
    }

    j->n_prompt = j->n_ids;
    j->prefill_ms = t1 - t0;
    j->decode_ms = t2 - t1;

    if (out_text) {
        if (acc.p) { out_text->p = acc.p; out_text->len = acc.len; out_text->cap = acc.cap; }
        else { sb_puts(out_text, ""); }
        acc.p = NULL;                    /* ownership moved */
    }
    sb_free(&acc);
    free(recent);
    return 0;
}

/* ---------------- endpoint helpers ---------------- */

static int auth_ok(server *sv, qw4_conn *c)
{
    size_t n;
    if (!sv->api_key[0]) return 1;
    n = strlen("Bearer ");
    if (strncmp(c->auth, "Bearer ", n) != 0) return 0;
    return strcmp(c->auth + n, sv->api_key) == 0;
}

static void require_ready(qw4_conn *c, server *sv)
{
    if (sv->S.state_kind == SLOT_READY) return;
    if (sv->S.state_kind == SLOT_LOADING) {
        send_error(c, 503, "server_error",
                   "a model is loading; retry when /v1/models reports it ready");
    } else if (sv->S.state_kind == SLOT_FAILED) {
        send_error(c, 503, "server_error", sv->S.last_error);
    } else {
        send_error(c, 503, "server_error",
                   "no model loaded: POST /v1/models/load with {\"path\":\"<file.qw4>\"}");
    }
}

static void model_object(json_buf *b, slot *S, const char *id)
{
    json_obj_open(b);
    json_key(b, "id");        json_put_str(b, id);
    json_key(b, "object");    json_put_str(b, "model");
    json_key(b, "created");   json_put_int(b, (long long)(S->loaded_at ? S->loaded_at : now_sec()));
    json_key(b, "owned_by");  json_put_str(b, "qw4");
    json_key(b, "ready");     json_put_bool(b, S->state_kind == SLOT_READY);
    if (S->state_kind == SLOT_READY) {
        json_key(b, "context_length"); json_put_int(b, S->n_ctx);
        json_key(b, "threads");        json_put_int(b, S->n_threads);
        json_key(b, "vocab");          json_put_int(b, S->model.cfg.vocab);
        json_key(b, "layers");         json_put_int(b, S->model.cfg.n_layer);
        json_key(b, "experts");        json_put_int(b, S->model.cfg.n_expert);
        json_key(b, "isa");            json_put_str(b, g_kern.isa ? g_kern.isa : "scalar");
    }
    json_obj_close(b);
}

/* ---------------- endpoints ---------------- */

static void ep_health(qw4_conn *c, server *sv)
{
    json_buf b;
    json_buf_init(&b);
    json_obj_open(&b);
    json_key(&b, "status");
    json_put_str(&b, sv->S.state_kind == SLOT_READY ? "ok" : "degraded");
    json_key(&b, "model_loaded");
    json_put_bool(&b, sv->S.state_kind == SLOT_READY);
    json_key(&b, "uptime_seconds");
    json_put_int(&b, (long long)(now_sec() - sv->started_at));
    json_key(&b, "requests");
    json_put_int(&b, (long long)sv->n_requests);
    json_key(&b, "isa");
    json_put_str(&b, g_kern.isa ? g_kern.isa : "scalar");
    json_obj_close(&b);
    /* 503 unless a model is actually serving: a 200 here once let readiness
     * probes pass against a model-less server (load had failed). */
    send_json(c, sv->S.state_kind == SLOT_READY ? 200 : 503, b.p, b.len);
    json_buf_free(&b);
}

static void ep_models(qw4_conn *c, server *sv)
{
    json_buf b;
    json_buf_init(&b);
    json_obj_open(&b);
    json_key(&b, "object"); json_put_str(&b, "list");
    json_key(&b, "data");
    json_arr_open(&b);
    if (sv->S.state_kind != SLOT_EMPTY) model_object(&b, &sv->S, sv->S.id);
    json_arr_close(&b);
    json_obj_close(&b);
    send_json(c, 200, b.p, b.len);
    json_buf_free(&b);
}

static void ep_model_one(qw4_conn *c, server *sv, const char *id)
{
    json_buf b;
    if (sv->S.state_kind == SLOT_EMPTY || strcmp(id, sv->S.id) != 0) {
        send_error(c, 404, "invalid_request_error", "no such model");
        return;
    }
    json_buf_init(&b);
    model_object(&b, &sv->S, sv->S.id);
    send_json(c, 200, b.p, b.len);
    json_buf_free(&b);
}

/* Async load: a 36 GB checkpoint takes minutes and every HTTP client will time
 * out before it finishes. So the endpoint returns 202 immediately and the slot
 * reports progress through /v1/models and /health. */
typedef struct { char path[1024]; char id[96]; int threads, ctx, expert_mb; } load_args;

static void load_worker(void *arg)
{
    load_args *a = (load_args *)arg;
    char err[512];
    lock_take(&g_sv.gen);
    if (slot_load(&g_sv.S, a->path, a->id, a->threads, a->ctx, a->expert_mb,
                  err, sizeof(err)) != 0) {
        g_sv.S.state_kind = SLOT_FAILED;
        snprintf(g_sv.S.last_error, sizeof(g_sv.S.last_error), "%s", err);
    }
    lock_give(&g_sv.gen);
    free(a);
}

static void ep_load(qw4_conn *c, server *sv)
{
    char err[256];
    json_doc *d;
    const char *path;
    const char *id;
    int threads, ctx, expert_mb, async;

    d = json_parse(c->body ? c->body : "", c->body_len, err, sizeof(err));
    if (!d) { send_error(c, 400, "invalid_request_error", err); return; }

    path = json_str(json_get(json_root(d), "path"), NULL);
    if (!path || !*path) {
        send_error(c, 400, "invalid_request_error", "'path' is required");
        json_free(d);
        return;
    }
    id = json_str(json_get(json_root(d), "id"), NULL);
    threads = json_int(json_get(json_root(d), "threads"), 0);
    ctx = json_int(json_get(json_root(d), "ctx"), 0);
    expert_mb = json_int(json_get(json_root(d), "expert_cache_mb"), 0);
    async = json_bool(json_get(json_root(d), "async"), 0);

    if (async) {
        load_args *a;
        json_buf b;
        lock_take(&sv->gen);
        if (sv->S.state_kind == SLOT_LOADING) {
            lock_give(&sv->gen);
            json_free(d);
            send_error(c, 409, "invalid_request_error", "a load is already in progress");
            return;
        }
        if (sv->S.state_kind != SLOT_EMPTY) slot_clear(&sv->S);
        sv->S.state_kind = SLOT_LOADING;
        snprintf(sv->S.id, sizeof(sv->S.id), "%s", (id && *id) ? id : "qw4");
        lock_give(&sv->gen);

        a = (load_args *)calloc(1, sizeof(*a));
        if (!a) { json_free(d); send_error(c, 500, "server_error", "out of memory"); return; }
        snprintf(a->path, sizeof(a->path), "%s", path);
        snprintf(a->id, sizeof(a->id), "%s", (id && *id) ? id : "qw4");
        a->threads = threads; a->ctx = ctx; a->expert_mb = expert_mb;
        if (thread_spawn(load_worker, a) != 0) {
            free(a);
            json_free(d);
            send_error(c, 500, "server_error", "could not start loader thread");
            return;
        }
        json_buf_init(&b);
        json_obj_open(&b);
        json_key(&b, "object"); json_put_str(&b, "model.load");
        json_key(&b, "status"); json_put_str(&b, "loading");
        json_key(&b, "id");     json_put_str(&b, a->id);
        json_obj_close(&b);
        send_json(c, 202, b.p, b.len);
        json_buf_free(&b);
        json_free(d);
        return;
    }

    lock_take(&sv->gen);
    if (sv->S.state_kind == SLOT_LOADING) {
        lock_give(&sv->gen);
        json_free(d);
        send_error(c, 409, "invalid_request_error", "a load is already in progress");
        return;
    }
    if (slot_load(&sv->S, path, id, threads, ctx, expert_mb, err, sizeof(err)) != 0) {
        sv->S.state_kind = SLOT_FAILED;
        snprintf(sv->S.last_error, sizeof(sv->S.last_error), "%s", err);
        lock_give(&sv->gen);
        json_free(d);
        send_error(c, 500, "server_error", err);
        return;
    }
    lock_give(&sv->gen);

    {
        json_buf b;
        json_buf_init(&b);
        model_object(&b, &sv->S, sv->S.id);
        send_json(c, 200, b.p, b.len);
        json_buf_free(&b);
    }
    json_free(d);
}

static void ep_unload(qw4_conn *c, server *sv, const char *id)
{
    lock_take(&sv->gen);
    if (sv->S.state_kind == SLOT_EMPTY) {
        lock_give(&sv->gen);
        send_error(c, 404, "invalid_request_error", "no model loaded");
        return;
    }
    if (sv->S.state_kind == SLOT_LOADING) {
        lock_give(&sv->gen);
        send_error(c, 409, "invalid_request_error", "a load is in progress; wait for it to finish");
        return;
    }
    if (id && *id && strcmp(id, sv->S.id) != 0) {
        lock_give(&sv->gen);
        send_error(c, 404, "invalid_request_error", "no such model");
        return;
    }
    slot_clear(&sv->S);
    lock_give(&sv->gen);
    qw4_http_respond(c, 200, NULL, "application/json",
                     "{\"object\":\"model.unload\",\"status\":\"unloaded\"}", 45);
}

static void ep_tokenize(qw4_conn *c, server *sv)
{
    char err[256];
    json_doc *d;
    const char *text;
    int *ids, n, i;
    json_buf b;

    d = json_parse(c->body ? c->body : "", c->body_len, err, sizeof(err));
    if (!d) { send_error(c, 400, "invalid_request_error", err); return; }
    text = json_str(json_get(json_root(d), "text"), NULL);
    if (!text) { json_free(d); send_error(c, 400, "invalid_request_error", "'text' is required"); return; }

    ids = (int *)malloc(sizeof(int) * (strlen(text) + 8));
    if (!ids) { json_free(d); send_error(c, 500, "server_error", "out of memory"); return; }
    if (sv->S.tok) {
        n = qw4_tok_encode(sv->S.tok, text, ids, (int)(strlen(text) + 8));
    } else {
        size_t k;
        n = (int)strlen(text);
        for (k = 0; k < (size_t)n; k++) ids[k] = (unsigned char)text[k];
    }
    if (n < 0) n = 0;

    json_buf_init(&b);
    json_obj_open(&b);
    json_key(&b, "count"); json_put_int(&b, n);
    json_key(&b, "tokens");
    json_arr_open(&b);
    for (i = 0; i < n; i++) json_put_int(&b, ids[i]);
    json_arr_close(&b);
    json_obj_close(&b);
    send_json(c, 200, b.p, b.len);
    json_buf_free(&b);
    free(ids);
    json_free(d);
}

static void ep_detokenize(qw4_conn *c, server *sv)
{
    char err[256];
    json_doc *d;
    const json_val *arr;
    int *ids, n = 0, i;
    sbuf out;

    d = json_parse(c->body ? c->body : "", c->body_len, err, sizeof(err));
    if (!d) { send_error(c, 400, "invalid_request_error", err); return; }
    arr = json_get(json_root(d), "tokens");
    if (!arr || arr->type != JSON_ARR) {
        json_free(d);
        send_error(c, 400, "invalid_request_error", "'tokens' must be an array of ids");
        return;
    }
    n = arr->n_items;
    ids = (int *)malloc(sizeof(int) * (size_t)(n ? n : 1));
    if (!ids) { json_free(d); send_error(c, 500, "server_error", "out of memory"); return; }
    for (i = 0; i < n; i++) ids[i] = json_int(arr->items[i], 0);

    memset(&out, 0, sizeof(out));
    if (sv->S.tok) {
        int cap = n * 8 + 64;
        char *buf = (char *)malloc((size_t)cap);
        if (buf) {
            int got = qw4_tok_decode(sv->S.tok, ids, n, buf, cap);
            if (got > 0) sb_put(&out, buf, (size_t)got);
            free(buf);
        }
    } else {
        for (i = 0; i < n; i++) { char ch = (char)(ids[i] & 0xFF); sb_put(&out, &ch, 1); }
    }

    {
        json_buf b;
        json_buf_init(&b);
        json_obj_open(&b);
        json_key(&b, "text");
        json_put_strn(&b, out.p ? out.p : "", out.len);
        json_obj_close(&b);
        send_json(c, 200, b.p, b.len);
        json_buf_free(&b);
    }
    sb_free(&out);
    free(ids);
    json_free(d);
}

static void ep_stats(qw4_conn *c, server *sv)
{
    json_buf b;
    uint64_t hits = 0, miss = 0, br = 0;
    int slots = 0;
    json_buf_init(&b);
    json_obj_open(&b);
    json_key(&b, "requests");   json_put_int(&b, (long long)sv->n_requests);
    json_key(&b, "failed");     json_put_int(&b, (long long)sv->n_failed);
    json_key(&b, "prompt_tokens");     json_put_int(&b, (long long)sv->n_prompt_tokens);
    json_key(&b, "completion_tokens"); json_put_int(&b, (long long)sv->n_out_tokens);
    json_key(&b, "avg_prefill_tok_per_s");
    json_put_num(&b, sv->total_prefill_ms > 0.0
                    ? (double)sv->n_prompt_tokens * 1000.0 / sv->total_prefill_ms : 0.0);
    json_key(&b, "avg_decode_tok_per_s");
    json_put_num(&b, sv->total_decode_ms > 0.0
                    ? (double)sv->n_out_tokens * 1000.0 / sv->total_decode_ms : 0.0);
    if (sv->S.state) {
        qw4_expert_cache_stats(sv->S.state, &hits, &miss, &br, &slots);
        json_key(&b, "kv_bytes");  json_put_int(&b, (long long)qw4_kv_bytes(sv->S.state));
    }
    json_key(&b, "expert_cache");
    json_obj_open(&b);
    json_key(&b, "slots");     json_put_int(&b, slots);
    json_key(&b, "hits");      json_put_int(&b, (long long)hits);
    json_key(&b, "misses");    json_put_int(&b, (long long)miss);
    json_key(&b, "bytes_read"); json_put_int(&b, (long long)br);
    json_obj_close(&b);
    json_key(&b, "isa");       json_put_str(&b, g_kern.isa ? g_kern.isa : "scalar");
    json_obj_close(&b);
    send_json(c, 200, b.p, b.len);
    json_buf_free(&b);
}

static void ep_metrics(qw4_conn *c, server *sv)
{
    char buf[1024];
    int n = snprintf(buf, sizeof(buf),
        "# HELP qw4_requests_total HTTP requests served\n"
        "# TYPE qw4_requests_total counter\n"
        "qw4_requests_total %llu\n"
        "# TYPE qw4_requests_failed_total counter\n"
        "qw4_requests_failed_total %llu\n"
        "# TYPE qw4_prompt_tokens_total counter\n"
        "qw4_prompt_tokens_total %llu\n"
        "# TYPE qw4_completion_tokens_total counter\n"
        "qw4_completion_tokens_total %llu\n"
        "# TYPE qw4_model_loaded gauge\n"
        "qw4_model_loaded %d\n",
        (unsigned long long)sv->n_requests,
        (unsigned long long)sv->n_failed,
        (unsigned long long)sv->n_prompt_tokens,
        (unsigned long long)sv->n_out_tokens,
        sv->S.state_kind == SLOT_READY ? 1 : 0);
    qw4_http_respond(c, 200, NULL, "text/plain; version=0.0.4", buf, (size_t)n);
}

/* ---------------- chat / completion ---------------- */

static int collect_stops(const json_val *v, genjob *j)
{
    if (!v) return 0;
    if (v->type == JSON_STR) {
        if (j->n_stop < 8 && v->s && v->n) {
            j->stop[j->n_stop++] = v->s;
            if ((size_t)v->n > j->stop_max) j->stop_max = (size_t)v->n;
        }
        return 0;
    }
    if (v->type == JSON_ARR) {
        int i;
        for (i = 0; i < v->n_items && j->n_stop < 8; i++) {
            const json_val *e = v->items[i];
            if (e->type == JSON_STR && e->s && e->n) {
                j->stop[j->n_stop++] = e->s;
                if ((size_t)e->n > j->stop_max) j->stop_max = (size_t)e->n;
            }
        }
    }
    return 0;
}

static void apply_sampler(genjob *j, const json_val *root)
{
    qw4_sampler_default(&j->sp, json_bool(json_get(root, "thinking"), 0));
    /* qw4_sampler_default pins seed to a constant, which makes every request
     * with temperature > 0 return the identical completion. That is the wrong
     * default for a server: it is only correct when the caller asked for
     * reproducibility by passing "seed". Zero means "pick one at random" in
     * gen_run. */
    j->sp.seed = 0;
    if (json_get(root, "temperature")) j->sp.temp = (float)json_num(json_get(root, "temperature"), j->sp.temp);
    if (json_get(root, "top_p"))       j->sp.top_p = (float)json_num(json_get(root, "top_p"), j->sp.top_p);
    if (json_get(root, "top_k"))       j->sp.top_k = json_int(json_get(root, "top_k"), j->sp.top_k);
    if (json_get(root, "min_p"))       j->sp.min_p = (float)json_num(json_get(root, "min_p"), j->sp.min_p);
    if (json_get(root, "presence_penalty"))
        j->sp.presence_penalty = (float)json_num(json_get(root, "presence_penalty"), j->sp.presence_penalty);
    if (json_get(root, "seed")) j->sp.seed = (uint64_t)json_int(json_get(root, "seed"), 0);
    if (j->sp.temp < 0.0f) j->sp.temp = 0.0f;
    if (j->sp.top_p <= 0.0f || j->sp.top_p > 1.0f) j->sp.top_p = 1.0f;
}

static void chat_completion(qw4_conn *c, server *sv)
{
    char err[256];
    json_doc *d;
    json_val *root;
    genjob j;
    const char *model_id;
    int stream, include_usage = 0;
    int *ids;
    int cap;
    char cid[64];

    d = json_parse(c->body ? c->body : "", c->body_len, err, sizeof(err));
    if (!d) { send_error(c, 400, "invalid_request_error", err); return; }
    root = json_root(d);

    lock_take(&sv->gen);
    if (sv->S.state_kind != SLOT_READY) {
        lock_give(&sv->gen);
        json_free(d);
        require_ready(c, sv);
        return;
    }

    sv->n_requests++;
    memset(&j, 0, sizeof(j));
    model_id = json_str(json_get(root, "model"), sv->S.id);
    j.model_id = model_id;
    j.is_chat = 1;
    j.stream = json_bool(json_get(root, "stream"), 0);
    stream = j.stream;
    j.max_tokens = json_int(json_get(root, "max_tokens"),
                            json_int(json_get(root, "max_completion_tokens"), 256));
    if (j.max_tokens <= 0) j.max_tokens = 256;
    {
        const json_val *so = json_get(root, "stream_options");
        if (so) include_usage = json_bool(json_get(so, "include_usage"), 0);
    }
    apply_sampler(&j, root);
    collect_stops(json_get(root, "stop"), &j);
    snprintf(cid, sizeof(cid), "chatcmpl-%016llx", (unsigned long long)next_rand());
    j.cid = cid;

    cap = sv->S.n_ctx + 16;
    ids = (int *)malloc(sizeof(int) * (size_t)cap);
    if (!ids) {
        lock_give(&sv->gen); json_free(d);
        send_error(c, 500, "server_error", "out of memory");
        return;
    }
    if (!sv->S.tok) {
        free(ids);
        lock_give(&sv->gen);
        json_free(d);
        send_error(c, 501, "server_error",
                   "this model container has no tokenizer blobs, so text cannot be tokenised");
        return;
    }
    j.n_ids = build_chat_prompt(&sv->S, json_get(root, "messages"), ids, cap - 8, err, sizeof(err));
    if (j.n_ids <= 0) {
        free(ids);
        lock_give(&sv->gen);
        json_free(d);
        send_error(c, 400, "invalid_request_error", err);
        return;
    }
    j.ids = ids;

    if (stream) {
        qw4_http_begin_chunked(c, 200, NULL, "text/event-stream");
        gen_run(&sv->S, &j, c, NULL);
        if (include_usage) emit_usage(c, &j, model_id);
        qw4_http_write(c, "data: [DONE]\n\n", 14);
        qw4_http_end(c);
    } else {
        sbuf text;
        json_buf b;
        memset(&text, 0, sizeof(text));
        if (gen_run(&sv->S, &j, NULL, &text) != 0) {
            free(ids);
            lock_give(&sv->gen);
            json_free(d);
            sb_free(&text);
            send_error(c, 500, "server_error", "generation failed");
            return;
        }
        json_buf_init(&b);
        json_obj_open(&b);
        json_key(&b, "id");      json_put_str(&b, cid);
        json_key(&b, "object");  json_put_str(&b, "chat.completion");
        json_key(&b, "created"); json_put_int(&b, (long long)now_sec());
        json_key(&b, "model");   json_put_str(&b, model_id);
        json_key(&b, "choices");
        json_arr_open(&b);
        json_obj_open(&b);
        json_key(&b, "index");   json_put_int(&b, 0);
        json_key(&b, "message");
        json_obj_open(&b);
        json_key(&b, "role");    json_put_str(&b, "assistant");
        json_key(&b, "content"); json_put_strn(&b, text.p ? text.p : "", text.len);
        json_obj_close(&b);
        json_key(&b, "finish_reason"); json_put_str(&b, j.finish ? j.finish : "stop");
        json_obj_close(&b);
        json_arr_close(&b);
        json_key(&b, "usage");
        json_obj_open(&b);
        json_key(&b, "prompt_tokens");     json_put_int(&b, j.n_prompt);
        json_key(&b, "completion_tokens"); json_put_int(&b, j.n_out);
        json_key(&b, "total_tokens");      json_put_int(&b, j.n_prompt + j.n_out);
        json_obj_close(&b);
        json_obj_close(&b);
        if (b.oom) send_error(c, 500, "server_error", "out of memory");
        else send_json(c, 200, b.p, b.len);
        json_buf_free(&b);
        sb_free(&text);
    }

    sv->n_prompt_tokens += (uint64_t)j.n_prompt;
    sv->n_out_tokens += (uint64_t)j.n_out;
    sv->total_prefill_ms += j.prefill_ms;
    sv->total_decode_ms += j.decode_ms;
    free(ids);
    lock_give(&sv->gen);
    json_free(d);
}

static void text_completion(qw4_conn *c, server *sv)
{
    char err[256];
    json_doc *d;
    json_val *root;
    genjob j;
    const char *model_id, *prompt;
    int *ids, cap;
    char cid[64];
    size_t plen;

    d = json_parse(c->body ? c->body : "", c->body_len, err, sizeof(err));
    if (!d) { send_error(c, 400, "invalid_request_error", err); return; }
    root = json_root(d);

    lock_take(&sv->gen);
    if (sv->S.state_kind != SLOT_READY) {
        lock_give(&sv->gen);
        json_free(d);
        require_ready(c, sv);
        return;
    }
    sv->n_requests++;

    memset(&j, 0, sizeof(j));
    model_id = json_str(json_get(root, "model"), sv->S.id);
    j.model_id = model_id;
    j.is_chat = 0;
    j.stream = json_bool(json_get(root, "stream"), 0);
    j.max_tokens = json_int(json_get(root, "max_tokens"), 256);
    if (j.max_tokens <= 0) j.max_tokens = 256;
    apply_sampler(&j, root);
    collect_stops(json_get(root, "stop"), &j);
    snprintf(cid, sizeof(cid), "cmpl-%016llx", (unsigned long long)next_rand());
    j.cid = cid;

    prompt = json_str(json_get(root, "prompt"), NULL);
    if (!prompt) {
        lock_give(&sv->gen); json_free(d);
        send_error(c, 400, "invalid_request_error",
                   "'prompt' must be a string (token-array prompts are not supported)");
        return;
    }
    plen = strlen(prompt);
    cap = sv->S.n_ctx + 16;
    ids = (int *)malloc(sizeof(int) * (size_t)cap);
    if (!ids) {
        lock_give(&sv->gen); json_free(d);
        send_error(c, 500, "server_error", "out of memory");
        return;
    }
    if (sv->S.tok) {
        int room = cap - 8;
        if ((size_t)room > plen + 8) room = (int)plen + 8;
        j.n_ids = qw4_tok_encode(sv->S.tok, prompt, ids, room);
    } else {
        size_t k;
        j.n_ids = (int)(plen < (size_t)cap ? plen : (size_t)cap);
        for (k = 0; k < (size_t)j.n_ids; k++) ids[k] = (unsigned char)prompt[k];
    }
    if (j.n_ids <= 0) {
        free(ids);
        lock_give(&sv->gen);
        json_free(d);
        send_error(c, 400, "invalid_request_error", "empty prompt");
        return;
    }
    j.ids = ids;

    if (j.stream) {
        qw4_http_begin_chunked(c, 200, NULL, "text/event-stream");
        gen_run(&sv->S, &j, c, NULL);
        qw4_http_write(c, "data: [DONE]\n\n", 14);
        qw4_http_end(c);
    } else {
        sbuf text;
        json_buf b;
        memset(&text, 0, sizeof(text));
        if (gen_run(&sv->S, &j, NULL, &text) != 0) {
            free(ids); lock_give(&sv->gen); json_free(d); sb_free(&text);
            send_error(c, 500, "server_error", "generation failed");
            return;
        }
        json_buf_init(&b);
        json_obj_open(&b);
        json_key(&b, "id");      json_put_str(&b, cid);
        json_key(&b, "object");  json_put_str(&b, "text_completion");
        json_key(&b, "created"); json_put_int(&b, (long long)now_sec());
        json_key(&b, "model");   json_put_str(&b, model_id);
        json_key(&b, "choices");
        json_arr_open(&b);
        json_obj_open(&b);
        json_key(&b, "index");  json_put_int(&b, 0);
        json_key(&b, "text");   json_put_strn(&b, text.p ? text.p : "", text.len);
        json_key(&b, "logprobs"); json_put_null(&b);
        json_key(&b, "finish_reason"); json_put_str(&b, j.finish ? j.finish : "stop");
        json_obj_close(&b);
        json_arr_close(&b);
        json_key(&b, "usage");
        json_obj_open(&b);
        json_key(&b, "prompt_tokens");     json_put_int(&b, j.n_prompt);
        json_key(&b, "completion_tokens"); json_put_int(&b, j.n_out);
        json_key(&b, "total_tokens");      json_put_int(&b, j.n_prompt + j.n_out);
        json_obj_close(&b);
        json_obj_close(&b);
        if (b.oom) send_error(c, 500, "server_error", "out of memory");
        else send_json(c, 200, b.p, b.len);
        json_buf_free(&b);
        sb_free(&text);
    }

    sv->n_prompt_tokens += (uint64_t)j.n_prompt;
    sv->n_out_tokens += (uint64_t)j.n_out;
    sv->total_prefill_ms += j.prefill_ms;
    sv->total_decode_ms += j.decode_ms;
    free(ids);
    lock_give(&sv->gen);
    json_free(d);
}

/* ---------------- router ---------------- */

static void route(qw4_conn *c, server *sv)
{
    const char *p = c->path;
    int is_get = strcmp(c->method, "GET") == 0;
    int is_post = strcmp(c->method, "POST") == 0;

    if (strcmp(c->method, "OPTIONS") == 0) {
        qw4_http_respond(c, 204, NULL, "text/plain", "", 0);
        return;
    }

    if (strcmp(p, "/health") == 0 || strcmp(p, "/v1/health") == 0) { ep_health(c, sv); return; }
    if (strcmp(p, "/metrics") == 0) { ep_metrics(c, sv); return; }
    if (strcmp(p, "/v1/models") == 0 && is_get) { ep_models(c, sv); return; }
    if (strcmp(p, "/v1/models/load") == 0 && is_post) { ep_load(c, sv); return; }
    if (strcmp(p, "/v1/admin/stats") == 0 && is_get) { ep_stats(c, sv); return; }
    if (strcmp(p, "/v1/tokenize") == 0 && is_post) { ep_tokenize(c, sv); return; }
    if (strcmp(p, "/v1/detokenize") == 0 && is_post) { ep_detokenize(c, sv); return; }
    if ((strcmp(p, "/v1/chat/completions") == 0) && is_post) { chat_completion(c, sv); return; }
    if ((strcmp(p, "/v1/completions") == 0) && is_post) { text_completion(c, sv); return; }

    if (strcmp(p, "/v1/embeddings") == 0) {
        send_error(c, 501, "invalid_request_error",
                   "embeddings are not implemented: this engine has no embedding head");
        return;
    }

    /* /v1/models/{id} and /v1/models/{id}/unload */
    if (strncmp(p, "/v1/models/", 11) == 0) {
        const char *rest = p + 11;
        const char *slash = strchr(rest, '/');
        char id[96];
        size_t n = slash ? (size_t)(slash - rest) : strlen(rest);
        if (n >= sizeof(id)) n = sizeof(id) - 1;
        memcpy(id, rest, n);
        id[n] = '\0';
        if (!slash && is_get) { ep_model_one(c, sv, id); return; }
        if (slash && strcmp(slash, "/unload") == 0 && is_post) { ep_unload(c, sv, id); return; }
    }

    if (strcmp(p, "/") == 0) {
        static const char page[] =
            "{\"name\":\"qw4\",\"endpoints\":["
            "\"GET /health\",\"GET /v1/models\",\"POST /v1/models/load\","
            "\"POST /v1/models/{id}/unload\",\"POST /v1/chat/completions\","
            "\"POST /v1/completions\",\"POST /v1/tokenize\",\"POST /v1/detokenize\","
            "\"GET /v1/admin/stats\",\"GET /metrics\"]}";
        qw4_http_respond(c, 200, NULL, "application/json", page, sizeof(page) - 1);
        return;
    }

    send_error(c, 404, "invalid_request_error", "unknown endpoint");
}

/* ---------------- main loop ---------------- */

static int serve_loop(server *sv)
{
    intptr_t lfd;
    char err[256];

    lfd = qw4_http_listen(sv->host, sv->port, 64, err, sizeof(err));
    if (lfd == -1) {
        fprintf(stderr, "qw4 serve: %s\n", err);
        return 1;
    }
    fprintf(stderr, "qw4 serve: listening on http://%s:%d\n", sv->host, sv->port);
    if (sv->api_key[0]) fprintf(stderr, "qw4 serve: bearer auth enabled\n");
    fflush(stderr);

    while (!g_stop) {
        qw4_conn c;
        char remote[64];
        char rerr[256];
        int rc;

        if (qw4_http_accept(lfd, &c, remote, sizeof(remote)) != 0) continue;

        for (;;) {
            rc = qw4_http_read_request(&c, rerr, sizeof(rerr));
            if (rc <= 0) {
                if (rc < 0) {
                    /* A malformed request still deserves an answer. The parser
                     * sets c.status for the cases that have a specific code
                     * (413 body too large, 431 head too large). */
                    int code = c.status ? c.status : 400;
                    if (!c.dead) send_error(&c, code, "invalid_request_error", rerr);
                }
                break;
            }
            if (!auth_ok(sv, &c)) {
                send_error(&c, 401, "invalid_request_error", "invalid or missing API key");
                break;
            }
            route(&c, sv);
            if (!c.keep_alive || c.dead) break;
        }
        qw4_conn_close(&c);
    }
    return 0;
}

int qw4_serve_main(int argc, char **argv);
int qw4_serve_main(int argc, char **argv)
{
    const char *model = NULL;
    char err[256];
    int i;

    memset(&g_sv, 0, sizeof(g_sv));
    g_sv.port = 8080;
    snprintf(g_sv.host, sizeof(g_sv.host), "127.0.0.1");
    lock_init(&g_sv.gen);
    /* Completion ids must not repeat across restarts: a client that caches by
     * id would serve a stale answer for a new request. */
    rng_state ^= (uint64_t)time(NULL) * 2654435761u ^ (uint64_t)clock();

    {
        int threads = 0, ctx = 0;
        /* Strict parse: an unknown option is an error, never a value or a
         * model path. (The old loop did not know --ctx, so its value was
         * taken as the model path, overwriting the real one.) */
        for (i = 2; i < argc; i++) {
            const char *a = argv[i];
            if (!strcmp(a, "--port") || !strcmp(a, "--host") || !strcmp(a, "--api-key") ||
                !strcmp(a, "--threads") || !strcmp(a, "--ctx")) {
                int *dst = !strcmp(a, "--port") ? &g_sv.port :
                           !strcmp(a, "--threads") ? &threads :
                           !strcmp(a, "--ctx") ? &ctx : NULL;
                const char *v;
                if (i + 1 >= argc) {
                    fprintf(stderr, "qw4 serve: %s needs a value\n", a);
                    return 2;
                }
                v = argv[++i];
                if (!strcmp(a, "--host")) snprintf(g_sv.host, sizeof(g_sv.host), "%s", v);
                else if (!strcmp(a, "--api-key")) snprintf(g_sv.api_key, sizeof(g_sv.api_key), "%s", v);
                else *dst = atoi(v);
            } else if (!strcmp(a, "--no-preload")) {
                g_sv.preload = 0;
            } else if (a[0] == '-' && a[1] != '\0') {
                fprintf(stderr, "qw4 serve: unknown option %s\n", a);
                return 2;
            } else if (model) {
                fprintf(stderr, "qw4 serve: unexpected argument '%s' (model is already '%s')\n", a, model);
                return 2;
            } else {
                model = a;
            }
        }
        g_sv.load_threads = threads;
        g_sv.load_ctx = ctx;
    }

    if (qw4_net_startup(err, sizeof(err)) != 0) {
        fprintf(stderr, "qw4 serve: %s\n", err);
        return 1;
    }
    g_sv.started_at = now_sec();

    if (model) {
        if (slot_load(&g_sv.S, model, NULL, g_sv.load_threads, g_sv.load_ctx, 0, err, sizeof(err)) != 0) {
            fprintf(stderr, "qw4 serve: %s\n", err);
            /* keep serving: the client can POST /v1/models/load instead */
            snprintf(g_sv.S.last_error, sizeof(g_sv.S.last_error), "%s", err);
            g_sv.S.state_kind = SLOT_FAILED;
        }
    } else {
        fprintf(stderr, "qw4 serve: no model given; POST /v1/models/load to load one\n");
    }

    serve_loop(&g_sv);
    qw4_net_cleanup();
    lock_done(&g_sv.gen);
    qw4_pool_shutdown();
    return 0;
}
