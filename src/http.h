/* HTTP/1.1 server primitives: sockets, request parsing, responses, SSE.
 *
 * Scope is deliberately small -- enough to be a correct OpenAI-compatible
 * endpoint and nothing more. What it does NOT do, stated so nobody assumes it:
 *   - no TLS. Put it behind a reverse proxy if it leaves localhost.
 *   - no chunked *request* bodies. Content-Length only; a chunked request is
 *     rejected with 411 rather than misread.
 *   - no pipelining, but keep-alive works: leftover bytes after a body stay in
 *     the connection buffer and become the next request.
 *   - HTTP/1.1 only.
 *
 * The platform split mirrors sys.c: a Win32 Winsock shim and a POSIX path, both
 * hidden behind intptr_t handles so the caller never sees SOCKET vs int.
 */
#ifndef QW4_HTTP_H
#define QW4_HTTP_H

#include <stddef.h>
#include <stdint.h>

#define QW4_HTTP_MAX_BODY   (64u * 1024u * 1024u)   /* request body ceiling */
#define QW4_HTTP_MAX_HEAD   32768u                  /* request head ceiling */

typedef struct {
    intptr_t fd;
    int      dead;

    /* request */
    char     method[16];
    char     path[1024];        /* percent-decoded, query stripped */
    char     query[1024];
    char    *body;
    size_t   body_len;
    char     content_type[160];
    char     auth[512];
    int      keep_alive;
    int      wants_sse;
    int      chunked_request;   /* rejected, but recorded for the error */

    /* response */
    int      head_sent;
    int      chunked;           /* response uses Transfer-Encoding: chunked */
    int      status;

    /* connection buffer; leftovers survive into the next keep-alive request */
    char    *in;
    size_t   in_len, in_cap;

    char     remote[64];
} qw4_conn;

int  qw4_net_startup(char *err, size_t errlen);
void qw4_net_cleanup(void);

/* Listen on host:port. Returns a handle, or -1 with err set. */
intptr_t qw4_http_listen(const char *host, int port, int backlog,
                         char *err, size_t errlen);
/* Returns 0 on success; fills remote as "ip:port". */
int  qw4_http_accept(intptr_t lfd, qw4_conn *c, char *remote, size_t remote_len);

void qw4_conn_init(qw4_conn *c);
void qw4_conn_close(qw4_conn *c);

/* Read and parse one request. 1 = ok, 0 = peer closed cleanly, -1 = error
 * (err filled). A malformed request leaves the connection usable for exactly
 * one 400 response, then the caller should close. */
int qw4_http_read_request(qw4_conn *c, char *err, size_t errlen);

/* Responses. content_len may be 0. Pass -1 for "stream until close" (only
 * valid when keep_alive is 0); prefer qw4_http_begin_chunked for streaming. */
int qw4_http_begin(qw4_conn *c, int code, const char *reason,
                   const char *ctype, long long content_len);
int qw4_http_begin_chunked(qw4_conn *c, int code, const char *reason, const char *ctype);
int qw4_http_write(qw4_conn *c, const void *p, size_t n);
int qw4_http_end(qw4_conn *c);

/* Convenience: a complete JSON (or text) response in one call. */
int qw4_http_respond(qw4_conn *c, int code, const char *reason,
                     const char *ctype, const void *body, size_t len);

/* SSE frame: "data: <payload>\n\n" with the payload copied verbatim. */
int qw4_http_sse(qw4_conn *c, const void *payload, size_t n);

#endif /* QW4_HTTP_H */
