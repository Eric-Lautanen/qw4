/* HTTP/1.1 server primitives. See http.h for the scope contract. */
#include "http.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <ctype.h>
#include <time.h>

#ifdef _WIN32
#  include <winsock2.h>
#  include <ws2tcpip.h>
   typedef SOCKET sock_t;
#  define SOCK_INVALID  INVALID_SOCKET
#  define sock_close(fd) closesocket(fd)
#  define SOCK_ERR      SOCKET_ERROR
#  define strncasecmp   _strnicmp
#else
#  include <sys/socket.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <arpa/inet.h>
#  include <unistd.h>
#  include <signal.h>
#  include <errno.h>
#  include <sys/time.h>
#  include <strings.h>
   typedef int sock_t;
#  define SOCK_INVALID  (-1)
#  define sock_close(fd) close(fd)
#  define SOCK_ERR      (-1)
#endif

#define IO_TIMEOUT_MS 15000

/* ---------------- platform ---------------- */

int qw4_net_startup(char *err, size_t errlen)
{
#ifdef _WIN32
    WSADATA wsa;
    int rc = WSAStartup(MAKEWORD(2, 2), &wsa);
    if (rc != 0) {
        if (err && errlen) snprintf(err, errlen, "WSAStartup failed (%d)", rc);
        return -1;
    }
#else
    /* Without this a client that hangs up mid-stream kills the process with
     * SIGPIPE. send() is called from a dozen places; ignore it once, here. */
    signal(SIGPIPE, SIG_IGN);
#endif
    (void)err; (void)errlen;
    return 0;
}

void qw4_net_cleanup(void)
{
#ifdef _WIN32
    WSACleanup();
#endif
}

static void set_timeouts(sock_t fd)
{
#ifdef _WIN32
    DWORD ms = IO_TIMEOUT_MS;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, (const char *)&ms, sizeof(ms));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, (const char *)&ms, sizeof(ms));
#else
    struct timeval tv;
    tv.tv_sec = IO_TIMEOUT_MS / 1000;
    tv.tv_usec = (IO_TIMEOUT_MS % 1000) * 1000;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
}

intptr_t qw4_http_listen(const char *host, int port, int backlog,
                         char *err, size_t errlen)
{
    sock_t fd;
    struct sockaddr_in sa;
    int one = 1;

    if (err && errlen) err[0] = '\0';
    fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd == SOCK_INVALID) {
        if (err && errlen) snprintf(err, errlen, "socket() failed");
        return -1;
    }
    /* SO_REUSEADDR so a restart after a crash does not need a TIME_WAIT wait.
     * On Windows this means "steal the port", which is what a dev harness
     * wants; it is not a security boundary. */
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, (const char *)&one, sizeof(one));

    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons((unsigned short)port);
    if (!host || !*host) host = "127.0.0.1";
    if (inet_pton(AF_INET, host, &sa.sin_addr) != 1) {
        if (err && errlen) snprintf(err, errlen, "bad listen address '%s'", host);
        sock_close(fd);
        return -1;
    }
    if (bind(fd, (struct sockaddr *)&sa, sizeof(sa)) == SOCK_ERR) {
        if (err && errlen) snprintf(err, errlen, "bind %s:%d failed", host, port);
        sock_close(fd);
        return -1;
    }
    if (listen(fd, backlog) == SOCK_ERR) {
        if (err && errlen) snprintf(err, errlen, "listen failed");
        sock_close(fd);
        return -1;
    }
    return (intptr_t)fd;
}

void qw4_conn_init(qw4_conn *c) { memset(c, 0, sizeof(*c)); c->fd = (intptr_t)SOCK_INVALID; }

int qw4_http_accept(intptr_t lfd, qw4_conn *c, char *remote, size_t remote_len)
{
    struct sockaddr_in sa;
#ifdef _WIN32
    int salen = (int)sizeof(sa);
#else
    socklen_t salen = sizeof(sa);
#endif
    sock_t fd;
    qw4_conn_init(c);
    if (remote && remote_len) remote[0] = '\0';

    fd = accept((sock_t)lfd, (struct sockaddr *)&sa, &salen);
    if (fd == SOCK_INVALID) return -1;

    set_timeouts(fd);
    /* Nagle off: SSE deltas are tiny and latency matters more than packet
     * count here. */
    {
        int one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, sizeof(one));
    }
    c->fd = (intptr_t)fd;
    if (remote && remote_len) {
        char ip[46];
        if (inet_ntop(AF_INET, &sa.sin_addr, ip, sizeof(ip)))
            snprintf(remote, remote_len, "%s:%d", ip, (int)ntohs(sa.sin_port));
    }
    snprintf(c->remote, sizeof(c->remote), "%s", remote ? remote : "");
    return 0;
}

void qw4_conn_close(qw4_conn *c)
{
    if (c->fd != (intptr_t)SOCK_INVALID && !c->dead) {
        sock_close((sock_t)c->fd);
        c->dead = 1;
    }
    free(c->in);
    c->in = NULL;
    c->in_len = c->in_cap = 0;
    free(c->body);
    c->body = NULL;
    c->body_len = 0;
}

/* ---------------- raw io ---------------- */

static int raw_send(qw4_conn *c, const char *p, size_t n)
{
    while (n) {
        int chunk = n > (size_t)1 << 20 ? (int)((size_t)1 << 20) : (int)n;
        int rc;
        if (c->dead) return -1;
#ifdef _WIN32
        rc = send((sock_t)c->fd, p, chunk, 0);
#else
        rc = (int)send((sock_t)c->fd, p, (size_t)chunk, MSG_NOSIGNAL);
#endif
        if (rc <= 0) { c->dead = 1; return -1; }
        p += rc;
        n -= (size_t)rc;
    }
    return 0;
}

static int buf_reserve(qw4_conn *c, size_t need)
{
    if (need <= c->in_cap) return 0;
    {
        size_t cap = c->in_cap ? c->in_cap : 8192;
        char *np;
        while (cap < need) cap *= 2;
        np = (char *)realloc(c->in, cap);
        if (!np) return -1;
        c->in = np;
        c->in_cap = cap;
    }
    return 0;
}

/* Pull at least `want` bytes into the buffer. Returns 0 when satisfied, 1 on
 * clean EOF with nothing more coming, -1 on error.
 *
 * The buffer is kept NUL terminated after every recv. Every header lookup below
 * uses strstr/strchr, and without the terminator they read past the received
 * bytes into uninitialised memory -- which does not crash, it just finds
 * nothing, so Content-Length silently reads as 0 and every POST body vanishes. */
static int fill(qw4_conn *c, size_t want)
{
    if (c->in) c->in[c->in_len] = '\0';
    while (c->in_len < want) {
        int rc;
        if (buf_reserve(c, (want < 16384 ? 16384 : want) + 1)) return -1;
#ifdef _WIN32
        rc = recv((sock_t)c->fd, c->in + c->in_len, (int)(c->in_cap - c->in_len - 1), 0);
#else
        rc = (int)recv((sock_t)c->fd, c->in + c->in_len, c->in_cap - c->in_len - 1, 0);
#endif
        if (rc == 0) return 1;
        if (rc < 0) return -1;
        c->in_len += (size_t)rc;
        c->in[c->in_len] = '\0';
    }
    return 0;
}

static void consume(qw4_conn *c, size_t n)
{
    if (n >= c->in_len) { c->in_len = 0; if (c->in) c->in[0] = '\0'; return; }
    memmove(c->in, c->in + n, c->in_len - n);
    c->in_len -= n;
    c->in[c->in_len] = '\0';
}

/* ---------------- request parsing ---------------- */

static char *find_head_end(char *p, size_t n)
{
    size_t i;
    for (i = 0; i + 3 < n; i++) {
        if (p[i] == '\r' && p[i + 1] == '\n' && p[i + 2] == '\r' && p[i + 3] == '\n')
            return p + i;
    }
    return NULL;
}

static int ci_prefix(const char *s, const char *pre)
{
    while (*pre) {
        if (tolower((unsigned char)*s) != tolower((unsigned char)*pre)) return 0;
        s++; pre++;
    }
    return 1;
}

/* Case-insensitive substring test. strcasestr is a GNU extension, so it cannot
 * be relied on; this is the two-line version. */
static int ci_contains(const char *hay, const char *needle)
{
    size_t nlen = strlen(needle);
    if (!nlen) return 1;
    for (; *hay; hay++) {
        if (tolower((unsigned char)*hay) == tolower((unsigned char)needle[0]) &&
            strncasecmp(hay, needle, nlen) == 0)
            return 1;
    }
    return 0;
}

static void percent_decode(char *s)
{
    char *r = s, *w = s;
    while (*r) {
        if (r[0] == '%' && isxdigit((unsigned char)r[1]) && isxdigit((unsigned char)r[2])) {
            int hi = r[1] <= '9' ? r[1] - '0' : (tolower((unsigned char)r[1]) - 'a' + 10);
            int lo = r[2] <= '9' ? r[2] - '0' : (tolower((unsigned char)r[2]) - 'a' + 10);
            *w++ = (char)((hi << 4) | lo);
            r += 3;
        } else {
            *w++ = *r++;
        }
    }
    *w = '\0';
}

static int header_value(const char *head, const char *name, char *out, size_t outlen)
{
    const char *p = head;
    size_t nlen = strlen(name);
    while (p && *p) {
        const char *eol = strstr(p, "\r\n");
        if (!eol) eol = p + strlen(p);
        if (p != head && (size_t)(eol - p) > nlen && p[nlen] == ':' &&
            strncasecmp(p, name, nlen) == 0) {
            const char *v = p + nlen + 1;
            size_t vlen;
            while (v < eol && (*v == ' ' || *v == '\t')) v++;
            vlen = (size_t)(eol - v);
            while (vlen && (v[vlen - 1] == ' ' || v[vlen - 1] == '\t')) vlen--;
            if (vlen >= outlen) vlen = outlen - 1;
            memcpy(out, v, vlen);
            out[vlen] = '\0';
            return 1;
        }
        p = (*eol) ? eol + 2 : NULL;
    }
    return 0;
}

int qw4_http_read_request(qw4_conn *c, char *err, size_t errlen)
{
    char *head_end;
    size_t head_len;
    long long content_len = 0;
    char tmp[64];
    char *line_end, *sp1, *sp2;

    if (err && errlen) err[0] = '\0';
    free(c->body);
    c->body = NULL;
    c->body_len = 0;
    c->head_sent = 0;
    c->chunked = 0;
    c->status = 0;
    c->keep_alive = 1;
    c->wants_sse = 0;
    c->chunked_request = 0;
    c->content_type[0] = '\0';
    c->auth[0] = '\0';

    /* Read the head. A slow or silent client is bounded by SO_RCVTIMEO. */
    for (;;) {
        int rc;
        head_end = find_head_end(c->in, c->in_len);
        if (head_end) break;
        if (c->in_len > QW4_HTTP_MAX_HEAD) {
            if (err && errlen) snprintf(err, errlen, "request head too large");
            c->status = 431;
            return -1;
        }
        rc = fill(c, c->in_len + 1);
        if (rc == 1) return c->in_len == 0 ? 0 : -1;   /* EOF */
        if (rc < 0) {
            if (err && errlen) snprintf(err, errlen, "read failed");
            return -1;
        }
    }
    head_len = (size_t)(head_end - c->in) + 4;

    /* Request line: METHOD SP TARGET SP HTTP/x.y */
    line_end = strstr(c->in, "\r\n");
    if (!line_end || line_end > head_end) {
        if (err && errlen) snprintf(err, errlen, "malformed request line");
        consume(c, head_len);
        return -1;
    }
    /* Everything is COPIED out of the request line rather than NUL-terminated
     * in place. Writing a NUL at sp1 would truncate the head string, and every
     * header lookup below starts at c->in and walks it as one C string -- so a
     * NUL in the request line hides all the headers, Content-Length reads as 0,
     * and every POST body silently arrives empty. That was a real bug here. */
    sp1 = strchr(c->in, ' ');
    sp2 = sp1 ? strchr(sp1 + 1, ' ') : NULL;
    if (!sp1 || !sp2) {
        if (err && errlen) snprintf(err, errlen, "malformed request line");
        consume(c, head_len);
        return -1;
    }
    {
        size_t mlen = (size_t)(sp1 - c->in);
        size_t tlen = (size_t)(sp2 - sp1 - 1);
        char *q;
        if (mlen >= sizeof(c->method)) mlen = sizeof(c->method) - 1;
        memcpy(c->method, c->in, mlen);
        c->method[mlen] = '\0';
        if (tlen >= sizeof(c->path)) tlen = sizeof(c->path) - 1;
        memcpy(c->path, sp1 + 1, tlen);
        c->path[tlen] = '\0';
        q = strchr(c->path, '?');
        if (q) {
            *q = '\0';
            snprintf(c->query, sizeof(c->query), "%s", q + 1);
        } else {
            c->query[0] = '\0';
        }
        percent_decode(c->path);
    }
    if (!ci_prefix(sp2 + 1, "HTTP/1.")) {
        if (err && errlen) snprintf(err, errlen, "unsupported protocol");
        consume(c, head_len);
        return -1;
    }
    /* sp2+1 is "HTTP/1.N", so the minor version digit is sp2[8]. Reading sp2[7]
     * instead yields '.', which is always != '0' and would treat every
     * HTTP/1.0 request as keep-alive. */
    c->keep_alive = (sp2[8] != '0');      /* HTTP/1.0 defaults to close */

    /* Headers. The head is NUL terminated at head_len-2 so strstr() in the
     * helpers cannot run into the body. */
    c->in[head_len - 2] = '\0';
    if (header_value(c->in, "Content-Length", tmp, sizeof(tmp)))
        content_len = atoll(tmp);
    if (header_value(c->in, "Connection", tmp, sizeof(tmp))) {
        if (ci_contains(tmp, "keep-alive")) c->keep_alive = 1;
        else if (ci_prefix(tmp, "close")) c->keep_alive = 0;
    }
    if (header_value(c->in, "Transfer-Encoding", tmp, sizeof(tmp))) {
        if (ci_contains(tmp, "chunked")) c->chunked_request = 1;
    }
    if (header_value(c->in, "Content-Type", c->content_type, sizeof(c->content_type))) { /* recorded */ }
    if (header_value(c->in, "Authorization", c->auth, sizeof(c->auth))) { /* recorded */ }
    if (header_value(c->in, "Accept", tmp, sizeof(tmp))) {
        if (strstr(tmp, "text/event-stream")) c->wants_sse = 1;
    }
    c->in[head_len - 2] = '\r';            /* restore for consume() */

    if (c->chunked_request) {
        if (err && errlen) snprintf(err, errlen, "chunked request bodies are not supported");
        consume(c, head_len);
        return -1;
    }
    if (content_len < 0 || (unsigned long long)content_len > QW4_HTTP_MAX_BODY) {
        if (err && errlen) snprintf(err, errlen, "request body too large");
        c->status = 413;
        consume(c, head_len);
        return -1;
    }

    consume(c, head_len);
    if (content_len) {
        int rc;
        c->body = (char *)malloc((size_t)content_len + 1);
        if (!c->body) {
            if (err && errlen) snprintf(err, errlen, "out of memory");
            return -1;
        }
        rc = fill(c, (size_t)content_len);
        if (rc != 0) {
            if (err && errlen) snprintf(err, errlen, "truncated request body");
            return -1;
        }
        memcpy(c->body, c->in, (size_t)content_len);
        c->body[(size_t)content_len] = '\0';
        c->body_len = (size_t)content_len;
        consume(c, (size_t)content_len);
    }
    return 1;
}

/* ---------------- responses ---------------- */

static const char *reason_for(int code)
{
    switch (code) {
    case 200: return "OK";
    case 201: return "Created";
    case 202: return "Accepted";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 403: return "Forbidden";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 409: return "Conflict";
    case 411: return "Length Required";
    case 413: return "Payload Too Large";
    case 422: return "Unprocessable Entity";
    case 429: return "Too Many Requests";
    case 500: return "Internal Server Error";
    case 501: return "Not Implemented";
    case 503: return "Service Unavailable";
    default:  return "OK";
    }
}

static int send_head(qw4_conn *c, int code, const char *reason, const char *ctype,
                     long long content_len, int chunked)
{
    char head[896];
    char date[64];
    time_t now = time(NULL);
    struct tm *tmv = gmtime(&now);
    int n;

    if (c->head_sent) return 0;
    c->head_sent = 1;
    c->status = code;
    if (!reason) reason = reason_for(code);

    if (!tmv || !strftime(date, sizeof(date), "%a, %d %b %Y %H:%M:%S GMT", tmv))
        snprintf(date, sizeof(date), "Thu, 01 Jan 1970 00:00:00 GMT");

    n = snprintf(head, sizeof(head),
        "HTTP/1.1 %d %s\r\n"
        "Date: %s\r\n"
        "Server: qw4/1.0\r\n"
        "Content-Type: %s\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Authorization, Content-Type\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "X-Content-Type-Options: nosniff\r\n",
        code, reason, date, ctype ? ctype : "application/json");
    if (chunked) {
        n += snprintf(head + n, sizeof(head) - (size_t)n,
                      "Transfer-Encoding: chunked\r\n");
    } else if (content_len >= 0) {
        n += snprintf(head + n, sizeof(head) - (size_t)n,
                      "Content-Length: %lld\r\n", content_len);
    }
    n += snprintf(head + n, sizeof(head) - (size_t)n, "Connection: %s\r\n\r\n",
                  c->keep_alive ? "keep-alive" : "close");
    return raw_send(c, head, (size_t)n);
}

int qw4_http_begin(qw4_conn *c, int code, const char *reason,
                   const char *ctype, long long content_len)
{
    return send_head(c, code, reason, ctype, content_len, 0);
}

int qw4_http_begin_chunked(qw4_conn *c, int code, const char *reason, const char *ctype)
{
    c->chunked = 1;
    return send_head(c, code, reason, ctype, -1, 1);
}

int qw4_http_write(qw4_conn *c, const void *p, size_t n)
{
    if (!c->head_sent) return -1;
    if (n == 0) return 0;
    if (c->chunked) {
        char pre[24];
        int pl = snprintf(pre, sizeof(pre), "%zx\r\n", n);
        if (raw_send(c, pre, (size_t)pl)) return -1;
        if (raw_send(c, (const char *)p, n)) return -1;
        return raw_send(c, "\r\n", 2);
    }
    return raw_send(c, (const char *)p, n);
}

int qw4_http_end(qw4_conn *c)
{
    if (c->chunked) {
        c->chunked = 0;
        return raw_send(c, "0\r\n\r\n", 5);
    }
    return 0;
}

int qw4_http_respond(qw4_conn *c, int code, const char *reason,
                     const char *ctype, const void *body, size_t len)
{
    if (qw4_http_begin(c, code, reason, ctype, (long long)len)) return -1;
    if (len && qw4_http_write(c, body, len)) return -1;
    return qw4_http_end(c);
}

int qw4_http_sse(qw4_conn *c, const void *payload, size_t n)
{
    /* Frame in one buffer when it fits, so a delta is one send() not three. */
    char stack[2048];
    char *p = stack;
    size_t need = n + 16;
    char *heap = NULL;
    if (need > sizeof(stack)) {
        heap = (char *)malloc(need);
        if (!heap) return -1;
        p = heap;
    }
    memcpy(p, "data: ", 6);
    memcpy(p + 6, payload, n);
    memcpy(p + 6 + n, "\n\n", 2);
    {
        int rc = qw4_http_write(c, p, n + 8);
        free(heap);
        return rc;
    }
}
