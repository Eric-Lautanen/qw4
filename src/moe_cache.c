/* Expert cache: a fixed working set of MoE expert slabs, read from the model
 * file with parallel positioned reads.
 *
 * Why not just mmap the whole file? Because when the model is bigger than RAM
 * the page cache turns into a random-access treadmill: each token routes to a
 * new set of experts, pages get evicted before they are ever reused, and the
 * OS spends the whole token doing demand faults serially on one thread. Keeping
 * a bounded arena and filling it with pread() lets us (a) keep the experts that
 * actually get routed resident, and (b) use every core for the I/O.
 *
 * Eviction is frequency first, LRU as the tie break. Routing is heavily skewed,
 * so the top experts stay put across tokens while the long tail churns.
 */
#define QW4_MATH_IMPL 1
#include "qw4.h"

#include <stdlib.h>
#include <string.h>

static size_t row_bytes(const qw4_mat *m)
{
    switch (m->dtype) {
    case QT_F32: return (size_t)m->cols * 4u;
    case QT_F16: return (size_t)m->cols * 2u;
    case QT_Q8:  return (size_t)(m->cols / QT_Q8_BLOCK) * QT_Q8_BYTES;
    case QT_Q4:  return (size_t)(m->cols / QT_Q4_BLOCK) * QT_Q4_BYTES;
    case QT_Q8H: return (size_t)(m->cols / QT_Q8_BLOCK) * QT_Q8H_BYTES;
    case QT_Q4H: return (size_t)(m->cols / QT_Q4_BLOCK) * QT_Q4H_BYTES;
    default:     return 0;
    }
}

static size_t align64(size_t n) { return (n + 63u) & ~(size_t)63u; }

struct ec_slot {
    int      expert;   /* -1 when free */
    int      counted;  /* already tallied by the prefetch that filled it */
    uint64_t used;     /* LRU stamp */
};

struct qw4_ecache {
    intptr_t fd;
    qw4_mat  g, u, d;          /* the whole per-layer tensors */
    int      n_expert, n_slots, ff, n_embd;

    size_t   g_bytes, u_bytes, d_bytes, slab;
    size_t   off_g, off_u, off_d;

    uint8_t *arena;
    struct ec_slot *slot;
    int     *by_expert;        /* expert -> slot, or -1 */
    uint32_t *freq;            /* routing hits per expert, survives eviction */

    uint64_t tick, hits, misses, bytes_read;
};

int qw4_ecache_slots_for_mb(const qw4_mat *gate, const qw4_mat *up,
                            const qw4_mat *down, int n_expert, int mb)
{
    size_t rb_g, rb_u, rb_d, slab;
    int ff, ne, slots;
    if (!gate || !up || !down || n_expert <= 0 || mb <= 0) return 0;
    ne = n_expert;
    ff = gate->rows / ne;
    if (ff <= 0) return 0;
    rb_g = row_bytes(gate);
    rb_u = row_bytes(up);
    rb_d = row_bytes(down);
    if (!rb_g || !rb_u || !rb_d) return 0;
    slab = align64((size_t)ff * rb_g) + align64((size_t)ff * rb_u) +
           align64((size_t)(down->rows / ne) * rb_d);
    if (slab == 0) return 0;
    /* The result is a budget for the whole model; qw4_set_expert_cache divides
     * it across layers. Clamping it to n_expert here instead was the bug that
     * pinned every cache above ~600 MB at six slabs per layer, which is fewer
     * than a token routes to and therefore reuses nothing. */
    slots = (int)(((uint64_t)mb * 1024ull * 1024ull) / (uint64_t)slab);
    return slots;
}

qw4_ecache *qw4_ecache_new(const char *path, const qw4_mat *gate, const qw4_mat *up,
                           const qw4_mat *down, int n_expert, int slots,
                           char *err, size_t errlen)
{
    qw4_ecache *c;
    int i;

    if (!gate || !up || !down || !gate->p || n_expert <= 0 || slots <= 0 || !path) {
        if (err && errlen) snprintf(err, errlen, "expert cache: bad arguments");
        return NULL;
    }
    if (slots > n_expert) slots = n_expert;

    c = (qw4_ecache *)calloc(1, sizeof(*c));
    if (!c) { if (err && errlen) snprintf(err, errlen, "expert cache: out of memory"); return NULL; }

    c->g = *gate;
    c->u = *up;
    c->d = *down;
    c->n_expert = n_expert;
    c->n_slots = slots;
    c->ff = gate->rows / n_expert;
    c->n_embd = down->rows / n_expert;
    if (c->ff <= 0 || c->n_embd <= 0) {
        if (err && errlen) snprintf(err, errlen, "expert cache: expert rows do not divide");
        free(c);
        return NULL;
    }

    c->g_bytes = (size_t)c->ff * row_bytes(gate);
    c->u_bytes = (size_t)c->ff * row_bytes(up);
    c->d_bytes = (size_t)c->n_embd * row_bytes(down);

    c->off_g = 0;
    c->off_u = align64(c->g_bytes);
    c->off_d = c->off_u + align64(c->u_bytes);
    c->slab = c->off_d + align64(c->d_bytes);

    if (c->slab == 0) {
        if (err && errlen) snprintf(err, errlen, "expert cache: empty slab");
        free(c);
        return NULL;
    }

    c->arena = (uint8_t *)calloc((size_t)slots, c->slab);
    c->slot = (struct ec_slot *)calloc((size_t)slots, sizeof(*c->slot));
    c->by_expert = (int *)malloc((size_t)n_expert * sizeof(int));
    c->freq = (uint32_t *)calloc((size_t)n_expert, sizeof(uint32_t));
    c->fd = qw4_fd_open(path);

    if (!c->arena || !c->slot || !c->by_expert || !c->freq || c->fd == (intptr_t)-1) {
        if (err && errlen) snprintf(err, errlen, "expert cache: cannot allocate %d slots of %zu bytes",
                                    slots, c->slab);
        qw4_ecache_free(c);
        return NULL;
    }
    for (i = 0; i < n_expert; i++) c->by_expert[i] = -1;
    for (i = 0; i < slots; i++) c->slot[i].expert = -1;
    return c;
}

void qw4_ecache_free(qw4_ecache *c)
{
    if (!c) return;
    if (c->fd != (intptr_t)-1 && c->fd != 0) qw4_fd_close(c->fd);
    free(c->arena);
    free(c->slot);
    free(c->by_expert);
    free(c->freq);
    free(c);
}

static int pick_victim_ex(qw4_ecache *c, const int *taken, int ntaken);

static int pick_victim(qw4_ecache *c)
{
    return pick_victim_ex(c, NULL, 0);
}

/* A batch claims several slots before any read starts. A slot claimed moments
 * ago still looks like the coldest one - its expert has no routing history yet -
 * so without `taken` the same slot would be handed to two experts and both reads
 * would race into the same arena, which corrupts both slabs. */
static int pick_victim_ex(qw4_ecache *c, const int *taken, int ntaken)
{
    int i, j, best = -1;
    for (i = 0; i < c->n_slots; i++) {
        int skip = 0;
        for (j = 0; j < ntaken; j++) if (taken[j] == i) { skip = 1; break; }
        if (skip) continue;
        if (c->slot[i].expert < 0) return i;          /* free slot wins */
        if (best < 0) { best = i; continue; }
        {
            int fe = c->slot[i].expert, be = c->slot[best].expert;
            uint32_t fi = c->freq[fe], fb = c->freq[be];
            if (fi < fb) { best = i; continue; }                       /* colder expert */
            if (fi == fb && c->slot[i].used < c->slot[best].used) best = i;  /* older */
        }
    }
    return best;
}

static void slot_mats(const qw4_ecache *c, int slot, qw4_mat *g, qw4_mat *u, qw4_mat *d)
{
    uint8_t *base = c->arena + (size_t)slot * c->slab;
    if (g) { *g = c->g; g->p = base + c->off_g; g->rows = c->ff; g->off = 0; }
    if (u) { *u = c->u; u->p = base + c->off_u; u->rows = c->ff; u->off = 0; }
    if (d) { *d = c->d; d->p = base + c->off_d; d->rows = c->n_embd; d->off = 0; }
}

static int load_expert(qw4_ecache *c, int expert, int slot)
{
    uint8_t *base = c->arena + (size_t)slot * c->slab;
    size_t rb_g = row_bytes(&c->g), rb_u = row_bytes(&c->u), rb_d = row_bytes(&c->d);
    uint64_t off;

    /* Reads stay serial here; qw4_ecache_prefetch issues a token's whole routing
     * set in one parallel burst, which is what uses the drive's queue depth. */
    off = c->g.off + (uint64_t)expert * c->ff * rb_g;
    if (!qw4_pread_at(c->fd, off, base + c->off_g, c->g_bytes)) return 0;
    off = c->u.off + (uint64_t)expert * c->ff * rb_u;
    if (!qw4_pread_at(c->fd, off, base + c->off_u, c->u_bytes)) return 0;
    off = c->d.off + (uint64_t)expert * c->n_embd * rb_d;
    if (!qw4_pread_at(c->fd, off, base + c->off_d, c->d_bytes)) return 0;

    c->bytes_read += (uint64_t)(c->g_bytes + c->u_bytes + c->d_bytes);
    return 1;
}

int qw4_ecache_get(qw4_ecache *c, int expert, qw4_mat *gate, qw4_mat *up, qw4_mat *down)
{
    int slot, victim;
    if (!c || expert < 0 || expert >= c->n_expert) return 0;

    c->freq[expert]++;
    slot = c->by_expert[expert];
    if (slot >= 0) {
        /* the prefetch that filled this slot already counted it, as a hit if it
         * was resident and as a miss if it had to read */
        if (c->slot[slot].counted) c->slot[slot].counted = 0;
        else c->hits++;
        c->slot[slot].used = ++c->tick;
        slot_mats(c, slot, gate, up, down);
        return 1;
    }

    victim = pick_victim(c);
    if (victim < 0) return 0;
    if (c->slot[victim].expert >= 0) c->by_expert[c->slot[victim].expert] = -1;

    if (!load_expert(c, expert, victim)) {
        c->slot[victim].expert = -1;
        return 0;
    }
    c->misses++;
    c->slot[victim].counted = 0;
    c->slot[victim].expert = expert;
    c->slot[victim].used = ++c->tick;
    c->by_expert[expert] = victim;
    slot_mats(c, victim, gate, up, down);
    return 1;
}

struct ec_load {
    qw4_ecache *c;
    const int  *expert;
    const int  *slot;
    int        *ok;
};

static void ec_load_worker(void *ctx, int i)
{
    struct ec_load *w = (struct ec_load *)ctx;
    w->ok[i] = load_expert(w->c, w->expert[i], w->slot[i]);
}

/* Load the experts a token routes to with one parallel burst.
 *
 * The slabs are independent reads, and qw4_ecache_get issues them one after
 * another on the caller's thread: eight 2.5 MB chains at queue depth one, while
 * the worker pool that just finished the previous matvec sits idle. Reserving
 * the slots first and handing the reads to the pool lets the drive work in
 * parallel, which is most of a token's wall time on a model that does not fit
 * in RAM. Reservation steals the slot before the read starts, so pick_victim
 * can never hand the same slot to two experts of the same batch.
 *
 * Counting happens here, not in qw4_ecache_get: a slab this function had to
 * read from disk is a miss even though it is resident by the time the layer
 * asks for it, and treating it as a hit made the hit rate meaningless (every
 * prefetched expert scored as a hit). Each slot therefore carries a `counted`
 * flag that get() consumes instead of tallying the same expert twice. */
int qw4_ecache_prefetch(qw4_ecache *c, int n, const int *experts)
{
    int ent[32], sl[32], ok[32], taken[32];
    struct ec_load w;
    int i, miss = 0, ntaken = 0;

    if (!c || !experts || n <= 0) return 0;
    if (n > 32) n = 32;

    for (i = 0; i < n; i++) {
        int e = experts[i], slot;
        ok[i] = 1;
        if (e < 0 || e >= c->n_expert) continue;
        slot = c->by_expert[e];
        if (slot >= 0) {
            /* here before it was asked for: a real hit */
            c->hits++;
            c->slot[slot].counted = 1;
            c->slot[slot].used = ++c->tick;
            continue;
        }
        slot = pick_victim_ex(c, taken, ntaken);
        if (slot < 0) continue;   /* batch already holds every slot: normal path reads it */
        taken[ntaken++] = slot;
        if (c->slot[slot].expert >= 0) c->by_expert[c->slot[slot].expert] = -1;
        c->slot[slot].expert = e;
        c->slot[slot].used = ++c->tick;
        c->by_expert[e] = slot;
        ent[miss] = e;
        sl[miss] = slot;
        miss++;
    }
    if (miss <= 0) return 0;

    w.c = c;
    w.expert = ent;
    w.slot = sl;
    w.ok = ok;
    qw4_parallel_for(miss, ec_load_worker, &w);

    for (i = 0; i < miss; i++) {
        if (!ok[i]) {
            /* a failed read must not leave a slot claiming data it never got */
            c->by_expert[ent[i]] = -1;
            c->slot[sl[i]].expert = -1;
            c->slot[sl[i]].counted = 0;
            continue;
        }
        /* read from disk just now, so this is a miss whatever get() sees later;
         * load_expert has already added the bytes */
        c->misses++;
        c->slot[sl[i]].counted = 1;
    }
    return miss;
}

void qw4_ecache_stats(const qw4_ecache *c, uint64_t *hits, uint64_t *misses,
                      uint64_t *bytes_read, int *slots)
{
    if (!c) return;
    if (hits) *hits = c->hits;
    if (misses) *misses = c->misses;
    if (bytes_read) *bytes_read = c->bytes_read;
    if (slots) *slots = c->n_slots;
}
