/* Top-k / top-p / min-p sampler with presence penalty. */
#define QW4_MATH_IMPL 1
#include "qw4.h"
#include <stdlib.h>
#include <string.h>

static uint64_t splitmix64(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static float frand(uint64_t *st)
{
    return (float)((splitmix64(st) >> 11) & ((1ULL << 53) - 1)) / (float)(1ULL << 53);
}

void qw4_sampler_default(qw4_sampler *s, int thinking)
{
    s->temp = thinking ? 1.0f : 0.7f;
    s->top_p = thinking ? 0.95f : 0.80f;
    s->top_k = 20;
    s->min_p = 0.0f;
    s->presence_penalty = thinking ? 0.0f : 1.5f;
    s->seed = 0x5eed1234ULL;
}

typedef struct { float p; int id; } pick;

int qw4_sample(const qw4_sampler *sp, const float *logits, int n, const uint8_t *recent,
               uint64_t *rng)
{
    int k = sp->top_k > 0 ? sp->top_k : n;
    pick small[512], *heap = small; /* per-token path allocates nothing at top-k <= 512 */
    int nh = 0, i, j, pen = recent && sp->presence_penalty > 0.0f;
    float inv;

    /* temp <= 0 is greedy. The old guard mapped it to inv = 1.0, which
     * sampled at T=1 with top-k/top-p/presence applied - deterministic only
     * because the seed is fixed. R2 keeps this in C on purpose. */
    if (sp->temp <= 0.0f) {
        int best = 0;
        float bv = logits[0] - (pen && recent[0] ? sp->presence_penalty : 0.0f);
        for (i = 1; i < n; i++) {
            float v = logits[i] - (pen && recent[i] ? sp->presence_penalty : 0.0f);
            if (v > bv) { bv = v; best = i; }
        }
        return best;
    }
    inv = 1.0f / sp->temp;

    if (k > n) k = n;
    if (k > 512) { heap = (pick *)malloc(sizeof(pick) * (size_t)k); if (!heap) return 0; }

    for (i = 0; i < n; i++) {
        float v = logits[i] * inv;
        if (pen && recent[i]) v -= sp->presence_penalty;
        if (nh < k) {
            int c = nh++;
            heap[c].p = v; heap[c].id = i;
            while (c > 0) {
                int p = (c - 1) / 2;
                if (heap[p].p <= heap[c].p) break;
                { pick t = heap[p]; heap[p] = heap[c]; heap[c] = t; }
                c = p;
            }
        } else if (v > heap[0].p) {
            int c = 0;
            heap[0].p = v; heap[0].id = i;
            for (;;) {
                int a = 2 * c + 1, b = 2 * c + 2, sm = c;
                if (a < nh && heap[a].p < heap[sm].p) sm = a;
                if (b < nh && heap[b].p < heap[sm].p) sm = b;
                if (sm == c) break;
                { pick t = heap[sm]; heap[sm] = heap[c]; heap[c] = t; }
                c = sm;
            }
        }
    }

    /* insertion sort descending (k is small, usually 20) */
    for (i = 1; i < nh; i++) {
        pick key = heap[i];
        for (j = i - 1; j >= 0 && heap[j].p < key.p; j--) heap[j + 1] = heap[j];
        heap[j + 1] = key;
    }

    /* softmax over the kept set */
    {
        float mx = heap[0].p, sum = 0.0f;
        for (i = 0; i < nh; i++) { heap[i].p = qw4_expf(heap[i].p - mx); sum += heap[i].p; }
        for (i = 0; i < nh; i++) heap[i].p /= sum;
    }

    /* min-p */
    if (sp->min_p > 0.0f) {
        float thr = heap[0].p * sp->min_p, sum = 0.0f;
        for (i = 0; i < nh; i++) {
            if (heap[i].p < thr) heap[i].p = 0.0f;
            sum += heap[i].p;
        }
        if (sum > 0.0f) for (i = 0; i < nh; i++) heap[i].p /= sum;
    }

    /* top-p (nucleus) */
    if (sp->top_p > 0.0f && sp->top_p < 1.0f) {
        float cum = 0.0f, sum = 0.0f;
        int cut = nh;
        for (i = 0; i < nh; i++) {
            cum += heap[i].p;
            if (cum >= sp->top_p) { cut = i + 1; break; }
        }
        for (i = 0; i < cut; i++) sum += heap[i].p;
        if (sum > 0.0f) for (i = 0; i < cut; i++) heap[i].p /= sum;
        nh = cut;
    }

    {
        float r = frand(rng), cum = 0.0f;
        int chosen = heap[0].id;
        for (i = 0; i < nh; i++) {
            cum += heap[i].p;
            if (r <= cum) { chosen = heap[i].id; break; }
            chosen = heap[i].id;
        }
        if (heap != small) free(heap);
        return chosen;
    }
}
