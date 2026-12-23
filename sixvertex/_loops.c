/* Samples that are fast and NOT exact: loops of arrows flipped, on a shape
 * grown from small sizes.
 *
 * ONE STEP is the loop algorithm of Evertz, Lana and Marcu (1993), on heights.
 * A vertex has corners tl, tr, bl, br and four edges; with a, b, c the square
 * roots of a1 a2, b1 b2, c1 c2 (only the products matter when the boundary is
 * fixed) its state is
 *      a   tl != br, tr == bl       b   tr != bl, tl == br       c   both equal
 * Its edges are paired in one of three ways,
 *      P   left with top, right with bottom:      wants tr == bl,  so a or c
 *      Q   left with bottom, right with top:      wants tl == br,  so b or c
 *      S   left with right, top with bottom:      wants a or b
 * or all four are tied together, T, which wants c. With weights p, q, s, t and
 *      a = p + s,    b = q + s,    c = p + q + t,
 * each vertex picks a pairing its state allows in proportion to the weights;
 * the edges then form loops, tied ones in bunches; and every bunch without an
 * edge on the boundary turns its arrows round or not, by a fair coin. Two
 * conditional laws of one joint law, so the six-vertex measure is kept. If
 * c <= a + b (Delta >= -1) then t = 0 and
 *      p = (a + c - b) / 2,    q = (b + c - a) / 2,    s = (a + b - c) / 2,
 * which needs c >= |a - b| (Delta <= 1); if c > a + b, s = 0 and t = c - a - b.
 *
 * GROWING. Loops settle fluctuations of every size in a few steps, but move the
 * shape as a whole only slowly. So that is found at a small size, averaged over
 * steps, stretched to twice the size, and the loops go on from there.
 *
 * After any number of steps the law is only near the right one, and nothing in
 * a sample says how near; tests/test_loops.py compares with exact samples.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "_bits.c"

typedef struct { uint32_t a, b, c, k; } loops_rng;
static inline uint32_t loops_draw(loops_rng *g) {
    const uint32_t o = g->a + g->b + g->k++;
    g->a = g->b ^ (g->b >> 9);
    g->b = g->c + (g->c << 3);
    g->c = ((g->c << 21) | (g->c >> 11)) + o;
    return o;
}

static inline int32_t loops_find(int32_t *up, int32_t x) {
    while (up[x] != x) { up[x] = up[up[x]]; x = up[x]; }
    return x;
}
static inline void loops_join(int32_t *up, int32_t x, int32_t y) {
    x = loops_find(up, x); y = loops_find(up, y);
    /* the smaller number is the root, and edge 0 stands for the boundary */
    if (x < y) up[y] = x; else up[x] = y;
}

/* p <= 1 as a number of 2^32ths, less one, so that r <= level has chance p;
 * -1 if p is 0 */
static int64_t loops_level(double p) {
    return p >= 1.0 ? 0xffffffffll : p <= 0.0 ? -1 : (int64_t)(p * 4294967296.0) - 1;
}

typedef struct { int64_t pa, qb, pc, qc; } loops_law;

/* Returns 0 if the weights are not ones this can do. */
static int loops_weights(loops_law *w, double a, double b, double c) {
    if (!(a > 0) || !(b > 0) || !(c > 0) || a > b + c || b > a + c) return 0;
    const int tied = c > a + b;
    const double p = tied ? a : (a + c - b) / 2, q = tied ? b : (b + c - a) / 2;
    w->pa = loops_level(p / a); w->qb = loops_level(q / b);
    w->pc = loops_level(p / c); w->qc = tied ? loops_level((p + q) / c)
                                             : 0xffffffffll;
    return 1;
}

/* One step on H, of (n + 1)^2 heights. up has room for 1 + 2 n (n + 1). */
static void loops_step(int32_t *H, int n, const loops_law *w, loops_rng *g,
                       int32_t *up, uint8_t *turn) {
    const int m = n + 1;
    /* edge left of vertex (i, j): 1 + i m + j; above it: V + i n + j */
    const int32_t V = 1 + n * m, edges = V + m * n;
    for (int32_t e = 0; e < edges; ++e) up[e] = e;
    for (int i = 0; i < n; ++i) { up[1 + i * m] = 0; up[1 + i * m + n] = 0; }
    for (int j = 0; j < n; ++j) { up[V + j] = 0; up[V + n * n + j] = 0; }
    for (int i = 0; i < n; ++i) {
        const int32_t *t = H + (size_t)i * m, *u = t + m;
        for (int j = 0; j < n; ++j) {
            const int32_t left = 1 + i * m + j, right = left + 1;
            const int32_t top = V + i * n + j, bottom = top + n;
            const int64_t r = loops_draw(g);
            const int fall = t[j] == u[j + 1], rise = t[j + 1] == u[j];
            int how;                                      /* P, Q, S, T */
            if (fall && rise) how = r <= w->pc ? 0 : r <= w->qc ? 1 : 3;
            else if (rise)    how = r <= w->pa ? 0 : 2;
            else              how = r <= w->qb ? 1 : 2;
            if (how == 2) {
                loops_join(up, left, right); loops_join(up, top, bottom);
            } else if (how == 1) {
                loops_join(up, left, bottom); loops_join(up, right, top);
            } else {
                loops_join(up, left, top); loops_join(up, right, bottom);
                if (how == 3) loops_join(up, left, right);
            }
        }
    }
    /* roots come first, so one pass settles every edge */
    turn[0] = 0;
    uint32_t coins = 0, k = 0;
    for (int32_t e = 1; e < edges; ++e) {
        if (up[e] == e) {
            if (!(k++ & 31)) coins = loops_draw(g);
            turn[e] = coins & 1; coins >>= 1;
        } else turn[e] = turn[up[e]];
    }
    /* heights again, along each row from its left end, which is fixed: the
     * step from (i, j) to (i, j + 1) crosses the edge above vertex (i, j) */
    for (int i = 1; i < n; ++i) {
        int32_t *h = H + (size_t)i * m, was = h[0], now = h[0];
        const uint8_t *over = turn + V + (size_t)i * n;
        for (int j = 0; j < n; ++j) {
            const int32_t d = h[j + 1] - was;
            was = h[j + 1];
            now += over[j] ? -d : d;
            h[j + 1] = now;
        }
    }
}

static loops_rng loops_seed(const uint32_t *seed, int seed_words, uint32_t part) {
    uint32_t ent[20], pool[4];
    uint64_t w4[4];
    if (seed_words > 16) seed_words = 16;
    memcpy(ent, seed, (size_t)seed_words * 4);
    ent[seed_words] = part;
    ent[seed_words + 1] = 0x6c6f6f70u;
    ss_mix_entropy(pool, ent, seed_words + 2);
    ss_state4(pool, w4);
    loops_rng g = {(uint32_t)w4[0], (uint32_t)(w4[0] >> 32), (uint32_t)w4[1],
                   (uint32_t)(w4[1] >> 32)};
    for (int k = 0; k < 16; ++k) loops_draw(&g);
    return g;
}

/* The heights on the rim for domain walls. */
static inline int loops_rim(int n, int i, int j) {
    return i == 0 ? j : j == 0 ? i : i == n ? n - j : n - i;
}

#define LOOPS_SMALLEST 64               /* at most, where growing begins */
#define LOOPS_LAST 40                   /* steps at the size asked for */
#define LOOPS_STEPS 30                  /* at half of it 2 * 30, then 4 *, ... */
#define FOR_GROWING 0x67726f77u

typedef struct {
    int n, level, size[20];             /* size[0] = n, and halves of it */
    double aa, bb, cc;
    loops_law law;
    const uint32_t *seed;
    int seed_words;
    int32_t *H, *up;
    uint8_t *turn;
    double *D, *mean, *shape, *extra;   /* D: H for the single flips */
    bits_t *z;
    loops_rng g;
    int step, steps, counted;
} loops_t;

static void loops_close(loops_t *s) {
    if (!s) return;
    bits_close(s->z);
    free(s->H); free(s->up); free(s->turn); free(s->D);
    free(s->mean); free(s->shape); free(s->extra); free(s);
}

/* Heights with the values `v` at least nearly: the greatest of the right
 * parity not above. Where v changes by at most one from site to site, as it
 * does if it is an average of heights or that stretched, so do these. */
static int32_t loops_height(double v, int n, int i, int j) {
    int32_t h = (int32_t)(v + 1.0);
    if ((h ^ (i + j)) & 1) --h;
    const int32_t lo = i > j ? i - j : j - i;
    const int32_t hi = i + j < n ? i + j : 2 * n - i - j;
    return h < lo ? lo : h > hi ? hi : h;
}

/* Begin at size[level]. */
static int loops_begin(loops_t *s) {
    const int n = s->size[s->level], m = n + 1;
    const size_t all = (size_t)m * m;
    if (s->shape) {
        /* The mean doubles with the size. What a sample adds to it does not:
         * it is of the same height at every scale. */
        const int was = s->size[s->level + 1];
        for (int i = 0; i < m; ++i) {
            const double y = (double)i * was / n;
            const int i0 = i == n ? was - 1 : (int)y;
            for (int j = 0; j < m; ++j) {
                const double x = (double)j * was / n;
                const int j0 = j == n ? was - 1 : (int)x;
                const double fy = y - i0, fx = x - j0;
                const double *A = s->shape + (size_t)i0 * (was + 1) + j0;
                const double *B = s->extra + (size_t)i0 * (was + 1) + j0;
                const double at = (1 - fy) * ((1 - fx) * A[0] + fx * A[1])
                                + fy * ((1 - fx) * A[was + 1] + fx * A[was + 2]);
                const double more = (1 - fy) * ((1 - fx) * B[0] + fx * B[1])
                                + fy * ((1 - fx) * B[was + 1] + fx * B[was + 2]);
                s->H[(size_t)i * m + j] = !i || !j || i == n || j == n
                    ? loops_rim(n, i, j)
                    : loops_height(at * n / was + more, n, i, j);
            }
        }
        /* The sum of the two may change by more than one here and there. */
        for (int i = 1; i < n; ++i)
            for (int j = 1; j < n; ++j) {
                int32_t *h = s->H + (size_t)i * m + j;
                const int32_t most = (h[-1] < h[-m] ? h[-1] : h[-m]) + 1;
                if (*h > most) *h = most;
            }
        for (int i = n - 1; i > 0; --i)
            for (int j = n - 1; j > 0; --j) {
                int32_t *h = s->H + (size_t)i * m + j;
                const int32_t most = (h[1] < h[m] ? h[1] : h[m]) + 1;
                if (*h > most) *h = most;
            }
    }
    bits_close(s->z);
    s->z = bits_open(n, s->aa, s->bb, s->cc, NULL);
    if (!s->z) return -2;
    s->z->chains = 1;
    if (!s->shape) {
        /* The smallest size: single flips, from the bottom, until settled. */
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j)
                s->D[(size_t)i * m + j] = i > j ? i - j : j - i;
        bits_split(s->z, s->D, s->z->chain[0]);
        const i64 blocks = 20 * (i64)n * n / BLOCK + 1;
        for (i64 b = 0; b < blocks; ++b) {
            bits_seed(s->z, s->seed, s->seed_words, (i64)(1u << 30) + b, FOR_GROWING);
            bits_sweeps(s->z, 0, BLOCK);
        }
        bits_merge(s->z, s->z->chain[0], s->D);
        for (size_t k = 0; k < all; ++k) s->H[k] = (int32_t)s->D[k];
    }
    s->g = loops_seed(s->seed, s->seed_words, (uint32_t)s->level);
    s->step = s->counted = 0;
    const int times = 1 << (s->level < 4 ? s->level : 4);
    s->steps = s->level ? LOOPS_STEPS * times : LOOPS_LAST;
    if (s->level) memset(s->mean, 0, all * sizeof(double));
    return 0;
}

/* The average and what the last sample adds to it, for the next size. For
 * domain walls the law is the same after exchanging rows and columns and after
 * half a turn, and if a = b also with left and right exchanged and H turned
 * over, so the average may be taken over those too. */
static void loops_settle(loops_t *s) {
    const int n = s->size[s->level], m = n + 1;
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) {
            const double v = s->mean[(size_t)i * m + j]
                           + s->mean[(size_t)j * m + i]
                           + s->mean[(size_t)(n - i) * m + n - j]
                           + s->mean[(size_t)(n - j) * m + n - i];
            s->shape[(size_t)i * m + j] = v / (4.0 * s->counted);
        }
    if (s->aa == s->bb)
        for (int i = 0; i < m; ++i)
            for (int j = 0; 2 * j <= n; ++j) {
                double *p = s->shape + (size_t)i * m + j;
                double *q = s->shape + (size_t)i * m + n - j;
                const double v = (*p + n - *q) / 2;
                *p = v;
                *q = n - v;
            }
    for (size_t k = 0; k < (size_t)m * m; ++k)
        s->extra[k] = s->H[k] - s->shape[k];
}

/* Returns NULL if the weights are not ones it can do, or there is no memory;
 * *why is then 1 or 2. */
static loops_t *loops_open(int n, double aa, double bb, double cc,
                           const uint32_t *seed, int seed_words, int *why) {
    *why = 1;
    loops_law law;
    const double a = __builtin_sqrt(aa), b = __builtin_sqrt(bb), c = __builtin_sqrt(cc);
    if (n < 2 || n > 8192 || !loops_weights(&law, a, b, c)) return NULL;
    /* near Delta = 1 the smallest size does not settle in the time it gets */
    if ((aa + bb - cc) > 0.9 * 2 * a * b) return NULL;
    *why = 2;
    loops_t *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->n = n; s->aa = aa; s->bb = bb; s->cc = cc; s->law = law;
    s->seed = seed; s->seed_words = seed_words;
    s->size[0] = n;
    while (s->size[s->level] > LOOPS_SMALLEST) {
        s->size[s->level + 1] = (s->size[s->level] + 1) / 2;
        ++s->level;
    }
    const size_t all = (size_t)(n + 1) * (n + 1), edges = 2 + 2 * (size_t)n * (n + 1);
    const int h = (n + 1) / 2 + 1;
    const size_t half = (size_t)h * h;
    s->H = malloc(all * 4);
    s->D = malloc(all * 8);
    s->up = malloc(edges * 4);
    s->turn = malloc(edges);
    s->mean = malloc(half * 8);
    if (!s->H || !s->D || !s->up || !s->turn || !s->mean || loops_begin(s)) {
        loops_close(s);
        return NULL;
    }
    s->shape = malloc(half * 8);
    s->extra = malloc(half * 8);
    if (!s->shape || !s->extra) { loops_close(s); return NULL; }
    return s;
}

/* One step at the present size, and on to the next size after its last.
 * Returns 1 when H is done, -2 if out of memory, or 0. */
static int loops_go(loops_t *s) {
    const int n = s->size[s->level];
    const size_t all = (size_t)(n + 1) * (n + 1);
    loops_step(s->H, n, &s->law, &s->g, s->up, s->turn);
    for (size_t k = 0; k < all; ++k) s->D[k] = s->H[k];
    bits_split(s->z, s->D, s->z->chain[0]);
    bits_seed(s->z, s->seed, s->seed_words,
              ((i64)s->level << 16) + s->step, FOR_GROWING);
    bits_sweeps(s->z, 0, BLOCK);
    bits_merge(s->z, s->z->chain[0], s->D);
    for (size_t k = 0; k < all; ++k) s->H[k] = (int32_t)s->D[k];
    ++s->step;
    if (s->level && 2 * s->step > s->steps) {
        for (size_t k = 0; k < all; ++k) s->mean[k] += s->H[k];
        ++s->counted;
    }
    if (s->step < s->steps) return 0;
    if (!s->level) return 1;
    loops_settle(s);
    --s->level;
    return loops_begin(s);
}

/* How much of the work is done, from 0 to 1. */
static double loops_share(const loops_t *s) {
    double all = 0, done = 0;
    for (int k = 0; k < 20 && s->size[k]; ++k) {
        const double one = (double)s->size[k] * s->size[k];
        const int steps = k ? LOOPS_STEPS * (1 << (k < 4 ? k : 4)) : LOOPS_LAST;
        all += one * steps;
        done += one * (k > s->level ? steps : k == s->level ? s->step : 0);
    }
    return done / all;
}

/* One sample: 0, or -1 for weights it cannot do, or -2 if out of memory. */
int sixvertex_grown_sample(int n, double aa, double bb, double cc,
                           const uint32_t *seed, int seed_words, double *out) {
    int why, rc = 0;
    loops_t *s = loops_open(n, aa, bb, cc, seed, seed_words, &why);
    if (!s) return -why;
    while (!rc) rc = loops_go(s);
    if (rc == 1) for (size_t k = 0; k < (size_t)(n + 1) * (n + 1); ++k) out[k] = s->H[k];
    loops_close(s);
    return rc == 1 ? 0 : -2;
}

/* `count` steps alone, on int32 heights, for the tests. */
int sixvertex_loops(int32_t *H, int n, double a, double b, double c,
                    const uint32_t *seed, int seed_words, int count) {
    loops_law law;
    if (!loops_weights(&law, a, b, c)) return -1;
    int32_t *up = malloc((2 + 2 * (size_t)n * (n + 1)) * 4);
    uint8_t *turn = malloc(2 + 2 * (size_t)n * (n + 1));
    if (up && turn) {
        loops_rng g = loops_seed(seed, seed_words, 0xffffffffu);
        for (int k = 0; k < count; ++k) loops_step(H, n, &law, &g, up, turn);
    }
    const int ok = up && turn;
    free(up); free(turn);
    return ok ? 0 : -2;
}
