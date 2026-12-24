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
 * HOW A STEP IS DONE. Heights are kept as one bit each, h / 2 mod 2, a row in
 * 64-bit words with column j at bit j; with the rim they fix the heights. Two
 * heights that are equal or two apart are equal if their bits are, which gives
 * the states. A sweep over the vertices carries a label along each line of
 * edges. S and Q only pass the labels on, straight or exchanged; P joins the two
 * that come in and hands out a new one; T joins them. So labels have to be
 * looked up in pairs for P and T alone, and that is put off to the end of a row
 * to keep the sweep free of branches. Turning an edge moves everything to its
 * right in the row by two, which changes the bits there.
 *
 * After any number of steps the law is only near the right one, and nothing in
 * a sample says how near; tests/test_loops.py compares with exact samples.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "_bits.c"

typedef uint64_t u64;
typedef struct { uint32_t a, b, c, k; } loops_rng;
static inline uint32_t loops_draw(loops_rng *g) {
    const uint32_t o = g->a + g->b + g->k++;
    g->a = g->b ^ (g->b >> 9);
    g->b = g->c + (g->c << 3);
    g->c = ((g->c << 21) | (g->c >> 11)) + o;
    return o;
}

/* 32 of them side by side */
#define LANES 32
typedef struct { uint32_t a[LANES], b[LANES], c[LANES], k; } loops_many;
static inline void loops_draws(loops_many *g, uint32_t *restrict out) {
    const uint32_t k = g->k++;
    for (int l = 0; l < LANES; ++l) {
        const uint32_t b = g->b[l], c = g->c[l], o = g->a[l] + b + k;
        g->a[l] = b ^ (b >> 9);
        g->b[l] = c + (c << 3);
        g->c[l] = ((c << 21) | (c >> 11)) + o;
        out[l] = o;
    }
}

static inline int32_t loops_find(int32_t *up, int32_t x) {
    while (up[x] != x) { up[x] = up[up[x]]; x = up[x]; }
    return x;
}
static inline void loops_join(int32_t *up, int32_t x, int32_t y) {
    x = loops_find(up, x); y = loops_find(up, y);
    /* the smaller number is the root, and 0 stands for the boundary */
    if (x < y) up[y] = x; else up[x] = y;
}

/* A chance p, as 32 bits and the 64 after them: r < lim, or r = lim and 64 more
 * bits < rest; or p = 1. */
typedef struct { uint32_t lim, sure; u64 rest; } loops_level;
static loops_level loops_chance(double p) {
    loops_level v = {0, 0, 0};
    if (p >= 1.0) { v.sure = 0xffffffffu; return v; }
    if (!(p > 0.0)) return v;
    const double x = p * 4294967296.0;
    v.lim = (uint32_t)x;
    v.rest = (u64)((x - v.lim) * 18446744073709551616.0);
    return v;
}

typedef struct { loops_level pa, qb, pc, qc; } loops_law;
/* Returns 0 if the weights are not ones this can do. */
static int loops_weights(loops_law *w, double a, double b, double c) {
    if (!(a > 0) || !(b > 0) || !(c > 0) || a > b + c || b > a + c) return 0;
    const int tied = c > a + b;
    const double p = tied ? a : (a + c - b) / 2, q = tied ? b : (b + c - a) / 2;
    w->pa = loops_chance(p / a); w->qb = loops_chance(q / b);
    w->pc = loops_chance(p / c); w->qc = loops_chance(tied ? (p + q) / c : 1.0);
    return 1;
}

static inline int loops_words(int n) { return n / 64 + 1; }   /* n + 1 bits */

/* Row h of n + 1 heights to bits, and back given h[0]. */
static void loops_pack(const int32_t *h, int n, u64 *x) {
    memset(x, 0, (size_t)loops_words(n) * 8);
    for (int j = 0; j <= n; ++j) x[j >> 6] |= (u64)((h[j] >> 1) & 1) << (j & 63);
}
static void loops_unpack(const u64 *x, int n, int32_t *h) {
    const int W = loops_words(n);
    /* from an even height the bit stays on the way up, from an odd one it
     * changes: up is 1 where the step to the right goes up */
    const u64 odd = h[0] & 1 ? 0x5555555555555555ull : 0xaaaaaaaaaaaaaaaaull;
    int32_t now = h[0];
    for (int w = 0; w < W; ++w) {
        const u64 next = (x[w] >> 1) | (w + 1 < W ? x[w + 1] << 63 : 0);
        const u64 up = ~(x[w] ^ next) ^ odd;
        const int most = n - 64 * w < 64 ? n - 64 * w : 64;
        int32_t *to = h + 64 * w + 1;
        for (int b = 0; b < most; ++b) {
            now += 2 * (int32_t)((up >> b) & 1) - 1;
            to[b] = now;
        }
    }
}

/* What a step needs beside the rows. */
typedef struct { int32_t *up, *over, *pair; uint8_t *turn; } loops_room;
static void loops_room_free(loops_room *r) {
    free(r->up); free(r->over); free(r->pair); free(r->turn);
}
static int loops_room_get(loops_room *r, int n) {
    const size_t all = (size_t)n * n;
    r->up = malloc((all + 1) * 4);          /* a label for each P, and 0 */
    r->over = malloc((all + n) * 4);        /* on the edge above each vertex */
    r->pair = malloc((size_t)n * 8 + 8);
    r->turn = malloc(all + 1);
    return r->up && r->over && r->pair && r->turn;
}

/* Where the 32 bits of r are just those of the chance in question, the next 64
 * say whether it is below; then make it so. Once in 2^32. */
static __attribute__((noinline))
void loops_settled(loops_many *g, const loops_law *w, uint32_t fall,
                   uint32_t rise, uint32_t *r) {
    uint32_t hi[LANES], lo[LANES];
    loops_draws(g, hi);
    loops_draws(g, lo);
    for (int l = 0; l < LANES; ++l) {
        const int f = (fall >> l) & 1, e = (rise >> l) & 1;
        const loops_level *v = !f ? &w->pa : !e ? &w->qb
                             : r[l] == w->pc.lim ? &w->pc : &w->qc;
        /* a chance below 2^-32, which only weights at the very edge of what
         * this can do have, is taken for 0 */
        if (!v->sure && v->lim && r[l] == v->lim &&
            (((u64)hi[l] << 32) | lo[l]) < v->rest) --r[l];
    }
}

/* A STEP, on the rows of bits X, n + 1 of loops_words(n), in two parts that can
 * be done a band of rows at a time (wasm/crew.c).
 *
 * The sweep over the rows of vertices [i0, i1): labels from `labels` on are free,
 * `edge` is that of the boundary, over holds those on the edges above row i0, and
 * out, if not NULL, takes those below the last row. Returns the first label not
 * used. */
static int32_t loops_sweep(const u64 *X, int n, const loops_law *law, loops_many *g,
                           int32_t *up, int32_t *over, int32_t *restrict pair,
                           int i0, int i1, int32_t edge, int32_t labels,
                           int32_t *out) {
    const int W = loops_words(n);
    const loops_law w = *law;
    for (int i = i0; i < i1; ++i) {
        const u64 *t = X + (size_t)i * W, *u = t + W;
        const int32_t *restrict top = over + (size_t)i * n;
        int32_t *restrict down = i + 1 < i1 || !out ? over + (size_t)(i + 1) * n : out;
        int32_t left = edge, pairs = 0;
        for (int j0 = 0; j0 < n; j0 += LANES) {
            const int v = j0 >> 6, b = j0 & 63;
            const u64 t1 = (t[v] >> 1) | (v + 1 < W ? t[v + 1] << 63 : 0);
            const u64 u1 = (u[v] >> 1) | (v + 1 < W ? u[v + 1] << 63 : 0);
            const uint32_t fall = (uint32_t)(~(t[v] ^ u1) >> b);
            const uint32_t rise = (uint32_t)(~(t1 ^ u[v]) >> b);
            uint32_t r[LANES], P[LANES], Q[LANES], J[LANES];
            loops_draws(g, r);
            uint32_t close = 0;
            for (int l = 0; l < LANES; ++l)
                close |= (r[l] == w.pc.lim) | (r[l] == w.qc.lim)
                       | (r[l] == w.pa.lim) | (r[l] == w.qb.lim);
            if (__builtin_expect(close, 0)) loops_settled(g, &w, fall, rise, r);
            for (int l = 0; l < LANES; ++l) {
                const uint32_t f = -((fall >> l) & 1), e = -((rise >> l) & 1);
                const uint32_t pc = -(uint32_t)(r[l] < w.pc.lim) | w.pc.sure;
                const uint32_t qc = -(uint32_t)(r[l] < w.qc.lim) | w.qc.sure;
                const uint32_t pa = -(uint32_t)(r[l] < w.pa.lim) | w.pa.sure;
                const uint32_t qb = -(uint32_t)(r[l] < w.qb.lim) | w.qb.sure;
                P[l] = e & ((f & pc) | (~f & pa));
                Q[l] = f & ((e & qc & ~pc) | (~e & qb));
                J[l] = P[l] | (e & f & ~pc & ~qc);
            }
            const int most = n - j0 < LANES ? n - j0 : LANES;
            for (int l = 0; l < most; ++l) {
                const int32_t above = top[j0 + l], p = (int32_t)P[l];
                const int32_t swap = (left ^ above) & (int32_t)Q[l];
                pair[2 * pairs] = left; pair[2 * pairs + 1] = above;
                pairs += (int32_t)(J[l] & 1);
                up[labels] = labels;
                const int32_t to = left ^ swap, under = above ^ swap;
                down[j0 + l] = under ^ ((under ^ labels) & p);
                left = to ^ ((to ^ labels) & p);
                labels += p & 1;
            }
        }
        for (int k = 0; k < pairs; ++k) loops_join(up, pair[2 * k], pair[2 * k + 1]);
        loops_join(up, left, edge);
    }
    return labels;
}

/* The bits of rows of heights [i0, i1), once every label is turned or not. */
static void loops_turn(u64 *X, int n, const int32_t *over, const uint8_t *turn,
                       int i0, int i1) {
    const int W = loops_words(n);
    /* column j + 1 changes if an odd number of edges up to j are turned */
    for (int i = i0; i < i1; ++i) {
        u64 *x = X + (size_t)i * W, before = 0;
        const int32_t *o = over + (size_t)i * n;
        for (int v = 0; 64 * v < n; ++v) {
            const int most = n - 64 * v < 64 ? n - 64 * v : 64;
            u64 y = 0;
            for (int b = 0; b < most; ++b) y |= (u64)turn[o[64 * v + b]] << b;
            for (int k = 1; k < 64; k *= 2) y ^= y << k;
            y ^= -before;
            x[v] ^= (y << 1) | before;
            before = y >> 63;
        }
        if (!(n & 63)) x[n >> 6] ^= before;
    }
}

static void loops_step(u64 *X, int n, const loops_law *law, loops_many *g,
                       const loops_room *room) {
    int32_t *restrict up = room->up;
    int32_t *over = room->over;
    up[0] = 0;
    memset(over, 0, (size_t)n * 4);
    const int32_t labels = loops_sweep(X, n, law, g, up, over, room->pair, 0, n, 0, 1,
                                       NULL);
    for (int j = 0; j < n; ++j) loops_join(up, over[(size_t)n * n + j], 0);

    /* a root is below what hangs on it, so one pass settles every label */
    uint8_t *restrict turn = room->turn;
    uint32_t coins[LANES];
    for (int32_t e = 0; e < labels; ++e) {
        if (!(e & (32 * LANES - 1))) loops_draws(g, coins);
        const uint8_t coin = (coins[(e >> 5) & (LANES - 1)] >> (e & 31)) & 1;
        const int32_t root = up[e];
        turn[e] = coin;                        /* the root's own, if e is it */
        turn[e] = e ? turn[root] : 0;
    }
    loops_turn(X, n, over, turn, 1, n);
}

static loops_many loops_seed(const uint32_t *seed, int seed_words, uint32_t part) {
    uint32_t ent[20], pool[4], out[LANES];
    uint64_t w4[4];
    if (seed_words > 16) seed_words = 16;
    memcpy(ent, seed, (size_t)seed_words * 4);
    ent[seed_words] = part;
    ent[seed_words + 1] = 0x6c6f6f70u;
    ss_mix_entropy(pool, ent, seed_words + 2);
    ss_state4(pool, w4);
    loops_rng one = {(uint32_t)w4[0], (uint32_t)(w4[0] >> 32), (uint32_t)w4[1],
                     (uint32_t)(w4[1] >> 32)};
    for (int k = 0; k < 16; ++k) loops_draw(&one);
    loops_many g = {.k = 1};
    for (int l = 0; l < LANES; ++l) {
        g.a[l] = loops_draw(&one); g.b[l] = loops_draw(&one); g.c[l] = loops_draw(&one);
    }
    for (int k = 0; k < 16; ++k) loops_draws(&g, out);
    return g;
}

#define FOR_GROWING 0x67726f77u

/* Rows of bits to the bit sampler's, which have even and odd columns apart,
 * and back. */
static inline u64 loops_even(u64 x) {
    x &= 0x5555555555555555ull;
    x = (x | x >> 1) & 0x3333333333333333ull;
    x = (x | x >> 2) & 0x0f0f0f0f0f0f0f0full;
    x = (x | x >> 4) & 0x00ff00ff00ff00ffull;
    x = (x | x >> 8) & 0x0000ffff0000ffffull;
    return (x | x >> 16) & 0xffffffffull;
}
static inline u64 loops_spread(u64 x) {
    x = (x | x << 16) & 0x0000ffff0000ffffull;
    x = (x | x << 8) & 0x00ff00ff00ff00ffull;
    x = (x | x << 4) & 0x0f0f0f0f0f0f0f0full;
    x = (x | x << 2) & 0x3333333333333333ull;
    return (x | x << 1) & 0x5555555555555555ull;
}
static void loops_load(bits_t *z, const u64 *X, int n) {
    const int W = loops_words(n);
    uint32_t *to = z->chain[0];
    for (int i = 0; i <= n; ++i)
        for (int w = 0; w < W; ++w) {
            const u64 x = X[(size_t)i * W + w];
            to[bits_at(z, i & 1, 0, w) + (i >> 1)] = (uint32_t)loops_even(x);
            to[bits_at(z, i & 1, 1, w) + (i >> 1)] = (uint32_t)loops_even(x >> 1);
        }
}
static void loops_unload(const bits_t *z, u64 *X, int n) {
    const int W = loops_words(n);
    const uint32_t *from = z->chain[0];
    for (int i = 1; i < n; ++i)
        for (int w = 0; w < W; ++w)
            X[(size_t)i * W + w] =
                loops_spread(from[bits_at(z, i & 1, 0, w) + (i >> 1)])
                | loops_spread(from[bits_at(z, i & 1, 1, w) + (i >> 1)]) << 1;
}
/* Single flips: `every` sweeps of all, and `edge` blocks of BLOCK sweeps of the
 * tiles marked in `only`, if there are any. */
static void loops_flips(bits_t *z, u64 *X, int n, int every, int edge,
                        const uint8_t *only, const uint32_t *seed,
                        int seed_words, i64 block, uint32_t purpose) {
    loops_load(z, X, n);
    bits_seed(z, seed, seed_words, block, purpose);
    bits_sweeps(z, 0, every);
    z->only = only;
    for (int k = 0; k < edge; ++k) {
        bits_seed(z, seed, seed_words, block + 1 + k, purpose);
        bits_sweeps(z, 0, BLOCK);
    }
    z->only = NULL;
    loops_unload(z, X, n);
}

/* The heights on the rim for domain walls. */
static inline int loops_rim(int n, int i, int j) {
    return i == 0 ? j : j == 0 ? i : i == n ? n - j : n - i;
}

#define LOOPS_SMALLEST 64               /* at most, where growing begins */
#define LOOPS_ZONED 200                 /* sizes from which the edge is apart */
#define LOOPS_INSIDE 16                 /* sweeps in a step away from it */
#ifndef LOOPS_EDGE
#define LOOPS_EDGE 1.0                  /* blocks of sweeps for it at n = 256, and 1 */
#endif
#ifndef LOOPS_FIRST
#define LOOPS_FIRST 20                  /* n^2 times this is spent at the first */
#endif
#define LOOPS_LAST 16                   /* steps at the size asked for */
#ifndef LOOPS_BETWEEN
#define LOOPS_BETWEEN 8                 /* at half the size 2 * this, then 4 *, ... */
#endif
#ifndef LOOPS_FINAL
#define LOOPS_FINAL 10                  /* the same from program 6 on */
#endif
#define LOOPS_STEPS 18                  /* at half of it 2 * 30, then 4 *, ... */

/* THE SMALLEST SIZE, from program 3 on. The mean is over CHAINS chains
 * that have nothing to do with one another, so that several threads can share
 * them. Each begins at an exact sample, by coupling from the past, and so every
 * step counts from the first. That takes c >= a and c >= b. For other weights,
 * which have Delta > 0, one state is made for all by 20 n^2 sweeps of single
 * flips from the lowest, enough there, and each chain first goes LEAD steps from
 * it that do not count, to be apart from the rest.
 *
 * Program 2 had one chain, which began with such sweeps for all weights and left
 * out half its steps. Below Delta = -4 that was not enough: the heights came out
 * too low, in the mean by a quarter of a unit at -5 and by four at -17. Nothing local
 * is enough there, and coupling from the past takes too long, so both now refuse
 * such weights. */
#define CHAINS 8
#define WAVES 8
#define LEAD 32
typedef struct {
    int32_t *H, *sum;
    u64 *X;
    loops_room room;
    bits_t *z;
} loops_chain;

typedef struct {
    int n, level, size[20];             /* size[0] = n, and halves of it */
    double aa, bb, cc;
    loops_law law;
    const uint32_t *seed;
    int seed_words;
    int32_t *H, *sum;                   /* sum: of H over the steps counted */
    u64 *X;                             /* the bits of H, which the steps move */
    double *shape, *extra;
    loops_room room;
    bits_t *z;
    loops_many g;
    int step, steps, counted, levels;   /* levels: the first one's number */
    double swell, sure;                 /* and the variance of what is known */
    uint8_t *only;                      /* the tiles at the frozen edge */
    int edge;                           /* blocks of sweeps they get in a step */
    int program;                        /* 6, or 2 to 5 for samples named before it */
    double *sine;                       /* from program 5 on: see THE WAVES */
    double wave[WAVES][WAVES], off[WAVES][WAVES];
    double *low, *high;                 /* at the smallest size, not in 2 */
    loops_chain chain[CHAINS];
} loops_t;

static void loops_close(loops_t *s) {
    if (!s) return;
    bits_close(s->z);
    loops_room_free(&s->room);
    free(s->H); free(s->X); free(s->sum); free(s->shape); free(s->extra);
    free(s->only); free(s->low); free(s->high); free(s->sine);
    for (int k = 0; k < CHAINS; ++k) {
        loops_chain *c = &s->chain[k];
        bits_close(c->z);
        loops_room_free(&c->room);
        free(c->H); free(c->sum); free(c->X);
    }
    free(s);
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

/* THE FROZEN EDGE does not double as the rest does. Let k be the mean number of
 * paths that lie between a point and the frozen corner; there the height is 2 k
 * from its extreme. Within n^(1/3) of the edge, k is F(s), the mean number of
 * points above s in the Airy process, with s the distance in units of n^(1/3)
 * and s < 0 inside. The same place at twice the size has s 2^(2/3) times as
 * large, so k becomes G(k) = F(2^(2/3) F^-1(k)), which is 2 k only further in;
 * and a shift of the edge by one unit, which is as likely at both sizes, moves
 * k by F'(2^(2/3) s) in place of F'(s). The tables have (2 k - G(k)) / k, and
 * the ratio of the two F' where it is below 1, at k = 2^-14, 2^-13, ..., 2.
 * This only makes a better beginning; the steps after it are what they are. */
static const double loops_edge[2][16] = {
    {1.9921, 1.9856, 1.9740, 1.9534, 1.9178, 1.8569, 1.7558, 1.5932,
     1.3440, 0.9882, 0.5366, 0.0803, -0.1640, -0.0316, 0.0, 0.0},
    {0.0093, 0.0169, 0.0303, 0.0537, 0.0938, 0.1610, 0.2700, 0.4395,
     0.6864, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0}};
static double loops_table(const double *t, double k) {
    if (k <= 1.0 / 16384) return t[0];
    if (k >= 2.0) return t[15];
    int e = 0;
    for (k *= 16384; k >= 2.0; k /= 2) ++e;
    return t[e] + (k - 1.0) * (t[e + 1] - t[e]);
}

/* Bits of the heights at the present size. */
static void loops_rows(loops_t *s) {
    const int n = s->size[s->level];
    for (int i = 0; i <= n; ++i)
        loops_pack(s->H + (size_t)i * (n + 1), n, s->X + (size_t)i * loops_words(n));
}

/* The number of steps at a size. */
static int loops_steps(const loops_t *s, int level) {
    if (!level) return s->program > 5 ? LOOPS_FINAL : LOOPS_LAST;
    /* fewer from program 5 on, which does not leave the slow waves to them */
    const int most = (level == s->levels || s->program < 5 ? LOOPS_STEPS
                      : s->program < 6 ? 12 : LOOPS_BETWEEN)
                   * (1 << (level < 4 ? level : 4));
    if (level < s->levels) return most;
    const double x = (double)s->n / s->size[level];
    const int first = (int)(LOOPS_FIRST * x * x);
    return first > most ? first : most;
}

/* Program 3: the steps each chain takes at the smallest size. As many count, all
 * together, as did in program 2. */
static int loops_each(const loops_t *s) {
    return (loops_steps(s, s->levels) / 2 + CHAINS - 1) / CHAINS;
}
/* A state of the smallest size to begin at, in the rows X. `part` tells apart
 * the random numbers. */
static void loops_first(const loops_t *s, bits_t *z, u64 *X, int part) {
    const int n = s->size[s->levels];
    const i64 at = (i64)(16 + part) << 25;
    if (z->ordered) {
        for (i64 from = 2 * (i64)n * n / BLOCK + 2; from < (1 << 22); from *= 2) {
            bits_start(z, s->low, s->high);
            for (i64 b = from; b > 0; --b) {
                bits_seed(z, s->seed, s->seed_words, at + b, FOR_GROWING);
                bits_block(z);
            }
            if (z->chains == 1) break;
        }
    } else {
        bits_split(z, s->low, z->chain[0]);
        z->chains = 1;
        for (i64 b = 20 * (i64)n * n / BLOCK + 1; b > 0; --b) {
            bits_seed(z, s->seed, s->seed_words, at + b, FOR_GROWING);
            bits_sweeps(z, 0, BLOCK);
        }
    }
    z->chains = 1;
    for (int i = 0; i <= n; ++i) {              /* for the rim */
        int32_t row[LOOPS_SMALLEST + 1];
        for (int j = 0; j <= n; ++j) row[j] = (int32_t)s->low[i * (n + 1) + j];
        loops_pack(row, n, X + (size_t)i * loops_words(n));
    }
    loops_unload(z, X, n);
}
/* All of chain k. Touches nothing the others do. */
static void loops_chain_go(const loops_t *s, int k) {
    const loops_chain *c = &s->chain[k];
    const int n = s->size[s->levels], m = n + 1, W = loops_words(n);
    const int lead = c->z->ordered ? 0 : LEAD, steps = lead + loops_each(s);
    loops_many g = loops_seed(s->seed, s->seed_words, 64 + k);
    if (!lead) loops_first(s, c->z, c->X, k);
    memset(c->sum, 0, (size_t)m * m * 4);
    for (int t = 0; t < steps; ++t) {
        loops_step(c->X, n, &s->law, &g, &c->room);
        /* three blocks from program 5 on: the flips settle the slow waves */
        loops_flips(c->z, c->X, n, BLOCK, s->program > 4 ? 2 : 0, NULL, s->seed,
                    s->seed_words, ((i64)(16 + CHAINS + k) << 25) + ((i64)t << 10), FOR_GROWING);
        if (t < lead) continue;
        for (int i = 0; i < m; ++i) {
            int32_t *h = c->H + (size_t)i * m, *sum = c->sum + (size_t)i * m;
            h[0] = i;
            loops_unpack(c->X + (size_t)i * W, n, h);
            for (int j = 0; j < m; ++j) sum[j] += h[j];
        }
    }
}
/* What program 3 needs at the smallest size; 0 if out of memory. */
static int loops_chains(loops_t *s) {
    const int n = s->size[s->levels], m = n + 1;
    const size_t all = (size_t)m * m;
    s->low = malloc(all * 8);
    s->high = malloc(all * 8);
    if (!s->low || !s->high) return 0;
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) {
            s->low[i * m + j] = i > j ? i - j : j - i;
            s->high[i * m + j] = i + j < n ? i + j : 2 * n - i - j;
        }
    for (int k = 0; s->levels && k < CHAINS; ++k) {
        loops_chain *c = &s->chain[k];
        c->H = malloc(all * 4);
        c->sum = malloc(all * 4);
        c->X = malloc((size_t)m * loops_words(n) * 8);
        c->z = bits_open(n, s->aa, s->bb, s->cc, NULL);
        if (!loops_room_get(&c->room, n) || !c->H || !c->sum || !c->X || !c->z) return 0;
        if (c->z->ordered) continue;
        if (!k) loops_first(s, c->z, c->X, 0);
        else memcpy(c->X, s->chain[0].X, (size_t)m * loops_words(n) * 8);
    }
    return 1;
}
/* Is it at the smallest of several sizes, and its steps are whole chains? */
static int loops_apart(const loops_t *s) {
    return s->program > 2 && s->levels && s->level == s->levels;
}

/* Begin at size[level]. */
static int loops_begin(loops_t *s) {
    const int n = s->size[s->level], m = n + 1;
    const size_t all = (size_t)m * m;
    if (s->shape) {
        /* The mean doubles with the size. What a sample adds to it does not:
         * it is of the same height at every scale. */
        const int was = s->size[s->level + 1];
        memset(s->only, 0, (size_t)(n / (2 * TILE) + 2) * (n / 64 + 1));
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
                if (!i || !j || i == n || j == n) {
                    s->H[(size_t)i * m + j] = loops_rim(n, i, j);
                    continue;
                }
                /* paths from the corners where H is greatest, and least */
                const double least = y > x ? y - x : x - y;
                const double most = x + y < was ? x + y : 2 * was - x - y;
                const double p = (most - at) / 2, q = (at - least) / 2;
                const double k = p < q ? p : q;
                if (k > 2e-4 && k < 3.0)
                    s->only[(size_t)(i / (2 * TILE)) * (size_t)(n / 64 + 1) + j / 64] = 1;
                double v = 2 * k * loops_table(loops_edge[0], k);
                if (k <= 0) v = 0;
                s->H[(size_t)i * m + j] = loops_height(
                    at * n / was + (p < q ? v : -v)
                    + more * loops_table(loops_edge[1], k), n, i, j);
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
    /* The edge moves as far as it does by itself, n^(1/3), and in step over
     * n^(2/3) along it, in about n^(4/3) sweeps. */
    s->edge = 0;
    if (s->shape && n >= LOOPS_ZONED) {
        const double x = n / 256.0, root = __builtin_sqrt(__builtin_sqrt(x));
        s->edge = (int)(LOOPS_EDGE * x * root * (1 + root) / 2 + 1.5);
        if (s->program > 5 && !s->level)        /* as many sweeps in fewer steps */
            s->edge = (s->edge * LOOPS_LAST + LOOPS_FINAL - 1) / LOOPS_FINAL;
    }
    s->z->parity = 0;                   /* of the height at the corner, 0 */
    if (!s->shape && s->program > 2) {
        if (!loops_chains(s)) return -2;
        if (!s->levels) loops_first(s, s->z, s->X, 0);
    } else if (!s->shape) {
        /* The smallest size: single flips, from the bottom, until settled. */
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j)
                s->H[(size_t)i * m + j] = i > j ? i - j : j - i;
        loops_rows(s);
        const i64 blocks = 20 * (i64)n * n / BLOCK + 1;
        for (i64 b = 0; b < blocks; ++b) {
            loops_flips(s->z, s->X, n, BLOCK, 0, NULL, s->seed, s->seed_words,
                        (i64)(1u << 30) + b, FOR_GROWING);
        }
    } else loops_rows(s);
    s->g = loops_seed(s->seed, s->seed_words, (uint32_t)s->level);
    s->step = s->counted = 0;
    s->steps = loops_apart(s) ? CHAINS : loops_steps(s, s->level);
    if (s->level) memset(s->sum, 0, all * 4);
    return 0;
}

/* THE SWELL. The slowest thing in a sample is how far the whole shape swells
 * toward its corners: it settles in some N / 16 steps at size N, more than are
 * spent, so that an average over them keeps most of the swell of its own sample,
 * and growing would add that once more at every size. But its mean is in
 * proportion to N very closely (at Delta = 0 the height at the quarter points is
 * 44.906 from the centre's for n = 256 and 179.707 for 1024). So it is measured
 * well at the smallest size, where steps cost next to nothing, carried up, and
 * weighed at every size against what is seen there, by their variances. */
static inline double loops_wave(double x) {     /* like sin(2 pi x) */
    return x < 0.5 ? 8 * x * (1 - 2 * x) : -8 * (1 - x) * (2 * x - 1);
}
static void loops_swell(loops_t *s) {
    const int n = s->size[s->level], m = n + 1;
    double seen = 0, gain = 0;
    for (int pass = 0; pass < 2; ++pass) {
        const double by = pass ? (s->swell - seen) / gain : 0;
        for (int i = 1; i < n; ++i) {
            const double y = loops_wave((double)i / n);
            for (int j = 1; j < n; ++j) {
                const double f = y * loops_wave((double)j / n);
                double *h = s->shape + (size_t)i * m + j;
                const double least = i > j ? i - j : j - i;
                const double most = i + j < n ? i + j : 2 * n - i - j;
                double k = *h - least < most - *h ? *h - least : most - *h;
                k = k > 2 ? 1 : k > 0 ? k / 2 : 0;          /* not outside */
                if (pass) *h += by * k * f;
                else { seen += f * *h; gain += k * f * f; }
            }
        }
        if (!pass) {
            seen /= (double)n * n; gain /= (double)n * n;
            /* it has a spread of 0.064 at every n, and some n / 8 steps count
             * as one independent sample */
            const double own = 0.0041 * n / 8 / s->counted;
            if (s->level == s->levels) { s->swell = seen; s->sure = own; }
            else {
                /* The mean is n times a constant plus 0.46 / n, 0.1 more or
                 * less: from exact samples at n = 33 to 256, at five Delta
                 * from -1.9 to 1/2 with a = b, and at two with b = 1.5 a. */
                const double N = s->size[s->level + 1], r = n / N;
                const double was = r * r * s->sure + 0.01 * (r / N) * (r / N);
                const double from = r * s->swell - 0.46 * (r / N - 1.0 / n);
                s->swell = (from * own + seen * was) / (own + was);
                s->sure = own * was / (own + was);
            }
            if (!(gain > 0)) return;
        }
    }
}

/* THE MEAN HEIGHT. If a = b it is n / 2 by symmetry, and the average is made so.
 * If not, it is slower still than the swell: single flips move it, in some n^2
 * sweeps, so that it too would be doubled with its error at every size. At
 * n = 1024 heights as a whole then spread six times as much from sample to sample
 * as they should, in programs 2 and 3. But it depends on the weights alone. With
 * f(x) = 4 x (1 - x), the mean M of the sum of f(i / n) f(j / n) H(i, j) / n^2 is
 * n mu - 0.45 / n, where mu has been measured, by 10^5 steps and more at n = 64
 * for each of 98 pairs of weights, and fitted. The fit is within 0.02 of M from
 * exact samples at n = 512, 1024 and 2048 at Delta = 0, and at n = 256 at -2.
 * In the measurements it is off by 4e-5 on the whole, and 2e-4 at Delta = -4.
 *
 * The weights enter as angles: a, b and c are the sides of a triangle in which
 * a b makes the angle arccos(Delta); let A and B be the other two. Then mu is a
 * smooth function of A / (A + B) and (A + B)^2, also through Delta = -1, where the
 * triangle is flat, and beyond, where sinh takes the place of sin. As the least
 * weight goes to 0 mu goes to 4 / 35, that of |x - y|. */
static double loops_angle(double z, int way) {  /* arctan, or artanh if way < 0 */
    double k = 1;
    for (int t = 0; t < 6; ++t, k *= 2) z /= 1 + __builtin_sqrt(1 + way * z * z);
    double sum = 0;
    for (int q = 13; q > 0; q -= 2) sum = 1.0 / q - way * z * z * sum;
    return k * z * sum;
}
static double loops_mu(double a, double b, double c) {
    static const double fit[3][5] = {
    {-0.0557145, 0.0015096, 0.0002744, 0.0000608, 0.0000731},
    {0.0017566, -0.0013765, 0.0000841, 0.0001107, 0.0000094},
    {0.0005111, 0.0004216, 0.0002395, 0.0000502, 0.0001068}};
    if (a > b) return 4.0 / 9 - loops_mu(b, a, c);
    const double D = (a * a + b * b - c * c) / (2 * a * b), w = (1 + D) / (1 - D);
    double x = a / (a + b), g = 0;
    if (w > 1e-9 || w < -1e-9) {
        const int way = w > 0 ? 1 : -1;
        const double s = (a + b + c) / 2;
        const double u = (s - b) * (s - c) / (s * (s - a));
        g = loops_angle(__builtin_sqrt(way * w), way);
        x = loops_angle(__builtin_sqrt(way * u), way) / g;
        g = way * 4 * g * g;
    }
    const double o = 1 - 2 * x, y = 2 * (g + 4.26) / 11.5 - 1, v = 2 * o * o - 1;
    const double tx[3] = {1, v, 2 * v * v - 1};
    double ty[5] = {1, y}, sum = 0;
    for (int k = 2; k < 5; ++k) ty[k] = 2 * y * ty[k - 1] - ty[k - 2];
    for (int p = 0; p < 3; ++p)
        for (int q = 0; q < 5; ++q) sum += fit[p][q] * tx[p] * ty[q];
    return 2.0 / 9 + o * (4.0 / 35 - 2.0 / 9 + (1 - o * o) * sum);
}
/* How much of a change at height h its place allows: none outside the curve. */
static inline double loops_give(double h, int n, int i, int j) {
    const double least = i > j ? i - j : j - i;
    const double most = i + j < n ? i + j : 2 * n - i - j;
    const double k = h - least < most - h ? h - least : most - h;
    return k > 2 ? 1 : k > 0 ? k / 2 : 0;
}
static void loops_mean(loops_t *s) {
    const int n = s->size[s->level], m = n + 1;
    const double want = n * loops_mu(__builtin_sqrt(s->aa), __builtin_sqrt(s->bb),
                                     __builtin_sqrt(s->cc)) - 0.45 / n;
    /* twice, since what a place allows changes with the height */
    for (int go = 0; go < 2; ++go) {
        double seen = 0, gain = 0, by = 0;
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = 1; i < n; ++i) {
                const double y = 4.0 * i * (n - i) / ((double)n * n);
                for (int j = 1; j < n; ++j) {
                    const double f = y * (4.0 * j * (n - j) / ((double)n * n));
                    double *h = s->shape + (size_t)i * m + j;
                    const double k = loops_give(*h, n, i, j);
                    if (pass) *h += by * k * f;
                    else { seen += f * *h; gain += k * f * f; }
                }
            }
            if (!(gain > 0)) return;
            by = (want * n * n - seen) / gain;
        }
    }
}

/* THE WAVES, in place of the swell from program 5 on. The mean and the swell are
 * only the first of what settles slowly. At n = 1024 all the waves
 * sin(pi p i / n) sin(pi q j / n) that the symmetry allows, up to p, q = 5 at
 * least, spread two or three times too much without this, though at 256 none did.
 * So each, up to p, q = WAVES, is carried up from the smallest size and weighed
 * at every size against what is seen there. Its amplitude c has a spread of about
 * sqrt(.4 / (p^2 + q^2)) at every n, its mean is in proportion to n but for -k / n,
 * with the k below, from thousands of exact samples each at n = 64 and 256 or 128,
 * for five pairs of weights from Delta = -2.5 to 1/2. They hardly depend on the
 * weights, coming as they do from the corners of the boundary. */
static const double loops_shift[2][WAVES][WAVES] = {{
    {1.6, 0, 2.2, 0, 3.5, 0, 4.75, 0}, {0, -1.4, 0, -1.75, 0, -2.25, 0, -2.85},
    {2.2, 0, 1.1, 0, 1.45, 0, 1.8, 0}, {0, -1.75, 0, -1.15, 0, -1.4, 0, -1.6},
    {3.5, 0, 1.45, 0, 1.45, 0, 1.4, 0}, {0, -2.25, 0, -1.4, 0, -1.35, 0, -1.45},
    {4.75, 0, 1.8, 0, 1.4, 0, 1.4, 0}, {0, -2.85, 0, -1.6, 0, -1.45, 0, -1.4}}, {     /* from program 6 on, better known */
    {1.55, 0, 2.25, 0, 3.47, 0, 4.81, 0},
    {0, -1.7, 0, -1.69, 0, -2.22, 0, -2.86},
    {2.25, 0, 1.2, 0, 1.47, 0, 1.83, 0},
    {0, -1.69, 0, -1.2, 0, -1.44, 0, -1.65},
    {3.47, 0, 1.47, 0, 1.4, 0, 1.45, 0},
    {0, -2.22, 0, -1.44, 0, -1.29, 0, -1.37},
    {4.81, 0, 1.83, 0, 1.45, 0, 1.33, 0},
    {0, -2.86, 0, -1.65, 0, -1.37, 0, -1.29}}};

static double loops_sine(double x) {            /* of pi x, 0 <= x <= 1 */
    if (x > 0.5) x = 1 - x;
    const double y = 3.14159265358979323846 * x, z = y * y;
    double sum = 1;
    for (int k = 20; k > 1; k -= 2) sum = 1 - z / (k * (k + 1)) * sum;
    return y * sum;
}
static void loops_sines(loops_t *s, int n) {
    double *one = s->sine;
    for (int j = 0; j <= n; ++j) one[j] = loops_sine((double)j / n);
    for (int p = 1; p < WAVES; ++p) {
        double *to = one + (size_t)p * (n + 1), *by = to - (n + 1);
        for (int j = 0; j <= n; ++j) {
            const double half = loops_sine(2 * j < n ? 0.5 - (double)j / n
                                                     : (double)j / n - 0.5);
            const double cosine = 2 * j < n ? half : -half;
            to[j] = 2 * cosine * by[j] - (p > 1 ? by[j - (n + 1)] : 0);
        }
    }
}
/* The amplitudes in the shape. */
static void loops_project(const loops_t *s, double c[WAVES][WAVES]) {
    const int n = s->size[s->level], m = n + 1;
    for (int p = 0; p < WAVES; ++p) for (int q = 0; q < WAVES; ++q) c[p][q] = 0;
    for (int i = 1; i < n; ++i) {
        const double *h = s->shape + (size_t)i * m;
        for (int q = 0; q < WAVES; ++q) {
            const double *w = s->sine + (size_t)q * m;
            double part[4] = {0, 0, 0, 0};
            int j = 1;
            for (; j + 4 <= n; j += 4)
                for (int l = 0; l < 4; ++l) part[l] += w[j + l] * h[j + l];
            double sum = (part[0] + part[1]) + (part[2] + part[3]);
            for (; j < n; ++j) sum += w[j] * h[j];
            for (int p = q & 1; p < WAVES; p += 2) c[p][q] += sum * s->sine[(size_t)p * m + i];
        }
    }
    for (int p = 0; p < WAVES; ++p)
        for (int q = 0; q < WAVES; ++q) c[p][q] *= 4 / ((double)n * n);
}
static void loops_waves(loops_t *s) {
    const int n = s->size[s->level], m = n + 1;
    const int even = s->aa == s->bb;            /* the rest is 0 by symmetry */
    double c[WAVES][WAVES], add[WAVES][WAVES];
    loops_sines(s, n);
    loops_project(s, c);
    for (int p = 0; p < WAVES; ++p)
        for (int q = p & 1; q < WAVES; q += 2) {
            const double k = (p + 1) * (p + 1) + (q + 1) * (q + 1);
            /* 36 / k steps count as one independent sample at n = 64; the flips
             * see to it, so it goes like n^2 over the sweeps */
            double steps = 36 / k * (n / 64.0) * (n / 64.0)
                         * (s->edge ? 4 : s->level == s->levels ? 1 / 3.0 : 1);
            steps = steps < 1 ? 1 : steps;
            const double own = 0.4 / k * (steps < s->counted ? steps / s->counted : 1);
            if (s->level == s->levels) {
                s->wave[p][q] = c[p][q]; s->off[p][q] = own;
                continue;
            }
            const double N = s->size[s->level + 1], r = n / N;
            const double doubt = (s->program < 6 ? 0.3 : p == q ? 0.2 : 0.1) * r / N;
            const double was = r * r * s->off[p][q] + doubt * doubt;
            const double from = r * s->wave[p][q]
                              + loops_shift[s->program > 5][p][q] * (r / N - 1.0 / n);
            s->wave[p][q] = (from * own + c[p][q] * was) / (own + was);
            s->off[p][q] = own * was / (own + was);
        }
    if (s->level == s->levels) return;
    /* Nothing is added outside the curve, so it takes a few rounds. */
    for (int go = 0; go < 6; ++go) {
        if (go) loops_project(s, c);
        for (int p = 0; p < WAVES; ++p)
            for (int q = 0; q < WAVES; ++q)
                add[p][q] = (p + q) & 1 || (even && !(p & 1)) ? 0 : s->wave[p][q] - c[p][q];
        for (int i = 1; i < n; ++i) {
            double row[WAVES], *h = s->shape + (size_t)i * m;
            for (int q = 0; q < WAVES; ++q) {
                row[q] = 0;
                for (int p = 0; p < WAVES; ++p) row[q] += add[p][q] * s->sine[(size_t)p * m + i];
            }
            for (int j = 1; j < n; ++j) {
                double sum = 0;
                for (int q = 0; q < WAVES; ++q) sum += row[q] * s->sine[(size_t)q * m + j];
                h[j] += loops_give(h[j], n, i, j) * sum;
            }
        }
    }
}

/* The average and what the last sample adds to it, for the next size. For
 * domain walls the law is the same after exchanging rows and columns and after
 * half a turn, and if a = b also with left and right exchanged and H turned
 * over, so the average may be taken over those too. */
static void loops_settle(loops_t *s) {
    const int n = s->size[s->level], m = n + 1;
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) {
            const double v = (double)s->sum[(size_t)i * m + j]
                           + (double)s->sum[(size_t)j * m + i]
                           + (double)s->sum[(size_t)(n - i) * m + n - j]
                           + (double)s->sum[(size_t)(n - j) * m + n - i];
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
    if (s->program > 4) loops_waves(s);
    if (s->program > 3 && s->aa != s->bb) {
        loops_mean(s);
        if (s->program > 4) {                   /* the first wave is known now */
            double c[WAVES][WAVES];
            loops_project(s, c);
            s->wave[0][0] = c[0][0]; s->off[0][0] = 0;
        }
    }
    if (s->program < 5) loops_swell(s);
    for (size_t k = 0; k < (size_t)m * m; ++k)
        s->extra[k] = s->H[k] - s->shape[k];
}

/* Returns NULL if the weights are not ones it can do, or there is no memory;
 * *why is then 1 or 2. */
static loops_t *loops_open(int n, double aa, double bb, double cc,
                           const uint32_t *seed, int seed_words, int program,
                           int *why) {
    *why = 1;
    loops_law law;
    const double a = __builtin_sqrt(aa), b = __builtin_sqrt(bb), c = __builtin_sqrt(cc);
    if (n < 2 || n > 8192 || !loops_weights(&law, a, b, c)) return NULL;
    /* near Delta = 1 the smallest size does not settle in the time it gets */
    if ((aa + bb - cc) > 0.9 * 2 * a * b) return NULL;
    /* nor below this, see THE SMALLEST SIZE; a hair for rounding */
    if ((aa + bb - cc) < -4 * 2 * a * b * (1 + 1e-9)) return NULL;
    *why = 2;
    loops_t *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->program = program;
    s->n = n; s->aa = aa; s->bb = bb; s->cc = cc; s->law = law;
    s->seed = seed; s->seed_words = seed_words;
    s->size[0] = n;
    while (s->size[s->level] > LOOPS_SMALLEST) {
        s->size[s->level + 1] = (s->size[s->level] + 1) / 2;
        ++s->level;
    }
    s->levels = s->level;
    const size_t all = (size_t)(n + 1) * (n + 1);
    const int h = (n + 1) / 2 + 1;
    const size_t half = (size_t)h * h;
    s->H = malloc(all * 4);
    s->X = malloc((size_t)(n + 1) * loops_words(n) * 8);
    s->sum = malloc(half * 4);
    s->only = malloc((size_t)(n / (2 * TILE) + 2) * (n / 64 + 1));
    if (!s->only || !s->H || !s->X || !s->sum || !loops_room_get(&s->room, n) || loops_begin(s)) {
        loops_close(s);
        return NULL;
    }
    s->shape = malloc(half * 8);
    s->extra = malloc(half * 8);
    if (program > 4) s->sine = malloc((size_t)WAVES * h * 8);
    if (!s->shape || !s->extra || (program > 4 && !s->sine)) {
        loops_close(s);
        return NULL;
    }
    return s;
}

/* Are the heights after this step wanted, for the average or as the sample? */
static int loops_wanted(const loops_t *s) {
    return s->level ? 2 * (s->step + 1) > s->steps : s->step + 1 == s->steps;
}
/* Then: the heights of rows [i0, i1), and into the sums. */
static void loops_tally(loops_t *s, int i0, int i1) {
    const int n = s->size[s->level], m = n + 1, W = loops_words(n);
    for (int i = i0; i < i1; ++i) {
        int32_t *h = s->H + (size_t)i * m, *sum = s->sum + (size_t)i * m;
        h[0] = i;
        loops_unpack(s->X + (size_t)i * W, n, h);
        if (s->level) for (int j = 0; j < m; ++j) sum[j] += h[j];
    }
}
static int loops_next(loops_t *s);

/* One step at the present size, and on to the next size after its last.
 * Returns 1 when H is done, -2 if out of memory, or 0. */
static int loops_go(loops_t *s) {
    const int n = s->size[s->level];
    if (loops_apart(s)) {
        loops_chain_go(s, s->step);
        return loops_next(s);
    }
    loops_step(s->X, n, &s->law, &s->g, &s->room);
    loops_flips(s->z, s->X, n, s->edge ? LOOPS_INSIDE : BLOCK, s->edge, s->only,
                s->seed, s->seed_words, ((i64)s->level << 25) + ((i64)s->step << 10),
                FOR_GROWING);
    if (loops_wanted(s)) loops_tally(s, 0, n + 1);
    return loops_next(s);
}

/* On to the next step or size. */
static int loops_next(loops_t *s) {
    if (s->level && loops_wanted(s)) ++s->counted;
    if (++s->step < s->steps) return 0;
    if (!s->level) return 1;
    if (loops_apart(s)) {
        const int n = s->size[s->level];
        const size_t all = (size_t)(n + 1) * (n + 1);
        memset(s->sum, 0, all * 4);
        for (int k = 0; k < CHAINS; ++k)
            for (size_t q = 0; q < all; ++q) s->sum[q] += s->chain[k].sum[q];
        memcpy(s->H, s->chain[0].H, all * 4);
        s->counted = CHAINS * loops_each(s);
    }
    loops_settle(s);
    --s->level;
    return loops_begin(s);
}

/* How much of the work is done, from 0 to 1. */
static double loops_share(const loops_t *s) {
    double all = 0, done = 0;
    for (int k = 0; k < 20 && s->size[k]; ++k) {
        const double one = (double)s->size[k] * s->size[k];
        const int apart = s->program > 2 && k && k == s->levels;
        const int steps = apart ? CHAINS * loops_each(s) : loops_steps(s, k);
        all += one * steps;
        done += one * (k > s->level ? steps : k == s->level
                       ? (double)steps * s->step / s->steps : 0);
    }
    return done / all;
}

/* One sample: 0, or -1 for weights it cannot do, or -2 if out of memory. */
int sixvertex_grown_sample(int n, double aa, double bb, double cc,
                           const uint32_t *seed, int seed_words, int program,
                           double *out) {
    int why, rc = 0;
    loops_t *s = loops_open(n, aa, bb, cc, seed, seed_words, program, &why);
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
    const int W = loops_words(n);
    loops_room room;
    u64 *X = malloc((size_t)(n + 1) * W * 8);
    const int ok = loops_room_get(&room, n) && X;
    if (ok) {
        loops_many g = loops_seed(seed, seed_words, 0xffffffffu);
        for (int i = 0; i <= n; ++i) loops_pack(H + (size_t)i * (n + 1), n, X + (size_t)i * W);
        for (int k = 0; k < count; ++k) loops_step(X, n, &law, &g, &room);
        for (int i = 0; i <= n; ++i) loops_unpack(X + (size_t)i * W, n, H + (size_t)i * (n + 1));
    }
    loops_room_free(&room); free(X);
    return ok ? 0 : -2;
}

/* MORE SAMPLES FROM AN EXACT ONE. Both moves, loops and single flips, keep the
 * law. So from an exact sample they lead to others with exactly the same law,
 * each of which costs a few steps and not a coupling from the past. They are
 * not independent of one another. A step here is one of loops and
 * 3 BLOCK sweeps of flips. */
#define FOR_RUNNING 0x72756e6eu
typedef struct {
    int n, seed_words, step;
    loops_law law;
    const uint32_t *seed;
    int32_t *H;
    u64 *X;
    loops_room room;
    bits_t *z;
    loops_many g;
} loops_run;

static void loops_run_close(loops_run *s) {
    if (!s) return;
    bits_close(s->z);
    loops_room_free(&s->room);
    free(s->H); free(s->X); free(s);
}

/* From heights H, whose rim stays; NULL if out of memory or the weights are
 * not ones for this. */
static loops_run *loops_run_open(const int32_t *H, int n, double aa, double bb,
                                 double cc, const uint32_t *seed, int seed_words) {
    loops_law law;
    if (n < 2 || n > 8192 || !loops_weights(&law, __builtin_sqrt(aa),
                                            __builtin_sqrt(bb), __builtin_sqrt(cc)))
        return NULL;
    loops_run *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    const size_t m = (size_t)n + 1;
    s->n = n; s->law = law; s->seed = seed; s->seed_words = seed_words;
    s->H = malloc(m * m * 4);
    s->X = malloc(m * loops_words(n) * 8);
    s->z = bits_open(n, aa, bb, cc, NULL);
    if (!loops_room_get(&s->room, n) || !s->H || !s->X || !s->z) {
        loops_run_close(s);
        return NULL;
    }
    s->z->chains = 1;
    s->z->parity = H[0] & 1;
    memcpy(s->H, H, m * m * 4);
    for (size_t i = 0; i < m; ++i) loops_pack(H + i * m, n, s->X + i * loops_words(n));
    s->g = loops_seed(seed, seed_words, 0xfffffffeu);
    return s;
}
static void loops_run_go(loops_run *s, int steps) {
    const int n = s->n;
    for (int k = 0; k < steps; ++k, ++s->step) {
        loops_step(s->X, n, &s->law, &s->g, &s->room);
        loops_flips(s->z, s->X, n, BLOCK, 2, NULL, s->seed, s->seed_words,
                    4 * (i64)s->step, FOR_RUNNING);
    }
    for (int i = 0; i <= n; ++i)
        loops_unpack(s->X + (size_t)i * loops_words(n), n, s->H + (size_t)i * (n + 1));
}

/* out[0] is a sample; fills out[1], ..., out[count - 1], each `steps` steps on
 * from the one before. 0, -1 for weights it cannot do, or -2. */
int sixvertex_onwards(int32_t *out, int count, int steps, int n, double aa, double bb,
                  double cc, const uint32_t *seed, int seed_words) {
    if (!loops_weights(&(loops_law){0}, __builtin_sqrt(aa), __builtin_sqrt(bb),
                       __builtin_sqrt(cc))) return -1;
    loops_run *s = loops_run_open(out, n, aa, bb, cc, seed, seed_words);
    if (!s) return -2;
    const size_t all = (size_t)(n + 1) * (n + 1);
    for (int k = 1; k < count; ++k) {
        loops_run_go(s, steps);
        memcpy(out + k * all, s->H, all * 4);
    }
    loops_run_close(s);
    return 0;
}
