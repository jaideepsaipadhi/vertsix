/* Domino shuffling on the Aztec diamond, in C.
 *
 * The Python reference in experiments/aztec_shuffle.py carries sets of
 * (i, j, orient) tuples and rebuilds them each step; that is clear but spends
 * all its time in hashing. This keeps the tiling in one cell grid.
 *
 * REPRESENTATION. One int8 per cell. A domino writes its direction at its
 * lower-left cell and direction+4 at the other cell, so the anchor is marked
 * and reconstruction is unambiguous. Direction alone would not be: two
 * horizontal N dominoes side by side give four cells in a row with the same
 * code and no way to tell which pairs with which.
 *
 *   0        empty
 *   1,2,3,4  anchor cell of a domino moving N, S, E, W
 *   5,6,7,8  the other cell of such a domino
 *
 * N and S are horizontal (cells (i,j), (i+1,j)); E and W are vertical
 * (cells (i,j), (i,j+1)). A domino's direction comes from its orientation and
 * the parity (i + j + k) & 1, where k is the order of the diamond it is
 * currently in -- the parity flips with k because AD(k) and AD(k+1) cover
 * different cells, which is the one fact the whole construction turns on.
 *
 * Storing the direction rather than recomputing it is sound because the
 * parity survives a step: a domino at (i,j) in AD(k) slides by (di,dj) with
 * di+dj odd, so (i+di) + (j+dj) + (k+1) and i + j + k agree mod 2 for every
 * one of the four directions. A slid domino therefore keeps its type.
 *
 * WEIGHTS. p_h is the probability that a newly created 2x2 block is filled
 * with two horizontal dominoes. At p_h = 1/2 the tilings are uniform, which
 * pushes forward to the six-vertex model at a = b = 1, c = sqrt(2). More
 * generally, tilings weighted x^(number of vertical dominoes) are sampled by
 * a CONSTANT coin with p(vertical) = x^2/(1+x^2) -- verified against the
 * weighted measure by enumeration at x = 1, 2, 1/2 -- and the push-forward of
 * that measure is the six-vertex model at the symmetric free-fermion point
 * with x = a/b, checked to be exact (max error 1e-16) at four points. So
 *
 *     p_h = b^2 / c^2,   p(vertical) = a^2 / c^2,   a^2 + b^2 = c^2,
 *
 * which covers the whole symmetric free-fermion curve rather than one point.
 * That the coin stays constant is the surprise here: destruction removes two
 * dominoes of the same orientation and creation adds two, so the orientation
 * bookkeeping survives sliding, and no weight propagation through the levels
 * is needed.
 *
 * RANDOMNESS. Each creation step consumes uniforms in row-major scan order,
 * exactly as the Python does, so feeding the same values reproduces the same
 * tiling and the two can be checked against each other bit for bit. Pass
 * u = NULL to draw from the built-in PCG64 instead, which is what large runs
 * use: matching Python's stream would mean shipping n^3/12 doubles across.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef int64_t i64;
typedef unsigned __int128 u128;

/* --- PCG64, the same generator numpy uses (see sixvertex/_sweep2.c) ------- */
static const u128 PCG_MULT =
    (((u128)0x2360ed051fc65da4ULL) << 64) | 0x4385df649fccf645ULL;

typedef struct { u128 state, inc; } pcg_t;

/* numpy's XSL-RR output: xor the halves, then rotate by the top 6 bits. */
static inline uint64_t pcg_out(u128 s) {
    uint64_t hi = (uint64_t)(s >> 64), lo = (uint64_t)s;
    uint64_t x = hi ^ lo;
    unsigned r = (unsigned)(hi >> 58);
    return (x >> r) | (x << ((64 - r) & 63));
}

static inline double pcg_double(pcg_t *r) {
    r->state = r->state * PCG_MULT + r->inc;
    return (double)(pcg_out(r->state) >> 11) * 0x1.0p-53;
}

/* --- the grid ------------------------------------------------------------ */
/* Cell (i, j) of AD(k), with i, j in [-k, k-1], lives at
 * (i + off) * stride + (j + off). */

static inline int in_ad(i64 i, i64 j, i64 k) {
    i64 a = 2 * i + 1, b = 2 * j + 1;
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    return a + b <= 2 * k;
}


/* The diamond's extent in row i: AD(k) holds (i, j) exactly when
 * |2j+1| <= 2k - |2i+1|, so j runs from -(m+1)/2 to (m-1)/2 with
 * m = 2k - |2i+1|, and m is always odd. Computing the ends beats testing
 * in_ad per cell, which the creation pass did over the whole bounding box --
 * twice the diamond's area, with two abs and two compares each. */
static inline int row_span(i64 i, i64 k, i64 *jlo, i64 *jhi) {
    i64 a = 2 * i + 1;
    if (a < 0) a = -a;
    const i64 m = 2 * k - a;
    if (m < 0) return 0;
    *jlo = -(m + 1) / 2;
    *jhi = (m - 1) / 2;
    return 1;
}

static const int DI[5] = {0, 0, 0, 1, -1};   /* index by direction 1..4 */
static const int DJ[5] = {0, 1, -1, 0, 0};

/* One step: a tiling of AD(k) in `g` becomes a tiling of AD(k+1) in `h`.
 * Returns 0 on success, or a negative code if the tiling was malformed. */
static int step(const int8_t *g, int8_t *h, i64 k, i64 off, i64 stride,
                pcg_t *rng, const double *u, i64 *u_at, double p_h) {
    const i64 lo = -(k + 1), hi = k + 1;
    /* Only the rows AD(k+1) can touch need clearing -- plus one on each side,
     * because the creation pass probes (i+1, j+1) and so reads one row past
     * the diamond. Clearing exactly [lo, hi-1] left that row holding the
     * previous step's cells, the probe read them as occupied, and every run
     * died with "the hole is not a 2x2 block" (code -3). */
    {
        i64 r0 = lo - 1 + off, r1 = hi + off;
        if (r0 < 0) r0 = 0;
        if (r1 > stride - 1) r1 = stride - 1;
        memset(h + r0 * stride, 0, (size_t)(r1 - r0 + 1) * stride);
    }

    /* --- destruction and sliding in one pass over the anchors.
     * A horizontal domino moving S sitting directly above one moving N is a
     * bad block, and so is a vertical E directly left of a vertical W. Both
     * are dropped; everything else slides. */
    for (i64 i = -k; i < k; ++i) {
        i64 jlo, jhi;
        if (!row_span(i, k, &jlo, &jhi)) continue;
        const int8_t *row = g + (i + off) * stride + off;
        for (i64 j = jlo; j <= jhi; ++j) {
            const int8_t c = row[j];
            if (c < 1 || c > 4) continue;             /* not an anchor */
            int d = c;
            if (d == 2) {                             /* S: look below */
                const int8_t below = g[(i + off) * stride + (j - 1 + off)];
                if (below == 1) continue;             /* bad block: drop */
            } else if (d == 1) {                      /* N: look above */
                const int8_t above = g[(i + off) * stride + (j + 1 + off)];
                if (above == 2) continue;
            } else if (d == 3) {                      /* E: look right */
                const int8_t right = g[(i + 1 + off) * stride + (j + off)];
                if (right == 4) continue;
            } else {                                  /* W: look left */
                const int8_t left = g[(i - 1 + off) * stride + (j + off)];
                if (left == 3) continue;
            }
            /* slide: the anchor and its partner both move by (DI, DJ) */
            const i64 ni = i + DI[d], nj = j + DJ[d];
            const i64 pi = ni + (d <= 2 ? 1 : 0), pj = nj + (d <= 2 ? 0 : 1);
            if (ni < lo || ni >= hi || nj < lo || nj >= hi) return -1;
            int8_t *a = &h[(ni + off) * stride + (nj + off)];
            int8_t *b = &h[(pi + off) * stride + (pj + off)];
            if (*a || *b) return -2;                  /* overlap */
            *a = (int8_t)d;
            *b = (int8_t)(d + 4);
        }
    }

    /* --- creation: what is left is a disjoint union of 2x2 blocks. Walking
     * in row-major order reaches each block's lower-left cell first. */
    for (i64 i = lo; i < hi; ++i) {
        i64 jlo, jhi;
        if (!row_span(i, k + 1, &jlo, &jhi)) continue;
        for (i64 j = jlo; j <= jhi; ++j) {
            int8_t *p = &h[(i + off) * stride + (j + off)];
            if (*p) continue;
            int8_t *pr = &h[(i + 1 + off) * stride + (j + off)];
            int8_t *pu = &h[(i + off) * stride + (j + 1 + off)];
            int8_t *pd = &h[(i + 1 + off) * stride + (j + 1 + off)];
            if (*pr || *pu || *pd) return -3;          /* hole is not 2x2 */
            const double x = u ? u[(*u_at)++] : pcg_double(rng);
            /* the parity that decides direction is (i + j + k + 1) for the
             * diamond being built; both cells of each new domino agree */
            if (x < p_h) {                             /* two horizontal */
                const int d0 = (((i + j + k + 1) & 1) == 0) ? 1 : 2;
                const int d1 = (((i + j + 1 + k + 1) & 1) == 0) ? 1 : 2;
                *p = (int8_t)d0;  *pr = (int8_t)(d0 + 4);
                *pu = (int8_t)d1; *pd = (int8_t)(d1 + 4);
            } else {                                   /* two vertical */
                const int d0 = (((i + j + k + 1) & 1) == 0) ? 3 : 4;
                const int d1 = (((i + 1 + j + k + 1) & 1) == 0) ? 3 : 4;
                *p = (int8_t)d0;  *pu = (int8_t)(d0 + 4);
                *pr = (int8_t)d1; *pd = (int8_t)(d1 + 4);
            }
        }
    }
    return 0;
}

/* A uniform tiling of AD(n). `out` receives the final grid (stride^2 bytes,
 * stride = 2n+2). Returns 0 on success. */
int aztec_sample(i64 n, int8_t *out, uint64_t seed_hi, uint64_t seed_lo,
                 uint64_t inc_hi, uint64_t inc_lo, const double *u,
                 double p_h) {
    const i64 stride = 2 * n + 2, off = n;
    int8_t *a = calloc(1, (size_t)stride * stride);
    int8_t *b = calloc(1, (size_t)stride * stride);
    if (!a || !b) { free(a); free(b); return -4; }

    /* Proper PCG seeding. Assigning the state directly and walking the seed
     * 1, 2, 3, ... gives streams that are related rather than independent, and
     * it showed: the push-forward failed a chi-squared test against the exact
     * law at n = 3 and 4 with p = 0.000, while the same code fed uniforms from
     * numpy was bit-exact. The increment must also be odd for the sequence to
     * have full period. */
    pcg_t rng;
    rng.inc = ((((u128)inc_hi) << 64) | inc_lo) | 1;
    rng.state = 0;
    rng.state = rng.state * PCG_MULT + rng.inc;
    rng.state += (((u128)seed_hi) << 64) | seed_lo;
    rng.state = rng.state * PCG_MULT + rng.inc;
    i64 u_at = 0;

    /* AD(1) needs no special case: a step at k = 0 finds no anchors and its
     * creation pass builds AD(1) with the directions the next step expects.
     * Hardcoding it instead had N and S the wrong way round. */
    for (i64 k = 0; k < n; ++k) {
        const int rc = step(a, b, k, off, stride, &rng, u, &u_at, p_h);
        if (rc) { free(a); free(b); return rc; }
        int8_t *t = a; a = b; b = t;
    }
    memcpy(out, a, (size_t)stride * stride);
    free(a); free(b);
    return 0;
}

/* Many samples from ONE stream.
 *
 * This is the entry point to use. Calling aztec_sample once per sample with
 * seeds 1, 2, 3, ... does NOT give independent samples: consecutive seeds
 * leave the streams related, and the bias is gross rather than subtle -- a
 * chi-squared test of the pushed-forward law against the exact one at n = 3
 * and 4 failed with p = 0.000 both before and after switching to PCG's own
 * seeding ritual. Drawing every sample from a single advancing stream is what
 * makes them independent.
 *
 * `out` receives `count` grids of stride^2 bytes each, back to back.
 */
int aztec_sample_many(i64 n, i64 count, int8_t *out,
                      uint64_t seed_hi, uint64_t seed_lo,
                      uint64_t inc_hi, uint64_t inc_lo, double p_h,
                      uint64_t *state_io) {
    const i64 stride = 2 * n + 2;
    const size_t plane = (size_t)stride * stride;
    int8_t *a = calloc(1, plane);
    int8_t *b = calloc(1, plane);
    if (!a || !b) { free(a); free(b); return -4; }

    /* state_io lets a caller draw a long run in chunks without reseeding,
     * which matters because the caller must hold `count` grids at once:
     * at n = 512 that is about 1 MB each, so a thousand samples in one call
     * would ask for a gigabyte of scratch. With the state carried in and out,
     * the chunk size is the caller's choice and the stream is unbroken --
     * and an unbroken stream is the whole point, since reseeding per sample
     * biases the output grossly (see the note above). */
    pcg_t rng;
    rng.inc = ((((u128)inc_hi) << 64) | inc_lo) | 1;
    if (state_io && (state_io[0] || state_io[1])) {
        rng.state = (((u128)state_io[0]) << 64) | state_io[1];
    } else {
        rng.state = 0;
        rng.state = rng.state * PCG_MULT + rng.inc;
        rng.state += (((u128)seed_hi) << 64) | seed_lo;
        rng.state = rng.state * PCG_MULT + rng.inc;
    }

    for (i64 s = 0; s < count; ++s) {
        memset(a, 0, plane);
        for (i64 k = 0; k < n; ++k) {
            i64 u_at = 0;
            const int rc = step(a, b, k, n, stride, &rng, NULL, &u_at, p_h);
            if (rc) { free(a); free(b); return rc; }
            int8_t *t = a; a = b; b = t;
        }
        memcpy(out + (size_t)s * plane, a, plane);
    }
    if (state_io) {
        state_io[0] = (uint64_t)(rng.state >> 64);
        state_io[1] = (uint64_t)rng.state;
    }
    free(a); free(b);
    return 0;
}

/* --- the push-forward, in C ---------------------------------------------
 *
 * Thurston's height on the lattice vertices, then the six-vertex height as
 *
 *     H(i,j) = s * h(-n + i + j, i - j),  normalised to H(0,0) = 0,
 *
 * with s = +1/2 for odd n and -1/2 for even n. The Python in aztec_height.py
 * is the reference; this reproduces it exactly and is checked against it.
 *
 * h is integrated by breadth-first search with every edge required to agree,
 * so a wrong colouring or a misidentified interior edge is reported (-6)
 * rather than returned as a plausible wrong answer.
 *
 * Vertex (x, y) with x, y in [-n-1, n+1] sits at (x + vo) * vs + (y + vo),
 * vs = 2n + 3, vo = n + 1.
 */

/* +1 if the cell left of the directed edge v->w is black, else -1; an edge
 * interior to a domino gets -3 times that instead. */
static inline int edge_delta(i64 vx, i64 vy, i64 wx, i64 wy, int interior) {
    i64 cx, cy;
    if (wx == vx + 1 && wy == vy)      { cx = vx;     cy = vy;     }
    else if (wx == vx - 1 && wy == vy) { cx = vx - 1; cy = vy - 1; }
    else if (wy == vy + 1 && wx == vx) { cx = vx - 1; cy = vy;     }
    else                               { cx = vx;     cy = vy - 1; }
    const int base = (((cx + cy) % 2 + 2) % 2 == 0) ? 1 : -1;
    return interior ? -3 * base : base;
}

int aztec_push_forward(i64 n, const int8_t *g, int64_t *out) {
    const i64 stride = 2 * n + 2, off = n;
    const i64 vs = 2 * n + 3, vo = n + 1;
    const size_t nv = (size_t)vs * vs;

    int8_t *inter = calloc(1, nv * 4);      /* interior edge flags, 4 per vertex */
    int8_t *live = calloc(1, nv);
    int64_t *h = calloc(nv, sizeof(int64_t));
    i64 *queue = malloc(nv * sizeof(i64));
    if (!inter || !live || !h || !queue) {
        free(inter); free(live); free(h); free(queue); return -4;
    }
    /* direction index: 0 = +x, 1 = -x, 2 = +y, 3 = -y */
    for (i64 i = -n; i < n; ++i) {
        for (i64 j = -n; j < n; ++j) {
            const int8_t c = g[(i + off) * stride + (j + off)];
            if (c < 1 || c > 4) continue;
            i64 ax, ay, bx, by;
            if (c <= 2) { ax = i + 1; ay = j;     bx = i + 1; by = j + 1; }
            else        { ax = i;     ay = j + 1; bx = i + 1; by = j + 1; }
            inter[((ax + vo) * vs + (ay + vo)) * 4 + (bx > ax ? 0 : 2)] = 1;
            inter[((bx + vo) * vs + (by + vo)) * 4 + (bx > ax ? 1 : 3)] = 1;
        }
    }
    for (i64 i = -n - 1; i <= n + 1; ++i) {
        for (i64 j = -n - 1; j <= n + 1; ++j) {
            if (in_ad(i, j, n) || in_ad(i - 1, j, n)
                || in_ad(i, j - 1, n) || in_ad(i - 1, j - 1, n))
                live[(i + vo) * vs + (j + vo)] = 1;
        }
    }

    i64 start = -1;
    for (size_t t = 0; t < nv && start < 0; ++t) if (live[t]) start = (i64)t;
    if (start < 0) { free(inter); free(live); free(h); free(queue); return -5; }

    int8_t *seen = calloc(1, nv);
    if (!seen) { free(inter); free(live); free(h); free(queue); return -4; }
    i64 head = 0, tail = 0;
    queue[tail++] = start; seen[start] = 1; h[start] = 0;
    const i64 DX[4] = {1, -1, 0, 0}, DY[4] = {0, 0, 1, -1};
    int rc = 0;
    while (head < tail) {
        const i64 v = queue[head++];
        const i64 vx = v / vs - vo, vy = v % vs - vo;
        for (int d = 0; d < 4; ++d) {
            const i64 wx = vx + DX[d], wy = vy + DY[d];
            if (wx < -n - 1 || wx > n + 1 || wy < -n - 1 || wy > n + 1) continue;
            const i64 w = (wx + vo) * vs + (wy + vo);
            if (!live[w]) continue;
            const int64_t dh = edge_delta(vx, vy, wx, wy, inter[v * 4 + d]);
            if (!seen[w]) { seen[w] = 1; h[w] = h[v] + dh; queue[tail++] = w; }
            else if (h[w] != h[v] + dh) { rc = -6; goto done; }
        }
    }

    {
        const int sgn = (n % 2) ? 1 : -1;
        const i64 p0 = ((-n + vo) * vs + (0 + vo));
        for (i64 i = 0; i <= n; ++i) {
            for (i64 j = 0; j <= n; ++j) {
                const i64 p = ((-n + i + j + vo) * vs + (i - j + vo));
                if (!live[p]) { rc = -7; goto done; }
                const int64_t num = sgn * (h[p] - h[p0]);
                if (num % 2) { rc = -8; goto done; }   /* not an integer */
                out[i * (n + 1) + j] = num / 2;
            }
        }
    }
done:
    free(inter); free(live); free(h); free(queue); free(seen);
    return rc;
}
