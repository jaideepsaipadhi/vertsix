/* Domino shuffling on the Aztec diamond, in C.
 *
 * The Python reference in aztec_shuffle.py carries sets of (i, j, orient)
 * tuples and rebuilds them each step; that is clear but spends all its time
 * in hashing. This keeps the tiling in one cell grid.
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

static const int DI[5] = {0, 0, 0, 1, -1};   /* index by direction 1..4 */
static const int DJ[5] = {0, 1, -1, 0, 0};

/* One step: a tiling of AD(k) in `g` becomes a tiling of AD(k+1) in `h`.
 * Returns 0 on success, or a negative code if the tiling was malformed. */
static int step(const int8_t *g, int8_t *h, i64 k, i64 off, i64 stride,
                pcg_t *rng, const double *u, i64 *u_at) {
    const i64 lo = -(k + 1), hi = k + 1;
    memset(h, 0, (size_t)stride * stride);

    /* --- destruction and sliding in one pass over the anchors.
     * A horizontal domino moving S sitting directly above one moving N is a
     * bad block, and so is a vertical E directly left of a vertical W. Both
     * are dropped; everything else slides. */
    for (i64 i = -k; i < k; ++i) {
        for (i64 j = -k; j < k; ++j) {
            const int8_t c = g[(i + off) * stride + (j + off)];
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
        for (i64 j = lo; j < hi; ++j) {
            if (!in_ad(i, j, k + 1)) continue;
            int8_t *p = &h[(i + off) * stride + (j + off)];
            if (*p) continue;
            int8_t *pr = &h[(i + 1 + off) * stride + (j + off)];
            int8_t *pu = &h[(i + off) * stride + (j + 1 + off)];
            int8_t *pd = &h[(i + 1 + off) * stride + (j + 1 + off)];
            if (*pr || *pu || *pd) return -3;          /* hole is not 2x2 */
            const double x = u ? u[(*u_at)++] : pcg_double(rng);
            /* the parity that decides direction is (i + j + k + 1) for the
             * diamond being built; both cells of each new domino agree */
            if (x < 0.5) {                             /* two horizontal */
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
                 uint64_t inc_hi, uint64_t inc_lo, const double *u) {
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
        const int rc = step(a, b, k, off, stride, &rng, u, &u_at);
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
                      uint64_t inc_hi, uint64_t inc_lo) {
    const i64 stride = 2 * n + 2;
    const size_t plane = (size_t)stride * stride;
    int8_t *a = calloc(1, plane);
    int8_t *b = calloc(1, plane);
    if (!a || !b) { free(a); free(b); return -4; }

    pcg_t rng;
    rng.inc = ((((u128)inc_hi) << 64) | inc_lo) | 1;
    rng.state = 0;
    rng.state = rng.state * PCG_MULT + rng.inc;
    rng.state += (((u128)seed_hi) << 64) | seed_lo;
    rng.state = rng.state * PCG_MULT + rng.inc;

    for (i64 s = 0; s < count; ++s) {
        memset(a, 0, plane);
        for (i64 k = 0; k < n; ++k) {
            i64 u_at = 0;
            const int rc = step(a, b, k, n, stride, &rng, NULL, &u_at);
            if (rc) { free(a); free(b); return rc; }
            int8_t *t = a; a = b; b = t;
        }
        memcpy(out + (size_t)s * plane, a, plane);
    }
    free(a); free(b);
    return 0;
}
