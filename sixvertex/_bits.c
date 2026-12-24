/* Coupling from the past with one bit per site.
 *
 * ONE BIT IS ENOUGH. Heights on neighbouring sites differ by one, so the
 * parity of a height is known from its position, and what is left of it
 * modulo 4 is one bit. The four neighbours N, S, W, E of a site are at most
 * two apart from one another, so they are equal exactly when they are equal
 * modulo 4; and when they are all v, each diagonal neighbour is v + 1 or
 * v - 1, which differ modulo 4. So everything the heat bath looks at can be
 * read from those bits, and with the rim known the heights can be read back
 * from them. A machine word then updates as many sites as it has bits.
 *
 * THE HEAT BATH. Around a site that can flip, the corner NW is a c vertex if
 * the diagonal there is on the side the site moves to and an a vertex if not;
 * likewise SE; and NE and SW with b in place of a. Let x be +1 if NW and SE
 * are both up, -1 if both are down and 0 otherwise, y the same for NE and SW,
 *      A = log(c1 c2 / a1 a2) / 2,     B = log(c1 c2 / b1 b2) / 2.
 * The odds of up against down are exp(2 (x A + y B)), so
 *      P(up) = (1 + q) / 2,    q = tanh(x A + y B).
 * (Only the products enter, as they must when the boundary is fixed. That
 * NW and SE go with a, not b, is the face convention of sampler.py.)
 *
 * THE COUPLING. Each site has a fair bit s and a uniform V in [0, 1), and
 *      s = 1:  up    unless q < 0 and V < -q
 *      s = 0:  down  unless q > 0 and V <  q.
 * That gives P(up) = 1/2 + q/2 for either sign, and what is chosen never goes
 * down when q goes up. For A, B >= 0, which is the region
 * c1 c2 >= max(a1 a2, b1 b2), q is increasing in every diagonal, so the
 * update is monotone in the heights and coupling from the past is exact.
 * At a = b = c nothing depends on V, and a sweep takes one random bit a site.
 *
 * V < |q| needs only four values of |q|, and the first PLANES bits of V
 * decide it except with probability 2^-PLANES a site; what is left is decided
 * by 64 more bits, hashed from the position. So q is used to 2^-72.
 *
 * THE RANDOM BITS are a function of the seed, the time and the position, and
 * of nothing else: not of the state, the number of planes looked at, the
 * width of the vectors, or how far back an attempt starts. Time is cut in
 * blocks of BLOCK sweeps counted back from 0, and in each block every row has
 * its own sfc32 generator, started from numpy's SeedSequence of (seed, block)
 * and the row. Integers only, so every build gives the same samples.
 *
 * LAYOUT. Bits of rows and columns of each parity are kept apart, as in
 * _sweep2.c, and a vector holds the same word of consecutive rows of one
 * parity: those never touch one another, whatever the width.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif
#include "_seed.h"

typedef long long i64;

#if defined(__AVX512F__)
#define BV_BYTES 64
#elif defined(__AVX2__)
#define BV_BYTES 32
#else
#define BV_BYTES 16
#endif
#define BV_LANES (BV_BYTES / 4)
typedef uint32_t bv __attribute__((vector_size(BV_BYTES), aligned(4), may_alias));

#define BLOCK 64
#ifndef PLANES
#define PLANES 10
#endif
#define PAD 16                  /* rows of slack on either side, any width */

#define MOST_CHAINS 8

typedef struct {
    i64 n, words, rows, stride; /* rows and stride count rows of one parity */
    i64 busy_words, busy_rows;  /* of those, the ones with sites inside the rim */
    i64 first;                  /* what row 0 here is, if these are only some
                                 * of the rows (wasm/bands.c); else 0 */
    int parity;                 /* of the height at the corner */
    int same, coin;             /* A == B; A == B == 0 */
    int flip[4];                /* q < 0 for 10, 01, 11, 1-1 */
    int ordered;                /* A, B >= 0: the update is monotone */
    uint8_t plane[4][PLANES];   /* leading bits of |q| for 10, 01, 11, 1-1 */
    uint64_t rest[4];           /* and the 64 after them */
    int sure[4];                /* |q| = 1 */
    size_t cells;
    uint32_t *chain[MOST_CHAINS], *free_;       /* two, unless asked for more */
    uint32_t *rng;              /* a, b, c for both parities of row */
    uint32_t count;             /* the generators' common counter */
    uint64_t key[2];
    int chains;
    i64 end;                    /* busy_rows of the whole, if this is a band */
    const uint8_t *only;        /* for _loops.c: if set, and there is one chain,
                                 * the tiles to sweep, bits_tile() of them */
} bits_t;

static inline bv bv_load(const uint32_t *p) { return *(const bv *)p; }
static inline void bv_store(uint32_t *p, bv x) { *(bv *)p = x; }
static inline bv bv_all(uint32_t x) { return x - (bv){0}; }
static inline int bv_any(bv x) {
#if defined(__AVX512F__)
    return _mm512_test_epi32_mask((__m512i)x, (__m512i)x) != 0;
#elif defined(__AVX2__)
    return !_mm256_testz_si256((__m256i)x, (__m256i)x);
#elif defined(__wasm_simd128__)
    return wasm_v128_any_true((v128_t)x);
#else
    typedef uint64_t w2 __attribute__((vector_size(16)));
    const w2 y = (w2)x;
    return (y[0] | y[1]) != 0;
#endif
}

/* A tile is 32 rows of 64 columns: whatever the width of a vector, all of it is
 * inside one, so that what is drawn does not depend on the machine. In a band
 * (wasm/crew.c) that begins between two it can lie in both; then the rows of the
 * one that is off are put back as they were, generators and all. */
#define TILE 16
static inline size_t bits_tile(const bits_t *z, i64 r, i64 w) {
    return (size_t)((z->first + r) / TILE * z->words + w);
}

/* the bits of rows of parity rp, columns of parity cp, word w */
static inline size_t bits_at(const bits_t *z, int rp, int cp, i64 w) {
    return (size_t)((((i64)rp * 2 + cp) * (z->words + 2) + w + 1) * z->stride
                    + PAD);
}

static inline uint64_t bits_mix(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

/* The 64 bits of V after the first PLANES. */
static inline uint64_t bits_rest(const bits_t *z, uint32_t sweep, i64 i, i64 j) {
    const uint64_t at = ((uint64_t)sweep << 40) | ((uint64_t)i << 20) | (uint64_t)j;
    return bits_mix(bits_mix(z->key[0] + at * 0x9e3779b97f4a7c15ULL) ^ z->key[1]);
}

/* q as an integer over 2^(PLANES + 64), rounded down. */
static void bits_level(bits_t *z, int k, double q) {
    z->sure[k] = q >= 1.0;
    if (z->sure[k]) q = 0.0;
    for (int b = 0; b < PLANES; ++b) {
        q *= 2.0;
        z->plane[k][b] = q >= 1.0;
        if (q >= 1.0) q -= 1.0;
    }
    z->rest[k] = (uint64_t)(q * 18446744073709551616.0);
    if (z->sure[k]) {                   /* nothing is ever left undecided */
        for (int b = 0; b < PLANES; ++b) z->plane[k][b] = 1;
        z->rest[k] = ~(uint64_t)0;
    }
}

/* aa, bb, cc are the products a1 a2, b1 b2, c1 c2. tanh of half a logarithm
 * is rational: q(xA + yB) with u = cc/aa, v = cc/bb. No libm, whose last bit
 * is not the same everywhere. Returns 0 if a product is not positive. */
static int bits_weights(bits_t *z, double aa, double bb, double cc) {
    if (!(aa > 0.0) || !(bb > 0.0) || !(cc > 0.0)
            || !(aa <= 1e150) || !(bb <= 1e150) || !(cc <= 1e150))
        return 0;
    /* a hair outside is rounding error, as in cftp_exact.in_monotone_region */
    if (aa > cc && aa <= cc + 1e-12) aa = cc;
    if (bb > cc && bb <= cc + 1e-12) bb = cc;
    const double q[4] = {(cc - aa) / (cc + aa), (cc - bb) / (cc + bb),
                         (cc * cc - aa * bb) / (cc * cc + aa * bb),
                         (bb - aa) / (bb + aa)};
    for (int k = 0; k < 4; ++k) {
        z->flip[k] = q[k] < 0.0;
        bits_level(z, k, z->flip[k] ? -q[k] : q[k]);
    }
    z->ordered = aa <= cc && bb <= cc;
    z->same = aa == bb && z->ordered;
    z->coin = aa == cc && bb == cc;
    return 1;
}

/* Heights to bits. */
static void bits_split(bits_t *z, const double *H, uint32_t *X) {
    const i64 n = z->n, S = z->stride;
    memset(X, 0, z->cells * 4);
    for (i64 i = 0; i <= n; ++i) {
        const double *h = H + i * (n + 1);
        for (int cp = 0; cp < 2; ++cp) {
            uint32_t *x = X + bits_at(z, i & 1, cp, 0) + (i >> 1);
            for (i64 j = cp; j <= n; x += S) {
                uint32_t word = 0;
                for (int b = 0; b < 32 && j <= n; ++b, j += 2)
                    word |= (((uint32_t)(int32_t)h[j] >> 1) & 1u) << b;
                *x = word;
            }
        }
    }
    /* the parity of height minus position, from any site that can move */
    z->parity = 0;
    for (i64 i = 1; i < n; ++i)
        for (i64 w = 0; w < z->words; ++w) {
            const uint32_t m = z->free_[bits_at(z, i & 1, 0, w) + (i >> 1)];
            const uint32_t o = z->free_[bits_at(z, i & 1, 1, w) + (i >> 1)];
            if (!(m | o)) continue;
            const i64 j = 64 * w + (m ? 2 * __builtin_ctz(m)
                                      : 2 * __builtin_ctz(o) + 1);
            z->parity = (int)(((i64)H[i * (n + 1) + j] + i + j) & 1);
            return;
        }
}

/* Bits to heights, over an array that has them right wherever they cannot
 * move. A site that can has its left neighbour in the domain. */
static void bits_merge(const bits_t *z, const uint32_t *X, double *H) {
    const i64 n = z->n, S = z->stride;
    for (i64 i = 1; i < n; ++i) {
        const size_t e = bits_at(z, i & 1, 0, 0) + (size_t)(i >> 1);
        const size_t o = bits_at(z, i & 1, 1, 0) + (size_t)(i >> 1);
        double *h = H + i * (n + 1);
        for (i64 w = 0; w < z->words; ++w) {
            const uint32_t f[2] = {z->free_[e + w * S], z->free_[o + w * S]};
            const uint32_t x[2] = {X[e + w * S], X[o + w * S]};
            if (!(f[0] | f[1])) continue;
            int32_t left = w ? (int32_t)h[64 * w - 1] : 0;
            for (i64 b = 0; b < 64 && 64 * w + b <= n; ++b) {
                double *at = h + 64 * w + b;
                if ((f[b & 1] >> (b >> 1)) & 1) {
                    const int32_t up = left + 1;
                    left += 1 - 2 * (((up >> 1) ^ (int32_t)(x[b & 1] >> (b >> 1))) & 1);
                    *at = left;
                } else {
                    left = (int32_t)*at;
                }
            }
        }
    }
}

/* What the random numbers are for: no two of these share any. */
#define FOR_CFTP    0x62697473u
#define FOR_SHUFFLE 0x73687566u
#define FOR_CHAIN   0x6c697665u

static void bits_block_words(const uint32_t *seed, int seed_words, i64 block,
                             uint32_t purpose, uint64_t w4[4]) {
    uint32_t ent[20], pool[4];
    if (seed_words > 16) seed_words = 16;
    for (int i = 0; i < seed_words; ++i) ent[i] = seed[i];
    ent[seed_words] = (uint32_t)block;
    ent[seed_words + 1] = purpose;
    ss_mix_entropy(pool, ent, seed_words + 2);
    ss_state4(pool, w4);
}

/* Start every row's generator for a block. */
static void bits_seed(bits_t *z, const uint32_t *seed, int seed_words, i64 block,
                      uint32_t purpose) {
    uint64_t w4[4];
    bits_block_words(seed, seed_words, block, purpose, w4);
    z->key[0] = w4[2]; z->key[1] = w4[3];
    for (int rp = 0; rp < 2; ++rp) {
        uint32_t *a = z->rng + (size_t)rp * 3 * z->stride,
                 *b = a + z->stride, *c = b + z->stride;
        for (i64 r = 0; r < z->rows; ++r) {
            a[r] = (uint32_t)w4[0];
            b[r] = (uint32_t)(w4[0] >> 32);
            c[r] = (uint32_t)w4[1] + (uint32_t)(2 * (z->first + r) + rp);
        }
        for (i64 r = 0; r < z->rows; r += BV_LANES) {
            bv va = bv_load(a + r), vb = bv_load(b + r), vc = bv_load(c + r);
            uint32_t k = (uint32_t)(w4[1] >> 32);
            for (int t = 0; t < 16; ++t) {
                const bv o = va + vb + bv_all(k++);
                va = vb ^ (vb >> 9);
                vb = vc + (vc << 3);
                vc = ((vc << 21) | (vc >> 11)) + o;
            }
            bv_store(a + r, va); bv_store(b + r, vb); bv_store(c + r, vc);
        }
    }
    z->count = (uint32_t)(w4[1] >> 32) + 16;
}

#define DRAW(out) DRAW_AT(out, bv_all(count++))
#define DRAW_AT(out, k) do {                                                  \
        const bv o_ = ra + rb + (k);                                          \
        ra = rb ^ (rb >> 9);                                                  \
        rb = rc + (rc << 3);                                                  \
        rc = ((rc << 21) | (rc >> 11)) + o_;                                  \
        (out) = o_;                                                           \
    } while (0)

/* What V < |q| leaves open after its first bits: one vector, one chain. */
static __attribute__((noinline))
bv bits_settle(const bits_t *z, bv up, bv s, bv xp, bv xm, bv yp, bv ym,
               const bv *open, bv can, uint32_t sweep, int rp, int cp,
               i64 w, i64 r) {
    /* Only s = 1 with q < 0 and s = 0 with q > 0 ever look at V. */
    const bv x0 = ~(xp | xm), y0 = ~(yp | ym);
    const bv plus[4] = {xp & y0, x0 & yp, xp & yp, xp & ym},
             minus[4] = {xm & y0, x0 & ym, xm & ym, xm & yp};
    bv any = {0};
    for (int k = 0; k < 4; ++k)
        any |= open[k] & (z->flip[k] ? (~s & minus[k]) | (s & plus[k])
                                     : (~s & plus[k]) | (s & minus[k]));
    any &= can;
    if (!bv_any(any)) return up;
    for (int l = 0; l < BV_LANES; ++l)
        for (uint32_t m = any[l]; m; m &= m - 1) {
            const int b = __builtin_ctz(m);
#define BIT(v) ((int)(((v)[l] >> b) & 1))
            const int x = BIT(xp) - BIT(xm), y = BIT(yp) - BIT(ym);
            const int k = x && y ? (x == y ? 2 : 3) : x ? 0 : 1;
            const int sign = BIT(s) ? -1 : 1;
#undef BIT
            const i64 i = 2 * (z->first + r + l) + rp, j = 2 * (32 * w + b) + cp;
            const int hit = z->sure[k] || bits_rest(z, sweep, i, j) < z->rest[k];
            const int new_up = hit ? sign > 0 : sign < 0;
            up[l] = (up[l] & ~(1u << b)) | ((uint32_t)new_up << b);
        }
    return up;
}

/* With tiles, the rows of a vector can have drawn different numbers of times. */
#define DRAW_ROW(out) do {                                                    \
        if (tiles) { DRAW_AT(out, counts); counts += bv_all(1); }             \
        else DRAW(out);                                                       \
    } while (0)

/* Rows [r0, r1) of parity rp, both parities of column, and up to a vector
 * less one beyond. Everything about the weights is a compile-time constant in
 * the copies made below. */
static inline __attribute__((always_inline))
void bits_rows(bits_t *z, int chains, int kind, int tiles, uint32_t sweep,
               uint32_t count0, int rp, i64 r0, i64 r1) {
    const i64 S = z->stride;
    uint32_t *ga = z->rng + (size_t)rp * 3 * S, *gb = ga + S, *gc = gb + S;
    const int levels = kind == 0 ? 0 : kind == 1 ? 3 : 4;
    uint32_t count = count0;
    for (int cp = 0; cp < 2; ++cp) {
        /* a diagonal or a new height is up if its bit is v's, or its
         * complement, according to the parity of v */
        const bv turn = bv_all(((z->parity + rp + cp + 1) & 1) ? 0u : ~0u);
        const i64 no = rp ? 0 : -1;              /* the row above, in the other
                                                  * parity; below is one on */
        if (tiles && cp) {
            /* on from where the last row there is stopped */
            count = count0;
            for (i64 w = 0; w < z->busy_words; ++w)
                if (z->only[(size_t)((z->end - 1) / TILE * z->words + w)])
                    count += 1 + (levels ? PLANES : 0);
        }
        const uint32_t from = count;
        for (i64 r = r0; r < r1; r += BV_LANES) {
            /* along the rows, so that a generator stays in registers */
            bv ra = bv_load(ga + r), rb = bv_load(gb + r), rc = bv_load(gc + r);
            size_t me = bits_at(z, rp, cp, 0);
            size_t up_ = bits_at(z, !rp, cp, 0), ot_ = bits_at(z, rp, !cp, 0);
            size_t di_ = bits_at(z, !rp, !cp, 0);
            count = from;
            bv counts = bv_all(from);           /* with tiles, a row's own */
            for (i64 w = 0; w < z->busy_words;
                    ++w, me += S, up_ += S, ot_ += S, di_ += S) {
                bv s, E[4], open[4];
                int part = 0;                   /* some of the rows are off */
                bv ra0, rb0, rc0, counts0;
                if (tiles) {
                    const int a = z->only[bits_tile(z, r, w)];
                    const int b = z->only[bits_tile(z, r + BV_LANES - 1, w)];
                    if (!(a | b)) continue;
                    part = a != b;
                    if (part) ra0 = ra, rb0 = rb, rc0 = rc, counts0 = counts;
                }
                DRAW_ROW(s);
                if (levels) {
                    /* open: every bit so far is that of |q|. The first to
                     * differ decides, for V < |q| if it is a 1 of |q|. */
                    for (int k = 0; k < levels; ++k) E[k] = (bv){0}, open[k] = ~(bv){0};
                    for (int b = 0; b < PLANES; ++b) {
                        bv R;
                        DRAW_ROW(R);
                        for (int k = 0; k < levels; ++k) {
                            if (kind == 1 && k == 1) continue;       /* is k = 0 */
                            if (z->plane[k][b]) {
                                E[k] |= open[k] & ~R;
                                open[k] &= R;
                            } else {
                                open[k] &= ~R;
                            }
                        }
                    }
                    if (kind == 1) { E[1] = E[0]; open[1] = open[0]; }
                    if (levels < 4) { E[3] = open[3] = (bv){0}; }
                }

                bv may = bv_load(z->free_ + me + r);
                if (tiles && __builtin_expect(part, 0)) {
                    bv on;
                    for (int l = 0; l < BV_LANES; ++l)
                        on[l] = z->only[bits_tile(z, r + l, w)] ? ~0u : 0u;
                    ra ^= (ra ^ ra0) & ~on; rb ^= (rb ^ rb0) & ~on;
                    rc ^= (rc ^ rc0) & ~on;
                    counts ^= (counts ^ counts0) & ~on;
                    may &= on;
                }
                for (int c = 0; c < chains; ++c) {
                    uint32_t *X = z->chain[c];
                    const bv N = bv_load(X + up_ + r + no);
                    const bv So = bv_load(X + up_ + r + no + 1);
                    const uint32_t *O = X + ot_ + r, *D = X + di_ + r + no;
                    bv W, Ea, NW, NE, SW, SE;
                    if (cp) {
                        W = bv_load(O); NW = bv_load(D); SW = bv_load(D + 1);
                        Ea = (W >> 1) | (bv_load(O + S) << 31);
                        NE = (NW >> 1) | (bv_load(D + S) << 31);
                        SE = (SW >> 1) | (bv_load(D + S + 1) << 31);
                    } else {
                        Ea = bv_load(O); NE = bv_load(D); SE = bv_load(D + 1);
                        W = (Ea << 1) | (bv_load(O - S) >> 31);
                        NW = (NE << 1) | (bv_load(D - S) >> 31);
                        SW = (SE << 1) | (bv_load(D - S + 1) >> 31);
                    }
                    const bv can = may & ~((N ^ So) | (N ^ W) | (N ^ Ea));
                    bv up = s;
                    const bv v = N ^ turn;
                    if (levels) {
                        NW ^= v; NE ^= v; SW ^= v; SE ^= v;
                        /* x and y are 0 where the two diagonals differ;
                         * which |q| it is, then its sign; and s stands unless
                         * V < |q| and it is against the sign */
                        const bv x0 = NW ^ SE, y0 = NE ^ SW;
                        const bv both = ~(x0 | y0), apart = NW ^ NE;
                        bv less, left;           /* V < |q|; or not yet known */
                        if (levels == 3) {
                            less = ((x0 ^ y0) & E[0]) | (both & ~apart & E[2]);
                            left = open[0] | open[2];
                        } else {
                            less = (y0 & ~x0 & E[0]) | (x0 & ~y0 & E[1])
                                 | (both & ((~apart & E[2]) | (apart & E[3])));
                            left = open[0] | open[1] | open[2] | open[3];
                        }
                        bv sign = NW ^ (x0 & apart);     /* NW, or NE if x = 0 */
                        if (levels == 4) sign ^= both & apart & bv_all(-(uint32_t)z->flip[3]);
                        if (kind == 3) sign ^= (y0 & ~x0 & bv_all(-(uint32_t)z->flip[0]))
                                             ^ (x0 & ~y0 & bv_all(-(uint32_t)z->flip[1]))
                                             ^ (both & ~apart & bv_all(-(uint32_t)z->flip[2]));
                        up = s ^ (less & (s ^ sign));
                        if (__builtin_expect(bv_any(can & left), 0)) {
                            const bv xp = NW & SE, xm = ~(NW | SE);
                            const bv yp = NE & SW, ym = ~(NE | SW);
                            up = bits_settle(z, up, s, xp, xm, yp, ym, open, can,
                                             sweep, rp, cp, w, r);
                        }
                    }
                    const bv C = bv_load(X + me + r);
                    bv_store(X + me + r, C ^ (can & (C ^ up ^ v)));
                }
            }
            bv_store(ga + r, ra); bv_store(gb + r, rb); bv_store(gc + r, rc);
        }
    }
}

/* Random words a row uses in a sweep. */
static inline uint32_t bits_words(const bits_t *z) {
    return (uint32_t)(2 * z->busy_words * (1 + (z->coin ? 0 : PLANES)));
}

/* Sweep t of the block, for rows [r0, r1) of parity rp; count is that of the
 * generators when the sweep begins. */
static void bits_some(bits_t *z, int t, uint32_t count, int rp, i64 r0, i64 r1) {
#define GO(ch, k) bits_rows(z, ch, k, 0, (uint32_t)t, count, rp, r0, r1)
#define GO_ONLY(k) bits_rows(z, 1, k, 1, (uint32_t)t, count, rp, r0, r1)
    if (z->chains > 2) {
        const int all = z->chains;
        if (z->coin) GO(all, 0); else if (z->same) GO(all, 1); else GO(all, 2);
        return;
    }
    if (z->chains == 2) {
        if (z->coin) GO(2, 0); else if (z->same) GO(2, 1); else GO(2, 2);
    } else if (z->only) {
        if (z->coin) GO_ONLY(0); else if (z->same) GO_ONLY(1);
        else if (z->ordered) GO_ONLY(2); else GO_ONLY(3);
    } else {
        if (z->coin) GO(1, 0); else if (z->same) GO(1, 1);
        else if (z->ordered) GO(1, 2); else GO(1, 3);
    }
#undef GO
#undef GO_ONLY
}

static void bits_pass(bits_t *z, int t, int rp) {
    bits_some(z, t, z->count, rp, 0, z->busy_rows);
}

static void bits_sweeps(bits_t *z, int t0, int t1) {
    for (int t = t0; t < t1; ++t) {
        bits_pass(z, t, 0);
        bits_pass(z, t, 1);
        z->count += bits_words(z);
    }
}

static void bits_meet(bits_t *z) {
    if (z->chains == 2 && !memcmp(z->chain[0], z->chain[1], z->cells * 4))
        z->chains = 1;
}

static void bits_block(bits_t *z) {
    bits_sweeps(z, 0, BLOCK);
    bits_meet(z);
}

static void bits_close(bits_t *z) {
    if (!z) return;
    for (int c = 0; c < MOST_CHAINS; ++c) free(z->chain[c]);
    free(z->free_); free(z->rng); free(z);
}

/* fixed: nonzero where a height may not move, besides the rim; or NULL. */
static bits_t *bits_open(i64 n, double aa, double bb, double cc,
                         const double *fixed) {
    bits_t *z = calloc(1, sizeof *z);
    if (!z) return NULL;
    if (n < 1 || n >= (1 << 20) || !bits_weights(z, aa, bb, cc)) {
        free(z);
        return NULL;
    }
    z->n = n;
    z->words = (n / 2 + 1 + 31) / 32;
    z->rows = n / 2 + 1;
    z->busy_words = ((n - 1) / 2) / 32 + 1;
    z->busy_rows = (n - 1) / 2 + 1;
    z->end = z->busy_rows;
    z->stride = ((z->rows + 15) & ~(i64)15) + 2 * PAD;
    z->cells = (size_t)(4 * (z->words + 2) * z->stride);
    z->chain[0] = calloc(z->cells, 4);
    z->chain[1] = calloc(z->cells, 4);
    z->free_ = calloc(z->cells, 4);
    z->rng = calloc((size_t)(6 * z->stride), 4);
    if (!z->chain[0] || !z->chain[1] || !z->free_ || !z->rng) {
        bits_close(z);
        return NULL;
    }
    for (i64 i = 1; i < n; ++i)
        for (i64 j = 1; j < n; ++j)
            if (!fixed || fixed[i * (n + 1) + j] == 0.0)
                z->free_[bits_at(z, i & 1, j & 1, (j >> 1) >> 5) + (i >> 1)]
                    |= 1u << ((j >> 1) & 31);
    return z;
}

static void bits_start(bits_t *z, const double *lo, const double *hi) {
    bits_split(z, lo, z->chain[0]);
    bits_split(z, hi, z->chain[1]);
    z->chains = 2;
}

/* Blocks from, from - 1, ..., from - count + 1. */
static void bits_run(bits_t *z, const uint32_t *seed, int seed_words, i64 from,
                     i64 count) {
    for (i64 b = from; b > from - count; --b) {
        bits_seed(z, seed, seed_words, b, FOR_CFTP);
        bits_block(z);
    }
}

/* One sample. lo and hi are the extreme configurations, and are not changed;
 * the sample goes to out. Starts `first` blocks back and doubles. Returns the
 * number of blocks used, and how often it started in *attempts; -1 if the
 * chains had not met from `most` blocks back; -2 if out of memory or the
 * weights are not ones this can do. */
i64 sixvertex_bits_sample(const double *lo, const double *hi, double *out, i64 n,
                          double aa, double bb, double cc, const double *fixed,
                          const uint32_t *seed, int seed_words, i64 first,
                          i64 most, int *attempts) {
    bits_t *z = bits_open(n, aa, bb, cc, fixed);
    if (!z || !z->ordered) { bits_close(z); return -2; }
    i64 used = -1;
    *attempts = 0;
    for (i64 from = first < 1 ? 1 : first; from <= most; from *= 2) {
        ++*attempts;
        bits_start(z, lo, hi);
        bits_run(z, seed, seed_words, from, from);
        if (z->chains == 1) { used = from; break; }
    }
    if (used > 0) {
        memcpy(out, lo, (size_t)(n + 1) * (n + 1) * sizeof(double));
        bits_merge(z, z->chain[0], out);
    }
    bits_close(z);
    return used;
}

/* `sweeps` sweeps of one block from any pair, in place, for the tests. */
int sixvertex_bits_sweeps(double *lo, double *hi, i64 n, double aa, double bb,
                          double cc, const double *fixed, const uint32_t *seed,
                          int seed_words, i64 block, int sweeps) {
    bits_t *z = bits_open(n, aa, bb, cc, fixed);
    if (!z) return -2;
    bits_start(z, lo, hi);
    bits_seed(z, seed, seed_words, block, FOR_CFTP);
    bits_sweeps(z, 0, sweeps);
    bits_merge(z, z->chain[0], lo);
    bits_merge(z, z->chain[1], hi);
    bits_close(z);
    return 0;
}

/* The Markov chain itself, forward from any configuration, for looking at.
 * Any positive weights: the heat bath does not need the order. `at` counts the
 * sweeps already made with this seed, so a run does not depend on how it is
 * cut into calls. Returns 0, or -2. */
int sixvertex_bits_chain(double *H, i64 n, double aa, double bb, double cc,
                         const double *fixed, const uint32_t *seed,
                         int seed_words, i64 at, i64 count) {
    bits_t *z = bits_open(n, aa, bb, cc, fixed);
    if (!z) return -2;
    z->chains = 1;
    const int skip = (int)(at % BLOCK);
    if (skip && count > 0) {             /* pass over the numbers used before */
        bits_seed(z, seed, seed_words, at / BLOCK, FOR_CHAIN);
        bits_sweeps(z, 0, skip);
    }
    bits_split(z, H, z->chain[0]);
    for (const i64 end = at + count; at < end;) {
        const int t0 = (int)(at % BLOCK);
        const int t1 = end - at < BLOCK - t0 ? t0 + (int)(end - at) : BLOCK;
        if (!t0) bits_seed(z, seed, seed_words, at / BLOCK, FOR_CHAIN);
        bits_sweeps(z, t0, t1);
        at += t1 - t0;
    }
    bits_merge(z, z->chain[0], H);
    bits_close(z);
    return 0;
}

/* ------------------------------------------------ Delta = 0: shuffling ----
 *
 * Domino shuffling of the Aztec diamond, written on the heights alone.
 *
 * A tiling of the diamond of order k is a pair of compatible configurations
 * of the square, H of size k and G of size k + 1, with a height of G over the
 * middle of every face of H (Elkies, Kuperberg, Larsen and Propp). With the
 * corners of the face called tl, tr, bl, br, compatible means
 *      G is tl or tl + 2, br or br + 2, tr - 1 or tr + 1, bl - 1 or bl + 1,
 * which leaves
 *      tl != br:                one value, tr + 1
 *      tr = bl = tl + 1:        two values, tl and tl + 2
 *      otherwise:               one value, tl.
 * So H has 2^(its c vertices of the second kind) partners. If H follows the
 * law with weight 2 for each of those and each two-way choice is a fair coin,
 * a given G comes with probability proportional to the number of its H's,
 * and that is again the law with Delta = 0, one size up. Starting from the
 * empty square, n steps give a sample of size n. With a coin that takes
 * tl + 2 with probability a1 a2 / c1 c2 the same holds for all weights with
 * a1 a2 + b1 b2 = c1 c2. tests/test_bits.py carries the exact law through a
 * step, and compares.
 *
 * On the bits: heights at (i, j) have the parity of i + j. Let Y be the bit
 * of the height tr + 1, or bl + 1, which is that of tr if i + j is odd at G
 * and its complement if even. Then tr = tl + 1 exactly if Y differs from the
 * bit of tl.
 */

static void shuffle_rim(uint32_t *X, i64 k, i64 words, i64 S) {
    /* G(i, 0) = i, G(0, j) = j, G(k, j) = k - j, G(i, k) = k - i */
    uint32_t *first = X + PAD, *last = X + (k >> 5) * S + PAD;
    const uint32_t bit = 1u << (k & 31);
    for (i64 i = 0; i <= k; ++i) {
        first[i] = (first[i] & ~1u) | (uint32_t)((i >> 1) & 1);
        last[i] = (last[i] & ~bit) | ((uint32_t)(((k - i) >> 1) & 1) << (k & 31));
    }
    /* j >> 1 & 1 is 0011 0011 ..., and (k - j) >> 1 & 1 the same shifted */
    uint32_t down = 0;
    for (int j = 0; j < 32; ++j) down |= (uint32_t)(((k - j) >> 1) & 1) << j;
    for (i64 w = 0; w < words; ++w) {
        X[w * S + PAD] = 0xccccccccu;
        X[w * S + PAD + k] = down;
    }
}

/* One sample of size n with coin p; heights to out. Rows are handled sixteen
 * at a time whatever the width, so that each uses the same random numbers. */
int sixvertex_shuffle_sample(i64 n, double p, const uint32_t *seed,
                             int seed_words, double *out) {
    if (n < 1 || n >= (1 << 20) || !(p >= 0.0) || !(p <= 1.0)) return -2;
    bits_t z = {0};                      /* only its random numbers */
    z.n = n;
    z.rows = z.busy_rows = n / 2 + 16;   /* two parities: n + 32 rows */
    z.stride = ((z.rows + 15) & ~(i64)15) + 2 * PAD;
    const i64 words = n / 32 + 1, S = ((n + 1 + 15) & ~(i64)15) + 2 * PAD;
    const size_t cells = (size_t)((words + 1) * S);
    uint32_t *A = calloc(cells, 4), *B = calloc(cells, 4);
    uint32_t *rng = calloc((size_t)(3 * S), 4);
    z.rng = calloc((size_t)(6 * z.stride), 4);
    if (!A || !B || !rng || !z.rng) {
        free(A); free(B); free(rng); free(z.rng);
        return -2;
    }
    bits_seed(&z, seed, seed_words, 0, FOR_SHUFFLE);
    for (i64 r = 0; r < S - 2 * PAD; ++r)
        for (int k = 0; k < 3; ++k)
            rng[k * S + r] = z.rng[((r & 1) * 3 + k) * z.stride + (r >> 1)];
    const int fair = p > 0.5 - 1e-12 && p < 0.5 + 1e-12;      /* sqrt(2)^2 */
    bits_level(&z, 0, p);
    uint32_t *ga = rng, *gb = rng + S, *gc = gb + S, count = z.count;
    /* a word of zeros before the first, for the carry */
    uint32_t *H = A + S, *G = B + S;
    uint32_t odd[16];                    /* 1 where i + j is odd */
    for (int r = 0; r < 16; ++r) odd[r] = (r & 1) ? 0x55555555u : 0xaaaaaaaau;

    for (i64 k = 1; k <= n; ++k) {       /* G of size k from H of size k - 1 */
        const i64 w1 = (k - 1) >> 5;     /* sites 1 .. k - 1 are inside */
        for (i64 w = 0; w <= w1; ++w) {
            const uint32_t from = count;
            for (i64 r = 0; r < k; r += 16)
                for (int l = 0; l < 16; l += BV_LANES) {
                    count = from;
                    const i64 i = r + l;
                    bv ra = bv_load(ga + i), rb = bv_load(gb + i), rc = bv_load(gc + i);
                    const uint32_t *h = H + w * S + PAD + i;
                    const bv tr = bv_load(h - 1), br = bv_load(h);
                    const bv tl = (tr << 1) | (bv_load(h - 1 - S) >> 31);
                    const bv bl = (br << 1) | (bv_load(h - S) >> 31);
                    const bv even = ~bv_load(odd + l);
                    const bv yr = tr ^ even, yl = bl ^ even;
                    const bv two = ~(tl ^ br) & (yr ^ tl) & (yl ^ tl);
                    bv up;
                    if (fair) {
                        DRAW(up);
                    } else {
                        bv open = ~(bv){0};
                        up = (bv){0};
                        for (int b = 0; b < PLANES; ++b) {
                            bv R;
                            DRAW(R);
                            if (z.plane[0][b]) { up |= open & ~R; open &= R; }
                            else                 open &= ~R;
                        }
                        open &= two;
                        if (__builtin_expect(bv_any(open), 0))
                            for (int q = 0; q < BV_LANES; ++q)
                                for (uint32_t m = open[q]; m; m &= m - 1) {
                                    const int b = __builtin_ctz(m);
                                    if (z.sure[0] || bits_rest(&z, (uint32_t)k, i + q,
                                                  32 * w + b) < z.rest[0])
                                        up[q] |= 1u << b;
                                }
                    }
                    bv_store(ga + i, ra); bv_store(gb + i, rb); bv_store(gc + i, rc);
                    const bv ne = tl ^ br;
                    bv_store(G + w * S + PAD + i,
                             (ne & yr) | (~ne & (tl ^ (two & up))));
                }
        }
        shuffle_rim(G, k, (k >> 5) + 1, S);
        uint32_t *t = H; H = G; G = t;
    }

    for (i64 i = 0; i <= n; ++i) {
        i64 h = i;
        out[i * (n + 1)] = (double)h;
        for (i64 j = 1; j <= n; ++j) {
            const i64 bit = (H[(j >> 5) * S + PAD + i] >> (j & 31)) & 1;
            h += (((h + 1) >> 1) & 1) == bit ? 1 : -1;
            out[i * (n + 1) + j] = (double)h;
        }
    }
    free(A); free(B); free(rng); free(z.rng);
    return 0;
}
