/* The browser build of the exact samplers.
 *
 * It INCLUDES the C the server runs rather than restating it, so a seed gives
 * the same sample in the browser, on the server and in the Python package.
 * All that is added is what a page needs and libc would have supplied: an
 * allocator, three string functions, a 128-bit multiply, and an entry point
 * that runs a bounded number of sweeps, so that progress can be reported.
 *
 * Build with ./build.sh; the result, static/exact.wasm, is committed because
 * the host that serves it has no reason to own a WebAssembly toolchain.
 */
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* --- what libc would have supplied ---------------------------------------- */

extern unsigned char __heap_base;
static size_t heap_at;

/* A bump allocator. free() does nothing: vt_reset() releases everything at
 * once, and every caller below is a call that ends. */
void *malloc(size_t n) {
    if (!heap_at) heap_at = (size_t)&__heap_base;
    const size_t p = (heap_at + 63) & ~(size_t)63;
    if (n > (size_t)-1 - p - 65536) return NULL;
    const size_t need = (p + n + 65535) >> 16, have = __builtin_wasm_memory_size(0);
    if (need > have && __builtin_wasm_memory_grow(0, need - have) == (size_t)-1)
        return NULL;
    heap_at = p + n;
    return (void *)p;
}
void *memset(void *d, int c, size_t n) { return __builtin_memset(d, c, n); }
void *memcpy(void *d, const void *s, size_t n) { return __builtin_memcpy(d, s, n); }
void *calloc(size_t n, size_t m) {
    void *p = malloc(n * m);
    return p ? memset(p, 0, n * m) : NULL;
}
void free(void *p) { (void)p; }
int memcmp(const void *a, const void *b, size_t n) {
    const unsigned char *x = a, *y = b;
    for (; n >= 8; n -= 8, x += 8, y += 8) {
        uint64_t u, v;
        __builtin_memcpy(&u, x, 8); __builtin_memcpy(&v, y, 8);
        if (u != v) break;
    }
    for (; n; --n, ++x, ++y) if (*x != *y) return *x < *y ? -1 : 1;
    return 0;
}

/* clang calls this for unsigned __int128 multiplication; it lives in
 * compiler-rt, which a freestanding build does not link. */
__int128 __multi3(__int128 a, __int128 b) {
    const uint64_t al = (uint64_t)a, bl = (uint64_t)b;
    const uint64_t ah = (uint64_t)((unsigned __int128)a >> 64),
                   bh = (uint64_t)((unsigned __int128)b >> 64);
    const uint64_t a0 = (uint32_t)al, a1 = al >> 32,
                   b0 = (uint32_t)bl, b1 = bl >> 32;
    const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + (uint32_t)p01 + (uint32_t)p10;
    const uint64_t lo = (mid << 32) | (uint32_t)p00;
    const uint64_t hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32)
                      + al * bh + ah * bl;
    return (__int128)(((unsigned __int128)hi << 64) | lo);
}

/* --- the samplers themselves ---------------------------------------------- */

#include "../sixvertex/_sweep2.c"
#include "lazy.c"
#include "../sixvertex/_loops.c"        /* which includes _bits.c */
#define PCG_MULT aztec_PCG_MULT         /* both files define these two */
#define pcg_out  aztec_pcg_out
#include "../sixvertex/_aztec.c"

#define EXPORT(name) __attribute__((export_name(#name)))

/* What was allocated before vt_keep(1) survives vt_reset, until vt_keep(0). */
static size_t heap_floor;
EXPORT(vt_reset) void vt_reset(void) { heap_at = heap_floor; }
EXPORT(vt_keep) void vt_keep(int on) { heap_floor = on ? heap_at : 0; }
EXPORT(vt_alloc) void *vt_alloc(size_t n) { return malloc(n); }

EXPORT(vt_build_pu) void vt_build_pu(const double *tbl, double *pu) {
    sixvertex_build_pu(tbl, pu);
}

/* Sweeps k = k_from, k_from - 1, ..., k_from - count + 1 of the coupled pair,
 * in place. fixed, if not null, is nonzero at the corners that must not move,
 * beyond the rim of the square, which never does. seed is the master seed as uint32 words, as numpy splits it.
 * Returns 0, or -2 if memory ran out. Scratch is released on return. */
EXPORT(vt_sweeps) int vt_sweeps(double *lo, double *hi, const double *pu,
                                int n, const uint32_t *seed, int seed_words,
                                int k_from, int count, const double *fixed) {
    const size_t mark = heap_at;
    uint64_t *sched = malloc((size_t)count * 32);
    if (!sched) return -2;
    fill_schedule_from(seed, seed_words, k_from, count, sched);
    const i64 rc = sixvertex_run_lazy(lo, hi, pu, n, count, sched, 64, fixed);
    heap_at = mark;
    return rc == -2 ? -2 : 0;
}

#ifdef VT_THREADS
#include "team.c"
#endif

/* The bit sampler (sixvertex/_bits.c), a piece at a time: open once, start
 * for each attempt, run blocks, and write the sample over a copy of lo. */
EXPORT(vt_bits_open) bits_t *vt_bits_open(int n, double aa, double bb,
                                          double cc, const double *fixed) {
    return bits_open(n, aa, bb, cc, fixed);
}
EXPORT(vt_bits_start) void vt_bits_start(bits_t *z, const double *lo,
                                         const double *hi) {
    bits_start(z, lo, hi);
}
/* Returns 1 once the chains have met. */
EXPORT(vt_bits_run) int vt_bits_run(bits_t *z, const uint32_t *seed,
                                    int seed_words, int from, int count) {
#ifdef VT_THREADS
    team_run(z, seed, seed_words, from, count);
#else
    bits_run(z, seed, seed_words, from, count);
#endif
    return z->chains == 1;
}
/* For Segment in static/exact-worker.js: up to MOST_CHAINS at once, on the
 * same random numbers. Where chain c is, or 0; */
EXPORT(vt_bits_chain) uint32_t *vt_bits_chain(bits_t *z, int c) {
    if (!z->chain[c]) z->chain[c] = calloc(z->cells, 4);
    return z->chain[c];
}
/* chain c from heights; */
EXPORT(vt_bits_put) void vt_bits_put(bits_t *z, int c, const double *H) {
    bits_split(z, H, z->chain[c]);
}
/* and how many to run. */
EXPORT(vt_bits_chains) void vt_bits_chains(bits_t *z, int count) {
    z->chains = count;
}
/* For static/gpu-worker.js, which runs the sweeps elsewhere: where the arrays
 * are and what the weights came to. */
EXPORT(vt_bits_look) void vt_bits_look(const bits_t *z, uint32_t *out) {
    const uint32_t head[] = {
        (uint32_t)z->words, (uint32_t)z->stride, (uint32_t)z->busy_words,
        (uint32_t)z->busy_rows, (uint32_t)z->parity, (uint32_t)z->coin,
        (uint32_t)(uintptr_t)z->chain[0], (uint32_t)(uintptr_t)z->chain[1],
        (uint32_t)(uintptr_t)z->free_, PAD, PLANES, BLOCK};
    memcpy(out, head, sizeof head);
    out += sizeof head / sizeof *head;
    for (int k = 0; k < 4; ++k) {
        uint32_t bits = 0;
        for (int b = 0; b < PLANES; ++b) bits |= (uint32_t)z->plane[k][b] << b;
        *out++ = bits;
        *out++ = (uint32_t)z->rest[k];
        *out++ = (uint32_t)(z->rest[k] >> 32);
        *out++ = (uint32_t)(z->sure[k] | z->flip[k] << 1);
    }
}
/* What bits_seed starts a block's generators from: 8 words for each of the
 * blocks from, from - 1, ... */
EXPORT(vt_bits_words) void vt_bits_words(const uint32_t *seed, int seed_words,
                                         int from, int count, uint32_t *out) {
    for (int b = from; b > from - count; --b, out += 8) {
        uint64_t w4[4];
        bits_block_words(seed, seed_words, b, FOR_CFTP, w4);
        memcpy(out, w4, 32);
    }
}
EXPORT(vt_bits_result) void vt_bits_result(const bits_t *z, double *lo) {
    bits_merge(z, z->chain[0], lo);
}

/* Shuffling, for a1 a2 + b1 b2 = c1 c2. p = a1 a2 / c1 c2. */
EXPORT(vt_shuffle) int vt_shuffle(int n, double p, const uint32_t *seed,
                                  int seed_words, double *out) {
    const size_t mark = heap_at;
    const int rc = sixvertex_shuffle_sample(n, p, seed, seed_words, out);
    heap_at = mark;
    return rc;
}

/* Approximate samples (sixvertex/_loops.c), a step at a time. */
EXPORT(vt_grow_open) loops_t *vt_grow_open(int n, double aa, double bb, double cc,
                                           const uint32_t *seed, int seed_words,
                                           int program) {
    int why;
    return loops_open(n, aa, bb, cc, seed, seed_words, program, &why);
}
/* 1 when done, 0 if not yet, -2 if out of memory. What a size used for its
 * flips is not given back until the end; all sizes together take little more
 * than the last. */
EXPORT(vt_grow_go) int vt_grow_go(loops_t *s) { return loops_go(s); }
EXPORT(vt_grow_share) double vt_grow_share(const loops_t *s) { return loops_share(s); }
EXPORT(vt_grow_heights) const int32_t *vt_grow_heights(const loops_t *s) { return s->H; }

/* More samples from an exact one: heights as int32, in and out. */
EXPORT(vt_run_open) loops_run *vt_run_open(const int32_t *H, int n, double aa,
                                           double bb, double cc,
                                           const uint32_t *seed, int seed_words) {
    return loops_run_open(H, n, aa, bb, cc, seed, seed_words);
}
EXPORT(vt_run_go) const int32_t *vt_run_go(loops_run *s, int steps) {
    loops_run_go(s, steps);
    return s->H;
}

/* The live chain: `count` sweeps on H, after `at` earlier ones. */
EXPORT(vt_chain) int vt_chain(double *H, int n, double aa, double bb, double cc,
                              const uint32_t *seed, int at, int count) {
    const size_t mark = heap_at;
    const int rc = sixvertex_bits_chain(H, n, aa, bb, cc, NULL, seed, 1, at, count);
    heap_at = mark;
    return rc;
}
/* The same for a page that draws every few sweeps: heights as the page keeps
 * them, and kept from one call to the next what does not depend on them, above
 * all where the generators are. vt_chain has to begin the block of BLOCK sweeps
 * again to find that. */
typedef struct { bits_t *z; uint32_t seed; int at; } live_t;
EXPORT(vt_live_open) live_t *vt_live_open(int n, double aa, double bb, double cc) {
    live_t *s = malloc(sizeof *s);
    if (!s || !(s->z = bits_open(n, aa, bb, cc, NULL))) return NULL;
    s->z->chains = 1;
    s->at = -1;
    return s;
}
EXPORT(vt_live_go) void vt_live_go(live_t *s, int16_t *H, uint32_t seed,
                                   int at, int count) {
    bits_t *z = s->z;
    if (at % BLOCK && (s->at != at || s->seed != seed)) {
        bits_seed(z, &seed, 1, at / BLOCK, FOR_CHAIN);
        bits_sweeps(z, 0, at % BLOCK);          /* of whatever is there */
    }
    const int n = (int)z->n, W = n / 64 + 1;
    const size_t m = (size_t)n + 1;
    uint32_t *X = z->chain[0];
    z->parity = H[0] & 1;
    for (int i = 0; i <= n; ++i) {
        const int16_t *h = H + i * m;
        for (int w = 0; w < W; ++w) {
            const int most = n + 1 - 64 * w < 64 ? n + 1 - 64 * w : 64;
            uint32_t two[2] = {0, 0};
            for (int b = 0; b < most; ++b)
                two[b & 1] |= (uint32_t)((h[64 * w + b] >> 1) & 1) << (b >> 1);
            X[bits_at(z, i & 1, 0, w) + (i >> 1)] = two[0];
            X[bits_at(z, i & 1, 1, w) + (i >> 1)] = two[1];
        }
    }
    for (const int end = at + count; at < end;) {
        const int t0 = at % BLOCK;
        const int t1 = end - at < BLOCK - t0 ? t0 + end - at : BLOCK;
        if (!t0) bits_seed(z, &seed, 1, at / BLOCK, FOR_CHAIN);
        bits_sweeps(z, t0, t1);
        at += t1 - t0;
    }
    s->at = at;
    s->seed = seed;
    for (int i = 1; i < n; ++i) {
        int16_t *h = H + i * m, now = h[0];
        for (int w = 0; w < W; ++w) {
            const u64 x = loops_spread(X[bits_at(z, i & 1, 0, w) + (i >> 1)])
                        | loops_spread(X[bits_at(z, i & 1, 1, w) + (i >> 1)]) << 1;
            const int most = n + 1 - 64 * w < 64 ? n + 1 - 64 * w : 64;
            for (int b = w ? 0 : 1; b < most; ++b) {
                /* up if the bit is that of the height above */
                const int16_t up = (int16_t)(now + 1);
                now = (int16_t)(up - 2 * (((up >> 1) ^ (int)(x >> b)) & 1));
                h[64 * w + b] = now;
            }
        }
    }
}

#include "sequential.c"
#include "tally.c"
#include "stochastic.c"

/* The first `count` doubles of numpy's default_rng(seed).random(). */
EXPORT(vt_uniforms) void vt_uniforms(const uint32_t *seed, int seed_words,
                                     int count, double *out) {
    uint32_t pool[4];
    uint64_t w4[4];
    u128 st, inc;
    ss_mix_entropy(pool, seed, seed_words);
    ss_state4(pool, w4);
    ss_pcg_seed(w4, &st, &inc);
    for (int k = 0; k < count; ++k) {
        st = st * PCG_MULT + inc;
        out[k] = (double)(pcg_out(st) >> 11) * (1.0 / 9007199254740992.0);
    }
}

/* One sample at Delta = 0. out holds (n+1)^2 int64 heights. */
EXPORT(vt_aztec) int vt_aztec(int n, uint64_t seed, uint64_t seed_top,
                              double p_h, int64_t *out) {
    const size_t mark = heap_at;
    int8_t *grid = malloc((size_t)(2 * n + 2) * (2 * n + 2));
    int rc = grid ? aztec_sample_many(n, 1, grid, seed, seed_top, 0, 1,
                                      p_h, NULL) : -4;
    if (!rc) rc = aztec_push_forward(n, grid, out);
    heap_at = mark;
    return rc;
}
