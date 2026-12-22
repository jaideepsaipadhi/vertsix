/* Vectorised two-core CFTP inner loop.
 *
 * Same contract as _sweep.c: BIT-FOR-BIT identity with _sweep() in
 * cftp_exact.py. Everything in that file's header about multiplication order,
 * the fmax(tot, 1e-300) corner and -ffp-contract=off applies here unchanged and
 * for the same reasons -- the face arithmetic in sixvertex_build_pu is copied
 * from it character for character.
 *
 * MEASURED BASELINE, which every claim below is relative to: n = 128, one
 * chain, Delta = -3, in the steady state reached after ~2000 sweeps (NOT from
 * the frozen start, where only 1% of sites are active instead of 33% and every
 * measurement is a fiction). The shipped tier cost 30 us to fill the random
 * field and 138 us per chain to sweep, so a coupled iteration cost
 * 30 + 2*138 = 306 us.
 *
 * ------------------------------------------------------------------
 * 1. SIXTEEN NEIGHBOURHOODS
 *
 * The update only ever touches a flippable site: one whose four von Neumann
 * neighbours N, S, E, W are all equal, to v say. Each diagonal neighbour is
 * adjacent to two of those four -- NW touches N and W -- and adjacent heights
 * differ by exactly one, so every diagonal is forced to v + 1 or v - 1. The 3x3
 * neighbourhood of a flippable site is therefore described completely by four
 * sign bits plus v.
 *
 * And v drops out: face_index reads only DIFFERENCES of neighbourhood values,
 * so translating the patch by v leaves all eight face indices alone, and
 * because heights are small integers held exactly in doubles that is true of
 * the floating-point values and not merely of the mathematics. So p_up is a
 * function of the four sign bits alone and takes at most SIXTEEN values, which
 * sixvertex_build_pu computes once per weight table from the canonical patch at
 * v = 0, by the same calls in the same order a site visit would perform.
 *
 * Per site this replaces eight table lookups, eight multiplications and the
 * thirty-two comparisons-with-branch inside eight face_index calls by four
 * comparisons and one load.
 *
 * 2. SPLITTING THE GRID BY COLUMN PARITY                 (the enabling step)
 *
 * The colour classes are (i % 2) * 2 + (j % 2), so a class walks every other
 * column and every neighbour it reads is at an odd offset from it. Laid out
 * flat that is stride-2 access throughout, which does not vectorise.
 *
 * Storing the even and odd columns as separate arrays -- A0[i][u] = H[i][2u],
 * A1[i][u] = H[i][2u+1] -- makes every access unit stride. The heights live
 * there as 32-bit integers rather than doubles, which is exact: a scan only
 * ever compares heights for equality and order and adds or subtracts one from
 * a small integer. Halving their width halves the bytes a scan loads and lets
 * the widest kernel do sixteen sites at a time instead of eight, worth 1.19x
 * on the driver. The random field stays double, because the one comparison
 * that does involve it -- rf < p_up -- must be the reference\'s comparison. A class whose
 * columns are even has its centres contiguous in A0, its W and E neighbours at
 * A1[i][u-1] and A1[i][u], and its diagonals at the same two offsets in rows
 * i-1 and i+1; a class whose columns are odd is the mirror image, reading
 * offsets u and u+1 of A0. Two patterns, both contiguous, which is what lets
 * the kernel below process four sites per instruction.
 *
 * The layout costs one split on entry and one merge on exit, each O(n^2) once
 * per attempt rather than per sweep, and nothing else. By itself it changes
 * nothing -- measured 29.5 us against the flat scan's 27.8 us at n = 64, i.e.
 * noise, confirming the scan was never memory-bound.
 *
 * 3. FOUR SITES AT A TIME                            (138 us -> 16 us)
 *
 * With the layout above the whole update vectorises: load the four von Neumann
 * neighbours, AND three equality compares into a flippability mask, skip the
 * group entirely if no lane survives, build the four-bit pattern per lane from
 * four more compares, gather p_up for the four patterns at once, compare
 * against the random field, blend v+1 against v-1, and store under the
 * flippability mask so untouched sites are not even written.
 *
 * This is exact by construction and not merely close. The only arithmetic the
 * scan performs is equality and ordering comparisons on heights, and v +- 1 on
 * small integers held exactly in doubles. There is no rounding anywhere in it
 * -- all the rounding lives in sixvertex_build_pu, which is scalar and runs
 * once per weight table. So widening the scan cannot perturb a result, and a
 * test pins the vector path, the scalar split path and the flat class-by-class
 * path against each other over a full run.
 *
 * Measured per chain: 88.2 -> 15.9 us at n = 128, 29.5 -> 4.8 us at n = 64.
 *
 * 4. THE LOOP, AND THE FILL                           (20.9 us -> 18.3 us)
 *
 * The shipped tier returned to Python once per sweep to build a SeedSequence, a
 * Generator and an (n+1)^2 array, then made two ctypes calls. Here Python
 * precomputes the seeded PCG64 state for every sweep of the attempt in one pass
 * and hands over the whole schedule, so the k-loop runs entirely in C and
 * allocates nothing per sweep.
 *
 * Once the scan was vectorised the fill became the larger term, so it is
 * vectorised too: see the block above fill_split_range. It stays numpy's own
 * PCG64 stream -- leaving it would invalidate every recorded seed -- and a test
 * checks the result against rng.random on raw bit patterns.
 *
 * 5. STOPPING THE SECOND CHAIN EARLY
 *
 * CFTP runs from -T to 0 with T at least the coalescence time, so the chains
 * typically meet before 0 and the remaining sweeps advance two identical
 * copies. Once they agree they stay equal -- same randomness, same
 * deterministic update -- so the second chain is dropped and copied back at the
 * end. Equality is checked every check_every sweeps, by memcmp, which is safe
 * in the strict direction: identical bits imply equal values (no NaN arises),
 * while a hypothetical -0.0 against 0.0 would merely fail to notice a
 * coalescence and cost speed, never claim a false one. The padding columns of
 * the parity arrays are zeroed once and never written -- the masked store stays
 * inside [u0, u1] -- so they compare equal and do not disturb this. Python
 * still decides the attempt with its own np.array_equal.
 *
 * ------------------------------------------------------------------
 * TWO THINGS THIS FILE DELIBERATELY DOES NOT DO, both of them measured.
 *
 * A PERSISTENT ACTIVE SET. Keeping the flippable sites in incrementally
 * repaired per-class lists, so inactive sites are never visited, measured 5x
 * SLOWER. It was aimed at the wrong number: the active fraction in the steady
 * state is 14-40%, not the 2% a frozen-start probe suggests, so skipping
 * inactive sites was never worth more than a few percent -- and the scattered
 * visit order it produces forces a jump into the PCG stream per site, about 128
 * squarings of a 128-bit integer each.
 *
 * A BRANCHLESS SCALAR SCAN. Computing both outcomes and selecting, to kill the
 * flippability branch, measured 1.4-1.75x slower (0.70x at n = 64, 0.57x at
 * n = 192): the branch predicts well and the unconditional diagonal loads and
 * stores cost more than it does. The vector path gets the same effect honestly,
 * by testing four lanes at once and storing under a mask.
 *
 * A LAGGED WAVEFRONT was rejected once and is now in use; see the note on
 * scan_split_wave. It was worth nothing on the flat scalar layout and is worth
 * 1.08 to 1.15x now, because the scan has since become fast enough to be
 * limited by memory. Its first apparent 1.5x was spurious for a third reason
 * again -- a micro-benchmark that reused ONE random field for 400 sweeps,
 * which drives H to a near-fixed point where almost nothing flips. Every
 * number in this header comes from a harness that draws a fresh field each
 * sweep.
 *
 * A ROW HEAT-BATH -- replacing a whole row at once by a draw from its exact
 * conditional, which a forward-backward pass gives in O(n) because the row's
 * weight factorises over consecutive pairs -- was the one remaining idea that
 * could have changed the sweep COUNT rather than the cost of a sweep. It needs
 * a monotone coupling to be usable in CFTP at all; the sequential inverse-CDF
 * coupling (one uniform per site, left to right) turns out to have one, with
 * no violation over 21048 ordered environment pairs and 8.4M draws at n = 5,
 * at three weight points. But the sweeps it saves do not pay for themselves:
 * coalescence of the coupled extremal pair at Delta = -3, median of 3 seeds,
 * came to 1.0x the single-site count at n = 8 and 12, 2.0x at n = 16 and 24,
 * and 0.5x -- worse -- at n = 32, all inside the 2-4x spread across seeds that
 * the coalescence table reports. Against that, a row sweep does a DP with a
 * division per site and does not vectorise, so it would cost several times a
 * site sweep even written as well as this file is. Measured, not assumed, and
 * only after checking the coupling: without monotonicity there is no exact
 * sampler here at all, so that had to come first either way.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef _OPENMP
#include <unistd.h>     /* sysconf, for the core count when OpenMP is absent */
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

typedef long long i64;
typedef unsigned __int128 u128;

/* ---------------------------------------------------------------- PCG64 */

static const u128 PCG_MULT =
    (((u128)0x2360ed051fc65da4ULL) << 64) | 0x4385df649fccf645ULL;

static inline uint64_t pcg_out(u128 s) {
    uint64_t hi = (uint64_t)(s >> 64), lo = (uint64_t)s;
    uint64_t x = hi ^ lo;
    unsigned rot = (unsigned)(hi >> 58);
    return (x >> rot) | (x << ((-rot) & 63));
}

/* Advance the LCG by `delta` steps, in O(log delta). */
static u128 pcg_advance(u128 state, u128 inc, u128 delta) {
    u128 cur_mult = PCG_MULT, cur_plus = inc;
    u128 acc_mult = 1, acc_plus = 0;
    while (delta > 0) {
        if (delta & 1) {
            acc_mult *= cur_mult;
            acc_plus = acc_plus * cur_mult + cur_plus;
        }
        cur_plus = (cur_mult + 1) * cur_plus;
        cur_mult *= cur_mult;
        delta >>= 1;
    }
    return acc_mult * state + acc_plus;
}

/* ------------------------------------------------------- face weights */

static inline int face_index(double tl, double tr, double bl, double br) {
    int i = 0;
    if (bl - tl == 1.0) i += 8;
    if (tr - tl == 1.0) i += 4;
    if (br - bl == 1.0) i += 2;
    if (br - tr == 1.0) i += 1;
    return i;
}

static inline double four_faces(const double *tbl, double cen,
                                double NW, double N, double NE,
                                double W,            double E,
                                double SW, double S, double SE) {
    double acc = 1.0;
    acc *= tbl[face_index(NW,  N,   W,   cen)];
    acc *= tbl[face_index(N,   NE,  cen, E  )];
    acc *= tbl[face_index(W,   cen, SW,  S  )];
    acc *= tbl[face_index(cen, E,   S,   SE )];
    return acc;
}

/* p_up for each of the sixteen diagonal sign patterns: bit 3 is NW, bit 2 NE,
 * bit 1 SW, bit 0 SE, a set bit meaning v + 1. The ONLY rounding in this
 * file. */
void sixvertex_build_pu(const double *tbl, double *pu_out) {
    for (int m = 0; m < 16; ++m) {
        const double NW = (m & 8) ? 1.0 : -1.0;
        const double NE = (m & 4) ? 1.0 : -1.0;
        const double SW = (m & 2) ? 1.0 : -1.0;
        const double SE = (m & 1) ? 1.0 : -1.0;
        const double N = 0.0, S = 0.0, E = 0.0, W = 0.0;

        const double wu = four_faces(tbl,  1.0, NW, N, NE, W, E, SW, S, SE);
        const double wd = four_faces(tbl, -1.0, NW, N, NE, W, E, SW, S, SE);

        const double tot = wu + wd;
        pu_out[m] = (tot > 0.0) ? (wu / fmax(tot, 1e-300)) : 0.5;
    }
}


/* ------------------------------------------------ numpy SeedSequence ----
 *
 * The driver needs the seeded PCG64 state for every sweep of an attempt, and
 * the reference defines it as SeedSequence([master_seed, k]) then PCG64. Built
 * in Python that cost 7.15 us per sweep -- 20% of a run at n = 128 -- almost
 * all of it object overhead rather than arithmetic: profiling showed numpy's
 * errstate context manager, an RLock and an abc isinstance check being created
 * once per sweep. The mixing itself is a few dozen 32-bit operations.
 *
 * So it is done here. This is a reimplementation of numpy's algorithm, which
 * numpy documents as stream-stable, and it is pinned to numpy's own output by
 * a test over a spread of seeds and k -- including multi-word seeds and zero.
 * If numpy ever did change it, that test fails loudly rather than this tier
 * drifting quietly away from _rand_field.
 */

#define SS_XSHIFT 16
static const uint32_t SS_INIT_A = 0x43b0d7e5u, SS_MULT_A = 0x931e8875u;
static const uint32_t SS_INIT_B = 0x8b51f9ddu, SS_MULT_B = 0x58f38dedu;
static const uint32_t SS_MIX_L  = 0xca01f9ddu, SS_MIX_R  = 0x4973f715u;

static inline uint32_t ss_hashmix(uint32_t value, uint32_t *hc) {
    value ^= *hc;
    *hc *= SS_MULT_A;
    value *= *hc;
    value ^= value >> SS_XSHIFT;
    return value;
}

static inline uint32_t ss_mix(uint32_t x, uint32_t y) {
    uint32_t r = SS_MIX_L * x - SS_MIX_R * y;
    r ^= r >> SS_XSHIFT;
    return r;
}

/* The four-word pool, from the assembled entropy. */
static void ss_mix_entropy(uint32_t *pool, const uint32_t *ent, int nent) {
    uint32_t hc = SS_INIT_A;
    for (int i = 0; i < 4; ++i)
        pool[i] = ss_hashmix(i < nent ? ent[i] : 0u, &hc);
    for (int src = 0; src < 4; ++src)
        for (int dst = 0; dst < 4; ++dst)
            if (src != dst)
                pool[dst] = ss_mix(pool[dst], ss_hashmix(pool[src], &hc));
    for (int src = 4; src < nent; ++src)
        for (int dst = 0; dst < 4; ++dst)
            pool[dst] = ss_mix(pool[dst], ss_hashmix(ent[src], &hc));
}

/* generate_state(4, uint64) == eight uint32 words, paired little-endian. */
static void ss_state4(const uint32_t *pool, uint64_t *w4) {
    uint32_t hc = SS_INIT_B, o[8];
    for (int i = 0; i < 8; ++i) {
        uint32_t v = pool[i & 3];
        v ^= hc;
        hc *= SS_MULT_B;
        v *= hc;
        v ^= v >> SS_XSHIFT;
        o[i] = v;
    }
    for (int i = 0; i < 4; ++i)
        w4[i] = (((uint64_t)o[2 * i + 1]) << 32) | o[2 * i];
}

/* pcg64_srandom_r: state starts at 0, is stepped, gets the seed added, and is
 * stepped again; the increment is the sequence selector shifted up with its
 * low bit set. */
static void ss_pcg_seed(const uint64_t *w4, u128 *state, u128 *inc) {
    const u128 seed = (((u128)w4[0]) << 64) | w4[1];
    const u128 seq  = (((u128)w4[2]) << 64) | w4[3];
    *inc = (seq << 1) | (u128)1;
    *state = 0;
    *state = *state * PCG_MULT + *inc;
    *state += seed;
    *state = *state * PCG_MULT + *inc;
}

/* Fill the driver's schedule for `count` sweeps k = k_from, k_from-1, ... The
 * browser build runs an attempt in pieces; everyone else takes k = T, ..., 1.
 *
 * ms_words is the master seed already coerced to little-endian uint32 words
 * the way numpy coerces an integer (at least one word, so zero contributes
 * one). k's own words are appended here, which is what makes the entropy
 * SeedSequence([master_seed, k]). out holds four uint64 per sweep: state
 * high, state low, increment high, increment low. */
static void fill_schedule_from(const uint32_t *ms_words, int n_ms, i64 k_from,
                               i64 count, uint64_t *out) {
    uint32_t ent[20];
    if (n_ms > 16) n_ms = 16;            /* far beyond any real seed */
    for (int i = 0; i < n_ms; ++i) ent[i] = ms_words[i];
    for (i64 t = 0; t < count; ++t) {
        const uint64_t k = (uint64_t)(k_from - t);
        int n = n_ms;
        ent[n++] = (uint32_t)k;                      /* k >= 1, so never 0 */
        if (k >> 32) ent[n++] = (uint32_t)(k >> 32);
        uint32_t pool[4];
        uint64_t w4[4];
        u128 st, inc;
        ss_mix_entropy(pool, ent, n);
        ss_state4(pool, w4);
        ss_pcg_seed(w4, &st, &inc);
        out[4 * t + 0] = (uint64_t)(st >> 64);
        out[4 * t + 1] = (uint64_t)st;
        out[4 * t + 2] = (uint64_t)(inc >> 64);
        out[4 * t + 3] = (uint64_t)inc;
    }
}

void sixvertex_fill_schedule(const uint32_t *ms_words, int n_ms, i64 T,
                             uint64_t *out) {
    fill_schedule_from(ms_words, n_ms, T, T, out);
}

/* ------------------------------------------------ flat reference scan */

/* The flat, stride-2, class-by-class sweep: a direct transcription of
 * _sweep(), kept so tests can pin the fast paths against something that
 * obviously matches the reference. Not used by the driver. */
static inline void flat_row(double *H, const double *pu, i64 n,
                            const double *rf, i64 i, i64 j0) {
    const i64 size = n + 1, base = i * size;
    const double *row = H + base, *rowN = row - size, *rowS = row + size;
    for (i64 j = j0; j <= n - 1; j += 2) {
        const double N = rowN[j], S = rowS[j];
        const double W = row[j - 1], E = row[j + 1];
        /* Flippability. This looks like a pure optimisation and is not; see
         * the long note in _sweep.c. At b1 = b2 = 0 the valid branch of a
         * non-flippable site also scores 0, tot falls to 0, and the 0.5
         * tie-break would overwrite the site at random -- 145 corrupted sites
         * in one sweep at n = 16, at weights this sampler accepts. It is also
         * what licenses the sixteen-entry table: away from a flippable site
         * the diagonals are not confined to v +- 1. */
        if (!(N == S && S == E && E == W)) continue;
        const double v = N;
        const int m = (((int)(rowN[j - 1] > v)) << 3)
                    | (((int)(rowN[j + 1] > v)) << 2)
                    | (((int)(rowS[j - 1] > v)) << 1)
                    |  ((int)(rowS[j + 1] > v));
        H[base + j] = (rf[base + j] < pu[m]) ? v + 1.0 : v - 1.0;
    }
}

void sixvertex_scan_flat(double *H, const double *pu, i64 n, const double *rf) {
    for (int c = 0; c < 4; ++c) {
        const i64 i0 = (c & 2) ? 1 : 2;
        const i64 j0 = (c & 1) ? 1 : 2;
        for (i64 i = i0; i <= n - 1; i += 2)
            flat_row(H, pu, n, rf, i, j0);
    }
}

/* ------------------------------------------------- parity-split layout */

/* Row stride of each parity array: half the columns, plus slack so that a
 * wide load starting at the last site cannot run off the end. Sized for the
 * widest kernel here (eight doubles), not the narrowest. */
i64 sixvertex_row_stride(i64 n) { return (n / 2) + 16; }

void sixvertex_split(const double *H, i64 n, int32_t *A0, int32_t *A1) {
    const i64 size = n + 1, Wp = sixvertex_row_stride(n);
    for (i64 i = 0; i < size; ++i)
        for (i64 j = 0; j < size; ++j)
            ((j & 1) ? A1 : A0)[i * Wp + (j >> 1)] =
                (int32_t)H[i * size + j];
}

/* The same rearrangement for a double array. Only the random field needs it,
 * and only in sixvertex_scan_split_flat, which takes a flat field so that
 * tests can hand it exactly what the numpy reference consumed. */
static void split_doubles(const double *F, i64 n, double *R0, double *R1) {
    const i64 size = n + 1, Wp = sixvertex_row_stride(n);
    for (i64 i = 0; i < size; ++i)
        for (i64 j = 0; j < size; ++j)
            ((j & 1) ? R1 : R0)[i * Wp + (j >> 1)] = F[i * size + j];
}

void sixvertex_merge(double *H, i64 n, const int32_t *A0, const int32_t *A1) {
    const i64 size = n + 1, Wp = sixvertex_row_stride(n);
    for (i64 i = 0; i < size; ++i)
        for (i64 j = 0; j < size; ++j)
            H[i * size + j] =
                (double)((j & 1) ? A1 : A0)[i * Wp + (j >> 1)];
}

/* Generate part of the sweep's random field straight into the split layout, so
 * the scan never pays for a rearrangement. Values are produced in flat index
 * order -- the order numpy produces them -- and land in two sequential streams.
 *
 * FOUR INTERLEAVED SUB-STREAMS. Stepping an LCG is one 128-bit multiply-add
 * whose input is its own previous output, so a plain loop runs at the LATENCY
 * of that multiply, not its throughput: measured 6 cycles per double, where the
 * multiply itself is about 5. Four cursors four apart, each advancing by M^4,
 * are mutually independent and let the multiplier pipeline.
 *
 * This is the same stream, not four streams: cursor r emits exactly the
 * indices congruent to r, and M^4 with its matching increment is the exact
 * four-step composition of the recurrence, so every value is numpy's value for
 * its own index. The tail falls back to single stepping.
 *
 * STATIC OUTPUT ADDRESSING. Interleaving the cursors alone bought nothing
 * (34.4 -> 36.5 us), which says the fill was never limited by the multiply.
 * The cost was on the other side: choosing R0 or R1 per value and testing for
 * the end of a row made two unpredictable branches per double. Taking four
 * consecutive indices at a time fixes their destinations at compile time --
 * they are always R0[u], R1[u], R0[u+1], R1[u+1] of the current row -- so the
 * inner loop has no branch at all, and the row boundary is handled once per
 * row instead of once per value. The cursor convention makes that possible
 * without a jump: `cur` is always the state whose output is the next index, so
 * the per-row tail just single-steps it.
 */

#ifdef __AVX512F__
/* ---------------------------------------------- vectorised PCG64 ------
 *
 * Eight cursors eight apart, advanced together. The 128-bit multiply has no
 * AVX-512 instruction, so it is built from 32-bit limb products; the xsl_rr
 * output rotate is vprorvq and the conversion to double is vcvtuqq2pd, both
 * of which do exist. This is the same stream, lane b emitting exactly the
 * indices congruent to b: the composition (M^8, C_8) is the exact eight-step
 * composition of the recurrence, and a test checks the result against
 * numpy's rng.random bit for bit.
 *
 * Measured 1.67 -> 0.94 ns per double against one scalar cursor. Two vectors
 * (sixteen cursors) reach 0.75 by giving the multiply two independent
 * dependency chains, but one vector is what the per-row structure below can
 * re-seed cheaply, and the fill is no longer the dominant term once it is
 * this fast.
 */
#define MASK32_512 _mm512_set1_epi64(0xffffffffLL)

/* full 64x64 -> 128 per lane, from 32-bit limb products */
static inline void v_mul64(__m512i a, __m512i b, __m512i *hi, __m512i *lo) {
    const __m512i a0 = _mm512_and_si512(a, MASK32_512);
    const __m512i a1 = _mm512_srli_epi64(a, 32);
    const __m512i b0 = _mm512_and_si512(b, MASK32_512);
    const __m512i b1 = _mm512_srli_epi64(b, 32);
    const __m512i a0b0 = _mm512_mul_epu32(a0, b0);
    const __m512i m1 = _mm512_add_epi64(_mm512_mul_epu32(a1, b0),
                                        _mm512_srli_epi64(a0b0, 32));
    const __m512i m2 = _mm512_add_epi64(_mm512_mul_epu32(a0, b1),
                                        _mm512_and_si512(m1, MASK32_512));
    *lo = _mm512_or_si512(_mm512_slli_epi64(m2, 32),
                          _mm512_and_si512(a0b0, MASK32_512));
    *hi = _mm512_add_epi64(_mm512_mul_epu32(a1, b1),
            _mm512_add_epi64(_mm512_srli_epi64(m1, 32),
                             _mm512_srli_epi64(m2, 32)));
}

/* low 64 bits of a*b; three vpmuludq rather than one multi-uop vpmullq */
static inline __m512i v_mullo(__m512i a, __m512i b) {
    const __m512i a0 = _mm512_and_si512(a, MASK32_512);
    const __m512i a1 = _mm512_srli_epi64(a, 32);
    const __m512i b0 = _mm512_and_si512(b, MASK32_512);
    const __m512i b1 = _mm512_srli_epi64(b, 32);
    return _mm512_add_epi64(
        _mm512_mul_epu32(a0, b0),
        _mm512_slli_epi64(_mm512_add_epi64(_mm512_mul_epu32(a0, b1),
                                           _mm512_mul_epu32(a1, b0)), 32));
}

/* (hi:lo) <- (hi:lo) * (mhi:mlo) + (chi:clo), mod 2^128, per lane */
static inline void v_lcg(__m512i *shi, __m512i *slo,
                         __m512i mhi, __m512i mlo,
                         __m512i chi, __m512i clo) {
    __m512i phi, plo;
    v_mul64(*slo, mlo, &phi, &plo);
    phi = _mm512_add_epi64(phi, v_mullo(*slo, mhi));
    phi = _mm512_add_epi64(phi, v_mullo(*shi, mlo));
    const __m512i nlo = _mm512_add_epi64(plo, clo);
    const __mmask8 carry = _mm512_cmplt_epu64_mask(nlo, clo);
    __m512i nhi = _mm512_add_epi64(phi, chi);
    *shi = _mm512_mask_add_epi64(nhi, carry, nhi, _mm512_set1_epi64(1));
    *slo = nlo;
}

/* xsl_rr, then numpy's (u >> 11) * 2**-53 */
static inline __m512d v_out(__m512i hi, __m512i lo) {
    const __m512i x = _mm512_xor_si512(hi, lo);
    const __m512i o = _mm512_rorv_epi64(x, _mm512_srli_epi64(hi, 58));
    return _mm512_mul_pd(_mm512_cvtepu64_pd(_mm512_srli_epi64(o, 11)),
                         _mm512_set1_pd(1.0 / 9007199254740992.0));
}
#endif

void sixvertex_fill_split_fast(double *R0, double *R1, i64 n,
                               uint64_t w0, uint64_t w1,
                               uint64_t w2, uint64_t w3, int half);

static void fill_split_range(double *R0, double *R1, i64 n, u128 s0, u128 inc,
                             i64 p_from, i64 p_to) {
    const i64 size = n + 1, Wp = sixvertex_row_stride(n);
    const double SCALE = 1.0 / 9007199254740992.0;

    /* Four-step composition: s -> M^4 s + (M^3 + M^2 + M + 1) inc. */
    const u128 M1 = PCG_MULT, M2 = M1 * M1, M4 = M2 * M2;
    const u128 C2 = (M1 + 1) * inc, C4 = (M2 + 1) * C2;

    /* `cur` is the state whose output is the value at index p. */
    u128 cur = ((p_from > 0) ? pcg_advance(s0, inc, (u128)p_from) : s0) * M1
               + inc;

#ifdef __AVX512F__
    /* Lane b of a group is cur advanced by b: state -> M^b state + C_b, with
     * C_b = (M^(b-1) + ... + M + 1) inc. Lane 0 is the identity. And every
     * group advances by eight. */
    uint64_t bmh[8], bml[8], bch[8], bcl[8];
    u128 Mp = 1, Cp = 0;                 /* after the loop: M^8 and C_8 */
    for (int b = 0; b < 8; ++b) {
        bmh[b] = (uint64_t)(Mp >> 64); bml[b] = (uint64_t)Mp;
        bch[b] = (uint64_t)(Cp >> 64); bcl[b] = (uint64_t)Cp;
        Cp += Mp * inc;
        Mp *= M1;
    }
    const __m512i vb_mhi = _mm512_loadu_si512((const void *)bmh);
    const __m512i vb_mlo = _mm512_loadu_si512((const void *)bml);
    const __m512i vb_chi = _mm512_loadu_si512((const void *)bch);
    const __m512i vb_clo = _mm512_loadu_si512((const void *)bcl);
    const __m512i v8_mhi = _mm512_set1_epi64((long long)(uint64_t)(Mp >> 64));
    const __m512i v8_mlo = _mm512_set1_epi64((long long)(uint64_t)Mp);
    const __m512i v8_chi = _mm512_set1_epi64((long long)(uint64_t)(Cp >> 64));
    const __m512i v8_clo = _mm512_set1_epi64((long long)(uint64_t)Cp);
    /* and the sixteen-step composition, by squaring the eight-step one */
    const u128 M16 = Mp * Mp, C16 = Mp * Cp + Cp;
    const __m512i v16_mhi = _mm512_set1_epi64((long long)(uint64_t)(M16 >> 64));
    const __m512i v16_mlo = _mm512_set1_epi64((long long)(uint64_t)M16);
    const __m512i v16_chi = _mm512_set1_epi64((long long)(uint64_t)(C16 >> 64));
    const __m512i v16_clo = _mm512_set1_epi64((long long)(uint64_t)C16);
#endif

    i64 i = p_from / size, j = p_from - i * size, p = p_from;

    while (p < p_to) {
        double *r0 = R0 + i * Wp, *r1 = R1 + i * Wp;
        /* Last index of this row that we are asked for, exclusive. */
        i64 end = size;
        if (p + (end - j) > p_to) end = j + (p_to - p);

#if defined(__AVX512F__) && !defined(VERTSIX_NO_VECTOR_FILL)
        /* Sixteen consecutive indices per step, as two vectors of eight.
         *
         * Two vectors rather than one because a single vector leaves the
         * 128-bit multiply with one dependency chain and runs at its latency:
         * measured 0.94 ns per double with eight cursors against 0.75 with
         * sixteen, on a flat harness. Thirty-two cursors gained nothing
         * further (0.76) and forty-eight lost (0.77) to register pressure.
         *
         * The indices start at an even j, so destinations are fixed: the
         * eight even ones to r0[u..u+7] and the eight odd ones to r1[u..u+7],
         * picked out by two permutex2var across the pair. The lane cursors
         * are re-seeded from `cur` once per row -- one vector multiply-add
         * against the precomputed (M^b, C_b) for the low eight, and one more
         * advance of eight for the high eight. */
        if ((j & 1) == 0 && j + 15 < end) {
            __m512i lo_hi = _mm512_set1_epi64((long long)(uint64_t)(cur >> 64));
            __m512i lo_lo = _mm512_set1_epi64((long long)(uint64_t)cur);
            v_lcg(&lo_hi, &lo_lo, vb_mhi, vb_mlo, vb_chi, vb_clo);
            __m512i hi_hi = lo_hi, hi_lo = lo_lo;
            v_lcg(&hi_hi, &hi_lo, v8_mhi, v8_mlo, v8_chi, v8_clo);
            const __m512i ev = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
            const __m512i od = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
            for (; j + 15 < end; j += 16, p += 16) {
                const __m512d a = v_out(lo_hi, lo_lo);
                const __m512d b = v_out(hi_hi, hi_lo);
                const i64 u = j >> 1;
                _mm512_storeu_pd(r0 + u, _mm512_permutex2var_pd(a, ev, b));
                _mm512_storeu_pd(r1 + u, _mm512_permutex2var_pd(a, od, b));
                v_lcg(&lo_hi, &lo_lo, v16_mhi, v16_mlo, v16_chi, v16_clo);
                v_lcg(&hi_hi, &hi_lo, v16_mhi, v16_mlo, v16_chi, v16_clo);
            }
            /* The low vector's lane 0 is the state whose output is index p. */
            {
                uint64_t hbuf[8], lbuf[8];
                _mm512_storeu_si512((void *)hbuf, lo_hi);
                _mm512_storeu_si512((void *)lbuf, lo_lo);
                cur = (((u128)hbuf[0]) << 64) | lbuf[0];
            }
        }
#endif
        if ((j & 1) == 0 && j + 3 < end) {
            u128 t0 = cur,          t1 = t0 * M1 + inc;
            u128 t2 = t1 * M1 + inc, t3 = t2 * M1 + inc;
            for (; j + 3 < end; j += 4, p += 4) {
                const uint64_t o0 = pcg_out(t0), o1 = pcg_out(t1),
                               o2 = pcg_out(t2), o3 = pcg_out(t3);
                t0 = t0 * M4 + C4;  t1 = t1 * M4 + C4;
                t2 = t2 * M4 + C4;  t3 = t3 * M4 + C4;
                const i64 u = j >> 1;
                r0[u]     = (o0 >> 11) * SCALE;   /* j     , even */
                r1[u]     = (o1 >> 11) * SCALE;   /* j + 1 , odd  */
                r0[u + 1] = (o2 >> 11) * SCALE;   /* j + 2 , even */
                r1[u + 1] = (o3 >> 11) * SCALE;   /* j + 3 , odd  */
            }
            cur = t0;
        }
        for (; j < end; ++j, ++p) {              /* row tail / odd start */
            ((j & 1) ? r1 : r0)[j >> 1] = (pcg_out(cur) >> 11) * SCALE;
            cur = cur * M1 + inc;
        }
        if (j == size) { j = 0; ++i; }
    }
}

/* --------------------------------------------------------- the kernels */

/* One row of one class.
 *
 * `ctr` holds the centres' parity, `oth` the other; `off` is 0 for a class
 * whose columns are even (W and E at u-1 and u of `oth`) and 1 for a class
 * whose columns are odd (at u and u+1). `rfc` is the random field in the
 * centres' parity. */
static inline void split_row_scalar(int32_t *ctr, const int32_t *oth,
                                    const double *pu, const double *rfc,
                                    i64 Wp, i64 i, i64 u0, i64 u1, int off) {
    int32_t *C = ctr + i * Wp;
    const int32_t *CN = ctr + (i - 1) * Wp, *CS = ctr + (i + 1) * Wp;
    const int32_t *ON = oth + (i - 1) * Wp, *OC = oth + i * Wp,
                  *OS = oth + (i + 1) * Wp;
    const double *R = rfc + i * Wp;
    for (i64 u = u0; u <= u1; ++u) {
        const i64 a = u - 1 + off, b = u + off;
        const int32_t N = CN[u], S = CS[u], W = OC[a], E = OC[b];
        if (!(N == S && S == E && E == W)) continue;
        const int32_t v = N;
        const int m = (((int)(ON[a] > v)) << 3) | (((int)(ON[b] > v)) << 2)
                    | (((int)(OS[a] > v)) << 1) |  ((int)(OS[b] > v));
        C[u] = (R[u] < pu[m]) ? v + 1 : v - 1;
    }
}

#ifdef __AVX2__
/* Four sites at a time. The heights are 32-bit, so they ride in a 128-bit
 * register while the random field and p_up stay 64-bit in a 256-bit one; the
 * two mask worlds are bridged through movemask and a sixteen-entry table of
 * lane masks, which is cheaper than shuffling 64-bit lanes down to 32. */
static const int32_t LANE_MASK4[16][4] = {
    {0,0,0,0},{-1,0,0,0},{0,-1,0,0},{-1,-1,0,0},
    {0,0,-1,0},{-1,0,-1,0},{0,-1,-1,0},{-1,-1,-1,0},
    {0,0,0,-1},{-1,0,0,-1},{0,-1,0,-1},{-1,-1,0,-1},
    {0,0,-1,-1},{-1,0,-1,-1},{0,-1,-1,-1},{-1,-1,-1,-1}};

static inline void split_row_avx(int32_t *ctr, const int32_t *oth,
                                 const double *pu, const double *rfc,
                                 i64 Wp, i64 i, i64 u0, i64 u1, int off) {
    int32_t *C = ctr + i * Wp;
    const int32_t *CN = ctr + (i - 1) * Wp, *CS = ctr + (i + 1) * Wp;
    const int32_t *ON = oth + (i - 1) * Wp, *OC = oth + i * Wp,
                  *OS = oth + (i + 1) * Wp;
    const double *R = rfc + i * Wp;
    const __m128i one = _mm_set1_epi32(1);
    i64 u = u0;
    for (; u + 3 <= u1; u += 4) {
        const i64 a = u - 1 + off, b = u + off;
        const __m128i N = _mm_loadu_si128((const __m128i *)(CN + u));
        const __m128i S = _mm_loadu_si128((const __m128i *)(CS + u));
        const __m128i W = _mm_loadu_si128((const __m128i *)(OC + a));
        const __m128i E = _mm_loadu_si128((const __m128i *)(OC + b));
        const __m128i f = _mm_and_si128(
            _mm_and_si128(_mm_cmpeq_epi32(N, S), _mm_cmpeq_epi32(S, E)),
            _mm_cmpeq_epi32(E, W));
        const int fm = _mm_movemask_ps(_mm_castsi128_ps(f));
        if (!fm) continue;                       /* no flippable lane */

        const __m128i v = N;
        __m128i idx = _mm_and_si128(_mm_cmpgt_epi32(
                          _mm_loadu_si128((const __m128i *)(ON + a)), v),
                          _mm_set1_epi32(8));
        idx = _mm_or_si128(idx, _mm_and_si128(_mm_cmpgt_epi32(
                  _mm_loadu_si128((const __m128i *)(ON + b)), v),
                  _mm_set1_epi32(4)));
        idx = _mm_or_si128(idx, _mm_and_si128(_mm_cmpgt_epi32(
                  _mm_loadu_si128((const __m128i *)(OS + a)), v),
                  _mm_set1_epi32(2)));
        idx = _mm_or_si128(idx, _mm_and_si128(_mm_cmpgt_epi32(
                  _mm_loadu_si128((const __m128i *)(OS + b)), v), one));

        const __m256d puv = _mm256_i32gather_pd(pu, idx, 8);
        const __m256d lt = _mm256_cmp_pd(_mm256_loadu_pd(R + u), puv,
                                         _CMP_LT_OQ);
        const __m128i ltm = _mm_loadu_si128(
            (const __m128i *)LANE_MASK4[_mm256_movemask_pd(lt)]);
        const __m128i sel = _mm_blendv_epi8(_mm_sub_epi32(v, one),
                                            _mm_add_epi32(v, one), ltm);
        _mm_maskstore_epi32((int *)(C + u), f, sel);
    }
    if (u <= u1)
        split_row_scalar(ctr, oth, pu, rfc, Wp, i, u, u1, off);
}
#endif

#ifdef __AVX512F__
/* Sixteen sites at a time.
 *
 * Storing the heights as 32-bit integers rather than doubles is what makes
 * this width reachable: the comparisons a scan performs are equality and
 * ordering on heights and v +- 1 on small integers, so nothing is lost, and
 * sixteen of them fit where eight doubles did. The random field and p_up stay
 * double, so their half of the work is done in two eight-lane halves and the
 * two masks are glued back into one sixteen-bit mask.
 *
 * Measured against the eight-wide double kernel, same state, fresh field each
 * sweep: 5.08 -> 2.69 us at n = 64, 11.80 -> 7.31 at n = 128, 20.06 -> 12.04
 * at n = 192, with zero cells differing after thousands of sweeps.
 */
static inline void split_row_avx512(int32_t *ctr, const int32_t *oth,
                                    const double *pu, const double *rfc,
                                    i64 Wp, i64 i, i64 u0, i64 u1, int off) {
    int32_t *C = ctr + i * Wp;
    const int32_t *CN = ctr + (i - 1) * Wp, *CS = ctr + (i + 1) * Wp;
    const int32_t *ON = oth + (i - 1) * Wp, *OC = oth + i * Wp,
                  *OS = oth + (i + 1) * Wp;
    const double *R = rfc + i * Wp;
    const __m512d PL = _mm512_loadu_pd(pu), PH = _mm512_loadu_pd(pu + 8);
    const __m512i one = _mm512_set1_epi32(1);
    i64 u = u0;
    for (; u + 15 <= u1; u += 16) {
        const i64 a = u - 1 + off, b = u + off;
        const __m512i N = _mm512_loadu_si512(CN + u);
        const __m512i S = _mm512_loadu_si512(CS + u);
        const __m512i W = _mm512_loadu_si512(OC + a);
        const __m512i E = _mm512_loadu_si512(OC + b);
        const __mmask16 f = _mm512_cmpeq_epi32_mask(N, S)
                          & _mm512_cmpeq_epi32_mask(S, E)
                          & _mm512_cmpeq_epi32_mask(E, W);
        if (!f) continue;                        /* no flippable lane */

        const __m512i v = N;
        __m512i idx = _mm512_setzero_si512();
        idx = _mm512_mask_add_epi32(idx, _mm512_cmpgt_epi32_mask(
                  _mm512_loadu_si512(ON + a), v), idx, _mm512_set1_epi32(8));
        idx = _mm512_mask_add_epi32(idx, _mm512_cmpgt_epi32_mask(
                  _mm512_loadu_si512(ON + b), v), idx, _mm512_set1_epi32(4));
        idx = _mm512_mask_add_epi32(idx, _mm512_cmpgt_epi32_mask(
                  _mm512_loadu_si512(OS + a), v), idx, _mm512_set1_epi32(2));
        idx = _mm512_mask_add_epi32(idx, _mm512_cmpgt_epi32_mask(
                  _mm512_loadu_si512(OS + b), v), idx, one);

        /* p_up for sixteen lanes: two sixteen-entry lookups, each one
         * permutex2var over the concatenation of the table's halves. */
        const __m512i i_lo =
            _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(idx, 0));
        const __m512i i_hi =
            _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(idx, 1));
        const __mmask8 lt_lo = _mm512_cmp_pd_mask(
            _mm512_loadu_pd(R + u), _mm512_permutex2var_pd(PL, i_lo, PH),
            _CMP_LT_OQ);
        const __mmask8 lt_hi = _mm512_cmp_pd_mask(
            _mm512_loadu_pd(R + u + 8), _mm512_permutex2var_pd(PL, i_hi, PH),
            _CMP_LT_OQ);
        const __mmask16 lt = (__mmask16)lt_lo | ((__mmask16)lt_hi << 8);

        __m512i sel = _mm512_sub_epi32(v, one);
        sel = _mm512_mask_add_epi32(sel, lt, v, one);
        /* Masked, so sites that are not flippable are not even written. */
        _mm512_mask_storeu_epi32(C + u, f, sel);
    }
    if (u <= u1)
        split_row_scalar(ctr, oth, pu, rfc, Wp, i, u, u1, off);
}
#endif

typedef void (*split_row_fn)(int32_t *, const int32_t *, const double *,
                             const double *, i64, i64, i64, i64, int);

static inline split_row_fn pick_row(int level) {
    split_row_fn row = split_row_scalar;
#ifdef __AVX2__
    if (level >= 1) row = split_row_avx;
#endif
#ifdef __AVX512F__
    if (level >= 2) row = split_row_avx512;
#endif
    (void)level;
    return row;
}

/* One full sweep of one chain, four passes over the grid, one per colour
 * class, in the order 0, 1, 2, 3: (i even, j even), (i even, j odd),
 * (i odd, j even), (i odd, j odd). Kept as the in-file reference that the
 * windowed traversal below is checked against. */
static void scan_split_classwise(int32_t *A0, int32_t *A1, const double *pu,
                                 const double *R0, const double *R1, i64 n,
                                 int level) {
    const i64 Wp = sixvertex_row_stride(n);
    const i64 eu0 = 1, eu1 = (n - 1) / 2;   /* even columns: j = 2u   */
    const i64 ou0 = 0, ou1 = (n - 2) / 2;   /* odd columns:  j = 2u+1 */
    const split_row_fn row = pick_row(level);
    for (i64 i = 2; i <= n - 1; i += 2) row(A0, A1, pu, R0, Wp, i, eu0, eu1, 0);
    for (i64 i = 2; i <= n - 1; i += 2) row(A1, A0, pu, R1, Wp, i, ou0, ou1, 1);
    for (i64 i = 1; i <= n - 1; i += 2) row(A0, A1, pu, R0, Wp, i, eu0, eu1, 0);
    for (i64 i = 1; i <= n - 1; i += 2) row(A1, A0, pu, R1, Wp, i, ou0, ou1, 1);
}

/* The same sweep, with all four classes done inside a four-row window rather
 * than four passes over the whole grid.
 *
 * A site reads only rows i-1, i, i+1, so working the even rows ascending and
 * letting the odd rows trail by one reproduces the class order exactly:
 *
 *   - class 0 at even i reads odd rows i-1 and i+1, which must still hold
 *     their pre-sweep values. With the odd rows trailing by one, only odd
 *     rows up to i-3 have been touched when even row i is reached, and
 *     neither i-1 nor i+1 is among them.
 *   - class 1 at even i reads row i at j+-1: class 0 sites, already updated,
 *     as the class order requires.
 *   - class 2 at odd r reads even rows r-1 and r+1, which must be past
 *     classes 0 and 1; odd row r is only started once even row r+1 is done.
 *   - class 3 at odd r reads row r at j+-1: class 2 sites, already updated.
 *
 * The trailing distance is one row, and the asymmetry matters. Trailing by
 * MORE is still correct -- it only widens the window and gives up the
 * locality this exists for -- so a mutation that lags by three rows passes
 * the equivalence test, correctly: it is an inert mutation, not a gap in the
 * test. Trailing by LESS, or running ahead, breaks class 0's requirement that
 * the odd rows it reads are untouched, and that is caught. A test compares
 * this against scan_split_classwise rather than trusting the argument.
 *
 * THIS WAS REMOVED ONCE AND IS BACK ON BETTER EVIDENCE. On the flat layout,
 * before the sixteen-entry table and the vector kernels, it measured 0.98 to
 * 1.01x, i.e. nothing, and was deleted as a measurement artifact. That was
 * the right call for the code as it then was: the scan was slow enough that
 * it was not limited by memory. Now that a scan is three times faster, H
 * traffic matters, and four interleaved repetitions per size show
 * non-overlapping distributions -- scan time per sweep, one thread:
 *
 *        n      class-by-class        windowed
 *       64      10.42-10.51 us     9.48-9.78 us     1.08x
 *      128      25.21-25.82 us    22.31-22.89 us    1.13x
 *      192      41.57-42.34 us    36.06-37.69 us    1.15x
 *
 * The gain grows with n, as it should if the cause is H no longer fitting in
 * cache. The first measurement was a single timing per configuration while
 * the state drifted; these are interleaved and repeated.
 */
static void scan_split_wave(int32_t *A0, int32_t *A1, const double *pu,
                            const double *R0, const double *R1, i64 n,
                            int level) {
    const i64 Wp = sixvertex_row_stride(n);
    const i64 eu0 = 1, eu1 = (n - 1) / 2;
    const i64 ou0 = 0, ou1 = (n - 2) / 2;
    const split_row_fn row = pick_row(level);
    i64 r = 1;                                  /* next odd row to finish */
    for (i64 i = 2; i <= n - 1; i += 2) {
        row(A0, A1, pu, R0, Wp, i, eu0, eu1, 0);        /* class 0 */
        row(A1, A0, pu, R1, Wp, i, ou0, ou1, 1);        /* class 1 */
        for (; r <= i - 1 && r <= n - 1; r += 2) {
            row(A0, A1, pu, R0, Wp, r, eu0, eu1, 0);    /* class 2 */
            row(A1, A0, pu, R1, Wp, r, ou0, ou1, 1);    /* class 3 */
        }
    }
    for (; r <= n - 1; r += 2) {                        /* drain */
        row(A0, A1, pu, R0, Wp, r, eu0, eu1, 0);
        row(A1, A0, pu, R1, Wp, r, ou0, ou1, 1);
    }
}

static inline void scan_split(int32_t *A0, int32_t *A1, const double *pu,
                              const double *R0, const double *R1, i64 n,
                              int level) {
    scan_split_wave(A0, A1, pu, R0, R1, n, level);
}

/* Exposed for tests: one sweep of a flat H through the split path. */
void sixvertex_scan_split_flat(double *H, const double *pu, i64 n,
                               const double *rf, int level, int classwise) {
    const i64 size = n + 1, Wp = sixvertex_row_stride(n);
    const size_t hb = (size_t)size * Wp * sizeof(int32_t);
    const size_t rb = (size_t)size * Wp * sizeof(double);
    int32_t *A0 = calloc(1, hb), *A1 = calloc(1, hb);
    double *R0 = calloc(1, rb), *R1 = calloc(1, rb);
    if (A0 && A1 && R0 && R1) {
        sixvertex_split(H, n, A0, A1);
        split_doubles(rf, n, R0, R1);
        if (classwise) scan_split_classwise(A0, A1, pu, R0, R1, n, level);
        else           scan_split_wave(A0, A1, pu, R0, R1, n, level);
        sixvertex_merge(H, n, A0, A1);
    }
    free(A0); free(A1); free(R0); free(R1);
}

/* Widest vector kernel compiled in: 2 = AVX-512 (sixteen sites at a time),
 * 1 = AVX2 (four), 0 = scalar. Lower levels only cost speed; all are
 * bit-identical, and a test pins them against each other. */
int sixvertex_simd_level(void) {
#ifdef __AVX512F__
    return 2;
#elif defined(__AVX2__)
    return 1;
#else
    return 0;
#endif
}

/* ----------------------------------------------------------- the driver */

/* Run T sweeps of a coupled pair, newest virtual time first.
 *
 *   seeds   4 uint64 per sweep, in the order consumed: state high, state low,
 *           increment high, increment low, as numpy seeded them.
 *   returns the sweep count at which coalescence was first detected, -1 if it
 *           was never detected, or -2 if a buffer could not be allocated.
 */
i64 sixvertex_run(double *Hlo, double *Hhi, const double *pu, i64 n, i64 T,
                  const uint64_t *seeds, i64 check_every, int nthreads,
                  int level, int fast_rng) {
    const i64 size = n + 1, Wp = sixvertex_row_stride(n);
    const size_t pb = (size_t)size * Wp * sizeof(int32_t);   /* a height plane */
    const size_t rb = (size_t)size * Wp * sizeof(double);    /* a field plane  */
    const size_t hb = (size_t)size * size * sizeof(double);  /* flat H         */
    int coalesced = 0;
    i64 detected = -1;
    if (check_every < 1) check_every = 1;
    if (nthreads < 1) nthreads = 1;

    /* Clamp to the cores actually available. The threaded path splits ROWS
     * across threads in two passes, so it does divide past two ways -- but
     * each pass ends at a barrier, and with more threads than cores every
     * pass waits for a descheduled one. On a two-core machine at n = 256,
     * 512 sweeps measured 26.9 ms on two threads, 62.1 ms on three and
     * 89.2 ms on eight: a 3.3x cliff for asking for threads that do not
     * exist. The result is identical either way, so this costs nothing and
     * lets a caller pass a generous nthreads without being punished for it. */
    {
        int cores =
#ifdef _OPENMP
            omp_get_num_procs();
#else
            (int)sysconf(_SC_NPROCESSORS_ONLN);
#endif
        if (cores >= 1 && nthreads > cores) nthreads = cores;
    }

    /* calloc, not malloc: the padding columns are compared by the coalescence
     * memcmp and are never written, so they must start equal. */
    int32_t *A0 = calloc(1, pb), *A1 = calloc(1, pb);
    int32_t *B0 = calloc(1, pb), *B1 = calloc(1, pb);
    double  *R0 = calloc(1, rb), *R1 = calloc(1, rb);
    if (!A0 || !A1 || !B0 || !B1 || !R0 || !R1) {
        free(A0); free(A1); free(B0); free(B1); free(R0); free(R1);
        return -2;
    }
    sixvertex_split(Hlo, n, A0, A1);
    sixvertex_split(Hhi, n, B0, B1);

    if (nthreads <= 1) {
        /* Serial: the windowed traversal, which is worth 1.08-1.15x but
         * cannot be split across threads (see below). */
        for (i64 t = 0; t < T; ++t) {
            const uint64_t *sd = seeds + 4 * t;
            const u128 s0  = (((u128)sd[0]) << 64) | sd[1];
            const u128 inc = (((u128)sd[2]) << 64) | sd[3];
            if (fast_rng) {
                sixvertex_fill_split_fast(R0, R1, n, sd[0], sd[1], sd[2], sd[3], 0);
                sixvertex_fill_split_fast(R0, R1, n, sd[0], sd[1], sd[2], sd[3], 1);
            } else
                fill_split_range(R0, R1, n, s0, inc, 0, size * size);
            scan_split_wave(A0, A1, pu, R0, R1, n, level);
            if (!coalesced) scan_split_wave(B0, B1, pu, R0, R1, n, level);
            if (!coalesced && (t + 1) % check_every == 0
                    && memcmp(A0, B0, pb) == 0 && memcmp(A1, B1, pb) == 0) {
                coalesced = 1;
                detected = t + 1;
            }
        }
    } else {
        /* Threaded: split by ROWS, not by chain.
         *
         * The obvious split is one chain per thread, and that is what this
         * did first. It scaled badly -- 1.18x at n = 128 -- for a reason the
         * phase timings hid: each thread fills half of rf but then scans a
         * whole chain, so it has to pull the other half, 150 KB per sweep,
         * across cores. Measured, that is about 9 us, which is most of the
         * shortfall. Each phase alone scaled 1.8x; together they scaled 1.3x.
         *
         * Splitting by rows removes it. Within one colour class there is no
         * cross-row hazard at all: a class writes only rows of one parity and
         * reads only rows of the other, so rows may be divided freely, and a
         * barrier between classes keeps the class order. Each thread then
         * fills the rf rows it alone reads back.
         *
         * That costs the windowed traversal, which needs the rows in order
         * and would race at a band boundary, so this path is class by class.
         * It loses 1.13x serially and wins much more in parallel:
         *
         *                        1 thread   2 threads
         *      chain-split        41.1 us     39.4 us
         *      row-split          44.1 us     25.8 us      (n = 128)
         *      chain-split        77.4 us     66.4 us
         *      row-split          83.9 us     44.7 us      (n = 192)
         *
         * so the driver uses the windowed traversal when serial and this
         * when not. Unlike the chain split, this one has work for more than
         * two threads, since it divides rows rather than chains.
         */
        const split_row_fn row = pick_row(level);
        const i64 eu0 = 1, eu1 = (n - 1) / 2;
        const i64 ou0 = 0, ou1 = (n - 2) / 2;
        #pragma omp parallel num_threads(nthreads)
        {
            for (i64 t = 0; t < T; ++t) {
                const uint64_t *sd = seeds + 4 * t;
                const u128 s0  = (((u128)sd[0]) << 64) | sd[1];
                const u128 inc = (((u128)sd[2]) << 64) | sd[3];

                /* Row-aligned halves, matching the static row schedule
                 * below so that a thread reads back the rf it wrote itself.
                 *
                 * The random field is identical whichever way the range is
                 * split, so no correctness test can see this; it is a
                 * locality property and is justified by measurement alone.
                 * Handing each thread the half the OTHER one scans costs
                 * 24.6 -> 28.1 us at n = 128 and 42.7 -> 56.5 at n = 192,
                 * which is the cross-core transfer this split exists to
                 * avoid. (A mutation that merely moves the split point by 64
                 * elements out of 16641 shows nothing, correctly: both halves
                 * are still essentially the right ones.) */
                if (fast_rng) {
                    #pragma omp for schedule(static)
                    for (int h = 0; h < 2; ++h)
                        sixvertex_fill_split_fast(R0, R1, n, sd[0], sd[1],
                                                  sd[2], sd[3], h);
                } else {
                    #pragma omp for schedule(static)
                    for (int h = 0; h < 2; ++h)
                        fill_split_range(R0, R1, n, s0, inc,
                                         (size * h / 2) * size,
                                         (size * (h + 1) / 2) * size);
                }

                const int two = coalesced ? 0 : 1;

                /* Two passes over the rows, not four. Classes 0 and 1
                 * share the even rows and 2 and 3 share the odd ones, and
                 * each pair can be done together: class 1 at row i reads only
                 * class 0 sites of THAT row, and class 3 only class 2 sites
                 * of its own row, so no barrier is needed between a pair --
                 * only between the pairs, where class 2 needs every even row
                 * finished. That halves the barriers and loads each row once
                 * for two classes instead of twice: 24.4 -> 22.8 us at
                 * n = 128 and 45.2 -> 41.8 at n = 192, on two threads.
                 *
                 * Checked against the four-pass form, which is the obvious
                 * transcription of the class order, over seven sizes and
                 * three thread counts. */
                #pragma omp for schedule(static)
                for (i64 i = 2; i <= n - 1; i += 2) {
                    row(A0, A1, pu, R0, Wp, i, eu0, eu1, 0);   /* class 0 */
                    row(A1, A0, pu, R1, Wp, i, ou0, ou1, 1);   /* class 1 */
                    if (two) {
                        row(B0, B1, pu, R0, Wp, i, eu0, eu1, 0);
                        row(B1, B0, pu, R1, Wp, i, ou0, ou1, 1);
                    }
                }
                #pragma omp for schedule(static)
                for (i64 i = 1; i <= n - 1; i += 2) {
                    row(A0, A1, pu, R0, Wp, i, eu0, eu1, 0);   /* class 2 */
                    row(A1, A0, pu, R1, Wp, i, ou0, ou1, 1);   /* class 3 */
                    if (two) {
                        row(B0, B1, pu, R0, Wp, i, eu0, eu1, 0);
                        row(B1, B0, pu, R1, Wp, i, ou0, ou1, 1);
                    }
                }

                /* omp master, NOT omp single: a barrier inside a conditional
                 * deadlocks if any thread evaluates the guard differently,
                 * which this did, every time, with three threads. master has
                 * no barrier. The write lands after class 3's barrier, so A
                 * and B are quiescent, and is read at `two` only after the
                 * next iteration's fill barrier. */
                if (!coalesced && (t + 1) % check_every == 0) {
                    #pragma omp master
                    {
                        if (!coalesced && memcmp(A0, B0, pb) == 0
                                && memcmp(A1, B1, pb) == 0) {
                            coalesced = 1;
                            detected = t + 1;
                        }
                    }
                }
            }
        }
    }

    sixvertex_merge(Hlo, n, A0, A1);
    if (coalesced) memcpy(Hhi, Hlo, hb);
    else           sixvertex_merge(Hhi, n, B0, B1);

    free(A0); free(A1); free(B0); free(B1); free(R0); free(R1);
    return detected;
}

/* Kept so that the single-threaded fill can be timed and tested on its own. */
void sixvertex_fill_split(double *R0, double *R1, i64 n,
                          uint64_t state_hi, uint64_t state_lo,
                          uint64_t inc_hi, uint64_t inc_lo) {
    const i64 cnt = (n + 1) * (n + 1);
    fill_split_range(R0, R1, n, (((u128)state_hi) << 64) | state_lo,
                     (((u128)inc_hi) << 64) | inc_lo, 0, cnt);
}

/* ===================================================================
 * A FASTER FILL, at the price of numpy's exact stream.
 *
 * Measured: the random field is 52-63% of a sweep -- more than the scan.
 * PCG64's 128-bit multiply is what costs; it does not vectorise, so the
 * sixteen-cursor fill above is already close to its ceiling at 0.76 ns per
 * double. xoshiro256+ is XOR, shift, add and rotate only, so eight lanes fit
 * in one AVX-512 register and it measures 0.245 ns per double -- 3.1x cheaper
 * at n = 512, 2.1x at n = 128.
 *
 * What is given up is bit-exactness with numpy, which is a TESTING property,
 * not a correctness one: CFTP returns an exact sample for any generator with
 * independent sweeps, and coalescence certifies each sample whatever produced
 * it. What is given up in practice is that a seed no longer reproduces the
 * same configuration across tiers, and that the cross-tier tests cannot
 * compare this path bit for bit -- so it is checked against the exact
 * distribution instead.
 *
 * Only the top 53 bits of each word are used (>> 11), which is the documented
 * way to use xoshiro256+: its low bits are weak and its high bits are not.
 * =================================================================== */

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

#if defined(__AVX512F__)
/* Eight independent xoshiro256+ lanes, seeded by splitmix64 from the sweep's
 * own words so that sweeps stay independent exactly as before. */
void sixvertex_fill_split_fast(double *R0, double *R1, i64 n,
                               uint64_t w0, uint64_t w1,
                               uint64_t w2, uint64_t w3, int half) {
    /* Seeded from the sweep's words AND the half index, so the two halves are
     * independent streams and the field does not depend on how many threads
     * share them -- the same property the PCG fill gets from jumping ahead.
     * The halves are always two, whatever nthreads is, so a sample cannot
     * depend on the thread count. */
    uint64_t seed = w0 ^ (w1 * 0x9e3779b97f4a7c15ULL)
                       ^ (w2 << 17) ^ (w3 >> 7)
                       ^ (0x632be59bd9b4e019ULL * (uint64_t)(half + 1));
    uint64_t lanes[32];
    for (int i = 0; i < 32; ++i) lanes[i] = splitmix64(&seed);

    __m512i s0 = _mm512_loadu_si512((const void *)(lanes +  0));
    __m512i s1 = _mm512_loadu_si512((const void *)(lanes +  8));
    __m512i s2 = _mm512_loadu_si512((const void *)(lanes + 16));
    __m512i s3 = _mm512_loadu_si512((const void *)(lanes + 24));
    const __m512d scale = _mm512_set1_pd(0x1.0p-53);
    const __m512i r45 = _mm512_set1_epi64(45);

    const i64 size = n + 1, Wp = sixvertex_row_stride(n);
    const i64 cols = (n + 1) / 2 + ((n + 1) & 1);
    const i64 r0row = size * half / 2, r1row = size * (half + 1) / 2;

    for (i64 i = r0row; i < r1row; ++i) {
        double *r0 = R0 + i * Wp, *r1 = R1 + i * Wp;
        for (i64 u = 0; u < cols; u += 8) {
            /* one block for each parity plane */
            for (int which = 0; which < 2; ++which) {
                const __m512i res = _mm512_add_epi64(s0, s3);
                const __m512i t = _mm512_slli_epi64(s1, 17);
                s2 = _mm512_xor_si512(s2, s0);
                s3 = _mm512_xor_si512(s3, s1);
                s1 = _mm512_xor_si512(s1, s2);
                s0 = _mm512_xor_si512(s0, s3);
                s2 = _mm512_xor_si512(s2, t);
                s3 = _mm512_rolv_epi64(s3, r45);
                const __m512d v = _mm512_mul_pd(
                    _mm512_cvtepu64_pd(_mm512_srli_epi64(res, 11)), scale);
                _mm512_storeu_pd((which ? r1 : r0) + u, v);
            }
        }
    }
}
#else
void sixvertex_fill_split_fast(double *R0, double *R1, i64 n,
                               uint64_t w0, uint64_t w1,
                               uint64_t w2, uint64_t w3, int half) {
    uint64_t seed = w0 ^ (w1 * 0x9e3779b97f4a7c15ULL)
                       ^ (w2 << 17) ^ (w3 >> 7)
                       ^ (0x632be59bd9b4e019ULL * (uint64_t)(half + 1));
    uint64_t s[4];
    for (int i = 0; i < 4; ++i) s[i] = splitmix64(&seed);
    const i64 size = n + 1, Wp = sixvertex_row_stride(n);
    const i64 cols = (n + 1) / 2 + ((n + 1) & 1);
    for (i64 i = size * half / 2; i < size * (half + 1) / 2; ++i) {
        double *r0 = R0 + i * Wp, *r1 = R1 + i * Wp;
        for (i64 u = 0; u < cols; ++u) {
            for (int which = 0; which < 2; ++which) {
                const uint64_t res = s[0] + s[3];
                const uint64_t t = s[1] << 17;
                s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
                s[2] ^= t;
                s[3] = (s[3] << 45) | (s[3] >> 19);
                (which ? r1 : r0)[u] = (double)(res >> 11) * 0x1.0p-53;
            }
        }
    }
}
#endif
