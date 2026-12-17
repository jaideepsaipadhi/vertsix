/* Compiled heat-bath sweep for CFTP.
 *
 * This is a transcription of _sweep() in cftp_exact.py, which stays the
 * reference implementation. The contract is BIT-FOR-BIT identity with it, not
 * approximate agreement: the same random values are consumed at the same
 * positions and the same arithmetic is performed in the same order, so this
 * is the same computation rather than a faster estimate of it.
 *
 * Two details carry that contract and are easy to lose:
 *
 *   * The probability is  tot > 0 ? wu / fmax(tot, 1e-300) : 0.5.  The numba
 *     path divides by tot itself, which differs from the numpy reference when
 *     0 < tot < 1e-300. That corner is unreachable with sane weights, but the
 *     reference is the reference, so this follows numpy.
 *
 *   * Face weights multiply LEFT TO RIGHT from 1.0, matching both numpy's
 *     a*b*c*d and numba's accumulator. Floating-point multiplication is not
 *     associative, so the order is part of the specification.
 *
 * The build must therefore use -ffp-contract=off and must NOT use -ffast-math.
 * That is not a precaution against something hypothetical: compiling this file
 * at -O3 -march=native emits exactly ONE fma instruction with the default
 * -ffp-contract=fast and zero with contraction off, and the one is the final
 * multiply of wu fused into the wu + wd addition -- rounding once where the
 * reference rounds twice.
 *
 * What that costs is invisible to a sampling test, and the suite should not be
 * credited with catching it. A 1-ulp change in pu flips Hf[p] only when rf[p]
 * lands inside that ulp, so each site diverges with probability ~1e-16;
 * comparing 72 full sweeps against the reference showed zero divergences with
 * contraction ON, which measures nothing but the width of an ulp. The flag is
 * justified by the instruction count above, not by a passing test.
 */

#include <math.h>

typedef long long i64;

/* Packed (l,t,b,r) -> l*8 + t*4 + b*2 + r, matching _weight_table. */
static inline int face_index(double tl, double tr, double bl, double br) {
    int i = 0;
    if (bl - tl == 1.0) i += 8;
    if (tr - tl == 1.0) i += 4;
    if (br - bl == 1.0) i += 2;
    if (br - tr == 1.0) i += 1;
    return i;
}

/* Product of the four faces around a centre value, left to right from 1.0. */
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

/* One full sweep over every colour class.
 *
 * idx holds the four classes' flat site indices concatenated; starts has
 * nclasses+1 entries delimiting them. Hf and rf are flat (n+1)*(n+1) arrays.
 */
void sixvertex_sweep(double *Hf, const double *tbl, const double *rf,
                     const i64 *idx, const i64 *starts,
                     i64 nclasses, i64 size) {
    for (i64 c = 0; c < nclasses; ++c) {
        const i64 lo = starts[c], hi = starts[c + 1];
        for (i64 k = lo; k < hi; ++k) {
            const i64 p = idx[k];

            const double N = Hf[p - size], S = Hf[p + size];
            const double W = Hf[p - 1],    E = Hf[p + 1];

            /* Flippability. This looks like a pure optimisation and is not.
             *
             * For a valid height function every neighbour of p differs from
             * Hf[p] by exactly one, so when the four are not all equal, one
             * of up/dn is the current value and the other is illegal. The
             * illegal branch contains a face outside the six, whose table
             * entry is 0, so tot is the valid branch alone and the site is
             * written back unchanged. With strictly positive weights the
             * check is therefore redundant -- deleting it changes nothing,
             * which a mutation test duly failed to notice.
             *
             * It stops being redundant the moment a weight the VALID branch
             * needs is zero. At b1 = b2 = 0 the valid configuration of a
             * non-flippable site also scores 0, so tot = 0, pu falls to the
             * 0.5 tie-break and the site is overwritten at random: measured
             * 145 corrupted sites in a single sweep at n = 16. And those
             * weights are legal here -- b1b2 = 0 <= c1c2 satisfies the
             * monotone region, so cftp_sample accepts them.
             */
            if (!(N == S && S == E && E == W)) continue;

            const double NW = Hf[p - size - 1], NE = Hf[p - size + 1];
            const double SW = Hf[p + size - 1], SE = Hf[p + size + 1];

            const double v  = N;
            const double up = v + 1.0, dn = v - 1.0;

            const double wu = four_faces(tbl, up, NW, N, NE, W, E, SW, S, SE);
            const double wd = four_faces(tbl, dn, NW, N, NE, W, E, SW, S, SE);

            const double tot = wu + wd;
            const double pu  = (tot > 0.0) ? (wu / fmax(tot, 1e-300)) : 0.5;

            Hf[p] = (rf[p] < pu) ? up : dn;
        }
    }
}
