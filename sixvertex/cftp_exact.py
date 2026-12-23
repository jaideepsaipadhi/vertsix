"""Exact sampling by Coupling From The Past, using the CORRECT transition rule.

The older `cftp.py` hardcodes `p_up = c1/(c1+c2)`, which targets the right
measure only at the uniform point. That is why the server historically
restricted CFTP to all-weights-equal-1.

The correct single-site rule is the four-face heat-bath probability (the same
one `sampler.py` uses), and the coupling of the two extremal chains driven by
shared uniforms is monotone exactly on

    C >= A   and   C >= B,        A = a1a2, B = b1b2, C = c1c2

so CFTP is valid on that whole region, not merely at the point. Outside it no
coupling is monotone at all -- the marginals are not ordered there -- so this
module refuses rather than returning something it cannot justify.
"""
from __future__ import annotations

import math

import numpy as np

from . import faces
from .boundary import boundary_extremes

# Optional C accelerator. Imported defensively: it compiles on first use, and
# nothing it can fail at -- missing compiler, read-only cache, unknown
# platform -- may stop this module importing. _csweep is None only if the
# module itself is absent or broken.
try:
    from . import _csweep
except Exception:  # pragma: no cover - import must never be fatal
    _csweep = None

try:
    from . import _csweep2
except Exception:            # pragma: no cover
    _csweep2 = None

# The (l,t,b,r) -> label map lives in domains.FACE, which is the single
# source for it; _weight_table below is the only encoding of it in this
# module. An unused copy used to sit here, and after the b1/b2 correction it
# disagreed with that table: it still called (0,1,1,0) b1 where the table
# calls it b2. Nothing imported it, so it changed no result -- it was just a
# second answer to the question, sitting at the top of the module that owns
# the first one.


def in_monotone_region(w, tol=1e-12):
    """Monotone iff c1c2 >= a1a2 and c1c2 >= b1b2.

    The hand calculation was done in this code's original labelling, where
    it read b1b2 >= a1a2 and b1b2 >= c1c2. Those labels had b and c swapped
    relative to the standard six-vertex convention (confirmed against the
    Izergin-Korepin determinant, and by the fact that the single N=1
    DWBC configuration is a c-vertex). With the labels corrected, the same
    theorem reads with c dominant.

    This is the antiferroelectric-favouring direction, so the monotone
    region *contains* Delta < -1 rather than excluding it: Gorin's Figure 17
    bottom (a=b=1, c=sqrt(8), Delta=-3) lies inside it and can be sampled
    exactly.

    The tolerance is relative to the scale of the products, not absolute.
    The Boltzmann measure is invariant under scaling all six weights by a
    common lambda (the factor cancels against the partition function), so
    this predicate must be too. With an absolute tol, it was not: the
    non-monotone point a=b=1, c=1/2 was correctly refused at lambda=1 and
    accepted at lambda=1e-6, where the products are themselves below 1e-12.
    CFTP would then have run on it without a monotone coupling, which makes
    its coalescence test meaningless -- a silently wrong sample rather than
    the refusal the caller relies on. Weights are only required to be
    finite and positive, so that scale is reachable from the API.
    """
    A = w["a1"] * w["a2"]
    B = w["b1"] * w["b2"]
    C = w["c1"] * w["c2"]
    scale = max(A, B, C)
    if not scale > 0.0:
        return False
    eps = tol * scale
    return (C >= A - eps) and (C >= B - eps)


def _weight_table(w):
    """16-entry lookup indexed by the packed bits (l,t,b,r) -> l*8+t*4+b*2+r.

    Replaces a chain of six full-array np.where calls with a single take.
    Profiling showed the where-chain was ~79% of sweep time: it is invoked 32
    times per sweep, and each call walked the whole n^2 array six times
    regardless of which few entries mattered.

    The labelling itself lives in sixvertex/faces.py. This used to spell out
    all six rows here, which made it one of five independent Python
    statements of the same convention -- the arrangement that let b1 and b2
    sit swapped in one of them while the others were right.
    """
    return np.array(faces.weight_list(w), dtype=np.float64)


def _face_weights(tl, tr, bl, br, tbl):
    """Face weights for arrays of corner heights, via a packed-bit lookup."""
    idx = (((bl - tl) == 1).astype(np.int8) << 3)
    idx |= (((tr - tl) == 1).astype(np.int8) << 2)
    idx |= (((br - bl) == 1).astype(np.int8) << 1)
    idx |= (((br - tr) == 1).astype(np.int8))
    return tbl[idx]


def extremal_height(n, kind):
    """The minimal ("lo") or maximal ("hi") height function for DWBC.

    `kind` is validated, and that is not pedantry. The branch used to be
    `if kind == "lo": ... else: <hi>`, so ANY other value -- "low", "LO",
    None, "" -- silently returned the hi height. A caller that typed the lo
    request wrong would start BOTH CFTP chains from the same configuration;
    they would then agree forever, coalesce at the first T, and the sampler
    would report an exact sample that is really a short run of one chain.

    Measured at n=6, Delta=-3, on the number of c-faces over 4000 samples,
    with the noise floor set by two independent exact runs:

        TV(exact, exact)          0.0255     <- noise floor
        TV(correct CFTP, exact)   0.0115     inside it
        TV(typo'd CFTP, exact)    0.0543     2.1x the floor -- wrong measure

    and the only symptom visible to a user was that it looked FASTER:
    attempts 1, sweeps 8 against the correct attempts 3, sweeps 32, because
    the doubling schedule never has to run. Faster reads as good news.
    """
    if kind not in ("lo", "hi"):
        raise ValueError(
            f"kind must be 'lo' or 'hi', got {kind!r}; anything but 'lo' "
            f"used to return the 'hi' height silently")
    i = np.arange(n + 1).reshape(-1, 1).astype(np.int64)
    j = np.arange(n + 1).reshape(1, -1).astype(np.int64)
    corners = [(0, 0, 0), (n, 0, n), (0, n, n), (n, n, 0)]
    if kind == "lo":
        H = np.full((n + 1, n + 1), -(10 ** 9), dtype=np.int64)
        for a, b, hv in corners:
            H = np.maximum(H, hv - (np.abs(i - a) + np.abs(j - b)))
    else:
        H = np.full((n + 1, n + 1), 10 ** 9, dtype=np.int64)
        for a, b, hv in corners:
            H = np.minimum(H, hv + (np.abs(i - a) + np.abs(j - b)))
    return H.astype(np.float64)


def _colour_indices(n):
    """Flat indices of the interior sites of each colour class, with the flat
    offsets of their neighbours.

    Working on the ~n^2/4 active sites of a colour class rather than the whole
    (n+1)^2 grid is worth roughly a factor of four: profiling showed the face
    weights dominated the sweep, and three quarters of every array they
    touched was discarded by the colour mask immediately afterwards.
    """
    size = n + 1
    i, j = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    interior = (i > 0) & (i < n) & (j > 0) & (j < n)
    colour = (i % 2) * 2 + (j % 2)
    out = []
    for c in range(4):
        idx = np.flatnonzero((interior & (colour == c)).ravel())
        out.append(idx)
    return out, size


def _sweep(H, tbl, rnd, colour_idx, size):
    """One full sweep over the 4-colouring, driven by the field `rnd`.

    Operates on flat views restricted to each colour class.
    """
    Hf = H.ravel()
    rf = rnd.ravel()
    for idx in colour_idx:
        N = Hf[idx - size]; S = Hf[idx + size]
        W = Hf[idx - 1];    E = Hf[idx + 1]
        flip = (N == S) & (S == E) & (E == W)
        if not flip.any():
            continue
        sel = idx[flip]
        N = Hf[sel - size]; S = Hf[sel + size]
        W = Hf[sel - 1];    E = Hf[sel + 1]
        NW = Hf[sel - size - 1]; NE = Hf[sel - size + 1]
        SW = Hf[sel + size - 1]; SE = Hf[sel + size + 1]

        v = N
        up, dn = v + 1, v - 1
        Wup = (_face_weights(NW, N, W, up, tbl) * _face_weights(N, NE, up, E, tbl) *
               _face_weights(W, up, SW, S, tbl) * _face_weights(up, E, S, SE, tbl))
        Wdn = (_face_weights(NW, N, W, dn, tbl) * _face_weights(N, NE, dn, E, tbl) *
               _face_weights(W, dn, SW, S, tbl) * _face_weights(dn, E, S, SE, tbl))
        tot = Wup + Wdn
        p_up = np.where(tot > 0, Wup / np.maximum(tot, 1e-300), 0.5)
        Hf[sel] = np.where(rf[sel] < p_up, up, dn)
    return H


# ---------------------------------------------------------------------------
# Optional compiled sweep.
#
# The numpy sweep already restricts work to the active colour class, but still
# allocates a dozen temporary arrays per class. A compiled explicit loop avoids
# them: measured 76x at n=40, 30x at n=80, 16x at n=128, with bit-for-bit
# identical output -- it consumes the same random values at the same positions,
# so it is the same computation, not an approximation.
#
# numba is optional; without it everything falls back to the numpy path, which
# remains the reference implementation.
# ---------------------------------------------------------------------------
try:
    from numba import njit as _njit
    _HAS_NUMBA = True
except ImportError:                                     # pragma: no cover
    _HAS_NUMBA = False


if _HAS_NUMBA:
    @_njit(cache=True)
    def _sweep_compiled(Hf, tbl, rf, idx_tuple, size):
        for ci in range(len(idx_tuple)):
            idx = idx_tuple[ci]
            for k in range(idx.shape[0]):
                p = idx[k]
                N = Hf[p - size]; S = Hf[p + size]
                W = Hf[p - 1];    E = Hf[p + 1]
                if not (N == S and S == E and E == W):
                    continue
                NW = Hf[p - size - 1]; NE = Hf[p - size + 1]
                SW = Hf[p + size - 1]; SE = Hf[p + size + 1]
                v = N
                up = v + 1.0; dn = v - 1.0
                wu = 1.0; wd = 1.0
                for which in range(2):
                    cen = up if which == 0 else dn
                    acc = 1.0
                    for f in range(4):
                        if f == 0:
                            tl = NW;  tr = N;   bl = W;   br = cen
                        elif f == 1:
                            tl = N;   tr = NE;  bl = cen; br = E
                        elif f == 2:
                            tl = W;   tr = cen; bl = SW;  br = S
                        else:
                            tl = cen; tr = E;   bl = S;   br = SE
                        i = 0
                        if bl - tl == 1.0: i += 8
                        if tr - tl == 1.0: i += 4
                        if br - bl == 1.0: i += 2
                        if br - tr == 1.0: i += 1
                        acc *= tbl[i]
                    if which == 0: wu = acc
                    else:          wd = acc
                tot = wu + wd
                pu = 0.5 if tot <= 0.0 else wu / tot
                Hf[p] = up if rf[p] < pu else dn
        return Hf


# How often the C driver compares the two chains to see whether they have met.
# Once they agree they stay equal, so the second chain can be dropped for the
# rest of the run; the comparison is two memcmps, so doing it every sweep would
# cost more than it saves, and doing it rarely wastes the saving.
_COALESCENCE_CHECK_EVERY = 64


def _rand_field(master_seed, k, shape):
    """Randomness for virtual time -k. Reused across doublings so that a
    longer run reproduces the tail of a shorter one, as CFTP requires."""
    ss = np.random.SeedSequence([int(master_seed), int(k)])
    return np.random.default_rng(ss).random(shape)


def _estimate_T(n, weights=None):
    """Starting window for the doubling schedule.

    The schedule multiplies T by two until the chains coalesce, so the total
    work is about twice the first T that works. Starting at 8 therefore costs
    roughly 2x the answer; starting at a good guess costs 1x. The whole game
    is the quality of this guess, and a doubling factor of two is already the
    optimum -- total work is bounded by r^2/(r-1) times the true T, which is
    minimised at r = 2.

    Overshooting is cheap and undershooting is not: if the guess is above the
    coalescence time the run costs the guess, whereas each doubling short of it
    adds another full pass. So this aims at the high end of what is observed.

    This affects efficiency only. Coalescence is what certifies the sample, so
    any starting window gives an exact result, and a sample is independent of T
    once the chains have met -- verified directly: at n=64 the default 16384,
    a hand-set 10240 and 1048576 all produce the identical configuration.

    WHAT IS MEASURED. The quantity that matters is the smallest T the doubling
    procedure accepts, which is NOT the forward coalescence time: a run of
    length s uses the LAST s random fields, not the first s, so observing the
    two chains meet s sweeps into a long run says nothing about whether a run
    of length s would have coalesced. So it was measured by doing what
    cftp_sample does -- try 8, 16, 32, ... and record the first T that works --
    over five seeds at each point:

        T*/n^2, median of five seeds        n=64    n=96   n=128
            Delta =  0.0                    1.00    1.78    1.00
            Delta = -0.5                    1.00    0.89    1.00
            Delta = -1.0                    1.00    1.78    2.00
            Delta = -2.0                    1.00    1.78    2.00
            Delta = -3.0                    2.00    3.56    8.00

    Two things follow. For Delta >= -2, every one of the sixty runs had
    T* <= 2 n^2, with no trend in n. Below that the ratio climbs with n, and
    the deeper into the antiferroelectric phase the sooner it starts
    (medians again, five seeds):

        T*/n^2                  n=32   n=48   n=64   n=96  n=128  n=160
            Delta = -2.5        2.00   1.78   2.00   1.78   2.00   2.56
            Delta = -3.0        2.00   1.78   2.00   3.56   8.00  10.24
            Delta = -4.0        2.00   3.56  16.00  28.44     --     --

    Hence the split below. For Delta >= -2 the guess is 2.5 n^2, a 25% margin
    over the largest T* observed, and NOT rounded up to a power of two: the
    doubling sequence does not require powers of two, and rounding wastes up to
    a factor of two on its own. At n=128 that is 40960 against the previous
    65536. An unlucky seed costs one extra doubling, which is the trade this
    makes knowingly.

    WHAT IS KNOWN TO BE WRONG BELOW Delta = -2, and why it is still here. The
    old comment claimed a factor of 2.5 "sits inside that range at every size
    tested"; the table above shows it does not. At Delta = -3 the guess
    undershoots from n=128 on, and the doubling then costs about 1.75x the
    sweeps a correct guess would -- 458752 against 262144 at n=160. At
    Delta = -4 it undershoots by n=64.

    It is left alone, and this has now been settled rather than assumed. The
    crossover WAS characterised: fitting

        T* = 2 n^2 max(1, (n / n_c)^alpha),   n_c = A exp(B / lambda)

    with Delta = -cosh(lambda) gives A = 0.30, B = 9.75, alpha = 2.5, and an
    rms error of 0.32 doublings, i.e. 1.25x in T*, over the nineteen measured
    points. B = 9.75 against pi^2 = 9.8696 is almost certainly not a
    coincidence: exp(-pi^2 / lambda) is the elliptic nome in Baxter's
    antiferroelectric parametrisation, so n_c is tracking the correlation
    length.

    And it does not help. Scoring every rule against the measured per-seed
    T* values, as expected sweeps relative to a perfect oracle:

        perfect oracle (unattainable: T* depends on the seed)    1.00x
        best fixed window per (n, Delta), chosen with hindsight  1.21x
        the window in place                                      1.68x
        the fitted model, used directly                          2.08x
        the fitted model, best variant found                     1.50x

    The fitted model is WORSE than the crude window it would replace, despite
    tracking T* to 1.25x, because the cost is asymmetric: undershooting by a
    few percent buys a whole extra doubling, while overshooting costs only the
    overshoot. A systematically high guess is worth more than an accurate one.
    The best variant found claws back 1.12x, in-sample, with three fitted
    parameters and a margin chosen after the fact on nineteen cells -- which is
    not a result.

    The ceiling is 1.39x over the current window and needs hindsight to reach,
    because the binding constraint is not the estimate: T* varies by a factor
    of two to four ACROSS SEEDS at fixed (n, Delta) -- the five seeds at
    Delta=-3, n=96 ranged over exactly that -- and no function of n and Delta
    can predict a per-seed quantity. The doubling schedule already caps the
    waste at 2x, which is most of the way to the 1.21x that perfect per-cell
    knowledge would give.

    Delta is also not the whole story: these were all measured at a1=a2=b1=b2=1,
    where Delta fixes c, and nothing here establishes that the anisotropic
    weights at the same Delta behave the same way. That is a second reason the
    tuned branch is kept to the regime where the ratio is flat.
    """
    # Only used where it demonstrably helps. Below n=64 a run is a fraction of
    # a second anyway, and a fixed factor overshoots badly at small n: at n=24
    # a start of 2048 did 2048 sweeps where doubling from 8 coalesced at 512
    # and did 1016. The table above starts at n=32 for the same reason.
    if n < 64:
        return 8

    if weights is not None:
        A = weights["a1"] * weights["a2"]
        B = weights["b1"] * weights["b2"]
        C = weights["c1"] * weights["c2"]
        denom = 2.0 * math.sqrt(A * B) if A * B > 0 else 0.0
        if denom > 0:
            d = (A + B - C) / denom
            if d >= -2.0:
                return int(math.ceil(2.5 * n * n))

    # Delta < -2, or weights not supplied: the conservative power-of-two form.
    target = 2.5 * n * n
    T = 8
    while T < target:
        T *= 2
    return T


def cftp_sample(n, weights, master_seed=None, initial_T=None, max_T=1 << 20,
                progress_cb=None, check_monotone=False,
                 fast_rng=False, boundary=None):
    """Draw one exact sample. Raises ValueError outside the monotone region.

    ``boundary`` replaces domain wall boundary conditions with another fixed
    boundary; see sixvertex/boundary.py.
    """
    if not in_monotone_region(weights):
        A = weights["a1"] * weights["a2"]
        B = weights["b1"] * weights["b2"]
        C = weights["c1"] * weights["c2"]
        raise ValueError(
            f"weights outside the monotone region (A={A:.4g}, B={B:.4g}, "
            f"C={C:.4g}): CFTP requires c1c2 >= a1a2 and c1c2 >= b1b2. "
            f"Outside it no coupling of the update is monotone, so no CFTP "
            f"scheme is valid here."
        )
    if master_seed is None:
        master_seed = int(np.random.randint(0, 2 ** 31 - 1))

    colour_idx, size = _colour_indices(n)
    tbl = _weight_table(weights)
    if initial_T is None:
        initial_T = _estimate_T(n, weights)
    if boundary is None:
        start = extremal_height(n, "lo"), extremal_height(n, "hi")
    else:
        start = boundary_extremes(n, boundary)
    T, attempts, violations = initial_T, 0, 0
    pu = None
    while T <= max_T:
        attempts += 1
        Hlo, Hhi = start[0].copy(), start[1].copy()

        # Four tiers, fastest first. All four are bit-for-bit identical to the
        # numpy reference -- they consume the same random values at the same
        # positions -- so the choice is purely about speed, and every recorded
        # seed reproduces its sample whichever tier runs.
        #
        # END-TO-END through this function at Delta=-1, from
        # experiments/bench_sweep.py, which reproduces the table:
        #
        #     n   sweeps    numpy    numba        C   _sweep2   vs C
        #    16      256    0.25s    0.01s    0.01s     0.00s    4.8x
        #    32     1024    1.08s    0.06s    0.08s     0.01s    7.1x
        #    64    10240    6.80s    0.86s    1.21s     0.09s   13.1x
        #   128    40960   49.99s   13.09s   17.76s     0.79s   22.4x
        #
        # The _sweep2 column was 0.06s and 0.62s on an earlier container, for
        # 19.7x and 29.6x. Bisection says the code did not change: the commit
        # that produced those measures 0.095s at n=64 today, like the current
        # code, while its numpy, numba and C columns reproduce within 2%. See
        # the README for what was ruled out. Ratios within one run are sound;
        # absolute values do not carry between machines.
        #
        # These are deliberately NOT per-sweep kernel numbers. Micro-benchmarks
        # of this loop have been wrong twice, in opposite directions and for
        # the same underlying reason -- a loop that reuses one random field
        # drives H to a near-fixed point where almost nothing flips, and a
        # measurement taken from the frozen start sees a 1% active fraction
        # instead of the 14-40% a real run has. Both made a change look good
        # that was worth nothing. The table above is what a caller experiences.
        #
        # The top tier runs the whole k-loop in C: the per-site face
        # arithmetic collapses to a sixteen-entry table, the grid is stored
        # split by column parity with the heights as 32-bit integers, so the
        # update vectorises sixteen sites at a time under AVX-512, the random
        # field is generated sixteen at a time
        # too, each sweep's PCG64 seed is derived in C rather than through
        # numpy, the two chains run on separate threads, and the second chain
        # is dropped once they have met. See _sweep2.c, which documents what
        # was tried and rejected as well.
        #
        # numba stays ahead of the single-sweep C tier, so it is preferred
        # over that one; but it is an optional heavy dependency and in
        # practice usually absent, and _sweep2 beats it too.
        # Fastest tier first: it runs the entire k-loop in C, so it replaces
        # the loop below rather than the body of it. check_monotone needs a
        # comparison after every single sweep, which the driver does not
        # expose, so that option falls back to the per-sweep tiers.
        if (_csweep2 is not None and _csweep2.available()
                and not check_monotone):
            # Rebuilt whole on a retry rather than prepending the new head
            # to the old tail. That reuse is what CFTP requires of the
            # randomness, and the schedule does have the previous attempt's
            # as its tail, but since this is computed in C it is 4 ms at
            # T = 131072 and not worth the bookkeeping.
            sched = _csweep2.schedule(master_seed, T)
            if pu is None:
                pu = _csweep2.weight_pu(tbl)
            _csweep2.run(Hlo.ravel(), Hhi.ravel(), pu, n, sched,
                         check_every=_COALESCENCE_CHECK_EVERY,
                         fast_rng=fast_rng)
            if progress_cb is not None:
                progress_cb(T, attempts, bool(np.array_equal(Hlo, Hhi)))
            if np.array_equal(Hlo, Hhi):
                return Hlo.astype(np.int16), {
                    "sweeps": T, "attempts": attempts,
                    "master_seed": int(master_seed), "method": "cftp"}
            T *= 2
            continue

        idx_tuple = tuple(colour_idx) if _HAS_NUMBA else None
        sweep_lo = sweep_hi = None
        if not _HAS_NUMBA and _csweep is not None and _csweep.available():
            sweep_lo = _csweep.Sweeper(Hlo, tbl, colour_idx, size).sweep
            sweep_hi = _csweep.Sweeper(Hhi, tbl, colour_idx, size).sweep

        for k in range(T, 0, -1):
            rnd = _rand_field(master_seed, k, Hlo.shape)
            if _HAS_NUMBA:
                _sweep_compiled(Hlo.ravel(), tbl, rnd.ravel(), idx_tuple, size)
                _sweep_compiled(Hhi.ravel(), tbl, rnd.ravel(), idx_tuple, size)
            elif sweep_lo is not None:
                sweep_lo(rnd)
                sweep_hi(rnd)
            else:
                Hlo = _sweep(Hlo, tbl, rnd, colour_idx, size)
                Hhi = _sweep(Hhi, tbl, rnd, colour_idx, size)
            if check_monotone and not np.all(Hlo <= Hhi):
                violations += 1
        if progress_cb is not None:
            progress_cb(T, attempts, bool(np.array_equal(Hlo, Hhi)))
        if np.array_equal(Hlo, Hhi):
            info = {"sweeps": T, "attempts": attempts,
                    "master_seed": int(master_seed), "method": "cftp"}
            if check_monotone:
                info["monotonicity_violations"] = violations
            return Hlo.astype(np.int16), info
        T *= 2
    raise RuntimeError(f"did not coalesce within {max_T} sweeps")
