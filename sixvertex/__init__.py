"""Samplers for the six-vertex model with domain-wall boundary conditions.

Three exact methods, covering complementary regimes:

``exact_sample``
    Sequential transfer-matrix sampling. Exact for *arbitrary* positive
    weights, but its cost grows like ``C(n, n/2)``, so it is limited to
    roughly ``n <= 14``.

``cftp_sample``
    Coupling from the past with the four-face heat-bath rule. Exact wherever
    the coupling is monotone, which is precisely

        c1*c2 >= a1*a2   and   c1*c2 >= b1*b2

    Outside that region no monotone coupling of the single-site update exists
    at all, so the function refuses rather than returning something it cannot
    justify. Cost scales like ``n^4``.

``free_fermion_sample``
    Domino shuffling on the Aztec diamond, pushed forward to a height
    function. Exact, with no Markov chain and no coalescence wait, but only at
    the symmetric free-fermion point ``a1 = a2 = b1 = b2 = a`` and
    ``c1 = c2 = a*sqrt(2)``. Cost scales like ``n^3`` rather than ``n^4``, so
    it beats ``cftp_sample`` by 58x at ``n = 128`` and 210x at ``n = 512``.
    Covers the whole free-fermion locus ``a1a2 + b1b2 = c1c2``, since the
    DWBC measure depends on those products alone; ``is_free_fermion`` tests
    whether weights qualify.

``stochastic.sample``
    The stochastic six-vertex model with step initial condition and free exit.
    There the vertex weights are conditional probabilities, so a configuration
    is generated in one sweep of the lattice: exact, ``O(n^2)``, no Markov
    chain. Covers ``Delta >= 1``.

``SixVertexSampler`` is the general-weight single-site heat-bath chain. It is
correct for any weights, but it is a Markov chain: in the ordered phases it
mixes slowly, and what you draw from it is not guaranteed to be a sample from
the measure.

Conventions follow the standard six-vertex labelling, checked against the
Izergin-Korepin determinant for DWBC (itself validated by reproducing the
alternating-sign-matrix numbers 1, 2, 7, 42, 429 at the ice point). With
``A = a1*a2``, ``B = b1*b2``, ``C = c1*c2`` the anisotropy is

    Delta = (A + B - C) / (2 * sqrt(A * B))
"""
from __future__ import annotations

import math as _math

from .sampler import SixVertexSampler
from .exact import exact_sample, ExactSampler, MAX_EXACT_N
from .cftp_exact import cftp_sample, in_monotone_region
from .boundary import BoundaryError, piecewise_boundary
from .bits import bits_sample, shuffle_sample
from .grown import grown_sample
from .runs import exact_run
from . import stochastic

__version__ = "0.1.0"

__all__ = [
    "SixVertexSampler", "exact_sample", "ExactSampler", "cftp_sample",
    "bits_sample", "shuffle_sample", "grown_sample", "exact_run",
    "in_monotone_region", "stochastic", "delta", "sample", "MAX_EXACT_N",
    "free_fermion_sample", "is_free_fermion",
    "free_fermion_creation_probability",
    "piecewise_boundary", "BoundaryError",
    "__version__",
]


_ROOT2 = _math.sqrt(2.0)


def is_free_fermion(weights, tol=1e-12):
    """Do these weights sit on the free-fermion locus ``A + B = C``?

    With ``A = a1*a2``, ``B = b1*b2``, ``C = c1*c2`` that is exactly
    ``Delta = 0``. No symmetry between the two weights of a pair is needed:
    under DWBC every configuration has ``#a1 = #a2``, ``#b1 = #b2`` and
    ``#c1 - #c2 = n``, so a configuration's weight is ``A^α B^β C^γ`` times a
    factor that does not depend on the configuration. The measure therefore
    depends on the products alone, which is checked here and, for the general
    domains, by ``test_label_swaps_leave_the_measure_invariant_on_general_
    domains_too``. Splitting ``a1 = 1/2, a2 = 2`` moves no probability at all.

    So the Aztec fast path covers the whole locus: any such weights have the
    law of the symmetric point ``sqrt(A), sqrt(B), sqrt(C)``, which shuffling
    samples with a creation coin of ``B/C``.
    """
    try:
        w = [float(weights[k]) for k in ("a1", "a2", "b1", "b2", "c1", "c2")]
    except (KeyError, TypeError, ValueError):
        return False
    # Each weight individually, not just the products. Checking only A, B, C
    # let a1 = a2 = -1 through, since (-1)*(-1) = 1: the products are positive
    # and the locus condition holds, so the fast path would have sampled from
    # weights the rest of the package refuses outright (_parse_request and
    # ExactSampler both demand every weight be strictly positive, because the
    # Boltzmann measure is undefined otherwise).
    if not all(v > 0.0 for v in w):
        return False
    A, B, C = w[0] * w[1], w[2] * w[3], w[4] * w[5]
    return abs(A + B - C) <= tol * max(A, B, C)


def free_fermion_creation_probability(weights):
    """The horizontal-fill probability shuffling needs for these weights.

    ``B/C`` with ``B = b1*b2`` and ``C = c1*c2``; the complementary ``A/C`` is
    the chance of a vertical fill. At the symmetric point these are ``b^2/c^2``
    and ``a^2/c^2``. Raises unless the weights pass ``is_free_fermion``.
    """
    if not is_free_fermion(weights):
        raise ValueError(
            "the Aztec fast path needs a1*a2 + b1*b2 = c1*c2 (Delta = 0); "
            "these weights are not on that locus")
    B = float(weights["b1"]) * float(weights["b2"])
    C = float(weights["c1"]) * float(weights["c2"])
    return B / C


def free_fermion_sample(n, weights=None, count=1, master_seed=None):
    """Exact samples on the symmetric free-fermion curve, without a chain.

    Returns an array of shape ``(count, n+1, n+1)`` of height functions, equal
    in law to ``cftp_sample`` at the same weights -- verified by enumerating
    every tiling at ``n = 2, 3, 4``, where the fibre fractions equal the
    Boltzmann probabilities exactly, not just statistically.

    ``weights`` defaults to ``a = b = 1, c = sqrt(2)``; any point of the
    free-fermion locus is allowed, symmetric or not, and the creation coin is
    set from it. Anything off the locus is refused rather than approximated.

    All ``count`` samples come from one random stream. Calling this repeatedly
    with consecutive seeds does not give independent samples; see
    ``sixvertex/_aztec.py`` for the measured bias.
    """
    from . import _aztec

    if weights is None:
        weights = {"a1": 1.0, "a2": 1.0, "b1": 1.0, "b2": 1.0,
                   "c1": _ROOT2, "c2": _ROOT2}
    p_h = free_fermion_creation_probability(weights)
    if not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    if not isinstance(count, int) or count < 1:
        raise ValueError(f"count must be a positive integer, got {count!r}")
    if not _aztec.available():
        raise RuntimeError(
            f"the free-fermion fast path needs its C extension, which could "
            f"not be built: {_aztec.status()}")
    if master_seed is None:
        import secrets

        master_seed = secrets.randbits(63)
    return _aztec.heights(n, count, seed=int(master_seed), p_h=p_h)


def delta(weights):
    """Anisotropy parameter. < -1 antiferroelectric, (-1,1) disordered,
    > 1 ferroelectric."""
    A = weights["a1"] * weights["a2"]
    B = weights["b1"] * weights["b2"]
    C = weights["c1"] * weights["c2"]
    return (A + B - C) / (2.0 * _math.sqrt(A * B))


def sample(n, weights, seed=None, method="auto"):
    """Draw one exact sample, choosing a method valid for the input.

    ``method="auto"`` uses the sequential sampler when ``n`` is small enough,
    and CFTP otherwise when the weights admit a monotone coupling. It raises
    rather than falling back on an approximate method: a configuration that is
    not a sample from the measure is worse than no configuration.

    Returns ``(height_function, info)``; ``info["method"]`` records what ran.
    """
    if method not in ("auto", "sequential", "cftp"):
        raise ValueError(f"unknown method {method!r}")

    # All six weights are required, and the reason is a real inconsistency
    # this used to have. The sequential route forwards **weights to
    # exact_sample, whose signature defaults each one to 1.0, so a partial
    # dict was silently completed with ones -- a sample from a DIFFERENT
    # measure than the caller asked for, with no complaint. The CFTP route
    # instead hit a bare KeyError from in_monotone_region. So
    # sample(4, {"c1": 2, "c2": 2}) returned a uniform-ish picture while
    # sample(16, {"c1": 2, "c2": 2}) raised KeyError: 'a1' -- the same call
    # behaving differently either side of the routing boundary, and the
    # quieter half being the dangerous one.
    _need = ("a1", "a2", "b1", "b2", "c1", "c2")
    missing = [k for k in _need if k not in weights]
    extra = [k for k in weights if k not in _need]
    if missing or extra:
        raise ValueError(
            "weights must give exactly a1, a2, b1, b2, c1, c2"
            + (f"; missing {missing}" if missing else "")
            + (f"; unexpected {extra}" if extra else "")
            + ". They are not defaulted here: a partial dict used to be "
              "completed with ones on one routing branch and to raise "
              "KeyError on the other.")

    if method == "sequential" or (method == "auto" and n <= MAX_EXACT_N):
        if n > MAX_EXACT_N:
            raise ValueError(
                f"the sequential sampler is limited to n <= {MAX_EXACT_N}; "
                f"its cost grows like C(n, n/2)")
        return exact_sample(n, seed=seed, **weights)

    if in_monotone_region(weights):
        return cftp_sample(n, weights, master_seed=seed)

    A = weights["a1"] * weights["a2"]
    B = weights["b1"] * weights["b2"]
    C = weights["c1"] * weights["c2"]
    raise ValueError(
        f"no exact method available for n={n} at these weights "
        f"(A={A:.4g}, B={B:.4g}, C={C:.4g}, Delta={delta(weights):+.4g}). "
        f"The sequential sampler is limited to n <= {MAX_EXACT_N}, and CFTP "
        f"requires c1*c2 >= a1*a2 and c1*c2 >= b1*b2 -- outside that region "
        f"no monotone coupling of the update exists."
    )
