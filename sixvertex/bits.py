"""Coupling from the past with one bit per site: the fast exact sampler.

The method is described and justified in _bits.c. It draws from the same
measure as cftp_exact.cftp_sample and is some thirty times faster, by updating
up to 512 sites with one instruction, but it uses its random numbers
differently, so a seed names a different sample here than there. Which one a
sample came from is in info["method"]: "cftp-bits" or "cftp".

The page draws with this one; its links say v=2, and those that say v=1 are
drawn by the other.

Needs a C compiler the first time it is used, and has no fallback.
"""
from __future__ import annotations

import ctypes
import math
import pathlib

import numpy as np

from sixvertex import _cbuild

BLOCK = 64                              # sweeps; as in _bits.c
_lib = _status = None


def _configure(lib):
    D = ctypes.POINTER(ctypes.c_double)
    U = ctypes.POINTER(ctypes.c_uint32)
    ll, d = ctypes.c_longlong, ctypes.c_double
    lib.sixvertex_bits_sample.restype = ll
    lib.sixvertex_bits_sample.argtypes = [
        D, D, D, ll, d, d, d, D, U, ctypes.c_int, ll, ll,
        ctypes.POINTER(ctypes.c_int)]
    lib.sixvertex_bits_sweeps.restype = ctypes.c_int
    lib.sixvertex_bits_sweeps.argtypes = [
        D, D, ll, d, d, d, D, U, ctypes.c_int, ll, ctypes.c_int]
    lib.sixvertex_shuffle_sample.restype = ctypes.c_int
    lib.sixvertex_shuffle_sample.argtypes = [ll, d, U, ctypes.c_int, D]
    lib.sixvertex_bits_chain.restype = ctypes.c_int
    lib.sixvertex_bits_chain.argtypes = [
        D, ll, d, d, d, D, U, ctypes.c_int, ll, ll]


def _load():
    global _lib, _status
    if _status is None:
        _lib, _status = _cbuild.build_and_load(
            pathlib.Path(__file__).with_name("_bits.c"), "bits",
            [_cbuild.REQUIRED_FLAGS + _cbuild.TUNING_FLAGS,
             _cbuild.REQUIRED_FLAGS], _configure)
    return _lib


def available() -> bool:
    return _load() is not None


def handles(w) -> bool:
    """Whether these weights can be sampled this way: c1c2 >= a1a2 and
    b1b2, where the coupling is monotone, and no weight zero."""
    from sixvertex.cftp_exact import in_monotone_region
    return in_monotone_region(w) and min(w.values()) > 0


def first_window(gap, w, share=1.0) -> int:
    """How many blocks to go back at first. Does not affect the sample.

    ``gap`` is the largest difference between the two starting heights, n for
    domain walls. Fitted to the number of sweeps the chains take to meet,
    measured at Delta from 0.5 to -10. Down to about -2 that is about gap^2, a
    little more for each doubling and near Delta = 1/2. Below, there is a flat
    region whose level single flips change only by moving a wall across it, and
    the number grows like exp(kappa gap) as well (experiments/meeting_time.c).
    Other shapes follow the gap within a factor of two or three, and other
    boundaries of the square need about 0.6 as many.
    """
    A, B, C = w["a1"] * w["a2"], w["b1"] * w["b2"], w["c1"] * w["c2"]
    d = (A + B - C) / (2 * math.sqrt(A * B))
    kappa = max(0.0, 0.019 * (-d - 2), 0.036 * (-d - 2.6))
    level = 0.4 / (1 + 0.3 * max(0.0, -d - 5)) * math.expm1(min(60.0, kappa * gap))
    per_site = (1.2 + 0.12 * max(0.0, math.log2(gap / 64))
                + 2.8 * max(0.0, d) ** 2 + level)
    return max(1, math.ceil(share * per_site * gap * gap / BLOCK))


def _doubles(x):
    return x.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _seed(master_seed):
    x = int(master_seed)
    if x < 0:
        raise ValueError("expected non-negative integer")
    if x >> 512:
        raise ValueError("the seed must be below 2^512")
    words = [x & 0xFFFFFFFF]
    while x := x >> 32:
        words.append(x & 0xFFFFFFFF)
    return (ctypes.c_uint32 * len(words))(*words), len(words)


def _products(w):
    return w["a1"] * w["a2"], w["b1"] * w["b2"], w["c1"] * w["c2"]


def _pair(n, boundary, mask):
    """The extreme configurations, and what may not move besides the rim."""
    if mask is not None:
        from sixvertex import domains
        lo, hi = domains.extremal_heights(mask)
        domains.check_monotone_precondition(mask)
        fixed = (~np.asarray(domains.free_corners(mask), dtype=bool)).astype(np.float64)
        inside = domains.corner_mask(mask)
        lo, hi = np.where(inside, lo, 0), np.where(inside, hi, 0)
    else:
        from sixvertex.boundary import boundary_extremes
        from sixvertex.cftp_exact import extremal_height
        fixed = None
        lo, hi = ((extremal_height(n, "lo"), extremal_height(n, "hi"))
                  if boundary is None else boundary_extremes(n, boundary))
    return (np.ascontiguousarray(lo, dtype=np.float64),
            np.ascontiguousarray(hi, dtype=np.float64), fixed)


def bits_sample(n, weights, master_seed=None, boundary=None, mask=None,
                initial_T=None, max_T=1 << 24):
    """Draw one exact sample: (heights, info).

    Domain wall boundary conditions, or another fixed ``boundary`` as in
    cftp_sample, or a general domain given by its ``mask`` of cells, as in
    domains.domain_mask, whose heights are 0 outside the domain.
    """
    lib = _load()
    if lib is None:
        raise RuntimeError(f"the bit sampler did not build: {_status}")
    if not handles(weights):
        raise ValueError("the bit sampler needs c1c2 >= a1a2, c1c2 >= b1b2 "
                         "and no weight zero")
    if mask is not None and np.shape(mask) != (n, n):
        raise ValueError(f"the mask must be {n} x {n}")
    if master_seed is None:
        master_seed = int(np.random.randint(0, 2 ** 31 - 1))
    words, count = _seed(master_seed)
    lo, hi, fixed = _pair(n, boundary, mask)
    first = (math.ceil(initial_T / BLOCK) if initial_T else
             first_window(max(1, int((hi - lo).max())), weights,
                          1.0 if boundary is None else 0.6))
    if not initial_T:
        first = min(first, max(1, max_T // BLOCK))
    out, attempts = np.empty_like(lo), ctypes.c_int()
    used = lib.sixvertex_bits_sample(
        _doubles(lo), _doubles(hi), _doubles(out), n, *_products(weights),
        None if fixed is None else _doubles(fixed), words, count, first,
        max(first, max_T // BLOCK), ctypes.byref(attempts))
    if used == -2:
        raise MemoryError("the bit sampler could not allocate its buffers")
    if used < 0:
        raise RuntimeError(f"did not coalesce within {max_T} sweeps")
    return out.astype(np.int16), {
        "sweeps": int(used) * BLOCK, "attempts": attempts.value,
        "master_seed": int(master_seed), "method": "cftp-bits"}


def shuffle_sample(n, weights, master_seed=None):
    """Draw one exact sample at Delta = 0, a1a2 + b1b2 = c1c2, by shuffling.

    Domain wall boundary conditions. Some 2 ms at n = 512. The method is in
    _bits.c; free_fermion_sample draws the same law from other random numbers.
    """
    from sixvertex import is_free_fermion
    lib = _load()
    if lib is None:
        raise RuntimeError(f"the bit sampler did not build: {_status}")
    if not is_free_fermion(weights) or min(weights.values()) <= 0:
        raise ValueError("shuffling needs a1a2 + b1b2 = c1c2")
    if master_seed is None:
        master_seed = int(np.random.randint(0, 2 ** 31 - 1))
    words, count = _seed(master_seed)
    out = np.empty((n + 1, n + 1))
    A, _, C = _products(weights)
    if lib.sixvertex_shuffle_sample(n, A / C, words, count, _doubles(out)):
        raise MemoryError("the bit sampler could not allocate its buffers")
    return out.astype(np.int16), {
        "sweeps": 0, "attempts": 1, "master_seed": int(master_seed),
        "method": "shuffle-bits"}


def chain(H, weights, seed, at, count, fixed=None):
    """``count`` sweeps of the Markov chain from ``H``, after ``at`` earlier
    ones with this seed. Any positive weights. What the page runs live."""
    H = np.array(H, dtype=np.float64, order="C")
    words, k = _seed(seed)
    if _load().sixvertex_bits_chain(
            _doubles(H), H.shape[0] - 1, *_products(weights),
            None if fixed is None else _doubles(fixed), words, k, at, count):
        raise ValueError("the chain needs positive weights")
    return H


def sweeps(lo, hi, weights, master_seed, block, count, fixed=None):
    """``count`` sweeps of one block on copies of a pair. For the tests."""
    lo = np.array(lo, dtype=np.float64, order="C")
    hi = np.array(hi, dtype=np.float64, order="C")
    words, k = _seed(master_seed)
    if _load().sixvertex_bits_sweeps(
            _doubles(lo), _doubles(hi), lo.shape[0] - 1, *_products(weights),
            None if fixed is None else _doubles(fixed), words, k, block, count):
        raise MemoryError
    return lo, hi
