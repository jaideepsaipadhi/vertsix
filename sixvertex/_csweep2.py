"""Vectorised C accelerator: the whole CFTP inner loop, not one sweep.

_csweep.py replaced the numpy sweep with a C transcription of it, called once
per chain per sweep. This tier goes further in three ways, all of them
described and measured in _sweep2.c:

  * the per-site face arithmetic collapses to a sixteen-entry table, because a
    flippable site's neighbourhood is four sign bits;
  * the grid is stored split by column parity, which makes every neighbour
    access unit stride and lets four sites be updated per instruction;
  * the k-loop itself moves into C, so a sweep costs no Python at all.

Per sweep at n = 128, measured back to back, the sweep itself went 53.9 us ->
27.1 us as the scan moved to AVX-512 (16.5 -> 11.4 us per chain), the random
fill was vectorised, and the two chains were put on separate threads. See
_sweep2.c for the decomposition and for what was tried and rejected.

What is left is split between the sweep and seeding. Building the schedule of
PCG64 states is pure numpy -- about 5.7 us of the 7.9 us per sweep is
SeedSequence itself -- and is the price of keeping numpy's exact random
stream, which is what makes every recorded seed still reproduce its sample.

WHAT THIS MODULE NEEDS FROM ITS CALLER, and why the API is shaped this way.
The driver runs a whole attempt in one call, so it needs the seeded PCG64
state for every sweep of that attempt up front. schedule() builds it. The
states are derived exactly as _rand_field does -- SeedSequence([seed, k]) then
PCG64 -- so this tier consumes the same values at the same positions as the
numpy reference, and tests pin that bit for bit rather than statistically.

Threading is ON by default (two threads, one under a small CPU quota; see
_cpus.py) and now earns its keep. It did not
always: when the two chains of a sweep were simply put on separate threads it
was worth nothing, because the scalar fill was latency-bound and the second
thread had nothing to do. The driver since splits ROWS across threads in two
passes, and the fill is vectorised, so on a two-core machine the measured
end-to-end gain is 1.14x at n = 64, 1.52x at n = 128, 1.66x at n = 192 and
1.73x at n = 256. The sample is bit-identical whatever the thread count, and
tests pin that.

Asking for more threads than the machine has cores is the one way to lose:
each pass ends at a barrier, so every pass waits for a descheduled thread.
sixvertex_run therefore clamps nthreads to the core count, which makes a
generous nthreads harmless rather than a 3.3x penalty.
"""
from __future__ import annotations

import ctypes
import pathlib

import numpy as np

from . import _cbuild, _cpus

_HERE = pathlib.Path(__file__).resolve().parent
_SOURCE = _HERE / "_sweep2.c"

_D = ctypes.POINTER(ctypes.c_double)
_U = ctypes.POINTER(ctypes.c_uint64)
_LL = ctypes.c_longlong
_I = ctypes.c_int

# OpenMP is optional: without it the pragmas compile away and the driver is
# serial, which is the default behaviour anyway.
# Below this size the AVX2 kernel beats the AVX-512 one; see run().
_AVX512_MIN_N = 72

_FLAG_SETS = [
    _cbuild.REQUIRED_FLAGS + _cbuild.TUNING_FLAGS + ["-fopenmp"],
    _cbuild.REQUIRED_FLAGS + _cbuild.TUNING_FLAGS,
    _cbuild.REQUIRED_FLAGS,
]

_lib = None
_status = "not attempted"


def _configure(lib):
    lib.sixvertex_build_pu.restype = None
    lib.sixvertex_build_pu.argtypes = [_D, _D]
    lib.sixvertex_run.restype = _LL
    lib.sixvertex_run.argtypes = [_D, _D, _D, _LL, _LL, _U, _LL, _I, _I, _I]
    lib.sixvertex_scan_flat.restype = None
    lib.sixvertex_scan_flat.argtypes = [_D, _D, _LL, _D]
    lib.sixvertex_scan_split_flat.restype = None
    lib.sixvertex_scan_split_flat.argtypes = [_D, _D, _LL, _D, _I, _I]
    lib.sixvertex_simd_level.restype = _I
    lib.sixvertex_simd_level.argtypes = []
    lib.sixvertex_fill_schedule.restype = None
    lib.sixvertex_fill_schedule.argtypes = [
        ctypes.POINTER(ctypes.c_uint32), _I, _LL, _U]
    lib.sixvertex_fill_split.restype = None
    lib.sixvertex_fill_split_fast.restype = None
    lib.sixvertex_fill_split_fast.argtypes = [
        _D, _D, _LL, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, _I]
    lib.sixvertex_fill_split.argtypes = [
        _D, _D, _LL, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64]
    lib.sixvertex_row_stride.restype = _LL
    lib.sixvertex_row_stride.argtypes = [_LL]


def available() -> bool:
    global _lib, _status
    if _lib is None and _status == "not attempted":
        try:
            _lib, _status = _cbuild.build_and_load(
                _SOURCE, "sixvertex_sweep2", _FLAG_SETS, _configure)
        except Exception as exc:        # never break import or sampling
            _lib, _status = None, f"{type(exc).__name__}: {exc}"
        if _lib is None and _status == "not attempted":
            _status = "unavailable"
    return _lib is not None


def status() -> str:
    available()
    return _status


def simd_level() -> int:
    """Widest vector kernel compiled in: 2 = AVX-512, 1 = AVX2, 0 = scalar.

    A lower level only costs speed. All three produce identical output over
    the same split layout, and a test pins every available one against the
    others and against the numpy sweep.
    """
    return int(_lib.sixvertex_simd_level()) if available() else 0


def _p(a):
    return a.ctypes.data_as(_D)


def _need():
    """Build-and-load on first use, or raise saying why it could not.

    Every entry point goes through this. Without it a caller that has not
    happened to call available() first meets `'NoneType' object has no
    attribute ...`, which says nothing about the actual problem -- the same
    trap the single-sweep loader fell into.
    """
    if not available():
        raise RuntimeError(f"C accelerator unavailable: {status()}")
    return _lib


def row_stride(n: int) -> int:
    return int(_need().sixvertex_row_stride(n))


def weight_pu(tbl) -> np.ndarray:
    """The sixteen p_up values for a face-weight table.

    Computed in C, by the same calls in the same order that the reference
    performs at a site, so the stored doubles are bit-for-bit what it would
    have produced.
    """
    pu = np.zeros(16, dtype=np.float64)
    _need().sixvertex_build_pu(_p(np.ascontiguousarray(tbl, dtype=np.float64)),
                            _p(pu))
    return pu


_M64 = (1 << 64) - 1


def _seed_words(x: int) -> np.ndarray:
    """A non-negative integer as little-endian uint32 words, numpy's way.

    numpy's SeedSequence coerces each integer of its entropy list like this,
    with zero contributing one word rather than none. Matching it is what
    makes the C schedule the same entropy as SeedSequence([master_seed, k]).
    """
    if x < 0:
        raise ValueError("expected non-negative integer")
    words = []
    if x == 0:
        words.append(0)
    while x > 0:
        words.append(x & 0xFFFFFFFF)
        x >>= 32
    return np.array(words, dtype=np.uint32)


def schedule(master_seed: int, T: int, k_stop: int = 1) -> np.ndarray:
    """Seeded PCG64 state and increment for sweeps k = T, T-1, ..., k_stop.

    Four uint64 per sweep: state high, state low, increment high, increment
    low, in the order the driver consumes them. Derived exactly as
    _rand_field does, which is what keeps this tier on numpy's own stream.

    k_stop exists for the doubling schedule. A run at 2T consumes k = 2T down
    to 1, whose tail k = T..1 is exactly the previous attempt's schedule --
    that reuse is what CFTP requires of the randomness in the first place --
    so a retry only has to build the new head and put it in front.

    Computed in C when the accelerator is available. In Python this cost
    7.15 us per sweep -- 20% of a run at n = 128 -- and profiling showed why:
    almost none of it is the mixing, which is a few dozen 32-bit operations,
    and almost all of it is numpy building a SeedSequence and a PCG64 object
    per sweep, down to an RLock and an errstate context manager each time.

    The Python path below remains as the fallback and as what the C version
    is tested against.
    """
    if available() and k_stop == 1:
        out = np.empty(4 * T, dtype=np.uint64)
        ms = _seed_words(int(master_seed))
        _lib.sixvertex_fill_schedule(
            ms.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ms.size, T, out.ctypes.data_as(_U))
        return out
    return schedule_python(master_seed, T, k_stop)


def schedule_python(master_seed: int, T: int, k_stop: int = 1) -> np.ndarray:
    """The schedule as numpy itself computes it; the reference for the above."""
    out = []
    PCG64 = np.random.PCG64
    SeedSequence = np.random.SeedSequence
    ms = int(master_seed)
    for k in range(T, k_stop - 1, -1):
        st = PCG64(SeedSequence([ms, k])).state["state"]
        s, inc = st["state"], st["inc"]
        out.append(s >> 64)
        out.append(s & _M64)
        out.append(inc >> 64)
        out.append(inc & _M64)
    return np.array(out, dtype=np.uint64)


def run(Hlo, Hhi, pu, n, sched, check_every=64, nthreads=None, level=None,
        fast_rng=False):
    """Advance a coupled pair through a whole attempt, in place.

    Hlo and Hhi are flat, contiguous, float64, length (n+1)^2. Returns the
    sweep count at which coalescence was first detected, or -1 if it was not.
    Raises MemoryError if the driver could not allocate its buffers.

    fast_rng swaps PCG64 for an eight-lane xoshiro256+ in the random field.
    That is 2.1x cheaper per double at n=128 and 3.1x at n=512, and the field
    is 52-63% of a sweep, so it is the largest remaining lever -- but the
    samples are then NOT numpy's stream, so a seed no longer reproduces the
    same configuration and the cross-tier bit-exactness tests do not apply to
    it. The samples are still exact: CFTP is exact for any generator with
    independent sweeps, and coalescence certifies each one.

    nthreads defaults to what the machine and any container CPU quota make
    worthwhile (_cpus.default_threads), and whatever is asked for is clamped
    to the number of cores the machine actually has. The
    threaded path splits rows, not chains, so it does divide more than two
    ways; what it cannot survive is oversubscription, because each of its two
    passes ends at a barrier. The sample does not depend on the thread count.
    """
    lib = _need()
    T = sched.size // 4
    if nthreads is None:
        nthreads = _cpus.default_threads()
    if level is None:
        level = simd_level()
        # simd_level() answers what the CPU supports, which is not the same as
        # what pays. A parity class holds only about n/2 sites per row, so the
        # 16-wide kernel runs mostly on masked tails at small n, and 512-bit
        # work can downclock besides. Measured on this host, alternating,
        # AVX-512 against AVX2: 1.51x slower at n=32, 1.22x at 48, 1.12x at 64,
        # then 1.14x faster at 80, 1.08x at 96, 1.23x at 128. So below the
        # crossover the narrower kernel is the faster one.
        #
        # The sample does not depend on the level -- tests pin every path
        # against the numpy reference -- so this is purely which arithmetic
        # gets there first. The threshold is from measurements on one machine;
        # a host whose 512-bit units do not throttle would want it lower.
        if level == 2 and n < _AVX512_MIN_N:
            level = 1
    det = lib.sixvertex_run(
        _p(Hlo), _p(Hhi), _p(pu), n, T,
        sched.ctypes.data_as(_U), check_every, int(nthreads), int(level),
        1 if fast_rng else 0)
    if det == -2:
        raise MemoryError("sixvertex_run could not allocate its buffers")
    return int(det)


def scan_flat(H, pu, n, rf):
    """One sweep of a flat H by the flat, class-by-class reference path."""
    _need().sixvertex_scan_flat(_p(H), _p(pu), n, _p(rf))


def scan_split_flat(H, pu, n, rf, level=None, classwise=False):
    """One sweep of a flat H through the split layout, for tests.

    classwise picks the four-passes-per-sweep traversal instead of the
    windowed one the driver uses; they must agree exactly.
    """
    if level is None:
        level = simd_level()
    _need().sixvertex_scan_split_flat(_p(H), _p(pu), n, _p(rf), int(level),
                                      1 if classwise else 0)


def fill_split_fast(n, words):
    """The fast generator's field, as (R0, R1). For tests."""
    lib = _need()
    size = n + 1
    Wp = row_stride(n)
    R0 = np.zeros(size * Wp, dtype=np.float64)
    R1 = np.zeros(size * Wp, dtype=np.float64)
    for half in (0, 1):
        lib.sixvertex_fill_split_fast(_p(R0), _p(R1), n,
                                      *[ctypes.c_uint64(w) for w in words],
                                      ctypes.c_int(half))
    return R0.reshape(size, Wp), R1.reshape(size, Wp)


def fill_split(n, state, inc):
    """The sweep's random field in the split layout, as (R0, R1)."""
    lib = _need()
    size = n + 1
    Wp = row_stride(n)
    R0 = np.zeros(size * Wp, dtype=np.float64)
    R1 = np.zeros(size * Wp, dtype=np.float64)
    lib.sixvertex_fill_split(_p(R0), _p(R1), n,
                              state >> 64, state & _M64,
                              inc >> 64, inc & _M64)
    return R0, R1
