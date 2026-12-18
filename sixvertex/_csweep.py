"""Optional C accelerator for the CFTP sweep.

Why this exists rather than relying on numba. The compiled sweep was worth
16x at n=128 and 76x at n=40, but it lived behind `pip install vertsix[fast]`
and numba is a heavy, version-sensitive dependency. In practice it is usually
absent -- it was absent in the environment this module was written in -- so
most runs got the numpy path and the project's own
test_compiled_sweep_matches_numpy_exactly SKIPPED, leaving the fast path's
correctness contract unenforced exactly when it was being relied on.

A C file plus the compiler that is already on nearly every machine removes the
dependency. There is no build-system change and no wheel to publish: the
source ships with the package and is compiled on first use into a cache keyed
by its own hash, the compiler, and the platform. If anything at all goes wrong
-- no compiler, read-only filesystem, unknown platform -- `available()` is
False and cftp_exact falls back to numpy. Nothing here can make the package
fail to import.

The flags, the cache key and the build itself live in _cbuild, shared with
_csweep2, because they are a correctness contract rather than a tuning choice
and two copies could drift apart silently.
"""
from __future__ import annotations

import ctypes
import pathlib

import numpy as np

from . import _cbuild

_HERE = pathlib.Path(__file__).resolve().parent
_SOURCE = _HERE / "_sweep.c"

# The flags, the cache key and the build live in _cbuild so that this loader
# and _csweep2 cannot drift apart about them; see that module's docstring for
# why -ffp-contract=off is a correctness contract rather than a tuning choice.
_FLAG_SETS = [
    _cbuild.REQUIRED_FLAGS + _cbuild.TUNING_FLAGS,
    _cbuild.REQUIRED_FLAGS,
]

_lib = None
_status = "not attempted"


def _configure(lib):
    lib.sixvertex_sweep.restype = None
    lib.sixvertex_sweep.argtypes = [
        ctypes.POINTER(ctypes.c_double),     # Hf
        ctypes.POINTER(ctypes.c_double),     # tbl
        ctypes.POINTER(ctypes.c_double),     # rf
        ctypes.POINTER(ctypes.c_longlong),   # idx
        ctypes.POINTER(ctypes.c_longlong),   # starts
        ctypes.c_longlong,                   # nclasses
        ctypes.c_longlong,                   # size
    ]


def available() -> bool:
    global _lib, _status
    if _lib is None and _status == "not attempted":
        try:
            _lib, _status = _cbuild.build_and_load(
                _SOURCE, "sixvertex_sweep", _FLAG_SETS, _configure)
        except Exception as exc:            # never break import or sampling
            _lib, _status = None, f"{type(exc).__name__}: {exc}"
        if _lib is None and _status == "not attempted":
            _status = "unavailable"
    return _lib is not None


def status() -> str:
    available()
    return _status


def pack_colour_indices(colour_idx):
    """Flatten the per-class index arrays once, for reuse across sweeps.

    cftp_sample performs thousands of sweeps on one geometry, so the
    concatenation is hoisted out rather than redone every sweep.
    """
    arrays = [np.ascontiguousarray(a, dtype=np.int64) for a in colour_idx]
    starts = np.zeros(len(arrays) + 1, dtype=np.int64)
    starts[1:] = np.cumsum([a.size for a in arrays])
    flat = (np.concatenate(arrays) if arrays
            else np.zeros(0, dtype=np.int64))
    return np.ascontiguousarray(flat), starts


class Sweeper:
    """A prepared sweep over one geometry.

    cftp_sample runs thousands of sweeps on a fixed lattice, where only the
    random field changes. The first version of this binding rebuilt every
    ctypes argument on each call, and that marshalling -- not the loop -- was
    the whole cost at small n: 11us per sweep at n=16 against numba's 2us,
    for a kernel doing 225 sites of work. Holding the pointers that do not
    change turns the per-call cost into one pointer conversion.

    Everything the C side touches is retained on the instance. ctypes does not
    keep the owning arrays alive through a raw pointer, so dropping them would
    leave the kernel writing into freed memory.
    """

    __slots__ = ("_H", "_tbl", "_flat", "_starts", "_size",
                 "_pH", "_ptbl", "_pflat", "_pstarts", "_nclasses")

    def __init__(self, H, tbl, colour_idx, size):
        if not available():
            raise RuntimeError(
                f"the compiled sweep is unavailable ({status()}); use "
                f"cftp_exact._sweep instead")

        flat, starts = pack_colour_indices(colour_idx)
        tbl = np.ascontiguousarray(tbl, dtype=np.float64)
        if not H.flags.c_contiguous:
            raise ValueError("H must be C-contiguous")

        # Held so the buffers outlive the pointers handed to C.
        self._H, self._tbl, self._flat, self._starts = H, tbl, flat, starts
        self._size = ctypes.c_longlong(size)
        self._nclasses = ctypes.c_longlong(len(starts) - 1)

        dbl = ctypes.POINTER(ctypes.c_double)
        ll = ctypes.POINTER(ctypes.c_longlong)
        self._pH = H.ctypes.data_as(dbl)
        self._ptbl = tbl.ctypes.data_as(dbl)
        self._pflat = flat.ctypes.data_as(ll)
        self._pstarts = starts.ctypes.data_as(ll)

    def sweep(self, rnd):
        """One sweep in place on the H this Sweeper was built around."""
        if not rnd.flags.c_contiguous:
            raise ValueError("rnd must be C-contiguous")
        _lib.sixvertex_sweep(
            self._pH, self._ptbl,
            rnd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self._pflat, self._pstarts, self._nclasses, self._size)
        return self._H


def sweep(H, tbl, rnd, packed, size):
    """One-shot sweep. Prefer Sweeper when sweeping the same lattice repeatedly.

    Kept because it mirrors cftp_exact._sweep's signature, which makes the
    bit-identity test read as a direct comparison of the two.

    The contiguity checks are not decoration. Every array here is handed to C
    as a bare pointer, and a view's pointer is the start of the ORIGINAL
    buffer, so a non-contiguous argument is read in the underlying layout
    rather than the one the caller meant. Measured with the rnd check
    removed, passing f.T on state 18 of the n=5 enumeration: no error, and
    the answer returned is the one for f, not for f.T. Note that it does not
    always show -- 129 of those 429 states are insensitive to the field at
    that point, and a strided slice happens to share f.ravel()'s layout --
    which is precisely why this is checked rather than left to coincide.

    Sweeper has carried these checks from the start; this function did not,
    and was simultaneously dead code (the sampler uses Sweeper, and nothing
    in the suite called this), so nothing noticed.
    """
    if not H.flags.c_contiguous:
        raise ValueError("H must be C-contiguous")
    if not rnd.flags.c_contiguous:
        raise ValueError("rnd must be C-contiguous")
    if not np.asarray(tbl).flags.c_contiguous:
        raise ValueError("tbl must be C-contiguous")
    if not available():
        # Without this, a caller that skipped available() got
        # "'NoneType' object has no attribute 'sixvertex_sweep'" from inside
        # ctypes, which says nothing about why the accelerator is missing.
        raise RuntimeError(
            f"the compiled sweep is unavailable ({status()}); call "
            f"available() and use cftp_exact._sweep instead")
    flat, starts = packed
    dbl = ctypes.POINTER(ctypes.c_double)
    ll = ctypes.POINTER(ctypes.c_longlong)
    _lib.sixvertex_sweep(
        H.ctypes.data_as(dbl), tbl.ctypes.data_as(dbl),
        rnd.ctypes.data_as(dbl),
        flat.ctypes.data_as(ll), starts.ctypes.data_as(ll),
        ctypes.c_longlong(len(starts) - 1), ctypes.c_longlong(size))
    return H
