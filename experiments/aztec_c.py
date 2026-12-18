"""Loader for the C domino-shuffling sampler in aztec_shuffle.c.

Builds through the same machinery as the rest of the package so the flags
cannot drift, and exposes two entry points:

    tilings(n, count, seed)   count uniform tilings of AD(n), from ONE stream
    tiling_from(n, uniforms)  one tiling from supplied uniforms

The second exists for testing: fed the same values, it reproduces
aztec_shuffle.py's tiling bit for bit, which is how the C is checked against
the Python reference.

USE tilings(), NOT a loop over seeds. Drawing one sample per seed with seeds
1, 2, 3, ... produces visibly biased output -- the pushed-forward law failed a
chi-squared test against the exact one at n = 3 and 4 with p = 0.000 -- because
consecutive seeds leave the streams related rather than independent. Switching
to PCG's own seeding ritual did not fix it; drawing every sample from a single
advancing stream did, giving p = 0.57 and 0.83. Note that the bit-for-bit test
against Python cannot catch this, since it supplies the uniforms itself.
"""
from __future__ import annotations

import ctypes
import pathlib

import numpy as np

from sixvertex import _cbuild

_SRC = pathlib.Path(__file__).with_name("aztec_shuffle.c")
_LIB = None


_FLAG_SETS = (
    _cbuild.REQUIRED_FLAGS + _cbuild.TUNING_FLAGS,
    _cbuild.REQUIRED_FLAGS,
)
_STATUS = None


def _configure(lib):
    lib.aztec_sample.restype = ctypes.c_int
    lib.aztec_sample.argtypes = [
        ctypes.c_int64, ctypes.POINTER(ctypes.c_int8),
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double)]
    lib.aztec_sample_many.restype = ctypes.c_int
    lib.aztec_sample_many.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int8),
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]


def available():
    return _lib_or_none() is not None


def status():
    _lib_or_none()
    return _STATUS


def _lib_or_none():
    global _LIB, _STATUS
    if _LIB is None and _STATUS is None:
        _LIB, _STATUS = _cbuild.build_and_load(
            _SRC, "aztec_shuffle", _FLAG_SETS, _configure)
    return _LIB


def _lib():
    lib = _lib_or_none()
    if lib is None:
        raise RuntimeError(f"the C sampler is unavailable: {_STATUS}")
    return lib


def _grid_to_dominoes(g, n):
    """Anchor cells (codes 1..4) name the dominoes; 1,2 are horizontal."""
    out = []
    for i in range(-n, n):
        for j in range(-n, n):
            c = int(g[i + n, j + n])
            if 1 <= c <= 4:
                out.append((i, j, "H" if c <= 2 else "V"))
    return out


def tilings(n, count=1, seed=0):
    """`count` uniform tilings of AD(n), all from one stream."""
    stride = 2 * n + 2
    plane = stride * stride
    buf = (ctypes.c_int8 * (plane * count))()
    rc = _lib().aztec_sample_many(n, count, buf, seed & ((1 << 64) - 1),
                                  (seed >> 64) & ((1 << 64) - 1), 0, 1)
    if rc:
        raise RuntimeError(f"aztec_sample_many failed with code {rc}")
    g = np.frombuffer(bytes(buf), dtype=np.int8).reshape(count, stride, stride)
    return [_grid_to_dominoes(g[s], n) for s in range(count)]


def tiling_from(n, uniforms):
    """One tiling from supplied uniforms, for checking against the Python."""
    stride = 2 * n + 2
    buf = (ctypes.c_int8 * (stride * stride))()
    u = np.ascontiguousarray(uniforms, dtype=np.float64)
    rc = _lib().aztec_sample(
        n, buf, 0, 0, 0, 1,
        u.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    if rc:
        raise RuntimeError(f"aztec_sample failed with code {rc}")
    g = np.frombuffer(bytes(buf), dtype=np.int8).reshape(stride, stride)
    return _grid_to_dominoes(g, n)
