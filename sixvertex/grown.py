"""Large samples in a moment, which are approximate and not exact.

The method and what is wrong with it are in _loops.c. A sample is grown from
size 64 by doubling, with loops of arrows flipped at every size. It takes work
in proportion to n^2, where coupling from the past takes n^4, and it does all
weights with |a - b| <= c, -4 <= Delta <= 0.9, for domain walls. Against exact
samples the heights, the frozen edge and their spread agree to about a tenth of
a standard deviation up to n = 1024 (README, tests/test_loops.py), but nothing
guarantees it, and for a result in print the exact samplers are the ones to use.
"""
from __future__ import annotations

import ctypes
import pathlib

import numpy as np

from sixvertex import _cbuild
from sixvertex.bits import _doubles, _products, _seed

_lib = _status = None


def _configure(lib):
    D = ctypes.POINTER(ctypes.c_double)
    U = ctypes.POINTER(ctypes.c_uint32)
    d, i = ctypes.c_double, ctypes.c_int
    lib.sixvertex_grown_sample.restype = i
    lib.sixvertex_grown_sample.argtypes = [i, d, d, d, U, i, i, D]
    lib.sixvertex_onwards.restype = i
    lib.sixvertex_onwards.argtypes = [
        ctypes.POINTER(ctypes.c_int32), i, i, i, d, d, d, U, i]
    lib.sixvertex_loops.restype = i
    lib.sixvertex_loops.argtypes = [
        ctypes.POINTER(ctypes.c_int32), i, d, d, d, U, i, i]


def _load():
    global _lib, _status
    if _status is None:
        _lib, _status = _cbuild.build_and_load(
            pathlib.Path(__file__).with_name("_loops.c"), "loops",
            [_cbuild.REQUIRED_FLAGS + _cbuild.TUNING_FLAGS,
             _cbuild.REQUIRED_FLAGS], _configure)
    if _lib is None:
        raise RuntimeError(f"the grown sampler did not build: {_status}")
    return _lib


def grown_sample(n, weights, master_seed=None, program=6):
    """One approximate sample with domain walls: (heights, info).

    ``program=2`` to ``5`` give the samples that links with v=2 to v=5 name. In 5
    two waves of the height spread 1.6 times too much at n = 2048. In 4 some slow waves of the height spread two or three times too much at
    n = 1024. In 3 it is so too, and if a != b heights as a whole spread far too
    much, more so the larger n is. In 2 besides, near Delta = 0.75, heights spread
    up to a fifth too much for any weights."""
    if program not in (2, 3, 4, 5, 6):
        raise ValueError("program is 2 to 6")
    if master_seed is None:
        master_seed = int(np.random.randint(0, 2 ** 31 - 1))
    words, count = _seed(master_seed)
    out = np.empty((n + 1, n + 1))
    rc = _load().sixvertex_grown_sample(n, *_products(weights), words, count,
                                        program, _doubles(out))
    if rc == -1:
        raise ValueError("growing needs positive weights with |a - b| <= c, "
                         "where a = sqrt(a1 a2) and so on, -4 <= Delta "
                         "<= 0.9 and 2 <= n <= 8192")
    if rc:
        raise MemoryError("the grown sampler could not allocate its buffers")
    return out.astype(np.int16), {"master_seed": int(master_seed),
                                  "method": "grown", "exact": False}


def loop_steps(H, weights, seed, count=1):
    """``count`` steps of the loop algorithm from H. Keeps the measure."""
    H = np.array(H, dtype=np.int32, order="C")
    words, k = _seed(seed)
    a, b, c = (p ** .5 for p in _products(weights))
    if _load().sixvertex_loops(
            H.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            H.shape[0] - 1, a, b, c, words, k, count):
        raise ValueError("the loops need |a - b| <= c")
    return H
