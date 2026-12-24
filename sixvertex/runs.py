"""Many exact samples for the price of a few: runs.

Loops of arrows turned (the algorithm of Evertz, Lana and Marcu) and single
flips both keep the six-vertex measure. So a run that begins at an exact sample
has exactly the right law at every step, with nothing to wait for. What it gives
up is independence: samples of one run resemble one another, those of different
runs do not. An average over them is as unbiased as over independent ones, and
its error has to be found from the runs, not from the samples.
"""
from __future__ import annotations

import ctypes

import numpy as np

from sixvertex.bits import _products, _seed, bits_sample
from sixvertex.grown import _load


def run_steps(n):
    """Steps between two samples: some n^(4/3) sweeps, in which the frozen edge
    forgets where it was. The height at the centre takes longer."""
    return max(1, int(n * np.cbrt(n) / 192 + 0.5))


def exact_run(n, weights, count, master_seed=None, steps=None, boundary=None):
    """``count`` samples as an array of heights [sample, row, column]. The first
    is bits_sample(n, weights, master_seed, boundary)."""
    if master_seed is None:
        master_seed = int(np.random.randint(0, 2 ** 31 - 1))
    if count < 1:
        raise ValueError("a run has at least one sample")
    H, _ = bits_sample(n, weights, master_seed, boundary)
    out = np.empty((count, n + 1, n + 1), dtype=np.int32)
    out[0] = H
    words, k = _seed(master_seed)
    rc = _load().sixvertex_onwards(out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                               count, run_steps(n) if steps is None else steps,
                               n, *_products(weights), words, k)
    if rc == -1:
        raise ValueError("a run needs |a - b| <= c")
    if rc:
        raise MemoryError("the run could not allocate its buffers")
    return out.astype(np.int16)
