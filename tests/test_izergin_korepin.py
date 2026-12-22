"""Samples at a size no enumeration reaches, against the determinant.

See experiments/ik_c_count.py, which prints the same comparison as a table.
"""
import pathlib
import sys

import numpy as np
import pytest

mp = pytest.importorskip("mpmath")
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import ik_c_count as ik  # noqa: E402


@pytest.mark.parametrize("delta", [0.5, 0.0, -1.0, -3.0])
def test_c_vertex_count_matches_the_determinant(delta):
    n, count = 24, 2000
    mp.mp.dps = 150 + 20 * n
    x = mp.sqrt(2 - 2 * mp.mpf(delta))
    mean, var = ik.exact_moments(n, x)
    c = float(x)
    w = dict(a1=1., a2=1., b1=1., b2=1., c1=c, c2=c)
    if delta == 0:
        H = ik.free_fermion_sample(n, w, count, master_seed=1)
    else:
        H = np.array([ik.cftp_sample(n, w, master_seed=s)[0]
                      for s in range(count)])
    H = np.asarray(H).astype(int)
    k = ((H[:, :-1, :-1] == H[:, 1:, 1:])
         & (H[:, :-1, 1:] == H[:, 1:, :-1])).sum((1, 2))
    assert abs(k.mean() - mean) < 4 * (var / count) ** .5
    # sd of a sample variance is about var * sqrt(2 / count)
    assert abs(k.var(ddof=1) - var) < 5 * var * (2 / count) ** .5
