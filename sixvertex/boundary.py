"""Fixed boundary conditions on the square, other than domain wall.

A boundary condition is the height function on the edge of the (n+1) x (n+1)
grid of corners: integers with the parity of i + j (row i from the top,
column j), neighbours differing by one. Domain wall is

    H(0, j) = j,  H(i, 0) = i,  H(n, j) = n - j,  H(i, n) = n - i.

Nothing in the CFTP sampler uses that except its two starting configurations,
which are the smallest and largest height functions with the given boundary.
The update, its monotonicity and the coalescence argument are local, and any
two configurations with the same boundary are joined by single-corner flips.
So ``cftp_sample(n, w, boundary=edge)`` is exact for every boundary that has a
configuration, on the same region c1c2 >= a1a2, c1c2 >= b1b2.

    edge = piecewise_boundary(64, top=[0, 1/2], right=[1/2, 0],
                              bottom=[1/2, 0], left=[0, 1/2])
    H, info = cftp_sample(64, w, master_seed=7, boundary=edge)

static/exact-worker.js restates this file for the page, and a test holds the
two to the same result.
"""
from __future__ import annotations

import math

import numpy as np


class BoundaryError(ValueError):
    """The boundary admits no configuration."""


def edge_mask(n):
    m = np.ones((n + 1, n + 1), dtype=bool)
    m[1:-1, 1:-1] = False
    return m


def _side(values, n, name):
    v = [float(x) for x in values]
    if len(v) < 2 or not all(map(math.isfinite, v)):
        raise BoundaryError(f"{name}: needs at least two finite heights")
    out = []
    for t in range(n + 1):
        x = t * (len(v) - 1) / n
        k = min(int(x), len(v) - 2)
        out.append(v[k] + (v[k + 1] - v[k]) * (x - k))
    return out


def piecewise_boundary(n, top, right, bottom, left):
    """The lattice boundary closest to a piecewise linear one.

    Each side lists heights in units of n at equally spaced points, its two
    ends included: top and bottom from left to right, left and right from top
    to bottom. Corners shared by two sides must agree.

    At each corner this takes the integer h of the right parity in
    (g - 1, g + 1], where g is the height asked for. If the heights asked for
    never differ by more than the lattice distance, neither do these: the
    difference is less than distance + 2 and has the distance's parity.
    """
    s = {k: _side(v, n, k) for k, v in
         dict(top=top, right=right, bottom=bottom, left=left).items()}
    for a, i, b, j, where in (("top", 0, "left", 0, "top left"),
                              ("top", n, "right", 0, "top right"),
                              ("bottom", 0, "left", n, "bottom left"),
                              ("bottom", n, "right", n, "bottom right")):
        if abs(s[a][i] - s[b][j]) > 1e-9:
            raise BoundaryError(
                f"{a} and {b} disagree at the {where} corner: "
                f"{s[a][i]:.6g} and {s[b][j]:.6g}")

    def nearest(g, parity):
        g = math.floor(g * n * 1e6 + 0.5) / 1e6      # absorb rounding error
        t = math.floor(g + 1)
        return t - ((t - parity) % 2)

    H = np.zeros((n + 1, n + 1), dtype=np.int64)
    for k in range(n + 1):
        H[k, 0] = nearest(s["left"][k], k)
        H[k, n] = nearest(s["right"][k], k + n)
        H[0, k] = nearest(s["top"][k], k)
        H[n, k] = nearest(s["bottom"][k], k + n)
    return H


def boundary_extremes(n, boundary):
    """The smallest and largest height functions with this boundary.

    Only the edge of ``boundary``, an (n+1) x (n+1) array, is read. Raises
    BoundaryError if no configuration has it.
    """
    B = np.asarray(boundary)
    if B.shape != (n + 1, n + 1):
        raise BoundaryError(f"boundary must have shape {(n + 1, n + 1)}, "
                            f"got {B.shape}")
    i, j = np.nonzero(edge_mask(n))
    h = np.asarray(B[i, j], dtype=np.float64)
    if not np.isfinite(h).all() or (h != np.rint(h)).any():
        raise BoundaryError("boundary heights must be integers")
    h = h.astype(np.int64)
    bad = (h - i - j) % 2 != 0
    if bad.any():
        k = int(np.argmax(bad))
        raise BoundaryError(
            f"the height at ({i[k]}, {j[k]}) is {h[k]}, but heights must have "
            f"the parity of row + column")
    I, J = np.indices((n + 1, n + 1))
    lo = np.full((n + 1, n + 1), -(10 ** 9), dtype=np.int64)
    hi = -lo
    for a, b, v in zip(i, j, h):
        d = np.abs(I - a) + np.abs(J - b)
        np.maximum(lo, v - d, out=lo)
        np.minimum(hi, v + d, out=hi)
    off = lo[i, j] != h
    if off.any():
        k = int(np.argmax(off))
        d = np.abs(i - i[k]) + np.abs(j - j[k])
        m = int(np.argmax(np.abs(h - h[k]) - d))
        raise BoundaryError(
            f"no configuration has this boundary: the heights at "
            f"({i[k]}, {j[k]}) and ({i[m]}, {j[m]}) differ by "
            f"{abs(h[k] - h[m])}, more than their distance {d[m]}")
    return lo.astype(np.float64), hi.astype(np.float64)
