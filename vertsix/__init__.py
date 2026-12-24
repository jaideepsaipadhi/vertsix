"""The six-vertex model: samples in one line, and the page of vertsix.com.

    import vertsix
    s = vertsix.sample(200, delta=-1, seed=1)     # exact, domain walls
    s.heights                                     # (201, 201) whole numbers
    s.types                                       # (200, 200), 1..6 = a1 ... c2
    s.save("picture.png"); s.link                 # the same picture on the page

    vertsix.from_link("https://www.vertsix.com/#v=2&model=dwbc&n=...")

Everything is drawn by the package ``sixvertex``, installed along with this one,
which has the samplers one by one and more of them. A seed gives the same sample
here, there and on the page.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

import sixvertex
from sixvertex import faces

from . import _links
from ._links import from_link

__version__ = sixvertex.__version__
__all__ = ["Sample", "Samples", "sample", "samples", "from_link", "weights", "delta"]

delta = sixvertex.delta
_NUMBER = np.zeros(16, np.int8)
for _face, _name in faces.FACE.items():
    _NUMBER[faces.pack(*_face)] = 1 + faces.WEIGHT_NAMES.index(_name)


@dataclasses.dataclass(eq=False)
class Sample:
    """One configuration."""
    heights: np.ndarray                 # (n + 1, n + 1), row 0 at the top
    weights: dict
    seed: int
    method: str                         # the function of sixvertex that drew it
    exact: bool = True
    link: str | None = None             # to it on the page
    mask: np.ndarray | None = None      # the cells there are, if not all

    @property
    def n(self):
        return self.heights.shape[0] - 1

    @property
    def types(self):
        """1 to 6 for a1, a2, b1, b2, c1, c2 at every vertex, and 0 where the
        domain has none."""
        H = np.asarray(self.heights, dtype=np.int64)
        tl, tr, bl, br = H[:-1, :-1], H[:-1, 1:], H[1:, :-1], H[1:, 1:]
        s = -1 if self.method == "stochastic.sample" else 1
        T = _NUMBER[8 * (s * (bl - tl) == 1) + 4 * (s * (tr - tl) == 1)
                    + 2 * (s * (br - bl) == 1) + (s * (br - tr) == 1)]
        return T if self.mask is None else np.where(self.mask, T, 0)

    @property
    def counts(self):
        """How many vertices there are of each type."""
        c = np.bincount(self.types.ravel(), minlength=7)
        return dict(zip(faces.WEIGHT_NAMES, map(int, c[1:])))

    def save(self, path, scale=None):
        """To .png (vertex types in colour), .npy, or anything else as a table of
        heights, which numpy.loadtxt reads."""
        path = str(path)
        if path.lower().endswith(".png"):
            from ._image import save_types
            save_types(path, self.types, scale)
        elif path.lower().endswith(".npy"):
            np.save(path, self.heights)
        else:
            np.savetxt(path, self.heights, fmt="%d", delimiter="\t", header="\n".join(
                [f"vertsix heights, n = {self.n}, row i from the top",
                 "exact sample" if self.exact else "APPROXIMATE sample, NOT exact",
                 f"weights: {self.weights}", f"seed: {self.seed}"]
                + ([f"link: {self.link}"] if self.link else [])))

    def __repr__(self):
        kind = "exact" if self.exact else "APPROXIMATE"
        return (f"<{kind} sample, n = {self.n}, {self.weights}, seed {self.seed}, "
                f"by {self.method}>")


@dataclasses.dataclass(eq=False)
class Samples:
    """Many, with the same weights."""
    heights: np.ndarray                 # (count, n + 1, n + 1)
    weights: dict
    seeds: list
    method: str
    exact: bool = True
    link: str | None = None
    run_length: int | None = None       # samples of one run are not independent

    def __len__(self):
        return len(self.heights)

    @property
    def mean(self):
        return self.heights.mean(0)

    @property
    def variance(self):
        """Of the height at every site, without bias if samples are independent;
        from pairs in different runs if they come in runs."""
        H = np.asarray(self.heights, dtype=float)
        if self.run_length is None:
            return H.var(0, ddof=1)
        N, total = len(H), H.sum(0)
        runs = [H[k:k + self.run_length].sum(0) for k in range(0, N, self.run_length)]
        sizes = [min(self.run_length, N - k) for k in range(0, N, self.run_length)]
        apart = total ** 2 - sum(r ** 2 for r in runs)
        return np.maximum(0, (H ** 2).mean(0) - apart / (N * N - sum(m * m for m in sizes)))

    def __repr__(self):
        kind = "exact" if self.exact else "APPROXIMATE"
        return f"<{len(self)} {kind} samples, n = {self.heights.shape[1] - 1}, {self.weights}>"


def weights(a=1.0, b=1.0, c=None, delta=None):
    """The six weights from three, or from a, b and Delta."""
    if (c is None) == (delta is None):
        raise ValueError("give c or delta, and not both")
    if not (a > 0 and b > 0):
        raise ValueError("a and b must be positive")
    if c is None:
        square = a * a + b * b - 2 * a * b * delta
        if not square > 0:
            raise ValueError(f"no weight c gives Delta = {delta} with a = {a}, b = {b}")
        c = math.sqrt(square)
    if not c > 0:
        raise ValueError("c must be positive")
    return dict(a1=a, a2=a, b1=b, b2=b, c1=c, c2=c)


def sample(n, weights=None, *, delta=None, a=1.0, b=1.0, c=None, seed=None,
           approximate=False):
    """One sample with domain walls: exact, by the fastest method there is, or a
    ValueError where there is none. ``approximate=True`` for a large one in a
    moment, which is near the right law but not exact."""
    w = _which(weights, a, b, c, delta)
    return _links.draw(n, w, _links.new_seed(seed), approximate)


def samples(n, count, weights=None, *, delta=None, a=1.0, b=1.0, c=None, seed=None,
            approximate=False):
    """``count`` independent ones, those the page averages for this seed."""
    w = _which(weights, a, b, c, delta)
    return _links.draw_many(n, w, _links.new_seed(seed), count, approximate)


def _which(given, a, b, c, delta):
    if given is None:
        return weights(a, b, c, delta)
    if c is not None or delta is not None or a != 1 or b != 1:
        raise ValueError("give all six weights, or a, b and one of c and delta")
    if sorted(given) != sorted(faces.WEIGHT_NAMES):
        raise ValueError(f"the weights are {', '.join(faces.WEIGHT_NAMES)}")
    return {k: float(given[k]) for k in faces.WEIGHT_NAMES}
