"""Every exact sampler, against brute-force enumeration.

The gold standard here is `exact_distribution`, which lists every
configuration and computes its Boltzmann probability directly from the weight
table. Anything in this package that claims to sample the six-vertex measure
exactly must agree with it, so this runs each of them against it at several
weight points and reports a chi-squared p-value.

The point is to check implementations that are normally only checked against
EACH OTHER. Cross-tier agreement is a strong test of the tiers, but it cannot
notice an error they share -- a wrong face convention, say, or a weight table
that mislabels b1 and b2.

`domains.py` is separately written -- it imports none of the sweep code -- but
it is deliberately built so the full-square case reproduces cftp_exact sample
for sample, and it does, which is why its column matches exactly rather than
merely statistically. That is a strong check of the two scans against each
other; brute force is what checks them both against the measure.

Run: python3 experiments/audit_all_samplers.py
"""
import math
import sys
import pathlib

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tests"))

from test_sampler import exact_distribution            # noqa: E402
import sixvertex                                       # noqa: E402
from sixvertex import cftp_exact as ce                  # noqa: E402
from sixvertex import domains as dm                     # noqa: E402

try:
    from scipy.stats import chi2 as _chi2
except ImportError:                                     # pragma: no cover
    _chi2 = None

N_DEFAULT = 12000

WEIGHTS = [
    ("ice point", dict(a1=1., a2=1., b1=1., b2=1., c1=1., c2=1.)),
    ("Delta = -1", dict(a1=1., a2=1., b1=1., b2=1.,
                        c1=math.sqrt(2), c2=math.sqrt(2))),
    ("Delta = -3", dict(a1=1., a2=1., b1=1., b2=1.,
                        c1=math.sqrt(8), c2=math.sqrt(8))),
    ("asymmetric", dict(a1=0.7, a2=1.3, b1=0.5, b2=1.6, c1=1.1, c2=2.3)),
]


def score(n, w, draw, N=N_DEFAULT):
    """Draw N samples and score them against the exact law."""
    cfgs, probs, _ = exact_distribution(n, w)
    index = {np.asarray(c, dtype=np.int64).tobytes(): k
             for k, c in enumerate(cfgs)}
    counts = np.zeros(len(cfgs))
    stray = 0
    for s in range(N):
        H = np.asarray(draw(n, w, s + 1), dtype=np.int64)
        k = index.get(H.tobytes())
        if k is None:
            stray += 1
        else:
            counts[k] += 1
    if stray:
        return None, stray, len(cfgs)
    expect = probs * N
    chi2 = float(((counts - expect) ** 2 / expect).sum())
    dof = len(cfgs) - 1
    p = float(_chi2.sf(chi2, dof)) if _chi2 else float("nan")
    return p, 0, len(cfgs)


def _tiered(backend, **kw):
    """cftp_sample with the tiers above `backend` switched off."""
    def draw(n, w, seed):
        saved = (ce._HAS_NUMBA, ce._csweep, ce._csweep2)
        try:
            if backend == "numpy":
                ce._HAS_NUMBA, ce._csweep, ce._csweep2 = False, None, None
            elif backend == "numba":
                ce._csweep, ce._csweep2 = None, None
            elif backend == "c":
                ce._csweep2 = None
            H, _ = ce.cftp_sample(n, w, master_seed=seed, **kw)
            return H
        finally:
            ce._HAS_NUMBA, ce._csweep, ce._csweep2 = saved
    return draw


def _domains_square(n, w, seed):
    """domains.py CFTP on the full n x n square: the same measure, by other code."""
    mask = np.ones((n, n), dtype=bool)
    H, _ = dm.cftp_sample(mask, w, master_seed=seed)
    return np.asarray(H, dtype=np.int64)


SAMPLERS = [
    ("exact_sample (sequential)",
     lambda n, w, s: sixvertex.exact_sample(
         n, seed=s, **{k: w[k] for k in ("a1", "a2", "b1", "b2")},
         c1=w["c1"], c2=w["c2"])[0]),
    ("cftp numpy tier", _tiered("numpy")),
    ("cftp numba tier", _tiered("numba")),
    ("cftp C tier", _tiered("c")),
    ("cftp vectorised tier", _tiered("vec")),
    ("cftp vectorised + fast_rng", _tiered("vec", fast_rng=True)),
    ("sample(method='auto')",
     lambda n, w, s: sixvertex.sample(n, w, seed=s)[0]),
    ("domains.py on a full square", _domains_square),
]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    N = int(sys.argv[2]) if len(sys.argv) > 2 else N_DEFAULT
    print(f"every exact sampler against brute force, n={n}, {N} draws each")
    print(f"{'sampler':30s}" + "".join(f"{lbl:>14s}" for lbl, _ in WEIGHTS))
    worst = []
    for label, draw in SAMPLERS:
        cells = []
        for wl, w in WEIGHTS:
            try:
                p, stray, ncfg = score(n, w, draw, N)
            except Exception as exc:                    # pragma: no cover
                cells.append(f"{type(exc).__name__:>14s}")
                worst.append((label, wl, f"raised {exc}"))
                continue
            if p is None:
                cells.append(f"{'STRAY ' + str(stray):>14s}")
                worst.append((label, wl, f"{stray}/{N} off the state space"))
            else:
                cells.append(f"{p:14.3f}")
                if p < 0.001:
                    worst.append((label, wl, f"chi-squared p = {p:.2e}"))
        print(f"{label:30s}" + "".join(cells), flush=True)
    print()
    if worst:
        print("FINDINGS")
        for label, wl, why in worst:
            print(f"  {label} at {wl}: {why}")
    else:
        print("no sampler disagreed with the exact law at p < 0.001")
    return 1 if worst else 0


if __name__ == "__main__":
    raise SystemExit(main())
