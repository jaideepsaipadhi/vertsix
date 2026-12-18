"""General-domain CFTP against brute-force enumeration, on NON-square domains.

This file is referenced by
`test_the_general_domain_cftp_matches_the_enumerated_law`, whose docstring
says the staircase version of its check "lives in
experiments/validate_domains.py". It did not: the path appears in no commit.
So the in-suite check ran on the full square, where the answer is already
known from `cftp_exact`, and the thing `domains.py` exists for -- domains that
are not squares -- had no check against an independent oracle anywhere.

What this does: enumerate every height function on a small non-square domain,
weight each by its vertex counts, and compare that exact law against what
`domains.cftp_sample` draws. The enumeration is the oracle; it shares no code
with the sampler beyond the face classification.

Run: python3 experiments/validate_domains.py [draws]
"""
import math
import sys
import pathlib

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from experiments.brute_domain import enumerate_heights      # noqa: E402
from sixvertex.domains import cftp_sample, classify_counts   # noqa: E402

try:
    from scipy.stats import chi2 as _chi2
except ImportError:                                          # pragma: no cover
    _chi2 = None


def _staircase():
    """A staircase: the 4x4 square with its top-right 2x2 block removed."""
    m = np.ones((4, 4), dtype=bool)
    m[0, 2:] = False
    m[1, 3] = False
    return m, "staircase (4x4 less a corner)"


def _ell():
    """An L: the 4x4 square with a 2x2 corner taken out of the bottom right."""
    m = np.ones((4, 4), dtype=bool)
    m[2:, 2:] = False
    return m, "L-shape (4x4 less a 2x2 corner)"


def _notch():
    """A square with a single cell bitten out of one edge."""
    m = np.ones((4, 4), dtype=bool)
    m[0, 3] = False
    return m, "square with one cell removed"


def _aztec_like():
    """Cut both top corners: a short diamond."""
    m = np.ones((4, 4), dtype=bool)
    m[0, 0] = False
    m[0, 3] = False
    return m, "both top corners removed"


def _five_notch():
    """5x5 with a single cell removed: 387 states, enough for real power."""
    m = np.ones((5, 5), dtype=bool)
    m[0, 4] = False
    return m, "5x5 with one cell removed"


def _five_stair():
    """A 5x5 staircase: 219 states."""
    m = np.array([[1, 1, 1, 0, 0],
                  [1, 1, 1, 1, 0],
                  [1, 1, 1, 1, 1],
                  [1, 1, 1, 1, 1],
                  [1, 1, 1, 1, 1]], dtype=bool)
    return m, "5x5 staircase"


WEIGHTS = [
    ("ice point", dict(a1=1., a2=1., b1=1., b2=1., c1=1., c2=1.)),
    ("c = 2", dict(a1=1., a2=1., b1=1., b2=1., c1=2., c2=2.)),
    ("asymmetric", dict(a1=0.8, a2=1.25, b1=0.6, b2=1.5, c1=1.3, c2=1.7)),
]


def exact_law(mask, w):
    hs = enumerate_heights(mask)
    weights = []
    for H in hs:
        x = 1.0
        for k, v in classify_counts(H, mask).items():
            x *= w[k] ** v
        weights.append(x)
    total = sum(weights)
    if total <= 0:
        raise RuntimeError("the enumerated law has zero total weight")
    return hs, np.array(weights) / total


def main():
    draws = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    print("general-domain CFTP against enumeration, on domains that are not "
          "squares")
    print(f"{draws} draws each\n")
    print(f"{'domain':34s}" + "".join(f"{lbl:>13s}" for lbl, _ in WEIGHTS)
          + f"{'states':>9s}")
    bad = []
    for build in (_notch, _staircase, _ell, _aztec_like,
                  _five_stair, _five_notch):
        mask, name = build()
        cells = []
        nstates = None
        for wl, w in WEIGHTS:
            try:
                hs, exact = exact_law(mask, w)
                nstates = len(hs)
                index = {H.tobytes(): i for i, H in enumerate(hs)}
                counts = np.zeros(len(hs))
                stray = 0
                for s in range(draws):
                    H, _ = cftp_sample(mask, w, master_seed=s + 1)
                    k = index.get(np.asarray(H, dtype=np.int64).tobytes())
                    if k is None:
                        stray += 1
                    else:
                        counts[k] += 1
                if stray:
                    cells.append(f"{'STRAY ' + str(stray):>13s}")
                    bad.append((name, wl, f"{stray}/{draws} off the state space"))
                    continue
                keep = exact > 0
                chi2 = float(((counts[keep] - exact[keep] * draws) ** 2
                              / (exact[keep] * draws)).sum())
                dof = int(keep.sum()) - 1
                p = float(_chi2.sf(chi2, dof)) if _chi2 else float("nan")
                cells.append(f"{p:13.3f}")
                if p < 0.001:
                    bad.append((name, wl, f"chi-squared p = {p:.2e} "
                                          f"on {dof} dof"))
            except Exception as exc:
                cells.append(f"{type(exc).__name__:>13s}")
                bad.append((name, wl, f"raised {exc}"))
        print(f"{name:34s}" + "".join(cells)
              + f"{(nstates if nstates else 0):9d}", flush=True)
    print()
    if bad:
        print("FINDINGS")
        for name, wl, why in bad:
            print(f"  {name} at {wl}: {why}")
        return 1
    print("every non-square domain agreed with its enumerated law")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
