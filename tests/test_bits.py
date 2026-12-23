"""The bit sampler (sixvertex/_bits.c), against everything it can be held to.

It uses its random numbers in its own way, so there is no bit-for-bit
comparison to make with the other samplers. Instead: the heat bath's
probabilities against the reference table, the order of the coupling, the law
against enumeration, exact moments at sizes enumeration cannot reach, and that
a sample depends on the seed alone.
"""
import pathlib
import sys

import numpy as np
import pytest

from sixvertex import _cbuild, bits
from sixvertex.cftp_exact import (_weight_table, cftp_sample, extremal_height,
                                  in_monotone_region)
from sixvertex.domains import (admits_configuration, classify_counts,
                               corner_mask, domain_mask)
from sixvertex.domains import cftp_sample as domain_sample
from test_boundary import edge, law
from test_wasm import in_browser_code, needs_node, weights

pytestmark = pytest.mark.skipif(not bits.available(), reason="no C compiler")

# Each branch of the program: A = B = 0; A = B; A > B; A < B; all six
# different; one of them on the edge of the region; Delta = 0; deep.
WS = [weights(1, 1, 1, 1, 1, 1), weights(1, 1, 1, 1, 1.7, 1.7),
      weights(.6, 1.1, .8, 1.9, 1.4, 1.3), weights(1.3, 1.2, .7, .9, 1.5, 1.4),
      weights(.7, 1.3, .5, 1.6, 1.1, 2.3), weights(1, 1, 1.4, 1.4, 1.4, 1.4),
      weights(1, 1, 1, 1, 2 ** .5, 2 ** .5), weights(1, 1, 1, 1, 3, 3)]


def test_the_heat_bath_has_the_right_probabilities():
    """Every site that can move moves up with the probability the face weights
    give, at each of the sixteen settings of its diagonals; every other site
    stays; the pair stays ordered; and what comes out is a configuration."""
    n = 60
    lo0, hi0 = extremal_height(n, "lo"), extremal_height(n, "hi")
    for w in WS:
        tbl = _weight_table(w)
        up, tot = np.zeros(16), np.zeros(16)
        for r in range(150):
            lo, hi = bits.sweeps(lo0, hi0, w, r, 5, 64)
            for b in (4, 3, 2):
                lo, hi = bits.sweeps(lo, hi, w, r, b, 64)
            assert (lo <= hi).all()
            new = bits.sweeps(lo, hi, w, r, 1, 1)
            for X, Y in zip((lo, hi), new):
                for axis in (0, 1):
                    assert (abs(np.diff(Y, axis=axis)) == 1).all()
                # the first class to be updated, so its surroundings are X's
                i, j = np.meshgrid(*[np.arange(2, n, 2)] * 2, indexing="ij")
                v = X[i - 1, j]
                can = ((X[i + 1, j] == v) & (X[i, j - 1] == v)
                       & (X[i, j + 1] == v))
                m = (8 * (X[i - 1, j - 1] > v) + 4 * (X[i - 1, j + 1] > v)
                     + 2 * (X[i + 1, j - 1] > v) + (X[i + 1, j + 1] > v))
                np.add.at(tot, m[can], 1)
                np.add.at(up, m[can], (Y[i, j] > v)[can])
                assert (Y[i, j] == X[i, j])[~can].all()
        for m in range(16):
            NW, NE, SW, SE = [1 if m & b else -1 for b in (8, 4, 2, 1)]

            def weight(c):
                f = lambda tl, tr, bl, br: tbl[  # noqa: E731
                    8 * (bl - tl == 1) + 4 * (tr - tl == 1)
                    + 2 * (br - bl == 1) + (br - tr == 1)]
                return (f(NW, 0, 0, c) * f(0, NE, c, 0) * f(0, c, SW, 0)
                        * f(c, 0, 0, SE))
            p = weight(1) / (weight(1) + weight(-1))
            # The two chains share their randomness, so allow twice the
            # variance of independent trials.
            sd = (2 * p * (1 - p) * max(tot[m], 1)) ** .5
            assert abs(up[m] - p * tot[m]) < 4.5 * sd + 1, (w, m, p, tot[m])
        assert (tot > 0).sum() >= 14


@pytest.mark.parametrize("name", ["domain wall", "flat", "half slope",
                                  "steps", "tilted"])
@pytest.mark.parametrize("k", range(len(WS)))
def test_samples_follow_the_exact_law(k, name):
    count, B = 8000, edge(4, name)
    p = law(B, WS[k])
    tally = dict.fromkeys(p, 0)
    for s in range(count):
        H, _ = bits.bits_sample(4, WS[k], s, boundary=B)
        tally[tuple(H.ravel().tolist())] += 1       # KeyError: impossible
    big = [q for q in p if count * p[q] >= 5]
    cells = [(tally[q], count * p[q]) for q in big]
    rest = count - sum(e for _, e in cells)
    if rest >= 5:
        cells.append((count - sum(t for t, _ in cells), rest))
    chi2, df = sum((t - e) ** 2 / e for t, e in cells), len(cells) - 1
    assert chi2 < df + 4 * (2 * df) ** .5 + 6, (chi2, df)


@pytest.mark.parametrize("n,delta,count", [
    (24, 0.5, 6000), (24, -1.0, 6000), (24, -3.0, 4000), (64, 0.5, 4000),
    (64, 0.0, 1500), (65, -1.0, 1500), (100, 0.5, 1000)])
def test_c_vertices_match_the_determinant(n, delta, count):
    """Mean and variance of their number, from Izergin and Korepin."""
    mp = pytest.importorskip("mpmath")
    sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "experiments"))
    import ik_c_count as ik
    mp.mp.dps = 150 + 20 * n
    x = mp.sqrt(2 - 2 * mp.mpf(delta))
    mean, var = map(float, ik.exact_moments(n, x))
    c = float(x)
    k = []
    for s in range(count):
        H = bits.bits_sample(n, weights(1, 1, 1, 1, c, c), s)[0]
        k.append(((H[:-1, :-1] == H[1:, 1:])
                  & (H[:-1, 1:] == H[1:, :-1])).sum())
    k = np.array(k, float)
    assert abs(k.mean() - mean) < 4 * (var / count) ** .5
    assert abs(k.var(ddof=1) - var) < 5 * var * (2 / count) ** .5


@pytest.mark.parametrize("k", [2, 3, 4])
def test_unequal_weights_agree_with_the_other_sampler(k):
    """Mean height at every site, 400 samples of each."""
    n, count = 20, 400
    a = np.array([bits.bits_sample(n, WS[k], s)[0] for s in range(count)], float)
    b = np.array([cftp_sample(n, WS[k], master_seed=s)[0]
                  for s in range(count)], float)
    sd = ((a.var(0) + b.var(0)) / count) ** .5
    z = (a.mean(0) - b.mean(0))[sd > 0] / sd[sd > 0]
    assert abs(z).max() < 5 and (z ** 2).mean() < 2


def test_the_sample_does_not_depend_on_where_it_starts():
    for w in WS[:4]:
        for n in (9, 33, 64, 65):
            H, info = bits.bits_sample(n, w, 11)
            for T in (64, 640, 4 * info["sweeps"] + 64):
                assert (bits.bits_sample(n, w, 11, initial_T=T)[0] == H).all()
    a, b = (bits.bits_sample(33, WS[1], s)[0] for s in (11, 12))
    assert (a != b).any()


def test_the_width_of_the_vectors_does_not_matter(tmp_path, monkeypatch):
    """The browser has 128 bits, servers 256 or 512."""
    jobs = [(n, w, s) for n in (4, 5, 31, 63, 64, 65, 66, 127, 129)
            for w in WS[:4] for s in (0, 2 ** 40 + 3)]
    want = [bits.bits_sample(*j) for j in jobs]
    try:
        for flags in ([], ["-mavx2"]):
            monkeypatch.setenv("VERTSIX_CACHE_DIR", str(tmp_path))
            monkeypatch.setattr(_cbuild, "TUNING_FLAGS", flags)
            monkeypatch.setattr(bits, "_status", None)
            if not bits.available():
                continue                         # not an x86 machine
            for j, (H, info) in zip(jobs, want):
                G, other = bits.bits_sample(*j)
                assert (G == H).all() and info == other, j
    finally:
        bits._status = None


DOMAINS = [([0, 6, 14, 20], [0, 6, 14, 20], [[0, 1, 1], [1, 1, 1], [1, 1, 0]]),
           ([0, 5, 13, 20], [0, 7, 15, 20], [[1, 1, 0], [1, 1, 1], [0, 1, 1]]),
           ([0, 6, 14, 20], [0, 6, 14, 20], [[1, 1, 1], [1, 1, 1], [1, 1, 0]])]


def _domains():
    out = [domain_mask(*d) for d in DOMAINS]
    out = [m for m in out if admits_configuration(m)]
    assert out
    return out


def test_general_domains():
    w, count = WS[2], 300
    for m in _domains():
        inside = corner_mask(m)
        a = []
        for s in range(count):
            H = bits.bits_sample(20, w, s, mask=m)[0]
            assert (H[~inside] == 0).all()
            a.append(H)
        classify_counts(a[0].astype(np.int64), m)
        a = np.array(a, float)
        b = np.array([np.where(inside, domain_sample(m, w, master_seed=s)[0], 0)
                      for s in range(count // 3)], float)
        assert ((a.var(0) == 0) >= (b.var(0) == 0)).mean() > .95
        sd = (a.var(0) / len(a) + b.var(0) / len(b)) ** .5
        use = (a.var(0) > 0) & (b.var(0) > 0)
        z = (a.mean(0) - b.mean(0))[use] / sd[use]
        assert abs(z).max() < 5.5, abs(z).max()


def test_what_it_cannot_do_is_refused():
    for w in (weights(2, 1, 1, 1, 1, 1), weights(0, 1, 1, 1, 1, 1)):
        with pytest.raises(ValueError):
            bits.bits_sample(10, w, 1)
    with pytest.raises(RuntimeError, match="did not coalesce"):
        bits.bits_sample(40, WS[7], 1, initial_T=64, max_T=128)
    with pytest.raises(ValueError):
        bits.bits_sample(10, WS[0], -1)
    # a hair outside is rounding error, and allowed as elsewhere
    w = weights(1, 1, 1, 1, 1, 1 - 1e-15)
    assert in_monotone_region(w) and bits.bits_sample(10, w, 1)


@needs_node
def test_the_browser_draws_the_same_sample():
    jobs = [dict(n=n, w=w, seed=s, method="cftp-bits") for w in WS
            for n in (8, 31, 64, 65, 100) for s in (0, 7, 2 ** 100 + 5)]
    for job, got in zip(jobs, in_browser_code(jobs)["out"]):
        H, info = bits.bits_sample(job["n"], job["w"], job["seed"])
        assert got["H"] == H.ravel().tolist(), job
        assert got["info"]["sweeps"] == info["sweeps"], job
        assert got["info"]["attempts"] == info["attempts"], job
        assert got["info"]["method"] == info["method"]


@needs_node
def test_the_browser_draws_the_same_on_other_shapes():
    import json
    import subprocess
    from test_domain_wasm import DRIVER, NODE, ROOT, in_python
    jobs = [dict(n=24, x=[8, 16], y=[8, 16], I=I, w=WS[k], seed=s)
            for I in ([[0, 1, 1], [1, 1, 1], [1, 1, 0]],
                      [[1, 1, 0], [1, 1, 1], [0, 1, 1]],
                      [[1, 1, 1], [1, 1, 1], [1, 1, 1]])
            for k in range(4) for s in (1, 2)]
    r = subprocess.run([NODE, "-e", DRIVER.replace('"cftp"', '"cftp-bits"'),
                        str(ROOT)], input=json.dumps(jobs), text=True,
                       capture_output=True, timeout=300)
    assert r.returncode == 0, r.stderr
    drawn = 0
    for job, got in zip(jobs, json.loads(r.stdout)):
        want = in_python(job)
        if want is None:
            assert "error" in got
            continue
        H = bits.bits_sample(24, job["w"], job["seed"], mask=want[3])[0]
        assert got["H"] == H.ravel().tolist(), job
        drawn += 1
    assert drawn >= 8
