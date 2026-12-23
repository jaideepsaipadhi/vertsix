"""The sequential sampler and the stochastic model, in the browser's code."""
import json
import subprocess

import numpy as np
import pytest

from sixvertex import piecewise_boundary, stochastic
from sixvertex.exact import exact_sample
from test_boundary import BOUNDARIES, law
from test_wasm import NODE, ROOT, needs_node, weights

DRIVER = r"""
const fs = require("fs"), vm = require("vm"), root = process.argv[1];
vm.runInThisContext(fs.readFileSync(root + "/static/exact-worker.js", "utf8"));
WebAssembly.instantiate(fs.readFileSync(root + "/static/exact.wasm"), {})
  .then(({instance}) => console.log(JSON.stringify(
    JSON.parse(fs.readFileSync(0, "utf8")).map(j => {
      const job = {...j, seed: BigInt(j.seed)};
      if (j.sides) job.edge = boundaryFromSides(j.n, j.sides);
      try {
        if (j.count) {
          const tally = {};
          for (const seed of runSeeds(job.seed, j.count)) {
            const k = draw(instance.exports, {...job, seed}).H.join(" ");
            tally[k] = (tally[k] || 0) + 1;
          }
          return {tally};
        }
        const g = draw(instance.exports, job);
        return {H: Array.from(g.H), h: g.h && Array.from(g.h),
                v: g.v && Array.from(g.v)};
      } catch (e) { return {error: e.message}; } }))));
"""

ANY = [weights(1, 1, 1, 1, 1, 1), weights(2.5, 1.3, .3, .4, .5, .7),
       weights(.4, .2, 2.9, 2.2, .3, .1), weights(.1, .1, 3, 3, .1, .1)]


def browser(jobs):
    r = subprocess.run([NODE, "-e", DRIVER, str(ROOT)], capture_output=True,
                       input=json.dumps(jobs), text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@needs_node
def test_sequential_samples_are_the_package_s():
    jobs = [dict(n=n, w=w, seed=s, method="sequential")
            for n in (1, 2, 4, 7, 10) for w in ANY
            for s in (0, 7, 2 ** 31 - 1, 2 ** 40 + 1, 2 ** 70)]
    for job, got in zip(jobs, browser(jobs)):
        H = exact_sample(job["n"], **job["w"], seed=job["seed"])[0]
        assert got["H"] == H.ravel().tolist(), job


@needs_node
@pytest.mark.parametrize("name", ["domain wall", "steps", "tilted"])
@pytest.mark.parametrize("w", ANY[1:3])
def test_sequential_samples_follow_the_exact_law(name, w):
    """Weights outside the region CFTP needs, on three boundaries."""
    count = 20000
    sides = dict(zip(("top", "right", "bottom", "left"), BOUNDARIES[name]))
    p = {" ".join(map(str, k)): v for k, v in
         law(piecewise_boundary(4, **sides), w).items()}
    got = browser([dict(n=4, w=w, seed=1, method="sequential", count=count,
                        sides=sides)])[0]["tally"]
    assert set(got) <= set(p)
    big = [k for k in p if count * p[k] >= 5]
    cells = [(got.get(k, 0), count * p[k]) for k in big]
    rest = 1 - sum(p[k] for k in big)
    if count * rest >= 5:
        cells.append((count - sum(t for t, _ in cells), count * rest))
    chi2 = sum((t - e) ** 2 / e for t, e in cells)
    df = len(cells) - 1
    assert df >= 3 and chi2 < df + 4 * (2 * df) ** .5 + 6, (chi2, df)


@needs_node
def test_sequential_at_its_largest_size():
    """n = 20 has no reference here, so check what can be: every corner of
    the slider range gives a valid configuration or a refusal, and with
    a = b = c the mean number of c vertices is the determinant's."""
    corners = [weights(a, a, b, b, c, c) for a in (.1, 3) for b in (.1, 3)
               for c in (.1, 3)]
    drawn = 0
    for w, got in zip(corners, browser([
            dict(n=20, w=w, seed=3, method="sequential") for w in corners])):
        if "error" in got:
            assert "too far apart" in got["error"]
            continue
        drawn += 1
        H = np.array(got["H"]).reshape(21, 21)
        assert (abs(np.diff(H, axis=0)) == 1).all()
        assert (abs(np.diff(H, axis=1)) == 1).all()
        assert (H[0] == range(21)).all() and (H[-1] == range(20, -1, -1)).all()
    assert drawn == len(corners), drawn
    assert "stops at" in browser([dict(n=21, w=corners[0], seed=1,
                                       method="sequential")])[0]["error"]


@needs_node
def test_sequential_counts_match_the_determinant():
    mp = pytest.importorskip("mpmath")
    import sys
    sys.path.insert(0, str(ROOT / "experiments"))
    import ik_c_count as ik
    n, count = 16, 400
    mp.mp.dps = 400
    for c in (1.0, 0.5):                  # 0.5: Delta = 0.875, CFTP cannot
        mean, var = ik.exact_moments(n, mp.mpf(c))
        got = browser([dict(n=n, w=weights(1, 1, 1, 1, c, c), seed=2,
                            method="sequential", count=count)])[0]["tally"]
        k = []
        for text, times in got.items():
            H = np.array(text.split(), int).reshape(n + 1, n + 1)
            k += [((H[:-1, :-1] == H[1:, 1:])
                   & (H[:-1, 1:] == H[1:, :-1])).sum()] * times
        assert abs(np.mean(k) - mean) < 4 * (var / count) ** .5, (c, mean)


@needs_node
def test_the_stochastic_model_is_the_package_s():
    jobs = [dict(n=n, w=dict(b1=b1, b2=b2), seed=s, method="stochastic")
            for n in (4, 5, 40) for b1, b2 in ((.3, .7), (.8, .2), (.5, .5))
            for s in (0, 7, 2 ** 40)]
    for job, got in zip(jobs, browser(jobs)):
        h, v = stochastic.sample(job["n"], **job["w"], seed=job["seed"])
        assert got["h"] == h.ravel().tolist() and got["v"] == v.ravel().tolist()
        assert got["H"] == stochastic.height_function(h, v)[::-1].ravel().tolist()
