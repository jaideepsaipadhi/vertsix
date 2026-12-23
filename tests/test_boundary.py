"""Fixed boundaries other than domain wall, in Python and in the browser."""
import json

import numpy as np
import pytest

from test_wasm import CFTP_WEIGHTS, NODE, ROOT, needs_node, weights
import subprocess

from sixvertex import BoundaryError, faces, piecewise_boundary
from sixvertex.boundary import boundary_extremes, edge_mask
from sixvertex.cftp_exact import cftp_sample, extremal_height

T = 1 / 3
BOUNDARIES = {
    "domain wall": ([0, 1], [1, 0], [1, 0], [0, 1]),
    "flat": ([0, 0], [0, 0], [0, 0], [0, 0]),
    "half slope": ([0, .5], [.5, 0], [.5, 0], [0, .5]),
    "steps": ([0, 0, T, T], [T, T, 0, 0], [T, T, 0, 0], [0, 0, T, T]),
    "tilted": ([.2, .6, .5], [.5, .1], [-.3, .1], [.2, -.3]),
}


def edge(n, name):
    return piecewise_boundary(n, *BOUNDARIES[name])


def every_configuration(B):
    """All height functions with this rim, by filling in corner by corner."""
    n = len(B) - 1
    H = {(i, j): int(B[i, j]) for i, j in np.argwhere(edge_mask(n))}
    free = [(i, j) for i in range(1, n) for j in range(1, n)]
    out = []

    def fill(at):
        if at == len(free):
            out.append(np.array([[H[i, j] for j in range(n + 1)]
                                 for i in range(n + 1)]))
            return
        i, j = free[at]
        for v in (H[i - 1, j] - 1, H[i - 1, j] + 1):
            if abs(v - H[i, j - 1]) == 1 \
                    and (i < n - 1 or abs(v - H[n, j]) == 1) \
                    and (j < n - 1 or abs(v - H[i, n]) == 1):
                H[i, j] = v
                fill(at + 1)
                del H[i, j]

    fill(0)
    return out


def law(B, w):
    p = {}
    for H in every_configuration(B):
        up = lambda a, b: (np.asarray(b) > np.asarray(a)).astype(int)
        bits = zip(up(H[:-1, :-1], H[1:, :-1]).ravel(),
                   up(H[:-1, :-1], H[:-1, 1:]).ravel(),
                   up(H[1:, :-1], H[1:, 1:]).ravel(),
                   up(H[:-1, 1:], H[1:, 1:]).ravel())
        p[tuple(H.ravel())] = np.prod(
            [w[faces.FACE[tuple(map(int, b))]] for b in bits])
    total = sum(p.values())
    return {k: v / total for k, v in p.items()}


@pytest.mark.parametrize("name", BOUNDARIES)
@pytest.mark.parametrize("n", [4, 5])
def test_the_extremes_are_the_extremes(name, n):
    B = edge(n, name)
    all_h = np.array(every_configuration(B))
    lo, hi = boundary_extremes(n, B)
    assert (lo == all_h.min(0)).all() and (hi == all_h.max(0)).all()


def test_domain_wall_is_the_special_case():
    for n in (8, 9, 40):
        lo, hi = boundary_extremes(n, edge(n, "domain wall"))
        assert (lo == extremal_height(n, "lo")).all()
        assert (hi == extremal_height(n, "hi")).all()
    w = CFTP_WEIGHTS[2]
    assert (cftp_sample(20, w, master_seed=3)[0] == cftp_sample(
        20, w, master_seed=3, boundary=edge(20, "domain wall"))[0]).all()


@pytest.mark.parametrize("w", [weights(1, 1, 1, 1, 1, 1),
                               weights(.7, 1.3, .5, 1.6, 1.1, 2.3)])
@pytest.mark.parametrize("name", ["flat", "half slope", "steps", "tilted"])
def test_samples_follow_the_exact_law(name, w):
    count = 6000
    B = edge(4, name)
    p = law(B, w)
    assert len(p) > 5
    tally = dict.fromkeys(p, 0)
    for s in range(count):
        tally[tuple(cftp_sample(4, w, master_seed=s, boundary=B)[0].ravel()
                    .tolist())] += 1            # KeyError: not a configuration
    # pool the rare configurations, for which chi-squared is not valid
    big = [k for k in p if count * p[k] >= 5]
    cells = [(tally[k], count * p[k]) for k in big]
    rest = 1 - sum(p[k] for k in big)
    if count * rest >= 5:
        cells.append((count - sum(t for t, _ in cells), count * rest))
    chi2 = sum((t - e) ** 2 / e for t, e in cells)
    df = len(cells) - 1
    assert chi2 < df + 4 * (2 * df) ** .5 + 6, (chi2, df)


@pytest.mark.parametrize("n", range(3, 60))
def test_rounding_never_breaks_a_boundary(n):
    """Any piecewise linear boundary that respects distances must round to
    one that does, at every n."""
    rng = np.random.default_rng(n)
    for name in BOUNDARIES:
        boundary_extremes(n, edge(n, name))
    for _ in range(20):
        # restrictions of 1-Lipschitz functions: minima of cones
        c = [(rng.random() * 2 - .5, rng.random() * 2 - .5, rng.random())
             for _ in range(4)]
        f = lambda y, x: min(h + abs(y - a) + abs(x - b) for a, b, h in c)
        t = np.linspace(0, 1, 7)
        try:
            boundary_extremes(n, piecewise_boundary(
                n, [f(0, x) for x in t], [f(y, 1) for y in t],
                [f(1, x) for x in t], [f(y, 0) for y in t]))
        except BoundaryError as e:
            raise AssertionError((n, c)) from e


@pytest.mark.parametrize("sides,message", [
    (([0, 1], [.5, 0], [1, 0], [0, 1]), "disagree at the top right"),
    (([0, 1.5], [1.5, 0], [1, 0], [0, 1]), "more than their distance"),
    (([0], [1, 0], [1, 0], [0, 1]), "at least two"),
    (([0, .9, .9], [.9, 0], [0, 0], [0, 0]), "more than their distance")])
def test_impossible_boundaries_are_refused(sides, message):
    with pytest.raises(BoundaryError, match=message):
        cftp_sample(20, CFTP_WEIGHTS[0],
                    boundary=piecewise_boundary(20, *sides))


def test_a_malformed_array_is_refused():
    B = edge(8, "flat")
    for change, message in (((0, 3, 2), "parity"), ((0, 3, .5), "integers"),
                            ((8, 8, float("nan")), "integers")):
        C = B.astype(float)
        C[change[0], change[1]] = change[2]
        with pytest.raises(BoundaryError, match=message):
            boundary_extremes(8, C)
    with pytest.raises(BoundaryError, match="shape"):
        boundary_extremes(9, B)


@needs_node
def test_the_browser_agrees():
    """Same rounding of the boundary, same sample."""
    jobs = [dict(n=n, w=w, seed=s, method="cftp",
                 sides=dict(zip(("top", "right", "bottom", "left"),
                                BOUNDARIES[name])))
            for name in BOUNDARIES for n in (15, 16, 33)
            for w, s in ((CFTP_WEIGHTS[0], 1), (CFTP_WEIGHTS[2], 2 ** 40))]
    jobs.append({**jobs[-1], "n": 64})
    script = r"""
const fs = require("fs"), vm = require("vm"), root = process.argv[1];
vm.runInThisContext(fs.readFileSync(root + "/static/exact-worker.js", "utf8"));
WebAssembly.instantiate(fs.readFileSync(root + "/static/exact.wasm"), {})
  .then(({instance}) => console.log(JSON.stringify(
    JSON.parse(fs.readFileSync(0, "utf8")).map(j => {
      const edge = boundaryFromSides(j.n, j.sides);
      return [Array.from(edge), Array.from(draw(instance.exports,
        {...j, seed: BigInt(j.seed), edge}).H)]; }))));
"""
    r = subprocess.run([NODE, "-e", script, str(ROOT)], capture_output=True,
                       input=json.dumps(jobs), text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    for j, (e, H) in zip(jobs, json.loads(r.stdout)):
        B = piecewise_boundary(j["n"], **j["sides"])
        assert e == B.ravel().tolist(), j
        assert H == cftp_sample(j["n"], j["w"], master_seed=j["seed"],
                                boundary=B)[0].ravel().tolist(), j
