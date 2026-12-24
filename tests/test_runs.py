"""Runs of exact samples (sixvertex/runs.py): the moves keep the law, so that
every sample of a run has it."""
import json
import pathlib
import shutil
import subprocess

import numpy as np
import pytest

from sixvertex import bits_sample, exact_run
from sixvertex.runs import run_steps
from test_loops import configurations, kinds, weights

ROOT = pathlib.Path(__file__).parent.parent


@pytest.mark.parametrize("w", [
    weights(1, 1, 1), weights(1, 1, 2), weights(1, 1.6, 1.7), weights(1, 1, 3.5),
    dict(a1=1, a2=2, b1=.5, b2=1, c1=1, c2=3)])
def test_every_sample_of_a_run_has_the_law(w):
    """At n = 4 against all 42 configurations: the first sample, the next, and
    the third, each over independent runs."""
    states = configurations(4)
    g = [(w[f"{k}1"] * w[f"{k}2"]) ** .5 for k in "abc"]
    p = np.array([np.prod([x ** k.sum() for x, k in zip(g, kinds(H))])
                  for H in states])
    p /= p.sum()
    index = {H.astype(np.int16).tobytes(): k for k, H in enumerate(states)}
    runs, seen = 15000, np.zeros((3, 42))
    for s in range(runs):
        for k, H in enumerate(exact_run(4, w, 3, s, steps=1)):
            seen[k, index[H.tobytes()]] += 1
    likely = runs * p > 5
    for k in range(3):
        rest = runs * p[~likely].sum()
        chi = ((seen[k] - runs * p)[likely] ** 2 / (runs * p[likely])).sum()
        if rest > 1:
            chi += (seen[k][~likely].sum() - rest) ** 2 / rest
        free = likely.sum()
        assert chi < free + 4.5 * np.sqrt(2 * free), (k, chi, free)


@pytest.mark.parametrize("n, w, runs", [(40, weights(1, 1, 1), 2500),
                                        (40, weights(1, 1, 2), 2500),
                                        (33, weights(1, 1.5, 3), 2500)])
def test_nothing_drifts(n, w, runs):
    """From independent exact samples, twenty steps on: the mean of each change
    is zero, and the spread stays."""
    def numbers(H):
        H = H.astype(int)
        a, b, c = kinds(H)
        m, q = n // 2, n // 4
        d = np.diagonal(H)
        return [c.sum(), H[m, m], H[q, q], (H[m, m] - m) ** 2, c[m, m],
                np.argmax(np.diff(d) == 0), np.argmax(np.diff(H[1]) < 0)]
    X = np.array([[numbers(H) for H in exact_run(n, w, 2, s, steps=20)]
                  for s in range(runs)], float)
    d = X[:, 1] - X[:, 0]
    z = d.mean(0) / (d.std(0, ddof=1) / runs ** .5)
    assert np.abs(z).max() < 4, z
    e = (X[:, 1] - X[:, 1].mean(0)) ** 2 - (X[:, 0] - X[:, 0].mean(0)) ** 2
    z = e.mean(0) / (e.std(0, ddof=1) / runs ** .5)
    assert np.abs(z).max() < 4, z


def test_nothing_drifts_on_another_boundary():
    from sixvertex.boundary import piecewise_boundary
    n = 36
    edge = piecewise_boundary(n, [0, 1 / 3], [1 / 3, 0], [.5, 0], [0, .5])
    w = weights(1, 1.2, 1.5)
    def numbers(H):
        H = H.astype(int)
        return [kinds(H)[2].sum(), H[18, 18], H[9, 27], H[27, 9],
                (H[18, 18] - 9) ** 2, H.sum()]
    X = []
    for s in range(2500):
        A = exact_run(n, w, 2, s, steps=20, boundary=edge)
        X.append([numbers(H) for H in A])
    rim = np.ones((n + 1, n + 1), bool)
    rim[1:-1, 1:-1] = False
    assert (A[1][rim] == A[0][rim]).all() and (A[1] != A[0]).any()
    X = np.array(X, float)
    d = X[:, 1] - X[:, 0]
    z = d.mean(0) / (d.std(0, ddof=1) / len(d) ** .5)
    assert np.abs(z).max() < 4, z


def test_a_run_begins_at_the_sample_of_its_seed():
    w = weights(1, 1, 2)
    A = exact_run(30, w, 5, 9)
    assert A.shape == (5, 31, 31)
    assert (A[0] == bits_sample(30, w, 9)[0]).all()
    assert (A == exact_run(30, w, 5, 9)).all()
    assert (A[:3] == exact_run(30, w, 3, 9)).all()
    assert all((A[k] != A[k + 1]).any() for k in range(4))
    for axis in (1, 2):
        assert (np.abs(np.diff(A.astype(int), axis=axis)) == 1).all()
    for rim in (A[:, 0], A[:, -1], A[:, :, 0], A[:, :, -1]):
        assert (rim == rim[0]).all()
    with pytest.raises(ValueError):
        exact_run(30, w, 0, 9)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_browser_runs_the_same():
    jobs = [dict(n=n, w=w, seed=s) for n in (9, 64, 97, 200) for s, w in (
        (1, weights(1, 1, 1)), (2 ** 40, weights(1, 1.3, 2.6)))]
    script = r"""
const fs = require("fs"), vm = require("vm"), root = process.argv[1];
vm.runInThisContext(fs.readFileSync(root + "/static/exact-worker.js", "utf8"));
const x = new WebAssembly.Instance(new WebAssembly.Module(
  fs.readFileSync(root + "/static/exact.wasm")), {}).exports;
console.log(JSON.stringify(JSON.parse(fs.readFileSync(0, "utf8")).map(j => [runSteps(j.n),
  [...drawRun(x, { ...j, method: "cftp-bits" }, j.seed, 4)].map(g => Array.from(g.H))])));"""
    r = subprocess.run(["node", "-e", script, str(ROOT)], input=json.dumps(jobs),
                       capture_output=True, text=True, timeout=200)
    assert r.returncode == 0, r.stderr
    for j, (steps, H) in zip(jobs, json.loads(r.stdout)):
        assert steps == run_steps(j["n"])
        want = exact_run(j["n"], j["w"], 4, j["seed"])
        assert (np.reshape(H, want.shape) == want).all(), j
