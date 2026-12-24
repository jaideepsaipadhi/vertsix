"""The fast approximate sampler (sixvertex/_loops.c). A step of it keeps the
exact law, which is tested on all configurations of a small square. A whole
sample is near it, which is tested against exact ones."""
import json
import pathlib
import shutil
import subprocess

import numpy as np
import pytest

from sixvertex import bits_sample, grown_sample, shuffle_sample
from sixvertex.grown import loop_steps

ROOT = pathlib.Path(__file__).parent.parent


def weights(a, b, c):
    return {"a1": a, "a2": a, "b1": b, "b2": b, "c1": c, "c2": c}


def kinds(H):
    """Which faces are a, b and c, by the diagonals that differ."""
    H = np.asarray(H, dtype=int)
    fall = H[:-1, :-1] == H[1:, 1:]
    rise = H[:-1, 1:] == H[1:, :-1]
    return ~fall, ~rise, fall & rise


def configurations(n):
    rim = lambda i, j: (j if i == 0 else i if j == 0 else n - j if i == n else n - i)
    out, H = [], np.zeros((n + 1, n + 1), dtype=int)

    def fill(k):
        if k == (n + 1) ** 2:
            out.append(H.copy())
            return
        i, j = divmod(k, n + 1)
        fixed = i in (0, n) or j in (0, n)
        for h in [rim(i, j)] if fixed else [H[i, j - 1] - 1, H[i, j - 1] + 1]:
            if (j and abs(h - H[i, j - 1]) != 1) or (i and abs(h - H[i - 1, j]) != 1):
                continue
            H[i, j] = h
            fill(k + 1)
    fill(0)
    return out


@pytest.mark.parametrize("a, b, c", [
    (1, 1, 1), (1, 1, 2), (1, 1, 3), (1, 1.7, 1.2), (1.5, .8, 3.1), (1, 1, .5)])
def test_a_step_keeps_the_law(a, b, c):
    """From each of the 42 configurations of n = 4 as often as the law has it,
    one step must give the law again."""
    states = configurations(4)
    assert len(states) == 42
    p = np.array([np.prod([float(w) ** k.sum() for w, k in zip((a, b, c), kinds(H))])
                  for H in states])
    p /= p.sum()
    index = {H.tobytes(): k for k, H in enumerate(states)}
    runs, seen = 12000, np.zeros(42)
    start = np.floor(np.cumsum(np.r_[0, p]) * runs + .5).astype(int)
    rng = np.random.default_rng(5)
    for k in range(42):
        for _ in range(start[k + 1] - start[k]):
            H = loop_steps(states[k], weights(a, b, c), int(rng.integers(2 ** 60)))
            seen[index[H.astype(int).tobytes()]] += 1
    chi = ((seen - runs * p) ** 2 / (runs * p)).sum()
    assert chi < 41 + 4 * np.sqrt(82)          # smaller than independent draws


def numbers(H):
    n = len(H) - 1
    a, b, c = kinds(H)
    d = np.diagonal(np.asarray(H, dtype=int))
    q, m = n // 4, n // 2
    return [c.sum(), a.sum() - b.sum(), H[m, m], H[q, q], H[q, n - q],
            np.argmax(np.diff(d) == 0), H.mean()]


@pytest.mark.parametrize("n, w, runs", [
    (128, weights(1, 1, 2 ** .5), 150), (256, weights(1, 1, 2 ** .5), 60),
    (128, weights(1, 1, 1), 100), (100, weights(1, 1, 2), 100),
    (100, weights(1, 1.4, 1.7), 100),
    (96, dict(a1=1, a2=2, b1=.5, b2=1, c1=1, c2=3), 100)])
def test_it_agrees_with_exact_samples(n, w, runs):
    """Means within five standard errors, and spreads within a third."""
    free = abs(w["a1"] * w["a2"] + w["b1"] * w["b2"] - w["c1"] * w["c2"]) < 1e-9
    exact = shuffle_sample if free else bits_sample
    X = np.array([numbers(exact(n, w, master_seed=1000 + s)[0]) for s in range(runs)])
    Y = np.array([numbers(grown_sample(n, w, master_seed=s)[0]) for s in range(runs)])
    frozen = (X == X[0]).all(0)
    assert (Y[:, frozen] == X[0, frozen]).all()
    X, Y = X[:, ~frozen], Y[:, ~frozen]
    sx, sy = X.std(0, ddof=1), Y.std(0, ddof=1)
    z = (X.mean(0) - Y.mean(0)) / np.sqrt((sx ** 2 + sy ** 2) / runs)
    assert np.abs(z).max() < 5, z
    assert (sy / sx < 1.6).all() and (sy / sx > .6).all(), sy / sx


def test_the_whole_shape_swells_as_much_as_it_should():
    """At n = 1024, Delta = 0. The amplitude of a wave with the four corners'
    signs has mean -0.043778 n and spread 0.064, from 1000 exact samples. It is
    the slowest thing there is, and was once 2.4 times as wide as this."""
    n, w = 1024, weights(1, 1, 2 ** .5)
    x = np.arange(1, n) / n
    f = np.where(x < .5, 8 * x * (1 - 2 * x), -8 * (1 - x) * (2 * x - 1))
    A = [f @ grown_sample(n, w, master_seed=s)[0][1:-1, 1:-1].astype(float) @ f / n ** 2
         for s in range(40)]
    assert abs(np.mean(A) + .043778 * n) < .06
    assert .04 < np.std(A) < .11


def test_the_edge_is_where_it_should_be():
    """The four places where the diagonals leave the frozen corners. Growing puts
    them too far in at first, and only single flips bring them back."""
    n, w = 256, weights(1, 1, 2 ** .5)
    def edge(H):
        a, b = np.diagonal(H), np.diagonal(H[:, ::-1])
        return np.mean([np.argmax(np.diff(d.astype(int)) == 0)
                        for d in (a, a[::-1], b, b[::-1])])
    X = [edge(shuffle_sample(n, w, master_seed=s)[0]) for s in range(3000)]
    Y = [edge(grown_sample(n, w, master_seed=s)[0]) for s in range(300)]
    assert abs(np.mean(X) - np.mean(Y)) < .25 * np.std(X)
    assert .8 < np.std(Y) / np.std(X) < 1.25


@pytest.mark.parametrize("n", [2, 3, 5, 63, 64, 65, 127, 129, 200])
@pytest.mark.parametrize("w", [weights(1, 1, 1), weights(1, 1.5, 1), weights(1, 1, 3),
                               weights(1, 1, .5)])
def test_it_gives_height_functions(n, w):
    H = grown_sample(n, w, master_seed=n)[0].astype(int)
    k = np.arange(n + 1)
    assert (H[0] == k).all() and (H[:, 0] == k).all()
    assert (H[n] == n - k).all() and (H[:, n] == n - k).all()
    for axis in (0, 1):
        assert (np.abs(np.diff(H, axis=axis)) == 1).all()


def test_seeds_and_refusals():
    w = weights(1, 1, 1)
    one, info = grown_sample(70, w, master_seed=1)
    assert info["exact"] is False
    assert (one == grown_sample(70, w, master_seed=1)[0]).all()
    assert (one != grown_sample(70, w, master_seed=2)[0]).any()
    for bad in (weights(1, 3, 1), weights(1, 1, .4), weights(0, 1, 1),
                weights(1, 1, 3.2)):
        with pytest.raises(ValueError):
            grown_sample(20, bad, master_seed=1)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_browser_draws_the_same():
    jobs = [dict(n=n, w=w, seed=s, program=program) for n in (9, 64, 97, 150) for s, w in (
        (1, weights(1, 1, 1)), (2 ** 40, weights(1, 1.3, 2.6)), (3, weights(1, 1.5, 1)))
            for program in (2, 3, 4, 5, 6)]
    script = r"""
const fs = require("fs"), vm = require("vm"), root = process.argv[1];
vm.runInThisContext(fs.readFileSync(root + "/static/exact-worker.js", "utf8"));
const x = new WebAssembly.Instance(new WebAssembly.Module(
  fs.readFileSync(root + "/static/exact.wasm")), {}).exports;
console.log(JSON.stringify(JSON.parse(fs.readFileSync(0, "utf8")).map(j =>
  Array.from(draw(x, { ...j, method: "grown" }).H))));"""
    r = subprocess.run(["node", "-e", script, str(ROOT)], input=json.dumps(jobs),
                       capture_output=True, text=True, timeout=100)
    assert r.returncode == 0, r.stderr
    for j, H in zip(jobs, json.loads(r.stdout)):
        want = grown_sample(j["n"], j["w"], j["seed"], j["program"])[0]
        assert (np.reshape(H, want.shape) == want).all(), j


@pytest.mark.parametrize("n, c", [(64, 3), (65, 10 ** .5), (130, 10 ** .5)])
def test_the_heights_are_not_too_low(n, c):
    """With a = b their mean is n / 2 by symmetry. For Delta below -4 what is now
    program 2 began too low and stayed there, by a quarter of a unit at -5."""
    x = [grown_sample(n, weights(1, 1, c), master_seed=s)[0][1:-1, 1:-1].mean() - n / 2
         for s in range(400)]
    assert abs(np.mean(x)) < 4 * np.std(x) / 20
    assert .15 < np.std(x) < .35


def test_samples_of_the_program_before_have_not_changed():
    """Links with v=2 name them."""
    import hashlib
    for n, c, want in ((64, 1, "1ee6a91f8a82"), (200, 2, "f689f3e25645"),
                       (333, 1, "f23aedd962f6")):
        H, _ = grown_sample(n, dict(a1=1, a2=1, b1=1, b2=1.2, c1=c, c2=c), 5, program=2)
        assert hashlib.sha1(H.tobytes()).hexdigest()[:12] == want


def test_heights_as_a_whole_spread_as_they_should_if_a_is_not_b():
    """At n = 512, Delta = 0, b = 1.5 a. In programs 2 and 3 the mean height
    spread nearly four times too much; it has to be known, not found again for
    every sample."""
    n, w = 512, weights(1, 1.5, 3.25 ** .5)
    x, y = (np.array([f(n, w, master_seed=s)[0].mean() for s in range(80)])
            for f in (shuffle_sample, grown_sample))
    assert np.std(y) < 1.6 * np.std(x)
    assert abs(np.mean(y) - np.mean(x)) < .5 * np.std(x)
    # the same picture with a and b exchanged
    z = [grown_sample(n, weights(1.5, 1, 3.25 ** .5), master_seed=s)[0].mean()
         for s in range(80)]
    assert abs(np.mean(z) + np.mean(x) - n) < .15


def test_if_a_is_b_program_4_is_3():
    for n, c in ((130, 1), (300, 2)):
        A, B = (grown_sample(n, weights(1, 1, c), 7, program=p)[0] for p in (3, 4))
        assert (A == B).all()


def test_no_wave_of_the_shape_spreads_too_much():
    """At n = 1024, Delta = 0, a = b, sin(2 pi x) sin(4 pi y) and sin(4 pi x)
    sin(4 pi y) had 2.35 and 2.2 times the spread of exact samples before
    program 5. It is within 1.2 now."""
    n, w = 1024, weights(1, 1, 2 ** .5)
    x = np.arange(n + 1) / n
    s, t = np.sin(2 * np.pi * x), np.sin(4 * np.pi * x)
    def waves(draw, seeds):
        H = [draw(n, w, master_seed=k)[0].astype(float) for k in range(seeds)]
        return np.std([[s @ h @ t + t @ h @ s, t @ h @ t] for h in H], 0, ddof=1)
    assert (waves(grown_sample, 50) < 1.45 * waves(shuffle_sample, 120)).all()
