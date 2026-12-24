"""What a link of the page names, drawn by the package. Must choose the methods
that static/draw.js does; tests/test_vertsix.py compares the two."""
from __future__ import annotations

import secrets
from fractions import Fraction
from urllib.parse import parse_qsl, urlencode, urlsplit

import numpy as np

import sixvertex
from sixvertex import faces, stochastic

PAGE = "https://www.vertsix.com/"
MASK = 2 ** 64 - 1
PROGRAM = 6                                # of the approximate sampler


def new_seed(seed):
    if seed is None:
        return secrets.randbelow(2 ** 31)
    seed = int(seed)
    if seed < 0:
        raise ValueError("a seed is a whole number, not negative")
    return seed


def run_seeds(first, count):
    """The seeds of an average whose first is this one; runSeeds in the page."""
    def mix(z):
        z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9 & MASK
        z = (z ^ z >> 27) * 0x94d049bb133111eb & MASK
        return z ^ z >> 31
    at, words = mix((first ^ first >> 64) & MASK), []
    for _ in range(2 * count - 2):
        at = at + 0x9e3779b97f4a7c15 & MASK
        words.append(mix(at))
    return [first] + [a << 64 | b for a, b in zip(words[::2], words[1::2])]


def plan_runs(count):
    """(samples in a run, runs); planRuns in the page."""
    least = max(min(count, 12), -(-count // 50))
    size = -(-count // least)
    return size, -(-count // size)


def _number(x):
    return repr(int(x)) if float(x).is_integer() else repr(float(x))


def _link(n, w, seed, version, **more):
    return PAGE + "#" + urlencode({
        "v": version, "model": "dwbc", "n": n, **{k: _number(w[k]) for k in w},
        "seed": seed, **more})


def _method(n, w, version, small=True):
    """(name, draws heights from a seed), for domain walls and exact."""
    A, B, C = w["a1"] * w["a2"], w["b1"] * w["b2"], w["c1"] * w["c2"]
    if not min(A, B, C) > 0:
        raise ValueError("the weights must be positive")
    eps = 1e-12 * max(A, B, C)
    sequential = ("exact_sample",
                  lambda s: sixvertex.exact_sample(n, **w, seed=s)[0])
    if n <= sixvertex.MAX_EXACT_N and small:
        return sequential
    if abs(A + B - C) <= eps:
        if version == 1:
            return ("free_fermion_sample", lambda s: sixvertex.free_fermion_sample(
                n, w, 1, master_seed=s)[0])
        return "shuffle_sample", lambda s: sixvertex.shuffle_sample(n, w, s)[0]
    if C >= A - eps and C >= B - eps:
        if version == 1:
            return "cftp_sample", lambda s: sixvertex.cftp_sample(n, w, master_seed=s)[0]
        return "bits_sample", lambda s: sixvertex.bits_sample(n, w, s)[0]
    if n <= sixvertex.MAX_EXACT_N:
        return sequential
    raise ValueError(
        "no exact method for these weights beyond n = "
        f"{sixvertex.MAX_EXACT_N}: that takes c1 c2 >= a1 a2 and c1 c2 >= b1 b2. "
        "approximate=True may do it, and says so if not.")


def _whole(H):
    return np.asarray(H).astype(np.int16)


def draw(n, w, seed, approximate=False, program=PROGRAM, version=2):
    from . import Sample
    if approximate:
        H = sixvertex.grown_sample(n, w, seed, program=program)[0]
        return Sample(_whole(H), w, seed, "grown_sample", False,
                      _link(n, w, seed, program, draw="grown"))
    name, one = _method(n, w, version)
    return Sample(_whole(one(seed)), w, seed, name, True, _link(
        n, w, seed, 1 if name in ("exact_sample", "cftp_sample",
                                  "free_fermion_sample") else 2))


def draw_many(n, w, seed, count, approximate=False, program=PROGRAM, version=2):
    from . import Samples
    if count < 1:
        raise ValueError("at least one sample")
    seeds = run_seeds(seed, count)
    if approximate:
        H = [_whole(sixvertex.grown_sample(n, w, s, program=program)[0]) for s in seeds]
        return Samples(np.array(H), w, seeds, "grown_sample", False, _link(
            n, w, seed, program, average=count, draw="grown"))
    name, one = _method(n, w, version, small=False)
    return Samples(np.array([_whole(one(s)) for s in seeds]), w, seeds, name, True,
                   _link(n, w, seed, 1 if name == "exact_sample" else version,
                         average=count))


def from_link(link):
    """The Sample or Samples that an address of the page names, or for a
    fluctuation field its two samples."""
    from . import Sample, Samples
    link = link.strip()
    part = urlsplit(link).fragment if "#" in link else link
    q = dict(parse_qsl(part, keep_blank_values=True))

    def get(key):
        if key not in q:
            raise ValueError(f"the link has no {key}")
        return q[key]
    version, model, how = int(get("v")), get("model"), q.get("draw")
    n, seed = int(get("n")), int(get("seed"))
    count = int(q["average"]) if "average" in q else None
    if how not in (None, "grown", "runs", "fluctuations"):
        raise ValueError(f"unknown kind of sample {how!r}: is this package too old?")
    if version > (PROGRAM if how == "grown" else 2) or version < 1:
        raise ValueError("the link is from a newer version of the page: "
                         "pip install --upgrade vertsix")
    link = PAGE + "#" + part
    if model == "stochastic":
        w = {k: float(get(k)) for k in ("b1", "b2")}

        def one(s):
            return stochastic.height_function(
                *stochastic.sample(n, w["b1"], w["b2"], seed=s))[::-1]
        name, more = "stochastic.sample", {}
    else:
        w = {k: float(get(k)) for k in faces.WEIGHT_NAMES}
        more = {}
        if model == "dwbc":
            if how == "grown":
                got = (draw(n, w, seed, True, version) if count is None
                       else draw_many(n, w, seed, count, True, version))
                got.link = link
                return got
            name, one = _method(n, w, version, small=count is None)
        elif model == "domain":
            from sixvertex.domains import domain_mask
            cut = lambda s: [0, *map(int, s.split(",")), n]          # noqa: E731
            keep = np.array([int(x) for x in get("blocks")]).reshape(3, 3).tolist()
            more["mask"] = mask = domain_mask(cut(get("x")), cut(get("y")), keep)
            if version == 1:
                raise ValueError("links with v=1 to a domain are drawn by the page only")
            name = "bits_sample"
            one = lambda s: sixvertex.bits_sample(n, w, s, mask=mask)[0]  # noqa: E731
        elif model == "boundary":
            side = lambda k: [float(Fraction(x.strip()))              # noqa: E731
                              for x in get(k).split(",")]
            edge = sixvertex.piecewise_boundary(
                n, *(side(k) for k in ("top", "right", "bottom", "left")))
            name = "bits_sample" if version == 2 else "cftp_sample"
            one = ((lambda s: sixvertex.bits_sample(n, w, s, boundary=edge)[0])
                   if version == 2 else (lambda s: sixvertex.cftp_sample(
                       n, w, master_seed=s, boundary=edge)[0]))
            more["edge"] = edge
        else:
            raise ValueError(f"unknown model {model!r}: is this package too old?")
    edge = more.pop("edge", None)
    if how == "fluctuations":
        return tuple(Sample(_whole(one(s)), w, s, name, True, None, more.get("mask"))
                     for s in (seed, _companion(seed)))
    if count is None:
        return Sample(_whole(one(seed)), w, seed, name, True, link, more.get("mask"))
    if how == "runs":
        size, runs = plan_runs(count)
        seeds = run_seeds(seed, runs)
        H = np.concatenate([sixvertex.exact_run(n, w, min(size, count - k * size), s,
                                                boundary=edge)
                            for k, s in enumerate(seeds)])
        return Samples(_whole(H), w, seeds, "exact_run", True, link, size)
    seeds = run_seeds(seed, count)
    return Samples(np.array([_whole(one(s)) for s in seeds]), w, seeds, name, True, link)


def _companion(seed):
    """The seed of the second sample of a fluctuation field; companionSeed."""
    low, big = seed % 2 ** 32, 2 ** 31 - 1
    t = (low ^ 0x9e3779b9) % big
    return (t + 1) % big if t == low % big else t
