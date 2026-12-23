"""General domains in the browser against sixvertex/domains.py."""
import itertools
import json
import subprocess

import numpy as np
import pytest

from sixvertex import domains
from test_wasm import CFTP_WEIGHTS, NODE, ROOT, needs_node

DRIVER = r"""
const fs = require("fs"), vm = require("vm"), root = process.argv[1];
vm.runInThisContext(fs.readFileSync(root + "/static/exact-worker.js", "utf8"));
WebAssembly.instantiate(fs.readFileSync(root + "/static/exact.wasm"), {})
  .then(({instance}) => console.log(JSON.stringify(
    JSON.parse(fs.readFileSync(0, "utf8")).map(j => {
      let region;
      try { region = domainRegion(j.n, j.x, j.y, j.I); }
      catch (e) { return {error: e.message}; }
      const out = {lo: Array.from(region.lo), hi: Array.from(region.hi),
                   fixed: Array.from(region.fixed)};
      if (j.w) out.H = Array.from(draw(instance.exports,
        {...j, seed: BigInt(j.seed), method: "cftp", region}).H);
      return out; }))));
"""


def browser(jobs):
    r = subprocess.run([NODE, "-e", DRIVER, str(ROOT)], capture_output=True,
                       input=json.dumps(jobs), text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def in_python(job):
    """(lo, hi, pinned) or None, exactly as the server decides it."""
    n = job["n"]
    try:
        m = domains.domain_mask([0, *job["x"], n], [0, *job["y"], n], job["I"])
        if not domains.admits_configuration(m):
            return None
        domains.check_monotone_precondition(m)
        lo, hi = domains.extremal_heights(m)
    except domains.DomainError:
        return None
    return lo, hi, ~domains.free_corners(m), m


@needs_node
def test_every_small_domain_is_judged_alike():
    """All 512 block patterns at four pairs of cuts: the same ones are
    accepted, with the same starting pair and the same pinned corners."""
    patterns = [[list(b[:3]), list(b[3:6]), list(b[6:])]
                for b in itertools.product((0, 1), repeat=9)]
    jobs = [dict(n=n, x=x, y=y, I=I) for n, x, y in (
        (3, [1, 2], [1, 2]), (6, [2, 4], [2, 4]), (7, [1, 4], [3, 4]),
        (8, [3, 4], [2, 7])) for I in patterns]
    accepted = 0
    for job, got in zip(jobs, browser(jobs)):
        want = in_python(job)
        assert ("error" in got) == (want is None), (job, got.get("error"))
        if want:
            accepted += 1
            for key, a in zip(("lo", "hi", "fixed"), want):
                assert got[key] == a.astype(int).ravel().tolist(), (job, key)
    assert accepted > 100, accepted


@needs_node
def test_the_samples_are_the_same():
    staircase = [[1, 1, 1], [0, 1, 1], [0, 0, 1]]
    jobs = [dict(n=n, x=x, y=y, I=I, w=w, seed=s)
            for n, x, y, I in (
                (24, [8, 16], [8, 16], staircase),
                (25, [7, 16], [9, 18], staircase),
                (30, [10, 20], [10, 20], [[1, 1, 1]] * 3),
                (21, [6, 13], [8, 15], [[1, 1, 1], [1, 1, 1], [0, 1, 1]]),
                (24, [8, 16], [8, 16], [[0, 1, 1], [1, 1, 1], [1, 1, 0]]))
            for w in CFTP_WEIGHTS[:3] for s in (0, 7, 2 ** 40)]
    drawn = 0
    for job, got in zip(jobs, browser(jobs)):
        want = in_python(job)
        if want is None:
            assert "error" in got
            continue
        H = domains.cftp_sample(want[3], job["w"], master_seed=job["seed"])[0]
        assert got["H"] == H.ravel().tolist(), job
        drawn += 1
    assert drawn >= 27, drawn


@pytest.mark.parametrize("n,x,y,I,message", [
    (24, [8, 16], [8, 16], [[1, 0, 1], [1, 1, 1], [1, 1, 1]], "not convex"),
    (24, [8, 16], [8, 16], [[0, 0, 0], [1, 1, 1], [1, 1, 1]], "every column"),
    (24, [8, 16], [8, 16], [[0, 1, 1], [0, 1, 1], [0, 1, 1]], "every row")])
@needs_node
def test_refusals_say_why(n, x, y, I, message):
    assert message in browser([dict(n=n, x=x, y=y, I=I)])[0]["error"]
