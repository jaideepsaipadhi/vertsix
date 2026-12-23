"""A sample cut in time (Segment in static/exact-worker.js) against the single
run in Python: the heights, for squares, other boundaries and a domain, with
segments short enough that the chains seldom meet within one."""
import json
import pathlib
import shutil
import subprocess

import numpy as np
import pytest

from sixvertex import bits_sample, piecewise_boundary
from sixvertex.domains import domain_mask

ROOT = pathlib.Path(__file__).parent.parent
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")

JS = r"""
const fs = require("fs"), vm = require("vm"), root = process.argv[1];
vm.runInThisContext(fs.readFileSync(root + "/static/exact-worker.js", "utf8")
                    + ";globalThis.Segment = Segment");
const x = new WebAssembly.Instance(new WebAssembly.Module(
  fs.readFileSync(root + "/static/exact.wasm")), {}).exports;
const out = [];
for (const job of JSON.parse(fs.readFileSync(0, "utf8"))) {
  const edge = job.sides ? boundaryFromSides(job.n, job.sides) : null;
  const region = job.cut ? domainRegion(job.n, ...job.cut) : null;
  const S = new Segment({ ...x }, { ...job, edge, region });
  const marks = 8, every = job.every, runs = [];
  const place = j => ({ from: (j + 1) * marks * every, marks, every });
  const ends = ({ paths, count }) => Array.from({ length: count }, (_, c) =>
    paths.slice(paths.length - (count - c) * S.size,
                paths.length - (count - c) * S.size + S.size));
  let got = null, others = 0;
  for (let j = 0; !got; j++) {
    runs.push(S.run(place(j)));
    const e = ends(runs[j]);
    let two = [e[0], e[e.length - 1]];
    for (let k = j - 1; k >= 0; k--)
      two = S.mend({ ...place(k), ...runs[k], states: two }).map(m => {
        if (m.state) { others++; return m.state; }
        return ends(runs[k])[m.path];
      });
    if (two[0].every((v, i) => v === two[1][i])) got = two[0];
  }
  out.push([Array.from(S.heights(got)), runs.length, runs[0].count, others]);
}
console.log(JSON.stringify(out));
"""


def sym(a, b, c):
    return {"a1": a, "a2": a, "b1": b, "b2": b, "c1": c, "c2": c}


SIDES = [[0, 0, 1 / 3, 1 / 3], [1 / 3, 1 / 3, 0, 0],
         [1 / 3, 1 / 3, 0, 0], [0, 0, 1 / 3, 1 / 3]]
CUT = [[8, 16], [8, 16], [[1, 1, 1], [1, 1, 1], [1, 1, 0]]]


def test_the_heights_are_those_of_a_single_run():
    jobs = []
    for seed in range(1, 7):
        jobs += [
            dict(n=24, w=sym(1, 1, 12 ** .5), every=1),
            dict(n=25, w=sym(1, 1, 3), every=1),
            dict(n=20, w=sym(1, .8, 1.2), every=1),
            dict(n=33, w=sym(1.2, 1, 2.6), every=2),
            dict(n=30, w=sym(1, 1, 2.5), every=1,
                 sides=dict(zip(("top", "right", "bottom", "left"), SIDES))),
            dict(n=24, w=sym(1, 1, 2.5), every=1, cut=CUT)]
        for j in jobs[-6:]:
            j["seed"] = seed
    r = subprocess.run(["node", "-e", JS, str(ROOT)], input=json.dumps(jobs),
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    for job, (H, _, paths, _) in zip(jobs, got):
        n, more = job["n"], {}
        if "sides" in job:
            more["boundary"] = piecewise_boundary(n, *SIDES)
        if "cut" in job:
            X, Y, I = CUT
            more["mask"] = domain_mask([0, *X, n], [0, *Y, n], I)
        want = bits_sample(n, job["w"], master_seed=job["seed"], **more)[0]
        assert (np.reshape(H, (n + 1, n + 1)) == want).all(), job
        assert paths == (6 if n % 2 == 0 else 5) or more
    assert sum(k > 1 for _, k, *_ in got) > len(got) / 3   # several segments
