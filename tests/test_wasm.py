"""The browser's exact sampler against the package, bit for bit.

static/exact.wasm and static/exact-worker.js are run in node, so this needs no
browser. A seed must name the same sample wherever it is drawn: that is what
lets a figure made on the page be checked with the Python code.
"""
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node not available")

DRIVER = r"""
const fs = require("fs"), vm = require("vm");
const [root, jobs] = [process.argv[1], JSON.parse(fs.readFileSync(0, "utf8"))];
vm.runInThisContext(fs.readFileSync(root + "/static/exact-worker.js", "utf8"));
WebAssembly.instantiate(fs.readFileSync(root + "/static/exact.wasm"), {})
  .then(({instance}) => {
    const out = jobs.map(j => {
      const seen = [];
      const {H, info} = draw(instance.exports, {...j, seed: BigInt(j.seed)},
                             p => seen.push([p.T, p.attempts, p.done]));
      return {H: Array.from(H), info, seen};
    });
    console.log(JSON.stringify({out, faces: FACE_ORDER}));
  }).catch(e => { console.error(e); process.exit(1); });
"""


def weights(a1, a2, b1, b2, c1, c2):
    return dict(a1=a1, a2=a2, b1=b1, b2=b2, c1=c1, c2=c2)


def in_browser_code(jobs):
    jobs = [{**j, "seed": str(j["seed"])} for j in jobs]
    r = subprocess.run([NODE, "-e", DRIVER, str(ROOT)], input=json.dumps(jobs),
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


CFTP_WEIGHTS = [weights(1, 1, 1, 1, 1, 1), weights(1, 1, 1, 1, 2, 2),
                weights(.7, 1.3, .5, 1.6, 1.1, 2.3),   # all six different
                weights(1, 1, .5, .5, 1.2, 1.2),
                weights(1, 1, 1, 1, 3, 3)]             # Delta < -2


@needs_node
def test_cftp_is_the_same_sample():
    from sixvertex.cftp_exact import cftp_sample
    jobs = [dict(n=n, w=w, seed=s, method="cftp")
            for w in CFTP_WEIGHTS for n in (15, 16, 17, 18, 33, 40)
            for s in (0, 7, 2 ** 31 - 1)]
    # the tuned window starts at n = 64; numpy splits these seeds into 1, 2
    # and 3 words
    jobs += [dict(n=64, w=CFTP_WEIGHTS[0], seed=s, method="cftp")
             for s in (3, 2 ** 40 + 5, 2 ** 70 + 11)]
    jobs += [dict(n=65, w=CFTP_WEIGHTS[4], seed=1, method="cftp")]
    retried = 0
    for job, got in zip(jobs, in_browser_code(jobs)["out"]):
        H, info = cftp_sample(job["n"], job["w"], master_seed=job["seed"])
        assert got["H"] == np.asarray(H).astype(int).ravel().tolist(), job
        assert got["info"]["sweeps"] == info["sweeps"], job
        assert got["info"]["attempts"] == info["attempts"], job
        # progress ends exactly at the end of the last window
        assert got["seen"][-1] == [info["sweeps"], info["attempts"],
                                   info["sweeps"]]
        retried += info["attempts"] > 1
    assert retried > 10


@needs_node
def test_shuffling_is_the_same_sample():
    from sixvertex import _aztec, free_fermion_sample
    if not _aztec.available():
        pytest.skip("no C compiler")
    root2 = 2 ** 0.5
    ws = [weights(1, 1, 1, 1, root2, root2), weights(.6, .6, .8, .8, 1, 1),
          weights(.5, 1.5, .4, 2, 1, .5 * 1.5 + .4 * 2)]
    jobs = [dict(n=n, w=w, seed=s, method="aztec") for w in ws
            for n in (15, 16, 41, 100) for s in (0, 7, 2 ** 63 + 9, 2 ** 70 + 3)]
    for job, got in zip(jobs, in_browser_code(jobs)["out"]):
        H = free_fermion_sample(job["n"], job["w"], 1,
                                master_seed=job["seed"])[0]
        assert got["H"] == np.asarray(H).astype(int).ravel().tolist(), job


@needs_node
def test_a_negative_seed_means_what_it_means_on_the_server():
    import server
    w = CFTP_WEIGHTS[1]
    for s in (-1, -5, -(2 ** 32), -(2 ** 33) - 1):
        a, b = in_browser_code([dict(n=20, w=w, seed=t, method="cftp")
                                for t in (s, server._normalise_seed(s))])["out"]
        assert a["H"] == b["H"] and a["info"] == b["info"], s


@needs_node
def test_the_face_order_is_the_package_s():
    from sixvertex import faces
    expected = [None] * 16
    for bits, name in faces.FACE.items():
        expected[faces.pack(*bits)] = name
    assert in_browser_code([])["faces"] == expected


def test_the_committed_build_is_current():
    """Editing the C without running wasm/build.sh would leave the browser on
    the old code while every other test passed."""
    h = hashlib.sha256()
    for f in ("wasm/kernel.c", "wasm/lazy.c", "sixvertex/_sweep2.c",
              "sixvertex/_aztec.c"):
        h.update((ROOT / f).read_bytes())
    assert (ROOT / "wasm/sources.sha256").read_text().strip() == h.hexdigest(), (
        "run wasm/build.sh, then raise LOCAL_VERSION in static/draw.js")
