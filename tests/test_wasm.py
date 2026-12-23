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
    for f in ("wasm/kernel.c", "wasm/lazy.c", "wasm/threads.c",
              "sixvertex/_sweep2.c",
              "sixvertex/_aztec.c"):
        h.update((ROOT / f).read_bytes())
    assert (ROOT / "wasm/sources.sha256").read_text().strip() == h.hexdigest(), (
        "run wasm/build.sh, then raise LOCAL_VERSION in static/draw.js")


RUN_DRIVER = r"""
const fs = require("fs"), vm = require("vm");
const [root, job] = [process.argv[1], JSON.parse(fs.readFileSync(0, "utf8"))];
vm.runInThisContext(fs.readFileSync(root + "/static/exact-worker.js", "utf8"));
WebAssembly.instantiate(fs.readFileSync(root + "/static/exact.wasm"), {})
  .then(({instance}) => {
    const {n, w, method, count} = job, tally = {};
    const seeds = runSeeds(BigInt(job.seed), count);
    const types = [];
    for (const seed of seeds) {
      const {H} = draw(instance.exports, {n, w, seed, method});
      const key = Array.from(H).join(" ");
      tally[key] = (tally[key] || 0) + 1;
      if (types.length < 20) types.push([H.join(" "), countTypes(H, n)]);
    }
    console.log(JSON.stringify({tally, types,
                                seeds: seeds.slice(0, 20).map(String)}));
  }).catch(e => { console.error(e); process.exit(1); });
"""


def run_of(**job):
    r = subprocess.run([NODE, "-e", RUN_DRIVER, str(ROOT)],
                       input=json.dumps({**job, "seed": str(job["seed"])}),
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def exact_law(n, w):
    """Every configuration of the n x n model, by filling the grid corner by
    corner, with its probability. Independent of all the samplers."""
    from sixvertex import faces
    H = {}
    for k in range(n + 1):
        H[0, k] = H[k, 0] = k
        H[n, k] = H[k, n] = n - k
    free = [(i, j) for i in range(1, n) for j in range(1, n)]
    law = {}

    def fill(at):
        if at == len(free):
            p = 1.0
            for i in range(n):
                for j in range(n):
                    c = [H[i, j], H[i, j + 1], H[i + 1, j], H[i + 1, j + 1]]
                    p *= w[faces.FACE[(int(c[2] > c[0]), int(c[1] > c[0]),
                                       int(c[3] > c[2]), int(c[3] > c[1]))]]
            law[" ".join(str(H[i, j]) for i in range(n + 1)
                         for j in range(n + 1))] = p
            return
        i, j = free[at]
        for v in (H[i - 1, j] - 1, H[i - 1, j] + 1):
            if abs(v - H[i, j - 1]) != 1:
                continue
            if i == n - 1 and abs(v - H[n, j]) != 1:
                continue
            if j == n - 1 and abs(v - H[i, n]) != 1:
                continue
            H[i, j] = v
            fill(at + 1)
            del H[i, j]

    fill(0)
    total = sum(law.values())
    return {k: p / total for k, p in law.items()}


@needs_node
@pytest.mark.parametrize("method,w", [
    ("aztec", weights(1, 1, 1, 1, 2 ** .5, 2 ** .5)),
    ("aztec", weights(.6, .6, .8, .8, 1, 1)),
    ("cftp", weights(1, 1, 1, 1, 2, 2)),
    ("cftp", weights(.7, 1.3, .5, 1.6, 1.1, 2.3))])
@pytest.mark.parametrize("seed", [1, 2, 12345])
def test_a_run_of_samples_follows_the_exact_law(method, w, seed):
    """The samples of one averaging run, together. Each being a valid draw is
    not enough: consecutive seeds give the shuffling sampler related streams
    and a grossly wrong tally, which is why runSeeds exists."""
    count = 20000
    law = exact_law(4, w)
    assert len(law) == 42
    got = run_of(n=4, w=w, method=method, seed=seed, count=count)
    assert set(got["tally"]) <= set(law)
    chi2 = sum((got["tally"].get(k, 0) - count * p) ** 2 / (count * p)
               for k, p in law.items())
    assert chi2 < 85, chi2            # 41 degrees of freedom: p = 7e-5


@needs_node
def test_run_seeds_and_vertex_counts():
    from sixvertex import faces, free_fermion_sample
    w = weights(1, 1, 1, 1, 2 ** .5, 2 ** .5)
    a = run_of(n=20, w=w, method="aztec", seed=7, count=20)
    b = run_of(n=20, w=w, method="aztec", seed=8, count=20)
    assert a["seeds"][0] == "7" and b["seeds"][0] == "8"
    assert len(set(a["seeds"] + b["seeds"])) == 40, "two runs share samples"
    order = ["a1", "a2", "b1", "b2", "c1", "c2"]
    for seed, (H, counts) in zip(a["seeds"], a["types"]):
        # what the export promises: Python draws the same sample
        mine = free_fermion_sample(20, w, 1, master_seed=int(seed))[0]
        assert H == " ".join(map(str, mine.ravel()))
        mine = mine.astype(int)
        expected = dict.fromkeys(order, 0)
        for i in range(20):
            for j in range(20):
                tl, tr, bl, br = (mine[i, j], mine[i, j + 1], mine[i + 1, j],
                                  mine[i + 1, j + 1])
                expected[faces.FACE[(int(bl > tl), int(tr > tl), int(br > bl),
                                     int(br > tr))]] += 1
        assert counts == [expected[t] for t in order]
        assert counts[4] - counts[5] in (20, -20)      # one more per row


THREADS_DRIVER = r"""
const fs = require("fs"), vm = require("vm");
const {Worker, isMainThread, workerData, parentPort} = require("worker_threads");
const root = isMainThread ? process.argv[2] : workerData.root;
vm.runInThisContext(fs.readFileSync(root + "/static/exact-worker.js", "utf8"));
if (!isMainThread) {
  joinTeam(workerData.message, () => parentPort.postMessage("ready"));
} else (async () => {
  const jobs = JSON.parse(fs.readFileSync(0, "utf8"));
  const module = await WebAssembly.compile(
    fs.readFileSync(root + "/static/exact-threads.wasm"));
  const {instance} = await WebAssembly.instantiate(
    fs.readFileSync(root + "/static/exact.wasm"), {});
  const out = [];
  for (const j of jobs) {
    const job = {...j, seed: BigInt(j.seed), method: "cftp"};
    if (j.domain) job.region = domainRegion(j.n, ...j.domain);
    if (j.sides) job.edge = boundaryFromSides(j.n, j.sides);
    const left = [];
    const many = await drawWithThreads(module, j.threads, job, null, m =>
      new Promise(r => {
        const h = new Worker(__filename, {workerData: {message: m, root}});
        left.push(new Promise(q => h.once("exit", q)));
        h.once("message", r); }));
    await Promise.all(left);               // every helper is let go
    const one = draw(instance.exports, job);
    out.push([many, one].map(g => ({H: Array.from(g.H), info: g.info})));
  }
  console.log(JSON.stringify(out));
})().catch(e => { console.error(e); process.exit(1); });
"""


@needs_node
def test_threads_do_not_change_the_sample(tmp_path):
    script = tmp_path / "threads.js"
    script.write_text(THREADS_DRIVER)
    a, b = CFTP_WEIGHTS[0], CFTP_WEIGHTS[2]
    jobs = [dict(n=n, w=w, seed=s, threads=t)
            for n, t in ((20, 1), (20, 2), (21, 3), (40, 4), (64, 2))
            for w, s in ((a, 3), (b, 2 ** 40 + 1))]
    jobs += [dict(n=48, w=a, seed=5, threads=3,
                  domain=[[24, 36], [12, 24],
                          [[1, 1, 1], [0, 1, 1], [0, 0, 1]]]),
             dict(n=41, w=b, seed=5, threads=2,
                  sides=dict(top=[0, .5], right=[.5, 0], bottom=[.5, 0],
                             left=[0, .5])),
             # more threads than rows: some have nothing to do
             dict(n=8, w=a, seed=1, threads=8)]
    r = subprocess.run([NODE, str(script), str(ROOT)], input=json.dumps(jobs),
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert len(got) == len(jobs)
    for job, (many, one) in zip(jobs, got):
        assert many == one, job
    assert any(one["info"]["attempts"] > 1 for _, one in got)
