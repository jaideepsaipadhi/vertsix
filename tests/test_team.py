"""One sample shared between threads (wasm/team.c) is the sample one thread
draws, whatever the number of threads and of cores."""
import json
import pathlib
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).parent.parent
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")

JS = r"""
const { Worker, isMainThread, workerData, parentPort } = require("worker_threads");
const fs = require("fs"), vm = require("vm");
const start = (module, memory) =>
  new WebAssembly.Instance(module, { env: { memory } }).exports;
if (!isMainThread) {
  const x = start(workerData.module, workerData.memory);
  parentPort.postMessage("here");
  x.__stack_pointer.value = x.vt_help_stack(workerData.me);
  x.vt_help(workerData.me);
}
(async () => {
  const [root, helpers, bands, jobs, grow] = JSON.parse(process.argv[2]);
  vm.runInThisContext(fs.readFileSync(root + "/static/exact-worker.js", "utf8")
                      + ";globalThis.Bands = Bands;globalThis.Crew = Crew");
  const load = f => new WebAssembly.Module(fs.readFileSync(root + "/static/" + f));
  const alone = new WebAssembly.Instance(load("exact.wasm"), {}).exports;
  const module = load("exact-mt.wasm");
  const memory = new WebAssembly.Memory({ initial: 64, maximum: 4096, shared: true });
  const team = { ...start(module, memory), memory, threads: bands,
                 halt: new Int32Array(1) };
  const workers = [];
  for (let me = 1; me <= helpers; me++) {
    const w = new Worker(__filename, { workerData: { module, memory, me },
                                       argv: process.argv.slice(2) });
    await new Promise(r => w.once("message", r));
    workers.push(w);
  }
  // Always the largest number, and never the timed choice, so that it is bands
  // and not one thread that is tested.
  const used = new Set();
  Bands.prototype.run = function (sd, length, from) {
    const k = this.sizes[this.sizes.length - 1];
    used.add(this.x.vt_team_bands(this.z, k));
    const blocks = Math.min(from, 7);
    return { blocks, met: this.x.vt_bits_run(this.z, sd, length, from, blocks) };
  };
  let same = 0;
  for (const job of jobs) {
    const go = x => draw(x, { ...job, method: "cftp-bits" });
    const a = go(alone), b = go(team);
    same += a.info.sweeps === b.info.sweeps && a.H.every((h, i) => h === b.H[i]);
  }
  // approximate samples as well: the same way, by bands and never by the clock
  let grown = 0, sizes = 0;
  Crew.prototype.go = function () {
    const { x, s } = this, size = x.vt_crew_size(s);
    sizes += size > 0;
    return x.vt_crew_go(s, bands);
  };
  for (const job of grow) {
    let good = true;
    for (const program of [2, 3, 4, 5, 6]) {
      const go = x => draw(x, { ...job, method: "grown", program });
      const a = go(alone), b = go(team);
      good = good && a.H.every((h, i) => h === b.H[i]);
    }
    grown += good;
  }
  console.log(JSON.stringify([same, [...used], grown, sizes]));
  process.exit();
})();
"""


def weights(a, b, c):
    return {"a1": a, "a2": a, "b1": b, "b2": b, "c1": c, "c2": c}


JOBS = [dict(n=n, w=weights(*w), seed=s) for n, w, s in (
    (37, (1, 1, 1), 1), (73, (1, 1, 1), 2), (74, (1, 1, 1), 3),
    (75, (1, 1, 1.3), 4), (110, (1, .8, 1.3), 5), (111, (1, 1.2, 1.2), 6),
    (128, (1, 1, 1.5), 7), (147, (1, 1, 1), 8), (180, (1, 1, 1), 9))]


GROW = [dict(n=n, w=weights(*w), seed=s) for n, w, s in (
    (199, (1, 1, 1), 1), (200, (1, 1, 1), 2), (201, (1, 1, 2), 3),
    (255, (1, 1.4, 1.5), 4), (256, (1, 1, 3), 5), (333, (1, 1, 2 ** .5), 6),
    (420, (1, .7, .6), 7), (513, (1, 1, 1), 8), (640, (1, 1, 2), 9))]


@pytest.mark.parametrize("helpers, bands", [(1, 2), (0, 4), (3, 4), (7, 8)])
def test_a_shared_sample_is_the_same(tmp_path, helpers, bands):
    script = tmp_path / "team.js"
    script.write_text(JS)
    out = subprocess.run(
        ["node", str(script), json.dumps([str(ROOT), helpers, bands, JOBS,
                                             GROW])],
        capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    same, used, grown, sizes = json.loads(out.stdout)
    assert grown == len(GROW) and sizes > 100
    assert same == len(JOBS)
    assert max(used) >= min(bands, 4) and 1 in used       # n = 37 is too small
