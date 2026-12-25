(() => {
  // Tells the inline watchdog in index.html that the app scripts arrived.
  // Set first thing, before anything that could throw.
  window.__vertsixLoaded = true;

  const canvas = document.getElementById("canvas");
  const ctx = canvas.getContext("2d");
  const off = document.createElement("canvas");
  const offCtx = off.getContext("2d");
  const stage = document.getElementById("stage");

  const nSlider = document.getElementById("n");
  const nOut = document.getElementById("n-out");
  const symmetricCheck = document.getElementById("symmetric-check");
  const a1Slider = document.getElementById("a1-weight");
  const a1Out = document.getElementById("a1-weight-out");
  const a2Slider = document.getElementById("a2-weight");
  const a2Out = document.getElementById("a2-weight-out");
  const b1Slider = document.getElementById("b1-weight");
  const b1Out = document.getElementById("b1-weight-out");
  const b2Slider = document.getElementById("b2-weight");
  const b2Out = document.getElementById("b2-weight-out");
  const c1Slider = document.getElementById("c1-weight");
  const c1Out = document.getElementById("c1-weight-out");
  const c2Slider = document.getElementById("c2-weight");
  const c2Out = document.getElementById("c2-weight-out");
  const deltaDisplay = document.getElementById("delta-display");
  const exactGateNote = document.getElementById("exact-gate-note");
  const orderedRegimeNote = document.getElementById("ordered-regime-note");
  const speedSlider = document.getElementById("speed");
  const speedOut = document.getElementById("speed-out");
  const btnInit = document.getElementById("btn-init");
  const btnPlay = document.getElementById("btn-play");
  const btnStep = document.getElementById("btn-step");
  const btnSave = document.getElementById("btn-save");
  const btnSaveSvg = document.getElementById("btn-save-svg");
  const btnExact = document.getElementById("btn-exact");
  const btnAverage = document.getElementById("btn-average");
  const btnGrow = document.getElementById("btn-grow");
  const averageCount = document.getElementById("average-count");
  const averageKind = document.getElementById("average-kind");
  const btnStop = document.getElementById("btn-stop");
  const viewMode = document.getElementById("viewmode");
  const sweepCount = document.getElementById("sweep-count");
  const exactInfo = document.getElementById("exact-info");
  const hudStatus = document.getElementById("hud-status");
  const hudDevice = document.getElementById("hud-device");
  const hudZoom = document.getElementById("hud-zoom");

  let errorBanner = null;
  function dlog(msg) {
    console.error(msg);
    if (!errorBanner) {
      errorBanner = document.createElement("div");
      errorBanner.style.cssText = "position:fixed;bottom:0;left:0;right:0;background:#3a1010;color:#ffb3b3;font-family:monospace;font-size:0.75rem;padding:0.6em 1em;z-index:2000;max-height:30vh;overflow-y:auto;border-top:2px solid #ff5555;";
      document.body.appendChild(errorBanner);
    }
    const line = document.createElement("div");
    line.textContent = msg;
    errorBanner.appendChild(line);
  }
  function dinfo(msg) {
    console.log(msg);
  }
  window.addEventListener("error", (e) => {
    dlog(`UNCAUGHT ERROR: ${e.message} (${e.filename}:${e.lineno})`);
  });

  // Bumped whenever n or the weights change. An exact-sampling request
  // captures the current value and its result is discarded if the value has
  // moved on -- otherwise a job started at one n lands after the user has
  // already changed n, silently overwriting the current chain. Observed:
  // start exact at n=13, drag to n=60, and the finished job reinstated a
  // 13x13 chain while the panel read 60 and the exported SVG came out 13x13.
  let paramGen = 0;
  function bumpParams() {
    paramGen++;
    // Work in this browser on a superseded question is wasted; end it now.
    stopLocal("discarded: the chain was reset or its parameters changed " +
              "while it was running");
  }

  // Exact samples drawn here rather than on the server.
  //
  // The server runs on a tenth of a CPU, so n = 128 took it about 25 seconds
  // while the visitor's own machine sat idle. exact.wasm is the same C, and a
  // seed gives the same sample in either place. The server remains for
  // browsers that cannot run this; with one that can, the page needs no server
  // at all, only its files.
  // The server gives every file an address that changes with its contents, so
  // that a browser can keep it. The number is for a server that does not; bump
  // it with exact.wasm or the worker.
  const LOCAL_VERSION = "31";
  const addressOf = (file) =>
    `${file}?v=${(window.FILE_VERSIONS || {})[file] || LOCAL_VERSION}`;
  // The app has a faster program for these workers to ask ("the engine of the
  // app" in exact-worker.js).
  let engine = !!window.VERTSIX_ENGINE;
  const samplerWorker = () =>
    new Worker(addressOf("exact-worker.js") + (engine ? "&engine=1" : ""));
  const CREW_N = 300;                    // the same for an approximate one
  const LOCAL_MAX_CFTP_N = 1024, LOCAL_MAX_AZTEC_N = 4096;
  let localModule = null;
  const localJobs = new Set();

  // Workers that have finished, for the next sample: starting one costs more
  // than most samples do, and one keeps the tables of the sequential method.
  const idleWorkers = [];
  function takeWorker() {
    return idleWorkers.pop() || samplerWorker();
  }
  // done: whether it is at rest, or in the middle of work nobody wants
  function returnWorker(worker, done) {
    worker.onmessage = worker.onerror = null;
    if (done && idleWorkers.length < 8) idleWorkers.push(worker);
    else worker.terminate();
  }

  // For one large sample at a time: a worker that leads, and others that share
  // the sample with it. Needs memory they all see, which a browser allows only
  // to a page served with the two headers server.py sets; elsewhere, and until
  // the module is here, one worker does it. The sample is the same.
  const TEAM_N = 160;                    // below this one thread is as fast
  let teamModule = null, team = null;    // { leader, helpers, busy }
  function takeTeam() {
    if (!teamModule || (team && team.busy)) return null;
    if (!team) {
      const threads = Math.min(16, navigator.hardwareConcurrency);
      const open = () => new Worker(addressOf("exact-worker.js"));
      const memory = new WebAssembly.Memory({ initial: 64, maximum: 4096,
                                              shared: true });
      const halt = new Int32Array(new SharedArrayBuffer(4));
      const shared = { module: teamModule, memory, threads, halt };
      team = { leader: open(), helpers: [], shared };
      for (let k = 1; k < threads; k++) {
        const helper = open();
        // without it the others do its share
        helper.onerror = (e) => e.preventDefault();
        helper.postMessage({ ...shared, help: k });
        team.helpers.push(helper);
      }
    }
    team.busy = true;
    return team;
  }
  function returnTeam(done) {
    team.leader.onmessage = team.leader.onerror = null;
    team.busy = false;
    if (done) return;
    [team.leader, ...team.helpers].forEach(x => x.terminate());
    team = null;
  }
  // The team at work on something nobody waits for any more: it notices within
  // a twentieth of a second, and is then free for the next sample.
  function haltTeam() {
    const { leader, shared } = team;
    Atomics.store(shared.halt, 0, 1);
    leader.onmessage = ({ data }) => {
      if (data.progress) return;
      Atomics.store(shared.halt, 0, 0);
      returnTeam(true);
    };
  }

  // The graphics card draws the same samples too (gpu-worker.js), large ones
  // much faster if it is a good one. That is not known beforehand, so it is
  // started along with the cores, and whichever is done first is taken.
  const CARD_N = 256;
  let card = null, cardFails = !navigator.gpu;
  function askCard(job, onDone, onProgress) {
    if (cardFails) return null;
    if (!card) card = new Worker(addressOf("gpu-worker.js"));
    const mine = card, fail = () => {
      cardFails = true;                       // and the cores do it
      mine.terminate();
      if (card === mine) card = null;
    };
    mine.onmessage = ({ data }) => {
      if (data.progress) onProgress(data.progress);
      else if (data.done) onDone(data.done);
      else fail();
    };
    mine.onerror = (e) => { e.preventDefault(); fail(); };
    mine.postMessage({ module: localModule, ...job });
    return () => {
      if (cardFails) return;
      mine.onmessage = null;
      mine.postMessage({ stop: true });
    };
  }

  async function loadTeam() {
    if (!self.crossOriginIsolated || !(navigator.hardwareConcurrency > 1)) return;
    try {
      const res = await fetch(addressOf("exact-mt.wasm"));
      if (res.ok) teamModule = await WebAssembly.compile(await res.arrayBuffer());
    } catch (e) { /* one worker, then */ }
  }

  const localReady = (async () => {
    try {
      const res = await fetch(addressOf("exact.wasm"));
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      localModule = await WebAssembly.compile(await res.arrayBuffer());
      loadTeam();
    } catch (e) {
      dinfo(`exact samples will come from the server (${e.message})`);
    }
  })();

  // Coupling from the past and shuffling each come in two programs: the bit
  // sampler, which is a hundred times faster, and the one before it. A seed names a different
  // sample in each, so a link from before (v=1) is drawn by the older one.
  let olderProgram = false;
  // The approximate sampler has its own: 6, and 2 to 5 for links from before.
  const GROWN = 6;
  let grownProgram = GROWN;
  function program(method) {
    return olderProgram ? method
      : { cftp: "cftp-bits", aztec: "shuffle-bits" }[method] || method;
  }

  function runsHere(w, n) {
    const m = methodFor(w, n);
    return localModule !== null && m !== null;
  }

  // region: a general domain from domainRegion, or nothing for the square.
  // how: a method to use whatever the weights are.
  function drawHere(n, w, seed, onProgress, region, how) {
    if (seed === null)
      seed = crypto.getRandomValues(new Uint32Array(1))[0] >>> 1;
    const method = how || program(region ? "cftp"
      : isStochastic() ? "stochastic" : methodFor(w, n));
    const task = { n, w, seed, method, edge: region ? null : boundary.edge,
                   region, ...(method === "grown" && { program: grownProgram }) };
    const need = method === "cftp-bits" ? sweepsToMeet(n, w, task.edge ? 0.6 : 1) : 0;
    if (need > LONG * (n < TEAM_N ? 1 : 2) * n * n && manyCores() > 1)
      return inSegments(task, need, onProgress).then((done) => {
        const frame = frameFromHeights(n, w, done.H, region);
        frame.info = done.info;
        frame.arrows = done;
        return frame;
      });
    return new Promise((resolve, reject) => {
      const large = method === "cftp-bits" && n >= TEAM_N ||
                    method === "grown" && n >= CREW_N;
      const shared = large && !engine && takeTeam();
      if (large && engine)
        task.threads = Math.min(16, navigator.hardwareConcurrency || 1);
      const worker = shared ? shared.leader : takeWorker();
      let stopCard = null, byCard = false;
      const job = { end(settle, value) {
        if (byCard && shared) haltTeam();
        else if (shared) returnTeam(settle === resolve);
        else returnWorker(worker, settle === resolve && !byCard);
        if (stopCard && !byCard) stopCard();
        localJobs.delete(job);
        settle(value);
      }, reject };
      localJobs.add(job);
      const finish = (done) => {
        const frame = frameFromHeights(n, w, done.H, region);
        frame.info = done.info;
        frame.arrows = done;              // h and v, for the stochastic model
        job.end(resolve, frame);
      };
      // of the two, whichever is further
      let far = 0;
      const advance = (p) => {
        const share = p.attempts + p.done / p.T;
        if (share < far || !onProgress) return;
        far = share;
        onProgress(p);
      };
      worker.onmessage = ({ data }) => {
        if (data.progress) advance(data.progress);
        else if (data.error) job.end(reject, new Error(data.error));
        else {
          // it did without: then the threads of the page are the faster ones
          if (large && !shared && !data.done.info.engine) engine = false;
          finish(data.done);
        }
      };
      worker.onerror = (e) => {
        e.preventDefault();
        job.end(reject, new Error(e.message || "the sampler did not start"));
      };
      worker.postMessage({ module: localModule, ...(shared && shared.shared),
                           ...task });
      if (method === "cftp-bits" && n >= CARD_N)
        stopCard = askCard(task, (done) => {
          if (!localJobs.has(job)) return;
          byCard = true;
          finish(done);
        }, advance);
    });
  }

  // One sample by segments of time (Segment in exact-worker.js has the method),
  // for Delta well below -2, where the chains wait long for a chance to meet.
  const LONG = 4;                        // times n^2 sweeps, or twice that
                                         // for a team, which does well too
  const WAY_OUT = 16 * MOST_SWEEPS;      // several cores go further back
  const manyCores = () => Math.min(16, (navigator.hardwareConcurrency || 2) - 1);
  function inSegments(task, need, onProgress) {
    const pool = manyCores(), n2 = task.n * task.n, BLOCK = 64;
    // Long enough for the paths to settle, and for all the workers together to
    // do most samples with a segment each, which is looked at 24 times.
    const marks = 24, every = Math.max(1, Math.round(
      Math.max(3 * n2, 1.5 * n2 + 0.8 * need / pool) / (marks * BLOCK)));
    const length = every * marks;
    const most = Math.max(1, Math.floor(WAY_OUT / (length * BLOCK)));
    return new Promise((resolve, reject) => {
      // ran[j]: { paths, count, ends } for the segments finished, the ends of
      // the two extremes being first and last. An end, or whatever else is come
      // upon at the end of a segment, is { j, state, next }: next is what it
      // becomes in segment j - 1.
      const workers = [], ran = [], ends = [];
      let next = 0, over = false;
      const job = { end(settle, value) {
        over = true;
        workers.forEach(w => returnWorker(w, settle === resolve && !w.task));
        localJobs.delete(job);
        settle(value);
      }, reject };
      localJobs.add(job);
      const known = (j, state) => {
        ends[j] = ends[j] || [];
        let e = ends[j].find(e => same(e.state, state));
        if (!e) ends[j].push(e = { j, state, next: null, asked: false });
        return e;
      };
      // Follow both extremes of segment j, for each j in turn. Gives the
      // sample's state if they come together.
      let found = Infinity;
      const follow = () => {
        for (let j = 0; ran[j] && j <= found; j++) {
          let a = ran[j].ends[0], b = ran[j].ends[ran[j].count - 1];
          while (a !== b && a.next && b.next) { a = a.next; b = b.next; }
          if (a !== b) continue;
          found = j;
          while (a.next) a = a.next;
          return a.j === 0 ? a.state : null;
        }
        return null;
      };
      // All that is known at the end of a segment and has not been taken
      // through the next, nearest to 0 first.
      const toMend = () => {
        for (let j = 1; j < ends.length && j <= found; j++) {
          const all = ran[j - 1] && ends[j] && ends[j].filter(e => !e.asked);
          if (all && all.length) return all.slice(0, 6);
        }
        return null;
      };
      const place = j => ({ from: (j + 1) * length, marks, every });
      const work = () => {
        if (over) return;
        const sample = follow();
        if (sample) {
          // whoever is free, or the first, once it is
          const w = workers.find(x => !x.task) || workers[0];
          over = true;
          w.task = { last: true };
          return w.postMessage({ module: localModule, segment: { heights: sample } });
        }
        for (const w of workers) {
          if (w.task) continue;
          const some = toMend();
          if (some) {
            const j = some[0].j - 1, { paths, count } = ran[j];
            some.forEach(e => { e.asked = true; });
            w.task = { mend: some };
            w.postMessage({ module: localModule, segment: { mend: {
              ...place(j), paths, count, states: some.map(e => e.state) } } });
          } else if (found === Infinity && next < most) {
            w.task = { run: next };
            w.postMessage({ module: localModule, segment: { run: place(next++) } });
          }
        }
        if (workers.every(w => !w.task))
          job.end(reject, new Error(`did not coalesce within ${WAY_OUT} sweeps`));
      };
      for (const w of Array.from({ length: pool }, takeWorker)) {
        workers.push(w);
        w.task = null;
        w.onmessage = ({ data }) => {
          if (data.error) return job.end(reject, new Error(data.error));
          if (data.heights) {
            w.task = null;
            return job.end(resolve, { H: data.heights, info: {
              sweeps: (found + 1) * length * BLOCK, attempts: 1,
              method: "cftp-bits", seed: Number(normaliseSeed(task.seed)) } });
          }
          if (over) { if (!w.task.last) w.task = null; return; }
          if (data.ran) {
            const { paths, count } = data.ran, j = w.task.run;
            const size = paths.length / (marks * count);
            const last = paths.length - count * size;
            ran[j] = { paths, count, ends: Array.from({ length: count }, (_, c) =>
              known(j, paths.slice(last + c * size, last + (c + 1) * size))) };
            const did = ran.filter(Boolean).length * length * BLOCK;
            if (onProgress) onProgress({ attempts: 1, done: did,
              T: Math.round(Math.max(1.05 * did, 0.7 * need)) });
          } else {
            w.task.mend.forEach((e, k) => {
              const { path, state } = data.mended[k];
              e.next = state ? known(e.j - 1, state) : ran[e.j - 1].ends[path];
            });
          }
          w.task = null;
          work();
        };
        w.onerror = (e) => {
          e.preventDefault();
          job.end(reject, new Error(e.message || "the sampler did not start"));
        };
        w.postMessage({ module: localModule, segment: { open: task } });
      }
      work();
    });
  }

  // Many samples at once, one worker per spare core. onSample(k, H, info) is
  // called for each, in whatever order they finish.
  // method is the program itself, as program() gives it.
  function drawMany({ n, w, method, edge, region }, seeds, onSample, plan) {
    const cores = navigator.hardwareConcurrency || 2;
    const pool = Math.max(1, Math.min(16, cores - 1, seeds.length));
    return new Promise((resolve, reject) => {
      const workers = [];
      const job = { end(settle, value) {
        workers.forEach(x => returnWorker(x, settle === resolve));
        localJobs.delete(job);
        settle(value);
      }, reject };
      localJobs.add(job);
      let next = 0, finished = 0;
      for (let p = 0; p < pool; p++) {
        const worker = takeWorker();
        workers.push(worker);
        let k = -1;
        const give = () => {
          if (next >= seeds.length) return;
          k = next++;
          worker.postMessage(plan
            ? { module: localModule, n, w, method, edge, run: { seed: seeds[k],
                count: Math.min(plan.size, plan.count - k * plan.size) } }
            : { module: localModule, n, w, method, seed: seeds[k], edge, region });
        };
        worker.onmessage = ({ data }) => {
          if (data.error) return job.end(reject, new Error(data.error));
          if (!data.done) return;
          onSample(plan ? k * plan.size + data.at : k, data.done.H);
          if (data.more) return;
          if (++finished === seeds.length) return job.end(resolve);
          give();
        };
        worker.onerror = (e) => {
          e.preventDefault();
          job.end(reject, new Error(e.message || "the sampler did not start"));
        };
        give();
      }
    });
  }

  // The same samples, but only what an average needs of them: every worker
  // adds up its own share (Tally in exact-worker.js) and the shares are added
  // here. The sums are of integers and exact, so how the seeds were shared
  // out does not show.
  // With a plan (planRuns, and the count), the seeds are those of runs.
  function tallyMany(job, seeds, onSome, plan) {
    const { n, region } = job, N = (n + 1) * (n + 1);
    const cores = navigator.hardwareConcurrency || 2;
    // each worker holds sums of its own: at n = 2048, some 100 MB
    const pool = Math.max(1, Math.min(16, cores - 1, seeds.length,
                                      Math.floor(6e8 / (24 * N))));
    return new Promise((resolve, reject) => {
      const workers = [], samples = new Array(plan ? plan.count : seeds.length);
      const runLines = plan ? new Array(seeds.length) : null;
      let first = null, total = null, next = 0, closed = 0;
      const local = { end(settle, value) {
        workers.forEach(x => returnWorker(x, settle === resolve));
        localJobs.delete(local);
        settle(value);
      }, reject };
      localJobs.add(local);
      for (let p = 0; p < pool; p++) {
        const worker = takeWorker();
        workers.push(worker);
        let size = 1, from = 0, began = 0;
        const give = () => {
          if (next >= seeds.length)
            return worker.postMessage({ module: localModule, tally: "close" });
          if (plan) {
            from = next++;
            return worker.postMessage({ module: localModule, tally: "run", from,
              seed: seeds[from],
              count: Math.min(plan.size, plan.count - from * plan.size) });
          }
          // About a tenth of a second at a time, and small shares at the end,
          // so that all finish together.
          from = next;
          const take = Math.min(size, Math.ceil((seeds.length - next) / (2 * pool)));
          next += take;
          began = performance.now();
          worker.postMessage({ module: localModule, tally: "add", from,
                               seeds: seeds.slice(from, next) });
        };
        worker.onmessage = ({ data }) => {
          if (data.error) return local.end(reject, new Error(data.error));
          if (data.some) return onSome(data.some);
          if (data.added && plan) {
            data.added.forEach((r, k) => { samples[from * plan.size + k] = r; });
            runLines[from] = data.lines;
            if (data.first) first = data.first;
            return give();
          }
          if (data.added) {
            data.added.forEach((r, k) => { samples[from + k] = r; });
            if (data.first) first = data.first;
            const ms = performance.now() - began, did = data.added.length;
            size = Math.max(1, Math.min(4 * size, Math.round(did * 100 / ms)));
            onSome(did);
            return give();
          }
          if (data.closed) {
            if (!total) total = data.closed;
            else for (const key of ["sum", "sumSq", "cAt", "lines", "runSq", "withCentre",
                                      "runWithCentre"]) {
              const a = total[key], b = data.closed[key];
              for (let i = 0; i < a.length; i++) a[i] += b[i];
            }
            if (++closed === pool)
              local.end(resolve, { first, samples, runLines, ...total });
          }
        };
        worker.onerror = (e) => {
          e.preventDefault();
          local.end(reject, new Error(e.message || "the sampler did not start"));
        };
        worker.postMessage({ module: localModule, tally: "open", ...job });
        give();
      }
    });
  }

  function stopLocal(why) {
    for (const job of [...localJobs]) {
      const err = new Error(why);
      err.stopped = true;
      job.end(job.reject, err);
    }
  }

  // Ownership of the Exact Sample button, kept separate from the general
  // `busy` flag. localInit() sets and then CLEARS `busy` as part of a normal
  // rebuild, so when the debounced n-slider rebuild fired during an exact
  // job it cleared the job's own busy flag and re-enabled the button --
  // letting a second job launch on top of the first (observed: 2 requests to
  // /api/exact/start where there should be 1, both running on a single
  // worker).
  let exactInFlight = false;

  // Shadow chain for a live equilibration check.
  //
  // A static "mixes slowly here" note is easy to read as boilerplate. This
  // runs a SECOND chain from the opposite extremal start with the same
  // weights and compares an observable. If two chains started from opposite
  // corners of the state space disagree, the run has provably not mixed and
  // what is on screen is not a sample from the measure.
  //
  // Measured at Delta=-3, 20000 sweeps: at n=40 the two starts agree to
  // 0.0004 (seed spread 0.009); at n=80 they differ by 0.131, eight times the
  // spread. The breakdown sits between those sizes, which is why a fixed
  // size threshold would be the wrong warning.
  let shadow = null;

  // Height-function fluctuations: two independent exact samples, differenced
  // and divided by sqrt(2). That normalisation preserves the variance of a
  // single height function, so the field shown has the same scale as the
  // fluctuation of one sample about its mean. Rendered on a diverging scale
  // (red positive, blue negative, white near zero).
  let fluctFrame = null;

  // Averages over many exact samples, or null:
  //   n, count, method, seeds
  //   mean, variance   of the height, at the (n+1)^2 lattice corners
  //   covariance       of the height with that at the centre, or null
  //   cDensity         chance of a c vertex, at the n^2 faces
  //   samples          per sample: [a1, a2, b1, b2, c1, c2, centre height, ...]
  //   lines            see countLines in exact-worker.js; domain wall only
  //   kind             "exact" or "approximate"
  //   runs             null, or { size, lines }: samples a run, lines of each
  let averages = null;
  const AVERAGE_VIEWS = { "avg-mean": "mean", "avg-var": "variance",
                          "avg-c": "cDensity",
                          "avg-cov": "covariance" };

  function setAverages(a) {
    averages = a;
    for (const v of Object.keys(AVERAGE_VIEWS)) {
      const opt = document.querySelector(`#viewmode option[value="${v}"]`);
      if (opt) opt.disabled = opt.hidden = a === null || !a[AVERAGE_VIEWS[v]];
    }
    const box = document.getElementById("average-results");
    if (box) box.style.display = a ? "" : "none";
    if (a) for (const [id, has] of [["lines", a.lines], ["cov", a.covariance]])
      document.getElementById(`btn-avg-${id}`).style.display = has ? "" : "none";
    if (a) drawHistogram();
    if (!a && viewMode.value in AVERAGE_VIEWS) viewMode.value = "height";
  }

  // Colour of a face in one of the average views. The mean runs over its own
  // range; variance and density from zero to their largest value.
  function averageColours(view) {
    const { n, cells } = averages, field = averages[AVERAGE_VIEWS[view]];
    const at = view === "avg-c" ? (i, j) => field[i * n + j]
      : (i, j) => { const k = i * (n + 1) + j;
          return (field[k] + field[k + 1] + field[k + n + 1] +
                  field[k + n + 2]) / 4; };
    let lo = view === "avg-mean" ? Infinity : 0, hi = -Infinity;
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) {
        if (cells && !cells[i * n + j]) continue;
        const v = at(i, j); lo = Math.min(lo, v); hi = Math.max(hi, v);
      }
    const span = hi - lo || 1;
    return (i, j) => cells && !cells[i * n + j] ? [26, 30, 38]
      : colorFor((at(i, j) - lo) / span).map(Math.round);
  }
  let arrowFrame = null;      // stochastic model: the arrow configuration

  // Paths are drawn black on white, matching the figures in the literature.
  const PATH_INK = "#11100e";

  function setFluctAvailable(on) {
    const opt = document.getElementById("opt-fluct");
    if (!opt) return;
    opt.disabled = !on;
    opt.textContent = on ? "height fluctuations (two samples)"
                         : "height fluctuations (needs two samples)";
  }

  // Shared by both poll loops. A long job is ~1000 status requests; an
  // isolated bad response must not abandon a computation the server is still
  // running. A proxy timeout returns HTML, so .json() throws rather than
  // returning {ok:false}.
  const MAX_CONSECUTIVE_FAILURES = 15;

  let sampler = null;
  let lastFrame = null;
  let shown = null;           // what lastFrame is; see describeShown
  let playing = false;
  let totalSweeps = 0;
  let busy = false;
  // Assigned where the n-slider debounce lives; see cancelPendingRebuild there.
  let cancelPendingRebuild = () => {};

  const DEFAULT_VERTEX6_COLORS = {
    a1: [232, 92, 92],
    a2: [232, 160, 92],
    b1: [232, 220, 92],
    b2: [180, 92, 232],
    c1: [127, 216, 232],
    c2: [92, 140, 232],
  };
  let VERTEX6_COLORS = { ...DEFAULT_VERTEX6_COLORS };

  function hexToRgb(hex) {
    const v = parseInt(hex.slice(1), 16);
    return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
  }
  function rgbToHex([r, g, b]) {
    return "#" + [r, g, b].map(x => x.toString(16).padStart(2, "0")).join("");
  }

  function isStochastic() {
    const m = document.getElementById("model");
    return !!m && m.value === "stochastic";
  }

  function isDomain() {
    const m = document.getElementById("model");
    return !!m && m.value === "domain";
  }

  function isBoundary() {
    const m = document.getElementById("model");
    return !!m && m.value === "boundary";
  }

  // The boundary the square is sampled with. edge is null for domain wall,
  // which the chain and the samplers have built in; error is set when the
  // sides typed in admit no configuration, and then nothing may be sampled.
  let boundary = { edge: null, sides: null, error: null };

  function readBoundary(n) {
    if (!isBoundary()) return { edge: null, sides: null, error: null };
    try {
      const sides = {}, text = {};
      for (const side of ["top", "right", "bottom", "left"]) {
        text[side] = document.getElementById(`bnd-${side}`).value.trim();
        sides[side] = parseSide(text[side], side);
      }
      const edge = boundaryFromSides(n, sides);
      return { edge, sides: text, ends: extremesOf(n, edge), error: null };
    } catch (e) {
      return { edge: null, sides: null, error: e.message };
    }
  }

  // What setShown records about the model, for a picture of the square.
  function squareModel() {
    return boundary.edge ? { model: "boundary", sides: boundary.sides }
                         : { model: "dwbc" };
  }

  function companionSeed(s) {
    // The fluctuation view differences two samples, so they must not share a
    // seed. They did: both calls sent currentSeed(), so with any seed in the
    // box the two samples were IDENTICAL and the field was identically zero
    // -- a blank picture captioned "from two independent exact samples".
    // Blank box (null) was fine, because the server then drew its own seed
    // each time, which is exactly why this survived: it only broke for
    // someone who set a seed to make their figure reproducible.
    //
    // Derive the second stream instead of randomising it, so a chosen seed
    // still reproduces the same pair of samples and the same picture. Both
    // samplers expand the seed through numpy's SeedSequence, which
    // decorrelates nearby values, but keep them far apart anyway.
    if (s === null) return null;
    const a = (s >>> 0) % 2147483647;
    let t = (((s >>> 0) ^ 0x9e3779b9) >>> 0) % 2147483647;
    if (t === a) t = (t + 1) % 2147483647;
    return t;
  }

  function currentSeed() {
    const el = document.getElementById("seed");
    if (!el) return null;
    const v = el.value.trim();
    if (v === "") return null;
    const k = parseInt(v, 10);
    return Number.isFinite(k) ? k : null;
  }

  function currentWeights() {
    return {
      a1: parseFloat(a1Slider.value), a2: parseFloat(a2Slider.value),
      b1: parseFloat(b1Slider.value), b2: parseFloat(b2Slider.value),
      c1: parseFloat(c1Slider.value), c2: parseFloat(c2Slider.value),
    };
  }

  // Default only; the server sends the authoritative value in /api/config
  // (field `max_exact_n`), which is what this page fetches on load. Keeping
  // a hardcoded copy in sync by hand is how client and server gating drift
  // apart. (This comment named /api/init, a session endpoint the shipped
  // client has not called since the chain moved into the browser -- it and
  // /api/step are now reached only by their own tests.)
  let MAX_EXACT_N = 14;
  // The browser's own sequential sampler goes further. It is used past
  // MAX_EXACT_N only where nothing else applies, so that a seed keeps meaning
  // the sample it always has.
  let MAX_ANY_WEIGHTS_N = 14;
  // Also server-supplied. 0 means "not available": until /api/config answers,
  // do not promise the shuffling route.
  let MAX_CFTP_N = 250;
  let MAX_FREE_FERMION_N = 0;

  // Above this n, CFTP is still exact but the wait becomes noticeable
  // (0.3 s to 2 s at n = 256, 6 s to 34 s at n = 512, on one core).
  const CFTP_SLOW_N = 256;

  // And below this Delta the coalescence time climbs steeply whatever n is:
  // the measured counts are flat down to about -5 and then take off (at
  // n = 16: 256 sweeps at Delta = -3, 16384 at -15, past 2^16 by -25).
  const CFTP_SLOW_DELTA = -5;

  function exactMethod(w, n) {
    // Which exact sampler the server will use, or null if none applies.
    // Same order as _run_exact_job.
    //
    // Small n: the sequential transfer-matrix sampler handles any weights.
    // Large n: CFTP, which is monotone exactly on c1c2 >= a1a2 and
    // c1c2 >= b1b2 -- a region, not just the uniform point. Outside it no
    // monotone coupling of the update exists at all, so there is nothing to
    // fall back on.
    // The tolerance is relative to the scale of the products: the measure is
    // invariant under scaling all six weights, so this test must be too, and
    // it must agree with in_monotone_region() on the server exactly -- a
    // disagreement either offers a button the server then refuses, or hides
    // one it would have honoured.
    if (n <= MAX_EXACT_N) return "sequential";
    const A = w.a1 * w.a2, B = w.b1 * w.b2, C = w.c1 * w.c2;
    const scale = Math.max(A, B, C);
    if (!(scale > 0)) return null;
    const eps = 1e-12 * scale;
    // Delta = 0: domino shuffling, no Markov chain. The shuffler needs all six
    // weights positive, which the sliders guarantee.
    if (MAX_FREE_FERMION_N > 0 && Math.abs(A + B - C) <= eps)
      return n <= MAX_FREE_FERMION_N ? "aztec" : null;
    if (n <= MAX_CFTP_N && C >= A - eps && C >= B - eps) return "cftp";
    if (n <= MAX_ANY_WEIGHTS_N) return "sequential";
    return null;
  }

  // Of approximate samples that only a link from before can ask for.
  function spreadNote(program, w, n) {
    if (program >= GROWN || (program === 5 && n < 1500)) return "";
    if (program === 5)
      return " It is drawn as when its link was made: at n = 2048 two waves of " +
        "its height vary 1.6 times too much from one sample to the next. Press " +
        "\u201cfast approximate sample\u201d for a better one.";
    return program === 4 || w.a1 * w.a2 === w.b1 * w.b2
      ? (n < 400 ? "" : " It is drawn as when its link was made: at large n " +
          "some waves of its height vary up to three times too much from one " +
          "sample to the next. Press \u201cfast approximate sample\u201d for a " +
          "better one.")
      : " It is drawn as when its link was made, which was wrong for these " +
        "weights: where a is not b, heights as a whole spread far too much from " +
        "one sample to the next. Press \u201cfast approximate sample\u201d for a " +
        "better one.";
  }

  function methodName(info) {
    return { "grown": "grown from size 64 by doubling, with loops of arrows flipped",
             "exact-sequential": "sequential transfer-matrix method",
             "aztec-shuffling": "domino shuffling on the Aztec diamond",
             "cftp-bits": "coupling from the past, bit sampler",
             "shuffle-bits":
               "domino shuffling on the Aztec diamond, bit sampler",
           }[info.method] || "coupling from the past";
  }

  // exactMethod is about domain wall. Any other boundary is CFTP wherever CFTP
  // applies, Delta = 0 included, since shuffling only knows domain wall; and
  // the sequential method elsewhere. The server does not offer it.
  function methodFor(w, n) {
    if (!isBoundary()) return exactMethod(w, n);
    if (localModule === null || boundary.error || n > MAX_CFTP_N) return null;
    const m = exactMethod(w, Math.max(n, MAX_EXACT_N + 1));
    return m === "aztec" ? "cftp" : m;
  }

  function isExactSafe(w, n) { return methodFor(w, n) !== null; }

  // Seconds-long jobs do not need a poll every 100 ms, but most samples finish
  // in well under a second, and a flat 1 s first poll made every one of them
  // take at least that. `waited` is in seconds.
  function pollInterval(waited) {
    return waited < 0.5 ? 100 : waited < 2 ? 250
         : waited < 30 ? 1000 : waited < 120 ? 2000 : 5000;
  }

  // Four decimals when a value is off the sliders' 0.02 grid (the Delta = 0
  // button sets c exactly); 1.41 would misreport what is being sampled.
  function weightText(v) {
    const x = parseFloat(v);
    return Math.abs(x * 100 - Math.round(x * 100)) < 1e-9
      ? x.toFixed(2) : x.toFixed(4);
  }

  function pairedSlider(sliderA, outA, sliderB, outB) {
    sliderA.addEventListener("input", () => {
      bumpParams();
      outA.textContent = weightText(sliderA.value);
      if (symmetricCheck.checked) {
        setSlider(sliderB, Number(sliderA.value));
        outB.textContent = weightText(sliderB.value);
      }
      updateDeltaDisplay();
    });
    sliderB.addEventListener("input", () => {
      // This call used to sit inside the handler above instead, twice over,
      // so moving a2, b2 or c2 while a sample was being drawn did not discard
      // it: a configuration drawn at the old weights appeared under the new.
      bumpParams();
      outB.textContent = weightText(sliderB.value);
      if (symmetricCheck.checked) {
        setSlider(sliderA, Number(sliderB.value));
        outA.textContent = weightText(sliderA.value);
      }
      updateDeltaDisplay();
    });
  }

  function updateDeltaDisplay() {
    const w = currentWeights();

    // Apply weight changes to a LIVE chain.
    //
    // `SixVertexJS` captured its weights at construction and nothing ever
    // updated them, so moving a slider mid-run changed only the Delta
    // readout: the UI could show "-3.03 antiferroelectric" while the chain
    // kept sampling at Delta=0.5 until the user happened to press Reset.
    // A picture that does not match its own stated parameters is exactly the
    // failure this tool has been bitten by before.
    //
    // Retargeting a Markov chain mid-run is legitimate -- it simply needs
    // time to re-equilibrate, which is what the user watching the slider
    // expects to see.
    if (sampler) sampler.w = w;

    const a1a2 = w.a1 * w.a2, b1b2 = w.b1 * w.b2, c1c2 = w.c1 * w.c2;
    const delta = (a1a2 + b1b2 - c1c2) / (2 * Math.sqrt(a1a2 * b1b2));
    // Delta = +-1 are the phase BOUNDARIES, in neither open phase. Naming
    // them is not pedantry here: the two panels disagreed about which side
    // Delta = 1 fell on -- this one called it "disordered" while the
    // stochastic panel hardcoded "(ferroelectric)" for a quantity that is
    // exactly 1 whenever b1 = b2, which is where both sliders sit by default.
    const EPS = 1e-9;
    let regime;
    if (delta > 1 + EPS) regime = "ferroelectric";
    else if (delta < -1 - EPS) regime = "antiferroelectric";
    else if (Math.abs(delta - 1) <= EPS) regime = "boundary (Δ = 1)";
    else if (Math.abs(delta + 1) <= EPS) regime = "boundary (Δ = −1)";
    else regime = "disordered";
    if (w.a1 === 1 && w.a2 === 1 && w.b1 === 1 && w.b2 === 1 && w.c1 === 1 && w.c2 === 1) regime += " (uniform weights)";
    // Rounding error at Delta = 0 is often negative; do not print "-0.00".
    const shown = Math.abs(delta) < 0.005 ? "0.00" : delta.toFixed(2);
    deltaDisplay.textContent = `${shown} \u00b7 ${regime}`;

    orderedRegimeNote.style.display = Math.abs(delta) > 1 ? "block" : "none";

    const n = parseInt(nSlider.value, 10);
    updateShownNote();
    const method = methodFor(w, n);
    const safe = method !== null;
    // In stochastic mode this button drives the other model; keep it off.
    // Without this check, moving any slider re-enabled it.
    //
    // Same for a general domain: this button samples the SQUARE, so leaving
    // it live there would quietly hand back a picture of the wrong region.
    // updateModelUI disables it on switching models, but this function runs
    // on every slider move and would undo that.
    updateGrowButton();
    btnExact.disabled = !safe || exactInFlight || isStochastic() || isDomain();
    updateAverageButton();

    // Warn when CFTP is valid but likely to be impractically slow.
    //
    // Being inside the monotone region guarantees correctness, not speed.
    // This warning used to trigger on Delta > 2, from measurements taken
    // under the old labelling, where b and c were swapped and the region was
    // b-dominant, so Delta could run off to +infinity inside it. With the
    // labels corrected the region is c-dominant, and there C >= max(A, B)
    // forces
    //     Delta = (A + B - C) / (2 sqrt(AB)) <= min(A,B) / (2 sqrt(AB)) <= 1/2,
    // so Delta > 2 is unreachable and the warning could never fire. (Checked
    // against the predicate over 133k random points inside the region: the
    // largest Delta seen was 0.4887.)
    //
    // BOTH n and Delta drive the cost, and an earlier version of this
    // warning said otherwise. It keyed on n alone and told the user
    // "Delta will not help", from measurements taken only at
    // Delta = +0.5, 0.0 and -3.0 -- which all sit in the flat part of the
    // curve, so the conclusion held exactly over the range it was drawn
    // from and nowhere else.
    //
    // Median sweeps to coalescence, a = b = 1, c set from Delta:
    //
    //        Delta   +0.5    -3     -6    -10    -15    -20
    //   n=10            64     64    256    512   4096   4096
    //   n=16           256    256   1024   2048  16384  >2^16
    //   n=24          2048   1024   4096  >2^16  >2^16  >2^16
    //
    // Flat down to about Delta = -5, then it climbs steeply, and the two
    // factors compound: n=24 at Delta=-10 already exceeds the budget that
    // n=96 meets at Delta=0. So the warning fires on either, and says which
    // one is responsible -- telling someone at Delta = -25 to reduce n was
    // advice that would not have helped them.
    const A = w.a1 * w.a2, B = w.b1 * w.b2, C = w.c1 * w.c2;
    const dlt = (A + B - C) / (2 * Math.sqrt(A * B));
    const slowNote = document.getElementById("slow-exact-note");
    if (slowNote) {
      const bigN = n > CFTP_SLOW_N;
      const deepDelta = dlt < CFTP_SLOW_DELTA;
      const risky = method === "cftp" && (bigN || deepDelta);
      slowNote.style.display = risky ? "block" : "none";
      if (risky) {
        const why = deepDelta && bigN
          ? `n = ${n} and \u0394 = ${dlt.toFixed(2)} both push this up`
          : deepDelta
            ? `\u0394 = ${dlt.toFixed(2)} is deep in the antiferroelectric ` +
              `phase, where the two chains take far longer to meet`
            : `n = ${n} is large`;
        const advice = deepDelta
          ? `Raise c\u2081c\u2082 toward a\u2081a\u2082 and b\u2081b\u2082 ` +
            `(less negative \u0394), or reduce n.`
          : `Reduce n if it stalls.`;
        slowNote.textContent =
          `Exact sampling is valid here but slow: ${why}. The sweeps needed ` +
          `for the two chains to meet grow about like n\u00b2 while \u0394 ` +
          `stays above about \u22125, and each sweep is another n\u00b2 ` +
          `(about 2 s at n = 256, 35 s at n = 512 and ten minutes at n = 1024 on ` +
          `an ordinary machine, and a fifth of that at a = b = c); below ` +
          `\u0394 \u2248 \u22125 they climb steeply on top of that \u2014 ` +
          `at n = 16 the count goes 256, 1024, 2048, 16384 at ` +
          `\u0394 = \u22123, \u22126, \u221210, \u221215. ${advice}`;
      }
    }
    btnExact.style.opacity = safe && !isStochastic() && !isDomain() ? "1" : "0.4";
    btnExact.style.cursor = safe && !isStochastic() && !isDomain()
      ? "pointer" : "not-allowed";
    exactGateNote.style.display = safe ? "none" : "block";
    const inRegion = C >= A * (1 - 1e-12) && C >= B * (1 - 1e-12);
    const bndMsg = document.getElementById("boundary-msg");
    if (bndMsg)
      bndMsg.textContent = boundary.error ? boundary.error
        : isBoundary() && localModule === null
        ? "this browser could not load the exact sampler, so only the live " +
          "chain is available for this boundary" : "";
    if (!safe && isBoundary() && (boundary.error || localModule === null)) {
      exactGateNote.style.display = "none";     // boundary-msg says why
    } else if (!safe && inRegion) {
      // The weights are fine; only the size is over the limit.
      exactGateNote.innerHTML =
        `Exact sampling at these weights is limited to n &le; ${MAX_CFTP_N} ` +
        `here, because the time grows like n<sup>4</sup>. Reduce n` +
        (MAX_FREE_FERMION_N >= n
          ? `, or use the &Delta; = 0 button, where a faster method reaches ` +
            `n = ${MAX_FREE_FERMION_N}.` : `.`);
    } else if (!safe) {
      // (the weights are what is wrong)
      exactGateNote.innerHTML =
        `Exact sampling for non-uniform weights uses an exact sequential ` +
        `(transfer-matrix) method whose cost grows exponentially with n, so ` +
        `it is limited to n &le; ${MAX_ANY_WEIGHTS_N}. Beyond that, the only exact ` +
        `method available (CFTP) requires c1c2 &ge; a1a2 and c1c2 &ge; b1b2, ` +
        `which these weights miss (a1a2 = ${A.toPrecision(4)}, ` +
        `b1b2 = ${B.toPrecision(4)}, c1c2 = ${C.toPrecision(4)}). Reduce n ` +
        `to ${MAX_ANY_WEIGHTS_N} or below, or raise c1c2 until it is the largest ` +
        `of the three &mdash; the whole region qualifies, not only the ` +
        `uniform point.`;
    }
  }

  // Changing n must actually resize the lattice.
  //
  // The chain's size is fixed when the sampler is built, and unlike the
  // weights it cannot be retargeted in place -- a different n is a different
  // state space. Previously the slider only relabelled the UI: with the
  // slider dragged to 200 while a chain built at n=20 kept running, the
  // exported SVG came out 20x20 while the panel read "200". An exported
  // artifact that contradicts its own stated parameters is the worst version
  // of this bug, so rebuild instead.
  //
  // Debounced: dragging the slider fires a stream of input events and each
  // rebuild allocates a fresh lattice.
  let nRebuildTimer = null;
  // Any server-side sample (DWBC exact, stochastic, general domain) must
  // cancel a pending rebuild first. The n slider schedules localInit() 200ms
  // out; changing the size and then clicking sample within that window let the
  // rebuild land AFTER the sample and silently replace it with a fresh
  // in-browser DWBC lattice. That is what "the stochastic rendering does not
  // work" looked like from the outside: a correct sample, drawn and then
  // thrown away a fraction of a second later.
  cancelPendingRebuild = () => { clearTimeout(nRebuildTimer); nRebuildTimer = null; };
  nSlider.addEventListener("input", () => {
    nOut.textContent = nSlider.value;
    bumpParams();
    // At once, not with the lattice: a sample asked for meanwhile cancels the
    // rebuild and is drawn at this size, so it needs this size's boundary.
    boundary = readBoundary(Number(nSlider.value));
    updateDeltaDisplay();
    clearTimeout(nRebuildTimer);
    nRebuildTimer = setTimeout(() => {
      nRebuildTimer = null;
      // localInit() leaves `playing` alone, so a running chain keeps running
      // at the new size rather than silently stopping.
      localInit();
    }, 200);
  });
  // A sample cancels the pending rebuild because it brings its own lattice.
  // One that was stopped or failed brings none, and would leave the old size
  // on screen under a slider that says another.
  function catchUpWithSize() {
    if (isStochastic() || isDomain() || !sampler || nRebuildTimer !== null ||
        sampler.n === Number(nSlider.value)) return;
    const said = exactInfo.textContent;
    localInit();
    exactInfo.textContent = said;
  }

  // Every number beside a slider can be typed over, for values between the
  // slider's steps and beyond its ends, up to these.
  // Beyond this, single samples at Delta = 0 only: the rest would take minutes,
  // or more memory than a page gets.
  const LARGEST = 2048;
  const SLIDER_LIMITS = { n: [8, 4096], sb1: [0.001, 0.999], sb2: [0.001, 0.999] };
  const WEIGHT_LIMITS = [0.01, 20];
  const limitsOf = (slider) => SLIDER_LIMITS[slider.id] || WEIGHT_LIMITS;

  // Give a slider any value its limits allow. Returns whether it took it.
  function setSlider(slider, value) {
    const [lo, hi] = limitsOf(slider), whole = slider.id === "n";
    if (!(value >= lo && value <= hi) || (whole && value % 1)) return false;
    if (value > Number(slider.max)) slider.max = !whole ? Math.ceil(value)
      : value > 2048 ? hi : 2048;
    if (value < Number(slider.min)) slider.min = lo;
    slider.value = value;
    if (Number(slider.value) !== value) {
      slider.step = "any";
      slider.value = value;
    }
    // It may keep one digit fewer than a double has.
    return Math.abs(slider.value - value) < 1e-12;
  }

  // Dragging puts a slider back on its grid.
  for (const s of [a1Slider, a2Slider, b1Slider, b2Slider, c1Slider, c2Slider,
                   document.getElementById("sb1"), document.getElementById("sb2")])
    for (const kind of ["pointerdown", "keydown"])
      s.addEventListener(kind, () => { s.step = "0.02"; }, true);

  for (const out of document.querySelectorAll("output[data-for]")) {
    const slider = document.getElementById(out.dataset.for);
    const name = out.dataset.name;
    let before = "";
    out.contentEditable = "true";
    out.spellcheck = false;
    out.tabIndex = 0;
    out.setAttribute("role", "textbox");
    out.setAttribute("aria-label", `${name}, type a value`);
    out.inputMode = "decimal";
    out.title = `click to type a value, from ${limitsOf(slider)[0]} to ` +
                `${limitsOf(slider)[1]}`;
    out.addEventListener("focus", () => {
      before = out.textContent;
      getSelection().selectAllChildren(out);
    });
    out.addEventListener("keydown", (e) => {
      if (e.key === "Escape") out.textContent = before;
      if (e.key === "Enter" || e.key === "Escape") { e.preventDefault(); out.blur(); }
    });
    out.addEventListener("blur", () => {
      const text = out.textContent.trim().replace(",", ".");
      out.textContent = before;
      if (text === before.trim()) return;
      const value = text === "" ? NaN : Number(text);
      if (!setSlider(slider, value)) {
        const [lo, hi] = limitsOf(slider);
        exactInfo.textContent = `${name} must be a ` +
          `${slider.id === "n" ? "whole number" : "number"} from ${lo} to ${hi}`;
        return;
      }
      slider.dispatchEvent(new Event("input", { bubbles: true }));
    });
  }

  // Set Delta by scaling c1 and c2 together. The sliders move in steps of
  // 0.02 and miss most values: at a = b = 1 the nearest c to Delta = 0 is
  // 1.42.
  function setDelta(delta) {
    const w = currentWeights(), A = w.a1 * w.a2, B = w.b1 * w.b2;
    const C = A + B - 2 * delta * Math.sqrt(A * B);
    if (!(C > 0)) {
      const most = (A + B) / (2 * Math.sqrt(A * B));
      exactInfo.textContent =
        `at these a and b, \u0394 must be below ${+most.toFixed(4)}`;
      return;
    }
    const k = Math.sqrt(C / (w.c1 * w.c2));   // keeps the ratio c1 : c2
    const c1 = w.c1 * k, c2 = w.c2 * k;
    const [lo, hi] = WEIGHT_LIMITS;
    if (Math.max(c1, c2) > hi || Math.min(c1, c2) < lo) {
      exactInfo.textContent = `\u0394 = ${delta} would need ` +
        `c\u2081 = ${c1.toFixed(3)}, c\u2082 = ${c2.toFixed(3)}, outside ` +
        `the range ${lo} to ${hi}; rescale a and b first.`;
      return;
    }
    bumpParams();
    setSlider(c1Slider, c1);
    setSlider(c2Slider, c2);
    c1Out.textContent = weightText(c1); c2Out.textContent = weightText(c2);
    updateDeltaDisplay();
  }
  document.getElementById("btn-delta0")
    .addEventListener("click", () => setDelta(0));
  const deltaValue = document.getElementById("delta-value");
  function typedDelta() {
    const text = deltaValue.value.trim().replace(",", ".").replace("\u2212", "-");
    if (text === "" || !Number.isFinite(Number(text)))
      exactInfo.textContent = "type a number for \u0394, such as -1";
    else setDelta(Number(text));
  }
  document.getElementById("btn-delta").addEventListener("click", typedDelta);
  deltaValue.addEventListener("keydown", (e) => {
    if (e.key === "Enter") typedDelta();
  });

  pairedSlider(a1Slider, a1Out, a2Slider, a2Out);
  pairedSlider(b1Slider, b1Out, b2Slider, b2Out);
  pairedSlider(c1Slider, c1Out, c2Slider, c2Out);
  symmetricCheck.addEventListener("change", () => {
    if (symmetricCheck.checked) {
      bumpParams();                   // this changes weights too
      setSlider(a2Slider, Number(a1Slider.value)); a2Out.textContent = weightText(a2Slider.value);
      setSlider(b2Slider, Number(b1Slider.value)); b2Out.textContent = weightText(b2Slider.value);
      setSlider(c2Slider, Number(c1Slider.value)); c2Out.textContent = weightText(c2Slider.value);
      updateDeltaDisplay();
    }
  });
  speedSlider.addEventListener("input", () => (speedOut.textContent = speedSlider.value));
  updateDeltaDisplay();

  let dpr = 1;
  function sizeStage() {
    const mainEl = stage.parentElement;

    // Clear any inline size we set on a previous call BEFORE measuring.
    // Otherwise we measure the width we ourselves pinned last time, so the
    // stage can never grow when the window is enlarged -- it stays frozen at
    // whatever size it had on first load. (Regression: resizing 1200 -> 2560
    // left the canvas stuck at 905px.)
    stage.style.width = "";
    stage.style.height = "";

    const rect = stage.getBoundingClientRect();
    const availWidth = rect.width > 10 ? rect.width : mainEl.clientWidth;
    const availHeight = mainEl.clientHeight;
    let w = Math.round(Math.max(280, Math.min(availWidth, 2000)));
    let h = Math.round(Math.max(280, Math.min(availHeight, 1400)));

    // Single-column (narrow) layout: cap the stage at square.
    //
    // The lattice is square and is fitted to min(width, height), so on a
    // phone a 360x1142 stage drew a 360x360 picture and left 68% of the
    // canvas empty -- pushing the controls 375px below the fold behind a
    // band of dead black. Nothing is gained by the extra height.
    if (window.matchMedia("(max-width: 55rem) and (min-height: 500px)").matches) {
      // Square, AND bounded by the actual viewport height.
      //
      // Capping to square alone was not enough: in landscape the column is
      // wide but short, so min(h, w) produced a 780x780 stage on a 390px-tall
      // screen -- the canvas was twice the height of the display and the
      // controls landed at y=820. Leave room for them.
      const side = Math.min(w, Math.round(window.innerHeight * 0.7));
      w = Math.max(280, side);
      h = w;
    }

    stage.style.width = w + "px";
    stage.style.height = h + "px";

    dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.width = w + "px";
    canvas.style.height = h + "px";

    fitCamera();
    draw();
  }

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(sizeStage, 150);
  });

  function colorFor(t) {
    const stops = [
      [5, 8, 20],
      [30, 70, 110],
      [127, 216, 232],
      [232, 200, 150],
      [232, 160, 92],
    ];
    const seg = t * (stops.length - 1);
    const i0 = Math.min(stops.length - 2, Math.floor(seg));
    const f = seg - i0;
    const a = stops[i0], b = stops[i0 + 1];
    return [
      a[0] + (b[0] - a[0]) * f,
      a[1] + (b[1] - a[1]) * f,
      a[2] + (b[2] - a[2]) * f,
    ];
  }

  // The four occupied edges at face (i,j), from whichever representation the
  // current model provides.
  //
  // This exists because the two views that need it -- the coloured-vertex
  // raster and the path drawing -- used to compute it separately, and only the
  // path drawing was taught about the stochastic model. The result was that
  // the coloured view read the stochastic height function with DWBC logic and
  // showed two vertex types instead of six.
  //
  // DWBC: heights of adjacent lattice points differ by exactly +-1, so the
  // sign of each difference is the edge bit.
  // Stochastic: the height function steps by 0 or 1, so those differences mean
  // something else entirely; the arrows are the source of truth. At vertex
  // (i,j) the occupied edges are left=h(i,j), right=h(i,j+1), bottom=v(i,j),
  // top=v(i+1,j).
  // Whether face (i, j) belongs to the model at all. Square models answer
  // yes everywhere; a general domain does not. Every renderer and every
  // export goes through this, for the same reason they all go through
  // faceBits: a per-call-site check is how the stochastic bug survived three
  // rounds of fixes.
  function faceInDomain(frame, i, j) {
    return !frame.inDomain || frame.inDomain(i, j);
  }

  function faceBits(frame, i, j) {
    if (!faceInDomain(frame, i, j)) return null;
    if (arrowFrame && arrowFrame.n === frame.n) {
      // The arrows use the MATHEMATICAL convention: v[m,j] is the edge
      // entering math row m from below, so "up" is increasing m. The canvas
      // uses the opposite: row i is drawn at y=i and y grows downward, so
      // increasing i goes DOWN the screen. Reading v[i,j] as the screen
      // bottom edge therefore inverted the vertical direction, and adjacent
      // cells referenced edges two rows apart: 19% of vertical segments did
      // not meet, which is what made the path picture incoherent.
      //
      // Screen row i is math row m = n-1-i, so math-up is screen-up. The
      // shared screen edge below row i is then v[m,j] from above and
      // v[(n-1-(i+1))+1, j] = v[m,j] from below -- the same edge.
      const m = arrowFrame.n - 1 - i;
      return { l: arrowFrame.h(m, j) === 1,
               r: arrowFrame.h(m, j + 1) === 1,
               t: arrowFrame.v(m + 1, j) === 1,
               b: arrowFrame.v(m, j) === 1 };
    }
    const tl = frame.get(i, j),     tr = frame.get(i, j + 1);
    const bl = frame.get(i + 1, j), br = frame.get(i + 1, j + 1);
    return { l: (bl - tl) === 1, t: (tr - tl) === 1,
             b: (br - bl) === 1, r: (br - tr) === 1 };
  }

  function classifyBits(l, t, b, r) {
    if (!l && !t && !b && !r) return "a1";
    if (l && t && b && r) return "a2";
    if (l && t && !b && !r) return "c1";
    if (!l && !t && b && r) return "c2";
    if (!l && t && b && !r) return "b2";   // vertical through
    if (l && !t && !b && r) return "b1";   // horizontal through
    // Not one of the six. Previously this fell through to "a1", which is how
    // the stochastic mislabelling stayed invisible: a wrong picture rather
    // than a loud one. Name it instead.
    return "invalid";
  }

  // A picture of heights drawn in this browser. On a general domain the cells
  // outside it are not part of the model, and neither are their heights.
  function frameFromHeights(n, w, H, region) {
    const chain = new SixVertexJS(n, w, 1);
    chain.H.set(H);
    const frame = frameFromSampler(chain);
    if (region) {
      frame.H = frame.active = null;
      frame.inDomain = (i, j) => region.cells[i * n + j] === 1;
      frame.getActive = () => false;
      frame.min = Infinity; frame.max = -Infinity;
      for (let i = 0; i <= n; i++)
        for (let j = 0; j <= n; j++)
          if (cornerInDomain(frame, i, j)) {
            const h = H[i * (n + 1) + j];
            frame.min = Math.min(frame.min, h);
            frame.max = Math.max(frame.max, h);
          }
    }
    return frame;
  }

  function frameFromSampler(s) {
    const size = s.size;
    // What only some views need is worked out when one asks for it.
    let ends = null, active = null;
    const range = () => ends || (ends = s.minMax());
    const mask = () => active || (active = s.activeMask());
    const frame = {
      n: s.n,
      H: s.H,                            // for drawing: every face is in use
      get: (i, j) => s.H[i * size + j],
      getActive: (i, j) => mask()[i * size + j] === 1,
      inDomain: () => true,
    };
    for (const [name, get] of [["active", mask], ["min", () => range().min],
                               ["max", () => range().max]])
      Object.defineProperty(frame, name, { get, configurable: true,
        set: value => Object.defineProperty(frame, name, { value, writable: true }) });
    return frame;
  }

  function frameFromServerData(data) {
    const heightBytes = Uint8Array.from(atob(data.height_b64), c => c.charCodeAt(0));
    const activeBytes = Uint8Array.from(atob(data.active_b64), c => c.charCodeAt(0));
    const domainBytes = data.domain_b64
      ? Uint8Array.from(atob(data.domain_b64), c => c.charCodeAt(0)) : null;
    if (domainBytes && domainBytes.length !== data.n * data.n) {
      throw new Error(
        `malformed domain mask: n=${data.n} implies ${data.n * data.n} cells, ` +
        `got ${domainBytes.length}`);
    }
    const height = new Int16Array(heightBytes.buffer);
    const size = data.n + 1;
    const expected = size * size;

    // Validate the frame against the n the server reported.
    //
    // Without this a short frame decodes happily and every out-of-range read
    // returns undefined, so the height field renders as NaN -- a visibly
    // corrupt picture with no error anywhere. Measured on a deliberately
    // truncated frame: 31 undefined reads, 41 NaN pixels, zero exceptions.
    //
    // This project has already shipped one silent frame-format mismatch (the
    // server moved to binary frames while this function still parsed the
    // plain-JSON ones, and "Exact Sample" quietly did nothing for weeks). Fail
    // loudly instead: the caller's try/catch surfaces it to the user.
    if (height.length !== expected || activeBytes.length !== expected) {
      throw new Error(
        `malformed frame from server: n=${data.n} implies ${expected} values, ` +
        `got ${height.length} heights and ${activeBytes.length} active flags`);
    }
    return {
      n: data.n,
      get: (i, j) => height[i * size + j],
      getActive: (i, j) => activeBytes[i * size + j] === 1,
      // General domains (Gorin-Kenyon): cells outside the region are not
      // part of the model and must not be drawn or exported. Defaults to
      // "everything is inside" so the square models are untouched.
      inDomain: domainBytes ? ((i, j) => domainBytes[i * data.n + j] === 1)
                            : (() => true),
      min: data.min, max: data.max,
    };
  }

  // The three common views of a whole square, a word a pixel from a table: the
  // colours of buildOffscreen below, which draws everything else.
  const word = (r, g, b) =>
    new Uint32Array(new Uint8ClampedArray([r, g, b, 255]).buffer)[0];

  function heightPixels({ n, H, min, max }, out) {
    const size = n + 1, span = Math.max(1, max - min);
    const table = Uint32Array.from({ length: 4 * (max - min) + 1 },
      (_, k) => word(...colorFor(k / 4 / span)));
    for (let i = 0, p = 0; i < n; i++)
      for (let k = i * size, end = k + n; k < end; k++)
        out[p++] = table[H[k] + H[k + 1] + H[k + size] + H[k + size + 1] - 4 * min];
  }

  function activePixels({ n, active }, out) {
    const size = n + 1, on = word(232, 160, 92), no = word(20, 30, 42);
    for (let i = 0, p = 0; i < n; i++)
      for (let k = i * size, end = k + n; k < end; k++)
        out[p++] = active[k] | active[k + 1] | active[k + size] |
                   active[k + size + 1] ? on : no;
  }

  function typePixels({ n, H }, out) {
    const size = n + 1;
    const table = Uint32Array.from({ length: 16 }, (_, f) => {
      const t = classifyBits(!!(f & 8), !!(f & 4), !!(f & 2), !!(f & 1));
      return t === "invalid" ? word(255, 0, 255) : word(...VERTEX6_COLORS[t]);
    });
    for (let i = 0, p = 0; i < n; i++)
      for (let k = i * size, end = k + n; k < end; k++) {
        const tl = H[k], tr = H[k + 1], bl = H[k + size], br = H[k + size + 1];
        out[p++] = table[(bl - tl === 1 ? 8 : 0) | (tr - tl === 1 ? 4 : 0) |
                         (br - bl === 1 ? 2 : 0) | (br - tr === 1 ? 1 : 0)];
      }
  }

  // The picture, a pixel for a face, in `off`. Zooming, moving and drawing lines
  // over it leave it as it is, so it is kept until something in it changes.
  let offscreen = [], offPixels = null;
  function buildOffscreen(frame, mode) {
    const n = frame.n;
    const now = [frame, mode, averages, fluctFrame, arrowFrame,
                 JSON.stringify(VERTEX6_COLORS)];
    if (off.width === n && now.every((x, k) => x === offscreen[k])) return n;
    offscreen = [];                      // until it is done
    if (off.width !== n || off.height !== n) {
      off.width = n;
      off.height = n;
    }
    if (!offPixels || offPixels.width !== n) offPixels = offCtx.createImageData(n, n);
    const img = offPixels;

    const quick = !frame.H || arrowFrame ? null : {
      height: heightPixels, active: activePixels, vertex6: typePixels }[mode];
    if (quick) {
      quick(frame, new Uint32Array(img.data.buffer));
    } else if (mode in AVERAGE_VIEWS) {
      if (!averages || averages.n !== n) {       // never a stale average
        viewMode.value = "height";
        return buildOffscreen(frame, "height");
      }
      const colour = averageColours(mode);
      for (let i = 0; i < n; i++)
        for (let j = 0; j < n; j++)
          img.data.set([...colour(i, j), 255], (i * n + j) * 4);
    } else if (mode === "active") {
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
          if (!faceInDomain(frame, i, j)) {
            const idx0 = (i * n + j) * 4;
            img.data[idx0] = [26, 30, 38][0]; img.data[idx0 + 1] = [26, 30, 38][1];
            img.data[idx0 + 2] = [26, 30, 38][2]; img.data[idx0 + 3] = 255;
            continue;
          }
          const isActive = frame.getActive(i, j) || frame.getActive(i + 1, j) ||
                            frame.getActive(i, j + 1) || frame.getActive(i + 1, j + 1);
          const idx = (i * n + j) * 4;
          if (isActive) {
            img.data[idx] = 232; img.data[idx + 1] = 160; img.data[idx + 2] = 92;
          } else {
            img.data[idx] = 20; img.data[idx + 1] = 30; img.data[idx + 2] = 42;
          }
          img.data[idx + 3] = 255;
        }
      }
    } else if (mode === "fluct") {
      // Selecting this view before any fluctuation field exists used to
      // dereference null and throw out of draw(). The option is disabled
      // until one exists, but guard anyway: a stale selection can survive a
      // reset, and a view mode should never be able to break rendering.
      if (!fluctFrame) {
        viewMode.value = "height";
        return buildOffscreen(frame, "height");
      }
      const F = fluctFrame;
      // m is the POINTWISE max, which is also the range the caption reports,
      // while each pixel below is the average over a face's four corners. A
      // face average cannot reach the pointwise max unless all four corners
      // sit at it, so the deepest colour drawn corresponds to somewhat less
      // than the stated range: measured at n = 16, 32, 48, 64 the face-average
      // max is 0.87, 0.75, 0.92 and 1.00 of the pointwise max. Normalising by
      // the face-average max instead would saturate the scale but then the
      // caption's +/- range would no longer be the physical one, so the
      // pointwise max is kept and the discrepancy recorded here.
      let m = 1e-9;
      for (let i = 0; i <= n; i++)
        for (let j = 0; j <= n; j++) m = Math.max(m, Math.abs(F.get(i, j)));
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
          const v = (F.get(i, j) + F.get(i + 1, j) +
                     F.get(i, j + 1) + F.get(i + 1, j + 1)) / 4 / m;
          // white at zero, red for positive, blue for negative.
          // The clamp is unreachable -- v is a four-corner average divided by
          // the pointwise max, so |v| <= 1 always -- and kept only so the
          // colour maths below cannot be read as relying on that.
          const t = Math.max(-1, Math.min(1, v));
          let r, g, b;
          if (t >= 0) { r = 255; g = Math.round(255 * (1 - t)); b = g; }
          else        { b = 255; r = Math.round(255 * (1 + t)); g = r; }
          const idx = (i * n + j) * 4;
          img.data[idx] = r; img.data[idx + 1] = g; img.data[idx + 2] = b;
          img.data[idx + 3] = 255;
        }
      }
    } else if (mode === "paths") {
      // White background; drawPaths() puts black paths on top after the blit.
      // This matches the convention in the literature and prints legibly.
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
          const idx = (i * n + j) * 4;
          img.data[idx] = 255; img.data[idx + 1] = 255; img.data[idx + 2] = 255;
          img.data[idx + 3] = 255;
        }
      }
    } else if (mode === "vertex6") {
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
          const fb = faceBits(frame, i, j);
          // null means the face is outside the domain: not part of the model,
          // so it gets the page background, never a vertex colour.
          const type = fb === null ? null
                                   : classifyBits(fb.l, fb.t, fb.b, fb.r);
          // A face that is not one of the six is a bug, not a colour choice:
          // paint it magenta so it cannot be mistaken for a valid type.
          const [r, g, b] = type === null ? [26, 30, 38]
                          : type === "invalid" ? [255, 0, 255]
                                               : VERTEX6_COLORS[type];
          const idx = (i * n + j) * 4;
          img.data[idx] = r; img.data[idx + 1] = g; img.data[idx + 2] = b;
          img.data[idx + 3] = 255;
        }
      }
    } else {
      const min = frame.min, max = frame.max;
      const span = Math.max(1, max - min);
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
          if (!faceInDomain(frame, i, j)) {
            const idx0 = (i * n + j) * 4;
            img.data[idx0] = [26, 30, 38][0]; img.data[idx0 + 1] = [26, 30, 38][1];
            img.data[idx0 + 2] = [26, 30, 38][2]; img.data[idx0 + 3] = 255;
            continue;
          }
          const avg = (frame.get(i, j) + frame.get(i + 1, j) + frame.get(i, j + 1) + frame.get(i + 1, j + 1)) / 4;
          const t = (avg - min) / span;
          const [r, g, b] = colorFor(t);
          const idx = (i * n + j) * 4;
          img.data[idx] = r; img.data[idx + 1] = g; img.data[idx + 2] = b;
          img.data[idx + 3] = 255;
        }
      }
    }
    offCtx.putImageData(img, 0, 0);
    offscreen = now;
    return n;
  }

  let camera = { x: 0, y: 0, scale: 1 };

  function fitCamera() {
    const n = lastFrame ? lastFrame.n : 100;
    const cssWidth = canvas.width / dpr;
    const cssHeight = canvas.height / dpr;
    const scale = Math.min(cssWidth, cssHeight) / n;
    const x = -((cssWidth / scale) - n) / 2;
    const y = -((cssHeight / scale) - n) / 2;
    camera = { x, y, scale };
    applyZoomLabel();
  }

  function applyZoomLabel() {
    // A finger scrolls the page over the whole picture and moves the picture
    // once it is zoomed.
    canvas.style.touchAction =
      camera.scale > baseScale() * 1.02 ? "none" : "pan-y";
    if (hudZoom) hudZoom.textContent = `${Math.round((camera.scale / baseScale()) * 100)}%`;
  }

  function baseScale() {
    const n = lastFrame ? lastFrame.n : 100;
    return Math.min(canvas.width, canvas.height) / dpr / n;
  }

  function drawGrid() {
    const s = dpr * camera.scale;
    const cssW = canvas.width / dpr, cssH = canvas.height / dpr;
    const pad = 2;
    const worldLeft = camera.x - pad;
    const worldTop = camera.y - pad;
    const worldRight = camera.x + cssW / camera.scale + pad;
    const worldBottom = camera.y + cssH / camera.scale + pad;

    const targetPx = 60;
    const rawSpacing = targetPx / camera.scale;
    const mag = Math.pow(10, Math.floor(Math.log10(rawSpacing)));
    const candidates = [1, 2, 5, 10];
    let spacing = mag;
    for (const c of candidates) {
      if (mag * c >= rawSpacing) { spacing = mag * c; break; }
      spacing = mag * 10;
    }

    ctx.save();
    ctx.setTransform(s, 0, 0, s, -camera.x * s, -camera.y * s);
    ctx.lineWidth = 1 / camera.scale;
    ctx.strokeStyle = "rgba(127, 216, 232, 0.08)";
    ctx.beginPath();
    const startX = Math.floor(worldLeft / spacing) * spacing;
    for (let x = startX; x <= worldRight; x += spacing) {
      ctx.moveTo(x, worldTop);
      ctx.lineTo(x, worldBottom);
    }
    const startY = Math.floor(worldTop / spacing) * spacing;
    for (let y = startY; y <= worldBottom; y += spacing) {
      ctx.moveTo(worldLeft, y);
      ctx.lineTo(worldRight, y);
    }
    ctx.stroke();
    ctx.restore();
  }

  // The lattice paths as lines, a straight stretch as one: the same ink as a
  // stub from every vertex to each of its edges, in far fewer pieces.
  function pathSegments(frame, line) {
    const n = frame.n;
    const start = new Float64Array(n).fill(-1);       // open vertical, by column
    const end = new Float64Array(n);
    const vertical = (j) => {
      if (start[j] < 0) return;
      line(j + 0.5, start[j], j + 0.5, end[j]);
      start[j] = -1;
    };
    for (let i = 0; i < n; i++) {
      let from = -1, to = -1;                         // open horizontal
      const horizontal = () => {
        if (from < 0) return;
        line(from, i + 0.5, to, i + 0.5);
        from = -1;
      };
      for (let j = 0; j < n; j++) {
        const fb = faceBits(frame, i, j);
        if (fb === null) { horizontal(); vertical(j); continue; }  // outside
        if (fb.l || fb.r) {
          const x0 = fb.l ? j : j + 0.5, x1 = fb.r ? j + 1 : j + 0.5;
          if (from < 0 || to !== x0) { horizontal(); from = x0; }
          to = x1;
        }
        if (fb.t || fb.b) {
          const y0 = fb.t ? i : i + 0.5, y1 = fb.b ? i + 1 : i + 0.5;
          if (start[j] < 0 || end[j] !== y0) { vertical(j); start[j] = y0; }
          end[j] = y1;
        }
      }
      horizontal();
    }
    for (let j = 0; j < n; j++) vertical(j);
  }

  function drawPaths(frame, scale) {
    // Standard six-vertex path convention (Gorin-Kenyon, arXiv:2408.14446,
    // Figure 1): paths run along lattice edges through each vertex --
    //   (1) a1 empty   (2) a2 crossing   (3) b1 HORIZONTAL
    //   (4) b2 VERTICAL   (5) c1 turn   (6) c2 turn
    //
    // Those two were the wrong way round here -- the eighth statement of the
    // b1/b2 geometry in the tree and the only one that disagreed with the
    // other seven, including the legend the user reads in index.html. The
    // drawing was never affected: it works from the edge bits directly, and
    // b1's bits (l and r set) draw a horizontal line whatever a comment says.
    // But this comment cites Figure 1 of the paper and tells a reader how to
    // read the picture, so it was telling them the opposite of the legend
    // beside it.
    //
    // The four bits already computed for the face type ARE the occupied
    // edges: l,t,b,r set means the left/top/bottom/right edge carries path.
    // So drawing a stub from the vertex centre to each set edge reproduces
    // the figure exactly -- turns for the c types, straight lines for b,
    // a crossing for a2, nothing for a1.
    //
    // (An earlier version drew level lines of the height function. That is a
    // valid picture of the same configuration but it is the dual one, and it
    // is not the convention used in the literature or described in this
    // interface.)
    const n = frame.n;
    ctx.strokeStyle = PATH_INK;
    ctx.lineWidth = Math.max(0.05, Math.min(0.16, 10 / n));
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();

    pathSegments(frame, (x0, y0, x1, y1) => {
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
    });
    ctx.stroke();
  }

  function downloadText(name, text) {
    downloadBlob(name, new Blob([text], { type: "text/plain" }));
  }
  function downloadBlob(name, blob) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = name;
    document.body.appendChild(a); a.click();
    document.body.removeChild(a); URL.revokeObjectURL(url);
  }

  // What the picture on screen IS, recorded when it is drawn.
  //
  // Exports used to describe the controls instead. Draw a sample at c = 2,
  // touch a slider, export, and the file said c = 1.2; have a general-domain
  // request refused, and the square still on screen was exported as "general
  // domain". So nothing below reads a slider.
  //   model    "dwbc" | "stochastic" | "domain"
  //   weights  the six weights, or {b1, b2} for the stochastic model
  //   method   how an exact sample was drawn, or null for a chain state
  //   seed     the seed that reproduces it
  //   from, sweeps, retargeted   history of a chain state
  function setShown(record) {
    shown = record;
    // Any other picture replaces the averages along with it.
    if (!record.average) setAverages(null);
    // And the difference of two samples: it used to stay on screen, with the new
    // sample's name on it.
    if (record.seed2 === undefined && fluctFrame) {
      fluctFrame = null;
      setFluctAvailable(false);
      if (viewMode.value === "fluct") viewMode.value = "height";
      draw();
    }
    updateShownNote();
    if (arcticCheck.checked) draw();       // it was drawn for the last picture
    // The address bar names the picture on screen or nothing at all.
    if (location.hash.length > 1 && !namesPicture(location.hash) &&
        !openingLink)
      history.replaceState(null, "", location.pathname + location.search);
  }

  function describeShown() {
    if (!shown) return ["nothing has been drawn"];
    const w = shown.weights, out = [];
    if (shown.model === "stochastic") {
      out.push("model: stochastic six-vertex, step initial condition");
      out.push(`b1 = ${w.b1}, b2 = ${w.b2}, Delta = ` +
        `${((w.b1 + w.b2) / (2 * Math.sqrt(w.b1 * w.b2))).toFixed(6)}`);
    } else {
      out.push(shown.model === "domain"
        ? "model: six-vertex on a general domain (blocks removed)"
        : shown.model === "boundary"
        ? "model: six-vertex on a square with a fixed boundary"
        : "model: six-vertex, domain wall boundary conditions");
      if (shown.model === "boundary")
        out.push("boundary heights / n, at equally spaced points: " +
          ["top", "right", "bottom", "left"]
            .map(k => `${k} ${shown.sides[k]}`).join("; ") +
          " (top and bottom left to right, left and right top to bottom)");
      out.push(`a1 = ${w.a1}, a2 = ${w.a2}, b1 = ${w.b1}, b2 = ${w.b2}, ` +
               `c1 = ${w.c1}, c2 = ${w.c2}`);
      if (shown.model === "domain")
        out.push(`column cuts ${shown.xCuts.join(", ")}; row cuts ` +
                 `${shown.yCuts.join(", ")}; blocks kept I[column][row] = ` +
                 JSON.stringify(shown.I));
    }
    if (shown.approximate) {
      out.push(`APPROXIMATE sample, NOT exact: ${shown.method}`);
      const note = spreadNote(shown.program, w, lastFrame.n);
      if (note) out.push(note.trim());
    } else if (shown.method) {
      out.push(`exact sample: ${shown.method}`);
    } else {
      out.push(`Markov chain state, NOT an exact sample: ${shown.sweeps} ` +
               `sweeps from ${shown.from}`);
      if (shown.retargeted)
        out.push("the weights were changed during the run; those above are " +
                 "the last ones used");
    }
    out.push(`seed: ${shown.seed}`);
    if (shown.seed2 !== undefined)
      out.push(`second sample for the fluctuation field: seed ${shown.seed2}`);
    const link = pictureLink();
    if (link) out.push(`link: ${link}`);
    if (shown.average)
      out.push(`averages: over ${samplesText(shown.average,
        shown.approximate ? "approximate" : "exact", shown.runs, true)}, ` +
               "of which the seed above names the first");
    if (shown.runs)
      out.push("a run begins at an independent exact sample and goes on by " +
               "moves that keep the law: every sample has exactly the right " +
               "law, but those of one run are not independent");
    return out;
  }

  // --- links ---------------------------------------------------------------
  // Everything after the # in an address that draws the picture on screen
  // again, or null if it is not an exact sample: a state of the live chain
  // depends on every slider move made while it ran. The part after # is not
  // sent to the server.
  // True from the start if the page was opened by a link, so that the picture
  // it starts with does not clear the address before openLink has read it.
  let openingLink = location.hash.length > 1;
  const shownFromLink = openingLink;

  function pictureHash() {
    if (!shown || !shown.method || !lastFrame) return null;
    const w = shown.weights, q = new URLSearchParams();
    q.set("v", shown.approximate ? String(shown.program)
      : shown.method.endsWith("bit sampler") ? "2" : "1");
    q.set("model", shown.model);
    q.set("n", lastFrame.n);
    for (const [k, x] of Object.entries(w)) q.set(k, x);
    if (shown.model === "boundary")
      for (const [k, x] of Object.entries(shown.sides)) q.set(k, x);
    if (shown.model === "domain") {
      q.set("x", shown.xCuts.join(","));
      q.set("y", shown.yCuts.join(","));
      q.set("blocks", shown.I.flat().join(""));
    }
    q.set("seed", shown.seed);
    if (shown.average) q.set("average", shown.average);
    if (shown.seed2 !== undefined) q.set("draw", "fluctuations");
    if (shown.approximate) q.set("draw", "grown");
    if (shown.runs) q.set("draw", "runs");
    return "#" + q.toString();
  }

  function pictureLink() {
    const hash = pictureHash();
    // In the app and from `vertsix app` a link is still one to the site.
    return hash && (window.VERTSIX_HOME ||
                    location.origin + location.pathname) + hash;
  }

  // How the picture is looked at, which a copied link also carries. Not part
  // of what the picture is: the link in an exported file leaves it out.
  const VIEW_KEYS = ["view", "arctic", "section", "histogram", "surface",
                     "growth"];
  function viewPart() {
    const q = new URLSearchParams();
    if (viewMode.value !== "height") q.set("view", viewMode.value);
    if (arcticCheck.checked) q.set("arctic", "1");
    if (surfaceCheck.checked)            // turn, tilt and relief
      q.set("surface", [surface.turn, surface.tilt].map(Math.round) + "," +
                       surfaceRelief.value);
    if (sectionCheck.checked)
      q.set("section", sectionLine.value + (sectionAt.disabled ? ""
                                            : `:${sectionAt.value}`));
    const of = document.getElementById("histogram-of").value;
    if (averages && of !== "c") q.set("histogram", of);
    if (averages && averages.growth) q.set("growth", "1");
    return q.toString() ? "&" + q : "";
  }

  function namesPicture(hash) {
    const q = new URLSearchParams(hash.slice(1));
    for (const k of VIEW_KEYS) q.delete(k);
    const own = pictureHash();
    if (own === null) return false;
    // Only these come in two versions.
    if (!/coupling|shuffling|grown/.test(shown.method) && q.has("v"))
      q.set("v", new URLSearchParams(own.slice(1)).get("v"));
    // A link written by hand may give a weight more digits than are kept.
    const mine = new URLSearchParams(own.slice(1));
    for (const k of ["a1", "a2", "b1", "b2", "c1", "c2"])
      if (q.has(k) && mine.has(k) &&
          Math.abs(q.get(k) - mine.get(k)) <= 1e-11 * mine.get(k))
        q.set(k, mine.get(k));
    // Nor need it have them in the order this page writes them.
    q.sort();
    mine.sort();
    return q.toString() === mine.toString();
  }

  // Once the picture is there: some views exist only then. A link that says
  // nothing about the view leaves it as it is, but for what drawing chooses.
  function applyView(hash) {
    const q = new URLSearchParams(hash.slice(1));
    if (!VIEW_KEYS.some(k => q.has(k))) return;
    const wanted = q.get("view") || "height";
    const opt = [...viewMode.options].find(o => o.value === wanted);
    if (opt && !opt.disabled) viewMode.value = wanted;
    vertex6Legend.style.display = viewMode.value === "vertex6" ? "block" : "none";
    arcticCheck.checked = q.get("arctic") === "1";
    const [turn, tilt, relief] = (q.get("surface") || "").split(",").map(Number);
    surfaceCheck.checked = !surfaceCheck.disabled && turn >= 0 && turn <= 360 &&
                           tilt >= 0 && tilt <= 88;
    if (surfaceCheck.checked) {
      Object.assign(surface, { turn, tilt, zoom: 1 });
      if (relief > 0) surfaceRelief.value = relief;
    }
    surfaceCheck.dispatchEvent(new Event("change"));
    const [line, at] = (q.get("section") || "").split(":");
    if (averages && q.has("histogram")) {
      const of = document.getElementById("histogram-of");
      of.value = [...of.options].some(o => o.value === q.get("histogram") &&
                                           !o.disabled) ? q.get("histogram") : "c";
      drawHistogram();
    }
    if (averages && !averages.growth && q.get("growth") === "1" &&
        btnGrowth.style.display === "") btnGrowth.click();
    sectionCheck.checked = [...sectionLine.options].some(o => o.value === line);
    if (sectionCheck.checked) {
      sectionLine.value = line;
      if (at >= 0 && at <= 100) sectionAt.value = at;
    }
    draw();
  }

  // A seed in the box is for good: say so, with a way out.
  const seedBox = document.getElementById("seed");
  function updateSeedNote() {
    document.getElementById("seed-note").style.display =
      currentSeed() === null ? "none" : "";
  }
  for (const kind of ["input", "change"]) seedBox.addEventListener(kind, updateSeedNote);
  document.getElementById("btn-random").addEventListener("click", () => {
    seedBox.value = "";
    updateSeedNote();
  });
  updateSeedNote();                    // a browser may have kept what was in it

  const examples = document.getElementById("examples");
  examples.addEventListener("change", () => {
    const link = examples.value;
    examples.selectedIndex = 0;                  // so it can be chosen again
    if (!link) return;
    if (location.hash === link) openLink(); else location.hash = link;
  });

  // Put a link's settings into the controls. Throws if any of them is missing
  // or out of range: a link that cannot be honoured exactly must not draw
  // something close to it.
  function applyLink(hash) {
    const q = new URLSearchParams(hash.slice(1));
    const get = (k) => {
      if (!q.has(k)) throw new Error(`${k} is missing`);
      return q.get(k);
    };
    const set = (el, value, name) => {
      if (el.type === "range") {
        if (!/^[\d.]+(e-?\d+)?$/i.test(value))
          throw new Error(`${name} is not a number`);
        if (!setSlider(el, Number(value)))
          throw new Error(`${name} = ${value} is outside the range allowed here`);
      } else el.value = value;
    };
    if (!(q.get("draw") === "grown" ? ["2", "3", "4", "5", "6"]
          : ["1", "2"]).includes(get("v")))
      throw new Error("it was made by a newer version of this page");
    const model = get("model");
    if (!["dwbc", "boundary", "domain", "stochastic"].includes(model))
      throw new Error("the model is unknown");
    if (!/^\d{1,16}$/.test(get("seed")) ||
        !Number.isSafeInteger(Number(get("seed"))))
      throw new Error("the seed is not a whole number");
    const average = q.has("average") ? get("average") : null;
    if (average !== null && !(/^\d+$/.test(average) && Number(average) >= 2 &&
                              Number(average) <= 10000))
      throw new Error("the number of samples must be from 2 to 10000");

    set(nSlider, get("n"), "n");
    if (model === "stochastic") {
      set(sb1, get("b1"), "b1");
      set(sb2, get("b2"), "b2");
    } else {
      const w = Object.fromEntries(["a1", "a2", "b1", "b2", "c1", "c2"]
        .map(k => [k, get(k)]));
      symmetricCheck.checked =
        w.a1 === w.a2 && w.b1 === w.b2 && w.c1 === w.c2;
      for (const [k, slider, out] of [
        ["a1", a1Slider, a1Out], ["a2", a2Slider, a2Out],
        ["b1", b1Slider, b1Out], ["b2", b2Slider, b2Out],
        ["c1", c1Slider, c1Out], ["c2", c2Slider, c2Out]]) {
        set(slider, w[k], k);
        out.textContent = weightText(slider.value);
      }
    }
    if (model === "boundary") {
      document.getElementById("bnd-preset").value = "custom";
      for (const k of ["top", "right", "bottom", "left"])
        document.getElementById(`bnd-${k}`).value = get(k);
    }
    if (model === "domain") {
      const bits = get("blocks");
      if (!/^[01]{9}$/.test(bits)) throw new Error("the blocks are malformed");
      document.getElementById("dom-xcuts").value = get("x");
      document.getElementById("dom-ycuts").value = get("y");
      const buttons = document.getElementById("domain-grid").children;
      for (let u = 0; u < 3; u++)
        for (let v = 0; v < 3; v++) {
          DOMAIN_I[u][v] = Number(bits[3 * u + v]);
          buttons[3 * v + u].setAttribute("aria-pressed",
                                          DOMAIN_I[u][v] ? "true" : "false");
        }
    }
    seedBox.value = get("seed");
    if (average !== null) {
      averageCount.value = average;
      averageKind.value = ["runs", "grown"].includes(q.get("draw"))
        ? q.get("draw") : "exact";
    }
    nOut.textContent = nSlider.value;
    modelSel.value = model;
    return average !== null ? "btn-average"
      : q.get("draw") === "fluctuations" ? "btn-fluct"
      : q.get("draw") === "grown" ? "btn-grow"
      : model === "domain" ? "btn-domain"
      : model === "stochastic" ? "btn-stoch" : "btn-exact";
  }

  async function openLink() {
    if (location.hash.length < 2) return;
    openingLink = true;
    let failed = null;
    try {
      bumpParams();                       // ends whatever is being drawn
      while (exactInFlight || busy) await new Promise(r => setTimeout(r, 20));
      const button = applyLink(location.hash);
      cancelPendingRebuild();
      updateModelUI();
      if (!isStochastic() && !isDomain()) localInit();
      updateDeltaDisplay();
      if (boundary.error) throw new Error(boundary.error);
      const el = document.getElementById(button);
      const hash = location.hash, q = new URLSearchParams(hash.slice(1));
      if (el.disabled || (q.get("draw") === "grown" && !canGrowHere()))
        throw new Error(q.get("draw") === "grown" && localModule !== null
          ? "approximate samples are for \u0394 from \u22124 to 0.9; below \u22124 " +
            "they used to be drawn, and were wrong"
          : "this browser cannot draw it here");
      olderProgram = q.get("v") === "1";
      if (q.get("draw") === "grown") grownProgram = Number(q.get("v"));
      el.click();
      (async () => {
        while (exactInFlight || busy) await new Promise(r => setTimeout(r, 5));
        olderProgram = false;                // it was for this picture only
        grownProgram = GROWN;
        if (namesPicture(hash)) applyView(hash);
        // So was its seed. Left in the box, it would have every sample asked for
        // from now on be this one again.
        if (seedBox.value === q.get("seed")) seedBox.value = "";
        updateSeedNote();
      })();
    } catch (e) {
      olderProgram = false;
      grownProgram = GROWN;
      failed = e.message;
      localInit();
    }
    openingLink = false;
    if (failed !== null) {
      history.replaceState(null, "", location.pathname + location.search);
      exactInfo.textContent = `this link could not be opened: ${failed}`;
    }
  }

  // What a visitor sees first is a sample, not the state the chain starts
  // from. Only when this browser can draw it, so that opening the page costs
  // the server nothing, and only if nothing has been touched meanwhile.
  // ?blank opens the page without it.
  let touched = false;
  for (const kind of ["pointerdown", "keydown", "input", "change", "click"])
    document.addEventListener(kind, () => { touched = true; },
                              { capture: true, once: true });

  function openingSample() {
    if (touched || shownFromLink || localModule === null || exactInFlight ||
        new URLSearchParams(location.search).has("blank") ||
        isStochastic() || isDomain() || !runsHere(currentWeights(),
                                                  parseInt(nSlider.value, 10)))
      return;
    btnExact.click();
  }

  function sameWeights(u, v) {
    return Object.keys(u).every(k => u[k] === v[k]);
  }

  function updateShownNote() {
    const el = document.getElementById("shown-info");
    if (!el || !shown) return;
    const w = shown.weights, t = weightText;
    const params = shown.model === "stochastic"
      ? `b\u2081=${w.b1}, b\u2082=${w.b2}`
      : (w.a1 === w.a2 && w.b1 === w.b2 && w.c1 === w.c2)
        ? `a=${t(w.a1)}, b=${t(w.b1)}, c=${t(w.c1)}`
        : `a=${t(w.a1)}/${t(w.a2)}, b=${t(w.b1)}/${t(w.b2)}, ` +
          `c=${t(w.c1)}/${t(w.c2)}`;
    let text = `picture: n=${lastFrame ? lastFrame.n : "?"}, ${params}, ` +
               `seed ${shown.seed}` +
               (shown.average ? `, ${shown.average} ` +
                 `${shown.approximate ? "APPROXIMATE" : "exact"} samples` +
                 (shown.runs ? ` in ${shown.runs} runs` : "")
                : shown.approximate ? ", APPROXIMATE"
                : shown.method ? ", exact" : ", Markov chain");
    // A running chain picks new weights up on its next step; a still picture
    // does not, and must not look as though it had.
    if (shown.model === squareModel().model && !playing && !isStochastic() &&
        !isDomain() &&
        !sameWeights(w, currentWeights()))
      text += ". The sliders have moved since it was drawn.";
    el.textContent = text;
  }

  function exportHeader(frame, what) {
    // Self-describing exports.
    //
    // The two models write their height functions in DIFFERENT conventions
    // -- DWBC steps by +-1 between neighbouring sites, the stochastic model
    // by 0 or -1 -- and both landed in a file called
    // vertsix_heights_n<N>.txt with nothing in it to say which. Reading one
    // with the other's rule produces a plausible-looking lattice of wrong
    // vertex types rather than an error: applying the DWBC face rule to a
    // stochastic height export disagreed with that same sample's type
    // export at 105 of 144 faces. These are the files someone puts in a
    // paper, so they should carry their own provenance.
    //
    // Every line is prefixed with '#', which numpy.loadtxt skips by default,
    // so the files still load exactly as before.
    const n = frame.n;
    const lines = [];
    lines.push(`vertsix ${what} export, n = ${n}`);
    lines.push(...describeShown());
    if (what === "height function") {
      lines.push(`layout: ${n + 1} x ${n + 1} integers, row i from the TOP of ` +
                 "the picture, tab separated");
      lines.push(shown.model === "stochastic"
        ? "convention: neighbouring values differ by 0 or -1 (stochastic)"
        : "convention: neighbouring values differ by +1 or -1" +
          (shown.model === "dwbc" ? " (DWBC)" : ""));
      lines.push("note: the two models use DIFFERENT height conventions; " +
                 "the face rule for one does not apply to the other");
      if (shown.model === "domain") {
        lines.push("blank = lattice corner outside the domain (not a height); " +
                   "numpy.loadtxt will not read a table with blanks -- use " +
                   "genfromtxt, which gives nan there");
      }
    } else {
      lines.push(`layout: ${n} x ${n} codes, row i from the TOP of the ` +
                 "picture, tab separated");
      lines.push("codes: 1=a1 2=a2 3=b1 4=b2 5=c1 6=c2 " +
                 "(Gorin-Kenyon convention; b1 is the horizontal " +
                 "through-vertex), 0 = not a legal vertex, blank = outside " +
                 "the domain");
    }
    return lines.map(l => `# ${l}`).join("\n") + "\n";
  }

  // Whether lattice CORNER (i,j) belongs to the model. inDomain is defined on
  // faces, and a corner belongs iff at least one of the up-to-four faces
  // around it does -- the same rule as domains.corner_mask on the server.
  function cornerInDomain(frame, i, j) {
    if (!frame.inDomain) return true;
    const n = frame.n;
    for (const [a, b] of [[i - 1, j - 1], [i - 1, j], [i, j - 1], [i, j]]) {
      if (a >= 0 && a < n && b >= 0 && b < n && frame.inDomain(a, b)) return true;
    }
    return false;
  }

  function heightsAsText(frame) {
    // (N+1)x(N+1) integer table, tab separated -- loads with numpy.loadtxt.
    //
    // Corners outside the domain are written BLANK, as typesAsText already
    // does for faces. They used to be written as plain numbers: the server
    // leaves 0 there, which on a general domain is inside the real height
    // range (0 to 6 on the staircase), so 12 of the 49 entries -- 24% of the
    // table -- were indistinguishable from measurements and nothing in the
    // header said so. The type export in this same file has always marked
    // them and documented the marker; this is that file's own convention
    // applied where it was missing, and exactly the per-call-site divergence
    // the faceBits comment above warns about.
    const n = frame.n, rows = [];
    for (let i = 0; i <= n; i++) {
      const row = [];
      for (let j = 0; j <= n; j++) {
        row.push(cornerInDomain(frame, i, j) ? frame.get(i, j) : "");
      }
      rows.push(row.join("\t"));
    }
    return exportHeader(frame, "height function") + rows.join("\n") + "\n";
  }

  const TYPE_CODE = { a1: 1, a2: 2, b1: 3, b2: 4, c1: 5, c2: 6 };

  function typesAsText(frame) {
    // NxN table of 1..6 = a1,a2,b1,b2,c1,c2; 0 marks a face that is not a
    // legal vertex type, which should never occur.
    //
    // This goes through the same shared edge bits as the views. It used to
    // classify raw heights, which is valid only under DWBC -- exporting a
    // stochastic sample wrote the same two-type garbage the coloured view
    // was showing, except into a file, where it looks authoritative.
    const n = frame.n, rows = [];
    for (let i = 0; i < n; i++) {
      const row = [];
      for (let j = 0; j < n; j++) {
        const fb = faceBits(frame, i, j);
        if (fb === null) { row.push(""); continue; }   // outside the domain
        const t = classifyBits(fb.l, fb.t, fb.b, fb.r);
        row.push(t === "invalid" ? 0 : TYPE_CODE[t]);
      }
      rows.push(row.join("\t"));
    }
    return exportHeader(frame, "vertex types") + rows.join("\n") + "\n";
  }

  // The limiting edge of the frozen corners, for the picture on screen: its
  // weights, not the sliders'. Known for domain wall only.
  const arcticCheck = document.getElementById("arctic-check");
  const arcticNote = document.getElementById("arctic-note");
  const ARCTIC_STROKES = [["#000000", 4], ["#ff4fd8", 1.8]];

  function arcticShown() {
    arcticNote.textContent = "";
    if (!arcticCheck.checked || !shown) return null;
    if (shown.model !== "dwbc") {
      arcticNote.textContent = "known only for domain wall boundary conditions";
      return null;
    }
    const curve = arcticCurve(shown.weights);
    if (!curve)
      arcticNote.textContent = "there is none at \u0394 \u2265 1";
    return curve;
  }
  arcticCheck.addEventListener("change", () => draw());

  // --- a cross section: the height along a line through the picture

  const sectionCheck = document.getElementById("section-check");
  const sectionLine = document.getElementById("section-line");
  const sectionAt = document.getElementById("section-at");
  const sectionPlot = document.getElementById("section-plot");
  const sectionNote = document.getElementById("section-note");

  // The line asked for: where point t = 0 .. n of it is, as [row, column].
  function section() {
    if (!sectionCheck.checked || !lastFrame) return null;
    const n = lastFrame.n, at = Math.round(n * sectionAt.value / 100);
    return {
      row: { at: t => [at, t], name: `row ${at}` },
      column: { at: t => [t, at], name: `column ${at}` },
      down: { at: t => [t, t], name: "diagonal from top left" },
      up: { at: t => [n - t, t], name: "diagonal from bottom left" },
    }[sectionLine.value];
  }

  // Its values: [t, row, column, height], and after an average the mean and
  // the standard deviation of a single sample there. null outside a domain.
  function sectionValues(cut) {
    const n = lastFrame.n;
    return Array.from({ length: n + 1 }, (_, t) => {
      const [i, j] = cut.at(t), k = i * (n + 1) + j;
      if (!cornerInDomain(lastFrame, i, j)) return null;
      return [t, i, j, lastFrame.get(i, j), ...(averages
        ? [averages.mean[k], Math.sqrt(averages.variance[k])] : [])];
    });
  }

  function plotSection(cut) {
    document.getElementById("section-box").style.display = cut ? "" : "none";
    if (!cut) return;
    const n = lastFrame.n, values = sectionValues(cut);
    sectionAt.disabled = !/row|column/.test(sectionLine.value);
    const W = 240, H = 130, L = 30, B = 16, T = 6, Rt = 4;
    const inside = values.filter(Boolean);
    const all = inside.flatMap(v => averages
      ? [v[3], v[4] - 2 * v[5], v[4] + 2 * v[5]] : [v[3]]);
    const lo = all.reduce((a, b) => Math.min(a, b), Infinity);
    const hi = all.reduce((a, b) => Math.max(a, b), -Infinity);
    const x = t => (L + (W - L - Rt) * t / n).toFixed(1);
    const y = h => (T + (H - T - B) * (hi - h) / (hi - lo || 1)).toFixed(1);
    // One piece for each stretch inside the domain.
    const runs = [[]];
    for (const v of values)
      if (v) runs[runs.length - 1].push(v); else runs.push([]);
    const line = (f) => runs.filter(r => r.length).map(r =>
      "M" + r.map(v => `${x(v[0])} ${y(f(v))}`).join("L")).join("");
    const band = averages && runs.filter(r => r.length).map(r =>
      "M" + [...r.map(v => `${x(v[0])} ${y(v[4] + 2 * v[5])}`),
             ...r.map(v => `${x(v[0])} ${y(v[4] - 2 * v[5])}`).reverse()]
        .join("L") + "Z").join("");
    const text = (tx, ty, anchor, what) =>
      `<text x="${tx}" y="${ty}" text-anchor="${anchor}">${what}</text>`;
    const tick = h => String(+h.toFixed(1)).replace("-", "\u2212");
    sectionPlot.innerHTML = !inside.length ? "" :
      `<path d="M${L} ${T}V${H - B}H${W - Rt}" class="axis"/>` +
      text(L - 4, T + 7, "end", tick(hi)) + text(L - 4, H - B, "end", tick(lo)) +
      text(L, H - 4, "start", "0") + text(W - Rt, H - 4, "end", `n = ${n}`) +
      (averages ? `<path d="${band}" class="band"/>` : "") +
      `<path d="${line(v => v[3])}" class="sample"/>` +
      (averages ? `<path d="${line(v => v[4])}" class="mean"/>` : "");
    sectionPlot.setAttribute("aria-label", `height along ${cut.name}`);
    sectionNote.textContent = `${cut.name}. ` + (averages
      ? `Orange: one sample. Blue: mean of ${averages.count}, shaded two ` +
        "standard deviations of a single sample either side."
      : "Average over samples to see the mean and the spread.");
  }

  for (const el of [sectionCheck, sectionLine, sectionAt])
    el.addEventListener("input", () => draw());
  sectionPlot.addEventListener("pointermove", (e) => {
    const cut = section();
    if (!cut) return;
    const box = sectionPlot.getBoundingClientRect(), n = lastFrame.n;
    const t = Math.round(((e.clientX - box.left) / box.width * 240 - 30) / 206 * n);
    const v = sectionValues(cut)[Math.max(0, Math.min(n, t))];
    if (v) sectionNote.textContent = `[${v[1]}, ${v[2]}]: height ${v[3]}` +
      (averages ? `, mean ${v[4].toFixed(3)}, s.d. ${v[5].toFixed(3)}` : "");
  });
  document.getElementById("btn-section").addEventListener("click", () => {
    const cut = section();
    if (!cut) return;
    const lines = [`vertsix height along ${cut.name}, n = ${lastFrame.n}`,
                   ...describeShown()];
    if (averages) lines.push(`mean and standard deviation of one sample, ` +
                             `from ${averages.count} ` +
                             `${averages.kind} samples`);
    lines.push("columns: position, row, column, height" +
               (averages ? ", mean, sd" : ""));
    downloadText(`vertsix_section_n${lastFrame.n}.txt`,
      lines.map(l => `# ${l}\n`).join("") +
      sectionValues(cut).filter(Boolean).map(v => v.join("\t")).join("\n") + "\n");
  });

  // --- what is under the pointer, indexed as in the exported tables

  const probe = document.getElementById("hud-probe");
  function showProbe(e) {
    if (surfaceOn()) { probe.textContent = ""; return; }
    const p = cssPos(e), f = lastFrame;
    const X = camera.x + p.x / camera.scale, Y = camera.y + p.y / camera.scale;
    const i = Math.floor(Y), j = Math.floor(X);
    const fb = f && i >= 0 && j >= 0 && i < f.n && j < f.n
      ? faceBits(f, i, j) : null;
    if (!fb) { probe.textContent = ""; return; }
    // the nearest corner of this face, which has a height
    const I = Math.round(Y), J = Math.round(X), k = I * (f.n + 1) + J;
    probe.textContent =
      `vertex [${i}, ${j}] ${classifyBits(fb.l, fb.t, fb.b, fb.r)}` +
      (averages ? `, c density ${averages.cDensity[i * f.n + j].toFixed(3)}` : "") +
      ` \u00b7 height [${I}, ${J}] = ${f.get(I, J)}` +
      (averages ? `, mean ${averages.mean[k].toFixed(3)}, s.d. ` +
                  Math.sqrt(averages.variance[k]).toFixed(3) : "");
  }
  canvas.addEventListener("pointermove", showProbe);
  canvas.addEventListener("pointerdown", showProbe);
  canvas.addEventListener("pointerleave", () => { probe.textContent = ""; });

  // The arctic curve and the line of the cross section, over a picture that is
  // drawn on `to` with a face `s` pixels wide.
  function drawLines(to, n, s, cut) {
    const curve = arcticShown(), wide = to === ctx ? dpr : s * n / 700;
    if (curve) {
      // Dark under light, to be seen on every colour map.
      for (const [colour, width] of ARCTIC_STROKES) {
        to.beginPath();
        curve.forEach(([x, y], k) => to[k ? "lineTo" : "moveTo"](x * n, y * n));
        to.closePath();
        to.strokeStyle = colour;
        to.lineWidth = width * wide / s;
        to.lineJoin = "round";
        to.stroke();
      }
    }
    if (cut) {
      const [i0, j0] = cut.at(0), [i1, j1] = cut.at(n);
      for (const [colour, width] of [["#000000", 3.5], ["#ffffff", 1.3]]) {
        to.beginPath();
        to.moveTo(j0, i0);
        to.lineTo(j1, i1);
        to.strokeStyle = colour;
        to.lineWidth = width * wide / s;
        to.stroke();
      }
    }
  }

  // --- the picture as a surface (surface.js)

  const surfaceCheck = document.getElementById("surface-check");
  const surfaceRelief = document.getElementById("surface-relief");
  const surfaceNote = document.getElementById("surface-note");
  const FROM = { turn: 325, tilt: 50, zoom: 1 };
  const surface = { ...FROM, gl: null, texture: document.createElement("canvas") };
  function surfaceOn() {
    return surfaceCheck.checked && viewMode.value !== "paths" && !!lastFrame;
  }
  // What stands up: the field that the colours show, or else the heights.
  function surfaceField() {
    const mode = viewMode.value, n = lastFrame.n;
    if (mode === "fluct" && fluctFrame) return fluctFrame.get;
    if (mode in AVERAGE_VIEWS && averages && mode !== "avg-c") {
      const field = averages[AVERAGE_VIEWS[mode]];
      return (i, j) => field[i * (n + 1) + j];
    }
    if (mode === "avg-c" && averages) {
      const f = averages.cDensity, at = (i, j) =>
        f[Math.min(n - 1, Math.max(0, i)) * n + Math.min(n - 1, Math.max(0, j))];
      return (i, j) => (at(i, j) + at(i - 1, j) + at(i, j - 1) + at(i - 1, j - 1)) / 4;
    }
    const frame = lastFrame;
    return (i, j) => frame.get(i, j);
  }
  function drawSurface(turned) {
    const n = lastFrame.n;
    if (!surface.gl) {
      try {
        surface.gl = new Surface();
      } catch (e) {
        surfaceCheck.checked = false;
        surfaceCheck.disabled = true;
        surfaceNote.textContent = `Not in this browser: ${e.message}.`;
        return draw();
      }
    }
    if (!turned) {
      buildOffscreen(lastFrame, viewMode.value);
      const t = surface.texture, k = Math.max(1, Math.ceil(1024 / n));
      t.width = t.height = n * k;
      const to = t.getContext("2d"), cut = section();
      to.imageSmoothingEnabled = false;
      to.setTransform(k, 0, 0, k, 0, 0);
      to.drawImage(off, 0, 0, n, n);
      drawLines(to, n, k, cut);
      surface.gl.paint(t);
      const frame = lastFrame;
      surface.gl.shape(n, surfaceField(), (i, j) => faceInDomain(frame, i, j));
      plotSection(cut);
    }
    const { width, height } = canvas;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = "#050607";
    ctx.fillRect(0, 0, width, height);
    ctx.drawImage(surface.gl.draw(width, height,
      { ...surface, relief: Number(surfaceRelief.value) },
      0.7 * surface.zoom * Math.min(width, height)), 0, 0);
    canvas.style.touchAction = "none";
    if (hudZoom) hudZoom.textContent =
      `turned ${Math.round(surface.turn)}\u00b0, tilted ${Math.round(surface.tilt)}\u00b0`;
  }
  function turnSurface(by) {
    if (by.turn) surface.turn = (((surface.turn + by.turn) % 360) + 360) % 360;
    if (by.tilt) surface.tilt = Math.max(0, Math.min(88, surface.tilt + by.tilt));
    if (by.zoom) surface.zoom = Math.max(0.3, Math.min(12, surface.zoom * by.zoom));
    if (surface.gl) drawSurface(true);
  }
  surfaceCheck.addEventListener("change", () => {
    document.getElementById("surface-box").style.display =
      surfaceCheck.checked ? "" : "none";
    if (!surfaceCheck.checked) applyZoomLabel();
    draw();
  });
  surfaceRelief.addEventListener("input", () => turnSurface({}));

  function draw() {
    if (!lastFrame) return;
    const drag = document.getElementById("hud-drag"), does = surfaceOn() ? "turn" : "pan";
    if (drag.textContent !== does) {
      drag.textContent = does;
      applyZoomLabel();
    }
    if (surfaceOn()) {
      try { drawSurface(); } catch (err) { dlog(`DRAW ERROR: ${err.message}`); }
      return;
    }
    const began = performance.now();
    try {
      const n = buildOffscreen(lastFrame, viewMode.value);
      ctx.imageSmoothingEnabled = viewMode.value === "height";
      ctx.imageSmoothingQuality = "high";
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.fillStyle = "#050607";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      drawGrid();
      const s = dpr * camera.scale;
      ctx.setTransform(s, 0, 0, s, -camera.x * s, -camera.y * s);
      ctx.drawImage(off, 0, 0, n, n);
      if (viewMode.value === "paths") drawPaths(lastFrame, s);
      const cut = section();
      drawLines(ctx, n, s, cut);
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      plotSection(cut);
      if (viewMode.value === "paths") {
        ctx.getImageData(0, 0, 1, 1);      // until it is really there
        keepDrawn(performance.now() - began);
      }
    } catch (err) {
      dlog(`DRAW ERROR: ${err.message}`);
    }
  }

  function renderFrame(frame) {
    // Keep the view when the next picture has the size of the last, so that
    // the same region can be compared from sample to sample.
    const sameSize = lastFrame && lastFrame.n === frame.n;
    lastFrame = frame;
    if (!sameSize) fitCamera();
    draw();
  }

  const vertex6Legend = document.getElementById("vertex6-legend");
  viewMode.addEventListener("change", () => {
    vertex6Legend.style.display = viewMode.value === "vertex6" ? "block" : "none";
    draw();
  });

  for (const type of Object.keys(DEFAULT_VERTEX6_COLORS)) {
    const input = document.getElementById(`color-${type}`);
    if (input) {
      input.addEventListener("input", () => {
        VERTEX6_COLORS[type] = hexToRgb(input.value);
        if (viewMode.value === "vertex6") draw();
      });
    }
  }
  const btnResetColors = document.getElementById("btn-reset-colors");
  if (btnResetColors) {
    btnResetColors.addEventListener("click", () => {
      VERTEX6_COLORS = { ...DEFAULT_VERTEX6_COLORS };
      for (const type of Object.keys(DEFAULT_VERTEX6_COLORS)) {
        const input = document.getElementById(`color-${type}`);
        if (input) input.value = rgbToHex(DEFAULT_VERTEX6_COLORS[type]);
      }
      if (viewMode.value === "vertex6") draw();
    });
  }

  function cssPos(e) {
    const rect = canvas.getBoundingClientRect();
    return { x: e.clientX - rect.left, y: e.clientY - rect.top };
  }

  // Several moves of the pointer or the wheel can come in one frame.
  let drawing = false;
  function drawSoon() {
    if (drawing) return;
    drawing = true;
    requestAnimationFrame(() => {
      drawing = false;
      if (!drawMoved()) draw();
    });
  }

  // Lines take long to draw at large n. So while the view moves, what was last
  // drawn is moved, and drawn again as soon as it rests.
  const SLOW = 30;                       // ms
  let drawn = null, rest = null;         // { canvas, frame, camera, dpr }
  function keepDrawn(took) {
    clearTimeout(rest);
    rest = null;
    if (took < SLOW) { drawn = null; return; }
    const copy = drawn ? drawn.canvas : document.createElement("canvas");
    copy.width = canvas.width;
    copy.height = canvas.height;
    copy.getContext("2d").drawImage(canvas, 0, 0);
    drawn = { canvas: copy, frame: lastFrame, camera: { ...camera }, dpr };
  }
  function drawMoved() {
    if (!drawn || drawn.frame !== lastFrame || viewMode.value !== "paths" ||
        surfaceOn() || drawn.dpr !== dpr || drawn.canvas.width !== canvas.width ||
        drawn.canvas.height !== canvas.height) return false;
    const was = drawn.camera, by = camera.scale / was.scale, s = dpr * camera.scale;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = "#050607";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.setTransform(by, 0, 0, by, (was.x - camera.x) * s, (was.y - camera.y) * s);
    ctx.drawImage(drawn.canvas, 0, 0);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    clearTimeout(rest);
    rest = setTimeout(draw, 120);
    return true;
  }

  canvas.addEventListener("wheel", (e) => {
    try {
      e.preventDefault();
      if (surfaceOn()) return turnSurface({ zoom: e.deltaY < 0 ? 1.1 : 1 / 1.1 });
      const p = cssPos(e);
      const worldX = camera.x + p.x / camera.scale;
      const worldY = camera.y + p.y / camera.scale;
      const factor = e.deltaY < 0 ? 1.1 : 1 / 1.1;
      const minScale = baseScale() * 0.2;
      const maxScale = baseScale() * 40;
      const newScale = Math.max(minScale, Math.min(maxScale, camera.scale * factor));
      camera.x = worldX - p.x / newScale;
      camera.y = worldY - p.y / newScale;
      camera.scale = newScale;
      applyZoomLabel();
      drawSoon();
    } catch (err) {
      dlog(`WHEEL ERROR: ${err.message}`);
    }
  }, { passive: false });

  // One pointer drags the picture; two pinch it, holding the point between
  // the fingers still. Whenever a finger lands or lifts, start afresh from
  // the ones that are left, so that the picture never jumps.
  const pointers = new Map();
  let grip = null;

  function takeGrip() {
    const ps = [...pointers.values()].slice(0, 2);
    grip = null;
    if (!ps.length) return;
    const q = ps[1] || ps[0];
    const mid = { x: (ps[0].x + q.x) / 2, y: (ps[0].y + q.y) / 2 };
    grip = { x: camera.x + mid.x / camera.scale,
             y: camera.y + mid.y / camera.scale,
             scale: camera.scale,
             apart: Math.hypot(ps[0].x - q.x, ps[0].y - q.y) };
  }

  function fitted() { return camera.scale <= baseScale() * 1.02; }

  canvas.addEventListener("pointerdown", (e) => {
    pointers.set(e.pointerId, cssPos(e));
    try { canvas.setPointerCapture(e.pointerId); } catch (err) {}
    canvas.classList.add("grabbing");
    takeGrip();
  });

  canvas.addEventListener("pointermove", (e) => {
    if (!pointers.has(e.pointerId)) return;
    const was = pointers.get(e.pointerId);
    const span = () => { const [a, b] = [...pointers.values()];
                         return b ? Math.hypot(a.x - b.x, a.y - b.y) : 0; };
    const apart = span();
    pointers.set(e.pointerId, cssPos(e));
    const [p, q] = [...pointers.values()];
    if (surfaceOn()) {
      const now = pointers.get(e.pointerId);
      return turnSurface(q ? { zoom: apart > 0 ? span() / apart : 1 }
        : { turn: (was.x - now.x) * 0.4, tilt: (was.y - now.y) * 0.4 });
    }
    // One finger on the whole picture is scrolling the page.
    if (!q && e.pointerType === "touch" && fitted()) return;
    const mid = q ? { x: (p.x + q.x) / 2, y: (p.y + q.y) / 2 } : p;
    if (q && grip.apart > 0) {
      const scale = grip.scale * Math.hypot(p.x - q.x, p.y - q.y) / grip.apart;
      camera.scale = Math.max(baseScale(), Math.min(baseScale() * 40, scale));
    }
    camera.x = grip.x - mid.x / camera.scale;
    camera.y = grip.y - mid.y / camera.scale;
    applyZoomLabel();
    drawSoon();
  });

  function endDrag(e) {
    if (!pointers.delete(e.pointerId)) return;
    if (!pointers.size) canvas.classList.remove("grabbing");
    // Pinched all the way out: back to the whole picture, in its place.
    if (e.pointerType === "touch" && fitted()) {
      fitCamera();
      draw();
    }
    takeGrip();
  }
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);
  // Two fingers are ours whatever the browser would do with them.
  for (const type of ["touchstart", "touchmove"])
    canvas.addEventListener(type, (e) => {
      if (e.touches.length > 1 && e.cancelable) e.preventDefault();
    }, { passive: false });
  canvas.addEventListener("dblclick", () => {
    if (surfaceOn()) {
      Object.assign(surface, FROM);
      return turnSurface({});
    }
    fitCamera();
    draw();
  });

  const loadStartTime = Date.now();
  // Floor on how long the loading screen shows, so a fast load does not make
  // it flash. It was 3000 ms, which was pure dead time: measured, the app is
  // ready in ~57 ms, so the screen was holding ~3.3 s -- 58x the actual load
  // -- on every single visit. That directly undercuts the work done on
  // sampling speed, and this tool's first review complaint was that it felt
  // slow. A short floor keeps the animation from flickering without making
  // the tool feel sluggish.
  const MIN_LOADING_MS = 200;

  function hideLoadingScreen() {
    const el = document.getElementById("loading-screen");
    if (!el) return;
    const elapsed = Date.now() - loadStartTime;
    const remaining = Math.max(0, MIN_LOADING_MS - elapsed);
    setTimeout(() => {
      el.classList.add("hidden");
      setTimeout(() => el.remove(), 250);
    }, remaining);
  }

  const isTouchOnly = "ontouchstart" in window && !window.matchMedia("(pointer: fine)").matches;
  if (isTouchOnly) {
    nSlider.value = "40"; nOut.textContent = "40";
    speedSlider.value = "10"; speedOut.textContent = "10";
    dinfo("mobile/touch device detected: reduced default n=40, sweeps=10 for performance");
  }

  function localInit() {
    // Any rebuild of the chain invalidates an exact-sampling request that is
    // still in flight. Bump here rather than in each caller: Reset went
    // unguarded when only the sliders bumped, so pressing Reset during a job
    // left the user with a fresh chain that the finished job then silently
    // replaced -- they asked to start over and got an exact sample instead.
    bumpParams();
    // A reset builds a new chain, so any fluctuation field from earlier
    // samples no longer describes what is on screen. Drop it and leave the
    // view, otherwise the canvas stays frozen on stale data.
    fluctFrame = null;
    arrowFrame = null;
    gapEMA = null;
    lastBadgeUpdate = 0;
    setFluctAvailable(false);
    if (viewMode.value === "fluct") viewMode.value = "height";
    busy = true;
    hudStatus.textContent = "initializing...";
    const n = parseInt(nSlider.value, 10);
    const w = currentWeights();
    try {
      // Honour the seed box here too. The in-browser chain is what the
      // page runs by DEFAULT, and it used to seed itself from the clock and
      // ignore the box entirely -- so the box's own tooltip ("the same seed,
      // n and weights give the same configuration") was false for the path
      // most people see first, and quietly: every run looks fine alone.
      //
      // For a Markov chain the seed fixes the trajectory from this reset, so
      // the same seed, n, weights and number of sweeps reproduce the same
      // state; it cannot undo a different history of slider moves.
      const s0 = currentSeed();
      const localSeed = s0 === null ? (Date.now() & 0xffffffff) : (s0 >>> 0);
      boundary = readBoundary(n);
      if (boundary.error) {
        // Keep the last picture, which still says what it is, but leave no
        // chain that would run under a boundary it does not have.
        sampler = shadow = null;
        hudStatus.textContent = "no such boundary";
        updateDeltaDisplay();
        busy = false;
        hideLoadingScreen();
        return;
      }
      sampler = new SixVertexJS(n, w, localSeed);
      shadow = makeShadow(n, w, localSeed);
      if (boundary.edge) {
        sampler.H.set(boundary.ends.lo);
        shadow.H.set(boundary.ends.hi);
      }
      totalSweeps = 0;
      sweepCount.textContent = totalSweeps;
      hudDevice.textContent = "in-browser (JS)";
      hudStatus.textContent = "ready";
      sampler.seed = localSeed;
      exactInfo.textContent = "";       // described the previous picture
      renderFrame(frameFromSampler(sampler));
      setShown({ ...squareModel(), weights: w, method: null, seed: localSeed,
                 sweeps: 0, retargeted: false,
                 from: "a deterministic starting state" });
      updateDeltaDisplay();
    } catch (err) {
      dlog(`LOCALINIT ERROR: ${err.message}`);
      hudStatus.textContent = "error (see log)";
    }
    busy = false;
    hideLoadingScreen();
  }

  function makeShadow(n, w, baseSeed) {
    // Same weights, opposite extremal start -- and INDEPENDENT randomness.
    // The badge compares the two chains to judge equilibration, so driving
    // them with the same stream would make them agree for the wrong reason
    // and report equilibrium early. companionSeed keeps them apart while
    // staying reproducible when the user has fixed a seed.
    const fallback = (Date.now() ^ 0x5bf03635) & 0xffffffff;
    const sd = baseSeed === undefined || baseSeed === null
      ? fallback : companionSeed(baseSeed);
    const S = new SixVertexJS(n, w, sd);
    // The MAX height function, from sixvertex.js. This used to be a copy of
    // that formula inlined right here -- a fifth copy of it in the project,
    // and the reason extremalHeight's "hi" branch sat unreachable while this
    // file reimplemented it with Math.min. The shared one is checked against
    // the definition and against both Python copies in the suite; a private
    // copy here was checked against nothing.
    S.H = extremalHeight(n, "hi");
    return S;
  }

  // The density of THROUGH-vertices (b1 horizontal, b2 vertical), which is
  // (l,t,b,r) = (1,0,0,1) and (0,1,1,0). This was called cFraction and the
  // badge below called it "c-vertex density", which was wrong twice over --
  // those bit patterns are the b vertices in classifyBits above, not the c
  // ones.
  //
  // DO NOT "fix" it to count c-vertices. That is the obvious reading of the
  // old name and it would destroy the diagnostic. The two extremal starting
  // configurations have EXACTLY EQUAL c-density and maximally different
  // b-density:
  //
  //       n      c-density lo / hi      b-density lo / hi
  //      12       0.0833 / 0.0833        0.9167 / 0.0000
  //      24       0.0417 / 0.0417        0.9583 / 0.0000
  //      48       0.0208 / 0.0208        0.9792 / 0.0000
  //
  // so the c-density cannot tell the two chains apart at all. Measured at
  // n=24, uniform weights, two chains from opposite extremes: the gap in
  // b-density runs 0.91, 0.79, 0.67, 0.49, 0.36, 0.125 at 1, 5, 20, 50, 100,
  // 200 sweeps and only falls under the threshold near 400, while the gap in
  // c-density is 0.017 after ONE sweep -- already inside its own equilibrium
  // fluctuation. A badge built on the c-density would report "equilibrated"
  // from the worst possible starting state.
  function bFraction({ n, H }) {
    // One diagonal of a b vertex has equal heights and the other does not:
    // the falling one, tl = br, tr != bl.
    const size = n + 1;
    let cc = 0;
    for (let i = 0; i < n; i++)
      for (let k = i * size, end = k + n; k < end; k++)
        cc += (H[k] === H[k + size + 1]) & (H[k + 1] !== H[k + size]);
    return cc / (n * n);
  }

  // Smoothed gap and a throttle. Both are needed: the comparison is between
  // two SINGLE samples, so the instantaneous gap is noisy, and it was being
  // re-evaluated every animation frame -- at small n the badge flickered
  // between the two messages several times a second.
  let gapEMA = null;
  let lastBadgeUpdate = 0;

  function updateMixingBadge() {
    const el = document.getElementById("mixing-badge");
    if (!el) return;
    // The badge compares two Markov chains. The stochastic model has no chain
    // at all -- one sweep gives an exact sample -- so the diagnostic is
    // meaningless there and must not linger from an earlier DWBC run.
    if (isStochastic()) { el.style.display = "none"; return; }
    if (!sampler || !shadow) return;
    if (totalSweeps < 200) { el.style.display = "none"; return; }

    const gap = Math.abs(bFraction(sampler) - bFraction(shadow));
    // exponential moving average: one sample of the gap says little
    gapEMA = gapEMA === null ? gap : 0.9 * gapEMA + 0.1 * gap;

    const now = Date.now();
    if (now - lastBadgeUpdate < 600) return;      // do not repaint every frame
    lastBadgeUpdate = now;

    // The gap between two independent samples fluctuates on the scale of the
    // observable's own standard error, which falls like 1/n. A fixed cutoff
    // therefore fires constantly at small n (at n=11 the fraction moves in
    // steps of 1/121, already 0.008) and is too loose at large n. Scale it,
    // with a floor so it never becomes hair-trigger.
    //
    // Measured at equilibrium, the b-density's standard deviation is about
    // 2.5x the c-density's, so the GAP between two independent chains has sd
    // sqrt(2) times that. Measured directly:
    //
    //      n     tol      equilibrium gap sd    tol/sd    gap at 1 sweep
    //     12    0.2083         0.0839            2.5x         0.750
    //     16    0.1562         0.0529            3.0x         0.844
    //     24    0.1042         0.0553            1.9x         0.906
    //     32    0.0781         0.0316            2.5x         0.930
    //
    // so tol sits 1.9x to 3.0x above the equilibrium gap -- loose enough not
    // to false-alarm -- while the cold-start gap is 0.75 to 0.93, an order of
    // magnitude clear of it, and stays above tol for hundreds of sweeps.
    const n = sampler.n;
    const tol = Math.max(0.02, 2.5 / n);

    el.style.display = "block";
    if (gapEMA > tol) {
      el.textContent =
        `NOT EQUILIBRATED - a second chain started from the opposite corner ` +
        `disagrees by ${gapEMA.toFixed(3)} in through-vertex (b) density ` +
        `(averaged; ` +
        `threshold ${tol.toFixed(3)} at this size). What is on screen is not ` +
        `yet a sample from the measure; it is where this particular run ` +
        `happens to be stuck.`;
      el.style.color = "#ffb3b3";
      el.style.borderLeft = "3px solid #b03a3a";
    } else {
      el.textContent =
        `two chains from opposite starts agree to ${gapEMA.toFixed(3)} - ` +
        `consistent with equilibrium (necessary, not sufficient)`;
      el.style.color = "#8a7c6c";
      el.style.borderLeft = "3px solid #3a5a3a";
    }
  }

  // The live chain is the same heat bath run by exact.wasm, some thirty times
  // faster than sixvertex.js, which remains for browsers without it. A chain
  // keeps the program it first moved with, so that its seed and the number of
  // sweeps still name its state.
  let chainModule = null, liveChains = [];
  localReady.then(async () => {
    if (localModule)
      chainModule = (await WebAssembly.instantiate(localModule, {})).exports;
  }).catch(() => {});

  function advance(chain, sweeps) {
    if (chain.fast === undefined)
      chain.fast = chainModule !== null && Object.values(chain.w).every(x => x > 0);
    if (!chain.fast) return chain.step(sweeps);
    const x = chainModule, w = chain.w, len = chain.H.length;
    const key = [chain.n, w.a1 * w.a2, w.b1 * w.b2, w.c1 * w.c2];
    if (!liveChains.includes(chain) || key.some((v, k) => v !== chain.live.key[k])) {
      // This chain and one other have a place in the module at a time.
      if (liveChains.length > 1 || liveChains.includes(chain)) {
        x.vt_reset();
        liveChains = [];
      }
      const at = x.vt_live_open(...key), H = x.vt_alloc(2 * len);
      if (!at || !H) {
        x.vt_reset();
        liveChains = [];
        throw new Error("out of memory for the live chain");
      }
      chain.live = { key, at, H };
      liveChains.push(chain);
    }
    const { at, H } = chain.live;
    new Int16Array(x.memory.buffer, H, len).set(chain.H);
    x.vt_live_go(at, H, chain._rngState, chain.made || 0, sweeps);
    chain.H.set(new Int16Array(x.memory.buffer, H, len));
    chain.made = (chain.made || 0) + sweeps;
  }

  function localStep() {
    if (busy || !sampler) return;
    const sweeps = parseInt(speedSlider.value, 10);
    hudStatus.textContent = playing ? "running" : "ready";
    advance(sampler, sweeps);
    totalSweeps += sweeps;
    sweepCount.textContent = totalSweeps;
    if (shadow) advance(shadow, sweeps);
    const now = currentWeights();       // what sampler.w was set to
    const rec = shown.method
      ? { ...squareModel(), weights: shown.weights, method: null, sweeps: 0,
          retargeted: false, seed: sampler.seed,
          from: `the ${shown.approximate ? "approximate" : "exact"} sample ` +
                `with seed ${shown.seed} (${shown.method})` }
      : { ...shown };
    if (!sameWeights(rec.weights, now)) {
      // moved before the first step: the chain simply ran at the new weights
      rec.retargeted = rec.retargeted || rec.sweeps > 0 || !!shown.method;
      rec.weights = now;
    }
    rec.sweeps += sweeps;
    lastFrame = frameFromSampler(sampler);
    setShown(rec);
    if (exactInfo.textContent.startsWith("exact sample"))
      exactInfo.textContent = "";       // no longer what is on screen
    draw();
    updateMixingBadge();
  }

  function loop() {
    if (!playing) return;
    localStep();
    requestAnimationFrame(loop);
  }

  // The picture itself, not the window on it.
  document.getElementById("btn-save-full").addEventListener("click", () => {
    if (!lastFrame) return;
    if (viewMode.value === "paths") {
      exactInfo.textContent = "lattice paths are lines, not squares: save the " +
        "SVG, or zoom and save the PNG";
      return;
    }
    const n = buildOffscreen(lastFrame, viewMode.value);
    const k = Math.max(1, Math.floor(2048 / n)), whole = document.createElement("canvas");
    whole.width = whole.height = k * n;
    const to = whole.getContext("2d");
    to.imageSmoothingEnabled = false;
    to.setTransform(k, 0, 0, k, 0, 0);
    to.drawImage(off, 0, 0, n, n);
    drawLines(to, n, k, null);
    whole.toBlob((blob) => {
      if (blob) downloadBlob(`vertsix_all_n${n}.png`, blob);
      else exactInfo.textContent = "this browser could not make so large a picture";
    });
  });
  const btnSaveHeights = document.getElementById("btn-save-heights");
  if (btnSaveHeights) btnSaveHeights.addEventListener("click", () => {
    if (!lastFrame) return;
    downloadText(`vertsix_heights_n${lastFrame.n}.txt`, heightsAsText(lastFrame));
  });
  const btnSaveTypes = document.getElementById("btn-save-types");
  if (btnSaveTypes) btnSaveTypes.addEventListener("click", () => {
    if (!lastFrame) return;
    downloadText(`vertsix_types_n${lastFrame.n}.txt`, typesAsText(lastFrame));
  });

  btnInit.addEventListener("click", () => {
    playing = false;
    btnPlay.classList.remove("active");
    btnPlay.textContent = "run";
    localInit();
  });

  btnPlay.addEventListener("click", () => {
    playing = !playing;
    btnPlay.classList.toggle("active", playing);
    btnPlay.textContent = playing ? "pause" : "run";
    if (playing) loop();
  });

  btnStep.addEventListener("click", () => {
    if (!playing) localStep();
  });

  async function fetchExactSample(n, w, seedOverride) {
    if (runsHere(w, n)) return drawHere(n, w, seedOverride);

    // One exact sample from the server, with the same poll-failure tolerance
    // as the main handler: a long job is many requests and an isolated bad
    // response must not abandon a computation the server is still running.
    const startRes = await fetch("/api/exact/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        n, a1: w.a1, a2: w.a2, b1: w.b1, b2: w.b2,
        c_up: w.c1, c_down: w.c2,
        seed: seedOverride === undefined ? currentSeed() : seedOverride,
        program: olderProgram ? 1 : 2 }),
    });
    const startData = await startRes.json();
    if (!startData.ok) throw new Error(startData.error || "failed to start");
    const jobId = startData.job_id;

    let waited = 0, fails = 0;
    while (waited < 45 * 60) {
      const interval = pollInterval(waited);
      await new Promise(r => setTimeout(r, interval));
      waited += interval / 1000;
      let st;
      try {
        st = await (await fetch(`/api/exact/status/${jobId}`)).json();
        fails = 0;
      } catch (e) {
        // a proxy hiccup must not abandon a job the server is still running
        if (++fails >= MAX_CONSECUTIVE_FAILURES)
          throw new Error("lost contact with the server");
        continue;
      }
      if (!st.ok) throw new Error(st.error || "status check failed");
      if (st.status === "error") throw new Error(st.error || "sampling failed");
      if (st.status === "done") {
        const frame = frameFromServerData(st.frame);
        frame.info = st.info;
        return frame;
      }
    }
    throw new Error("gave up waiting for the server");
  }

  const btnFluct = document.getElementById("btn-fluct");
  if (btnFluct) btnFluct.addEventListener("click", async () => {
    if (exactInFlight) return;
    const w = currentWeights();
    const n = parseInt(nSlider.value, 10);
    if (!isExactSafe(w, n)) return;
    cancelPendingRebuild();
    exactInFlight = true;
    playing = false;
    btnPlay.classList.remove("active");
    btnPlay.textContent = "run";
    busy = true;
    btnExact.disabled = true; btnFluct.disabled = true;
    const requestedGen = paramGen;
    hudStatus.textContent = "sampling two copies...";
    exactInfo.textContent = "drawing two independent samples...";
    const here = runsHere(w, n);
    if (here) btnStop.style.display = "";
    try {
      const seedA = currentSeed();
      const first = fetchExactSample(n, w, seedA);
      if (!here) await first;           // one at a time on the server
      const [A, B] = await Promise.all(
        [first, fetchExactSample(n, w, companionSeed(seedA))]);
      if (paramGen !== requestedGen) {
        exactInfo.textContent =
          "discarded: the chain was reset or its parameters changed";
        return;
      }
      // (H_A - H_B)/sqrt(2) -- preserves the variance of a single height
      const inv = 1 / Math.SQRT2;
      const size = n + 1;
      const diff = new Float64Array(size * size);
      for (let i = 0; i <= n; i++)
        for (let j = 0; j <= n; j++)
          diff[i * size + j] = (A.get(i, j) - B.get(i, j)) * inv;
      fluctFrame = { n, get: (i, j) => diff[i * size + j] };
      setFluctAvailable(true);
      lastFrame = A;
      sampler = null;
      arrowFrame = null;
      setShown({ ...squareModel(), weights: w, method: methodName(A.info),
                 seed: A.info.seed, seed2: B.info.seed });
      viewMode.value = "fluct";
      const legend = document.getElementById("vertex6-legend");
      if (legend) legend.style.display = "none";
      fitCamera();
      draw();
      let mx = 0;
      for (let k = 0; k < diff.length; k++) mx = Math.max(mx, Math.abs(diff[k]));
      if (mx === 0) {
        // Two independent samples agreeing everywhere is not a fluctuation
        // field; say so rather than showing an empty picture as a result.
        exactInfo.textContent =
          "the two samples came back identical, so the difference is zero " +
          "everywhere. That is not a fluctuation field -- please report it.";
        hudStatus.textContent = "fluctuations unavailable";
        return;
      }
      exactInfo.textContent =
        `height fluctuations: (H1 - H2)/sqrt(2) from two independent exact ` +
        `samples; range +/-${mx.toFixed(2)}`;
      hudStatus.textContent = "fluctuations";
    } catch (err) {
      exactInfo.textContent = err.stopped ? err.message
        : `fluctuation sampling failed: ${err.message}`;
      stopLocal("stopped");             // the other copy, if one failed
      hudStatus.textContent = "ready";
    } finally {
      btnStop.style.display = "none";
      exactInFlight = false;
      busy = false;
      // not simply back on: the model may have no such view
      btnFluct.disabled = isStochastic() || isDomain();
      updateDeltaDisplay();
      catchUpWithSize();
    }
  });

  const modelSel = document.getElementById("model");
  const stochParams = document.getElementById("stoch-params");
  const stochNote = document.getElementById("stochastic-note");
  const sb1 = document.getElementById("sb1"), sb2 = document.getElementById("sb2");

  function updateModelUI() {
    if (!modelSel) return;
    const stoch = modelSel.value === "stochastic";
    const domain = modelSel.value === "domain";
    const domParams = document.getElementById("domain-params");
    const domNote = document.getElementById("domain-note");
    if (domParams) domParams.style.display = domain ? "block" : "none";
    if (domNote) domNote.style.display = domain ? "block" : "none";
    for (const id of ["boundary-params", "boundary-note"])
      document.getElementById(id).style.display =
        isBoundary() ? "block" : "none";

    updateGrowButton();
    if (stochParams) stochParams.style.display = stoch ? "block" : "none";
    if (stochNote) stochNote.style.display = stoch ? "block" : "none";
    const badge = document.getElementById("mixing-badge");
    if (badge && stoch) badge.style.display = "none";

    // "liquid / frozen" marks the sites a local Markov chain can still flip.
    // The stochastic model has no chain, and the server sends an empty mask
    // for it, so that view would render the whole domain as frozen -- a
    // confident wrong picture. Take it off the menu instead.
    // The subtitle names the boundary conditions, so it is wrong for any
    // model but DWBC. It said "domain wall boundary conditions" while a
    // general domain was on screen.
    const sub = document.querySelector(".subtitle");
    if (sub) {
      if (!sub.dataset.dwbc) sub.dataset.dwbc = sub.innerHTML;
      sub.innerHTML = domain
        ? "six-vertex height-function sampler \u00b7 general domain (Gorin\u2013Kenyon)"
        : stoch
        ? "six-vertex height-function sampler \u00b7 stochastic, free exit"
        : isBoundary()
        ? "six-vertex height-function sampler \u00b7 fixed boundary conditions"
        : sub.dataset.dwbc;
    }

    // "liquid / frozen" marks the sites a local Markov chain can still flip.
    // Neither the stochastic model nor a general domain has such a mask --
    // the server sends an empty one for both -- so this view would paint the
    // entire configuration as frozen: a confident wrong picture, which is
    // exactly the failure this view was taken off the menu for once already.
    // The domain case was missed when that model was added, and was caught by
    // actually stepping a browser through every model in every view.
    const activeOpt = document.querySelector('#viewmode option[value="active"]');
    const noMask = stoch || domain;
    if (activeOpt) {
      activeOpt.disabled = noMask;
      activeOpt.textContent = noMask
        ? "liquid / frozen (DWBC only)"
        : "liquid / frozen";
    }
    if (noMask && viewMode.value === "active") viewMode.value = "paths";
    // The DWBC controls drive a different model with different boundary
    // conditions. Disable rather than hide them: leaving them clickable would
    // invite a silent mismatch, but hiding them makes the tool look like it
    // lost features. Disabled with a reason is the honest middle.
    for (const id of ["btn-init", "btn-play", "btn-step",
                      "btn-exact", "btn-fluct", "btn-average"]) {
      const el = document.getElementById(id);
      if (!el) continue;
      el.style.display = "";
      if (el.dataset.title === undefined) el.dataset.title = el.title;
      if (stoch && id !== "btn-average") {
        el.disabled = true;
        el.title = "This control drives the DWBC model. The stochastic model " +
                   "has free-exit boundary conditions and is sampled in one " +
                   "sweep, so there is no chain to run and no separate exact " +
                   "step. Switch the model selector back to use it.";
      } else if (domain && id !== "btn-average") {
        // The in-browser Markov chain runs on a full square. Let loose on a
        // general domain it would flip sites OUTSIDE the region and silently
        // produce configurations that are not in the model, so the chain
        // controls are off; this model has its own exact sampler.
        //
        // This case belongs HERE rather than in a second loop over the same
        // buttons: an earlier version added one, and this block's `else`
        // promptly re-enabled everything it had just disabled.
        el.disabled = true;
        el.title = "General domains are sampled by exact CFTP. " +
                   "Use \u201csample (exact)\u201d in the domain panel.";
      } else {
        el.title = el.dataset.title;
        if (!["btn-exact", "btn-fluct", "btn-average"].includes(id))
          el.disabled = false;
      }
    }
    if (!stoch) {
      // A stochastic sample clears the live chain (different model, different
      // boundary conditions), so switching back must rebuild it -- otherwise
      // Run is silently dead, exactly as it was after an exact sample once.
      // The square's two models have different boundaries, so a chain of one
      // cannot carry on as the other. Nor can one of another size: a link to
      // a domain sets the size, and may be left before it has drawn anything.
      if (!sampler || (!domain && (shown.model !== modelSel.value ||
                                   sampler.n !== Number(nSlider.value))))
        localInit();
      updateDeltaDisplay();
    }
    if (stoch && sb1 && sb2) {
      updateAverageButton();
      const b1 = parseFloat(sb1.value), b2 = parseFloat(sb2.value);
      const d = (b1 + b2) / (2 * Math.sqrt(b1 * b2));
      document.getElementById("sb1-out").textContent = weightText(b1);
      document.getElementById("sb2-out").textContent = weightText(b2);
      // AM-GM gives d >= 1 always, with equality exactly at b1 = b2, so the
      // label cannot be a constant: at equal sliders this is the boundary,
      // not the ferroelectric phase.
      const dReg = d > 1 + 1e-9
        ? "ferroelectric"
        : "boundary (b\u2081 = b\u2082)";
      document.getElementById("stoch-delta").textContent =
        `\u0394 = ${d.toFixed(3)} \u00b7 ${dReg}`;
    }
  }

  // ---------------------------------------------------------------- domains
  // Gorin-Kenyon domains, k = l = 3 (arXiv:2408.14446 Section 2.1).
  const DOMAIN_I = [[1, 1, 1], [0, 1, 1], [0, 0, 1]];   // a staircase to start

  function buildDomainGrid() {
    const grid = document.getElementById("domain-grid");
    if (!grid || grid.dataset.built) return;
    grid.dataset.built = "1";
    // Rendered row-major as the user sees the domain: row v, column u. The
    // server takes I indexed [column block][row block], so the transpose
    // happens once, at the request, and is noted there.
    for (let v = 0; v < 3; v++) {
      for (let u = 0; u < 3; u++) {
        const b = document.createElement("button");
        b.type = "button";
        b.setAttribute("aria-pressed", DOMAIN_I[u][v] ? "true" : "false");
        b.setAttribute("aria-label", `block row ${v + 1}, column ${u + 1}`);
        b.addEventListener("click", () => {
          DOMAIN_I[u][v] = DOMAIN_I[u][v] ? 0 : 1;
          b.setAttribute("aria-pressed", DOMAIN_I[u][v] ? "true" : "false");
          // Changing the blocks changes the DOMAIN, so a sample already in
          // flight is for a different region. Without this bump (and the
          // generation check where the result lands) the finished job drew
          // the old domain's configuration underneath the new grid, with
          // the old coupling window printed beside it.
          bumpParams();
        });
        grid.appendChild(b);
      }
    }
  }

  function parseCuts(text, n, label) {
    const parts = String(text || "").split(/[,\s]+/).filter(Boolean).map(Number);
    if (parts.length !== 2 || parts.some(v => !Number.isInteger(v))) {
      throw new Error(`${label} needs exactly two whole numbers, e.g. "${Math.round(n / 3)}, ${Math.round(2 * n / 3)}"`);
    }
    if (!(0 < parts[0] && parts[0] < parts[1] && parts[1] < n)) {
      throw new Error(`${label} must satisfy 0 < ${parts[0]} < ${parts[1]} < ${n}`);
    }
    return parts;
  }

  // Left blank, the cuts are not at thirds: with equal cuts the staircase the
  // page starts with comes apart into three separate domain wall squares.
  function readCuts(n) {
    const at = q => Math.floor(q * n / 4 + 0.5);
    return [["dom-xcuts", at(2), at(3), "column cuts"],
            ["dom-ycuts", at(1), at(2), "row cuts"]].map(([id, a, b, label]) =>
      parseCuts(document.getElementById(id).value || `${a},${b}`, n, label));
  }

  // The domain the controls describe, or an Error saying what is wrong.
  function readDomain(n) {
    const [xc, yc] = readCuts(n);
    const blocks = DOMAIN_I.map(r => [...r]);
    return { xc, yc, blocks, region: domainRegion(n, xc, yc, blocks) };
  }

  function acceptDomain(frame, w, d, average) {
    sampler = null;
    arrowFrame = null;
    renderFrame(frame);
    setShown({ model: "domain", weights: w, method: methodName(frame.info),
               seed: frame.info.seed, xCuts: d.xc, yCuts: d.yc, I: d.blocks,
               average });
  }

  async function sampleDomainHere(n, w, xc, yc, blocks) {
    const requestedGen = paramGen;
    const btn = document.getElementById("btn-domain");
    const msg = document.getElementById("domain-msg");
    const A = w.a1 * w.a2, B = w.b1 * w.b2, C = w.c1 * w.c2;
    let region;
    try {
      if (n > LOCAL_MAX_CFTP_N)
        throw new Error(`n must be at most ${LOCAL_MAX_CFTP_N} for a domain`);
      if (!domainWeightsOk(w))
        throw new Error(`CFTP needs c1c2 >= a1a2 and c1c2 >= b1b2 (here ` +
          `A=${+A.toFixed(4)}, B=${+B.toFixed(4)}, C=${+C.toFixed(4)}), and ` +
          `no other exact method here covers a general domain`);
      region = domainRegion(n, xc, yc, blocks);
    } catch (e) {
      msg.textContent = e.message;
      return;
    }
    exactInFlight = busy = true;
    btn.disabled = true;
    btnStop.style.display = "";
    msg.textContent = "sampling\u2026";
    hudStatus.textContent = "exact sampling (this browser)...";
    try {
      const frame = await drawHere(n, w, currentSeed(), (p) => {
        msg.textContent = `sampling\u2026 ${Math.floor(100 * p.done / p.T)}%` +
          (p.attempts > 1 ? ` of attempt ${p.attempts}` : "");
      }, region);
      if (paramGen !== requestedGen) return;     // unreachable: bump ends it
      acceptDomain(frame, w, { xc, yc, blocks });
      exactInfo.textContent = "";
      msg.textContent =
        `exact sample (CFTP, coalesced after ${frame.info.sweeps} sweeps)`;
    } catch (e) {
      msg.textContent = e.message;
    } finally {
      exactInFlight = busy = false;
      btn.disabled = false;
      btnStop.style.display = "none";
      hudStatus.textContent = "ready";
      updateDeltaDisplay();
    }
  }

  function domainWeightsOk(w) {
    const A = w.a1 * w.a2, B = w.b1 * w.b2, C = w.c1 * w.c2;
    const eps = 1e-12 * Math.max(A, B, C);
    return C >= A - eps && C >= B - eps;
  }

  async function sampleDomain() {
    cancelPendingRebuild();
    const btn = document.getElementById("btn-domain");
    const msg = document.getElementById("domain-msg");
    const n = parseInt(nSlider.value, 10);
    const w = currentWeights();
    let xc, yc;
    try {
      [xc, yc] = readCuts(n);
    } catch (e) {
      msg.textContent = e.message;
      return;
    }
    // Snapshot the parameter generation, as both exact handlers do, so a
    // result that lands after the domain or the weights moved is discarded
    // rather than drawn under controls it does not belong to.
    const requestedGen = paramGen;
    const blocks = DOMAIN_I.map(r => [...r]);
    if (localModule !== null) {
      if (exactInFlight) return;
      await sampleDomainHere(n, w, xc, yc, blocks);
      return;
    }
    if (btn) btn.disabled = true;
    msg.textContent = "sampling\u2026";
    hudStatus.textContent = "exact sampling";
    try {
      const start = await fetch("/api/domain/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          n, c_up: w.c1, c_down: w.c2, a1: w.a1, a2: w.a2, b1: w.b1, b2: w.b2,
          x_cuts: xc, y_cuts: yc, I: DOMAIN_I,
          // same omission as the DWBC button: the server has always accepted
          // a seed on this endpoint, the client just never sent one
          seed: currentSeed(), program: olderProgram ? 1 : 2,
        }),
      });
      const sd = await start.json();
      if (!sd.ok) { msg.textContent = sd.error; return; }
      for (let waited = 0; waited < 45 * 60;) {
        const interval = pollInterval(waited);
        await new Promise(r => setTimeout(r, interval));
        waited += interval / 1000;
        const st = await (await fetch(`/api/exact/status/${sd.job_id}`)).json();
        if (!st.ok) { msg.textContent = `status check failed: ${st.error}`; return; }
        if (st.status === "running") {
          msg.textContent = st.last_T ? `coupling window ${st.last_T}\u2026` : "sampling\u2026";
          continue;
        }
        if (st.status === "error") { msg.textContent = st.error; return; }
        // Render the SERVER frame directly. Routing it through the local
        // sampler, as the DWBC exact path does, would drop the domain mask
        // (frames built from the in-browser chain are full squares) and the
        // region would silently render as the whole square again.
        if (paramGen !== requestedGen) {
          // The domain or the weights moved while this ran. The two exact
          // handlers have always checked this; this one did not, so the
          // result of a job started on one domain was rendered under
          // whatever the controls showed when it landed.
          msg.textContent =
            "discarded: the domain or its weights changed while this " +
            "sample was being drawn";
          return;
        }
        const f = frameFromServerData(st.frame);
        const inf = st.info || {};
        sampler = null;
        arrowFrame = null;
        renderFrame(f);
        setShown({ model: "domain", weights: w, method: methodName(inf),
                   seed: inf.seed, xCuts: xc, yCuts: yc, I: blocks });
        msg.textContent = `exact sample (CFTP, coupling window ${inf.T})`;
        return;
      }
      msg.textContent = "gave up waiting for the server";
    } catch (e) {
      msg.textContent = `request failed: ${e.message}`;
    } finally {
      if (btn) btn.disabled = false;
      hudStatus.textContent = "ready";
    }
  }

  if (modelSel) modelSel.addEventListener("change", () => {
    bumpParams();              // a sample of the previous model is not wanted
    updateModelUI();
  });

  // --- boundary conditions typed in by hand --------------------------------
  const BOUNDARY_PRESETS = {
    flat: ["0, 0", "0, 0", "0, 0", "0, 0"],
    half: ["0, 1/2", "1/2, 0", "1/2, 0", "0, 1/2"],
    steps: ["0, 0, 1/3, 1/3", "1/3, 1/3, 0, 0", "1/3, 1/3, 0, 0",
            "0, 0, 1/3, 1/3"],
    corner: ["0, 1/2, 1/2", "1/2, 0", "0, 1/2, 0", "0, 1/2, 0"],
    wall: ["0, 1", "1, 0", "1, 0", "0, 1"],
  };
  {
    const preset = document.getElementById("bnd-preset");
    const inputs = ["top", "right", "bottom", "left"]
      .map(k => document.getElementById(`bnd-${k}`));
    let timer = null;
    const rebuild = () => { if (isBoundary()) localInit(); };
    preset.addEventListener("change", () => {
      const v = BOUNDARY_PRESETS[preset.value];
      if (!v) return;
      inputs.forEach((el, k) => { el.value = v[k]; });
      rebuild();
    });
    for (const el of inputs) el.addEventListener("input", () => {
      preset.value = "custom";
      bumpParams();
      clearTimeout(timer);
      timer = setTimeout(rebuild, 300);
    });
  }
  buildDomainGrid();
  for (const id of ["dom-xcuts", "dom-ycuts"])
    document.getElementById(id).addEventListener("input", bumpParams);
  {
    const db = document.getElementById("btn-domain");
    if (db) db.addEventListener("click", sampleDomain);
  }
  for (const s of [sb1, sb2]) s.addEventListener("input", () => {
    bumpParams();              // a sample at the old value is not wanted
    updateModelUI();
  });
  updateModelUI();

  // One drawn here. arrows: h and v, as the worker gives them.
  function acceptStochastic(frame, arrows, { b1, b2 }, average) {
    frame.getActive = () => false;            // no chain, so nothing can flip
    showStochastic(frame, arrows, { b1, b2, seed: frame.info.seed,
      delta: (b1 + b2) / (2 * Math.sqrt(b1 * b2)) }, "in this browser", average);
  }

  const btnStoch = document.getElementById("btn-stoch");
  if (btnStoch) btnStoch.addEventListener("click", async () => {
    if (busy) return;
    cancelPendingRebuild();
    busy = true; btnStoch.disabled = true;
    hudStatus.textContent = "sampling (stochastic)...";
    try {
      if (localModule !== null) {
        const n = parseInt(nSlider.value, 10), requestedGen = paramGen;
        const b1 = parseFloat(sb1.value), b2 = parseFloat(sb2.value);
        const frame = await drawHere(n, { b1, b2 }, currentSeed());
        if (paramGen !== requestedGen) return;
        acceptStochastic(frame, frame.arrows, { b1, b2 });
        return;
      }
      const res = await fetch("/api/stochastic", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          n: parseInt(nSlider.value, 10),
          b1: parseFloat(sb1.value), b2: parseFloat(sb2.value),
          seed: currentSeed() }),
      });
      const data = await res.json();
      if (!data.ok) { exactInfo.textContent = data.error; return; }
      const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
      showStochastic(frameFromServerData(data.frame),
                     { h: bytes(data.frame.h_b64), v: bytes(data.frame.v_b64) },
                     data.info, "server");
    } catch (err) {
      exactInfo.textContent = err.stopped ? `stochastic sample ${err.message}`
        : `stochastic sampling failed: ${err.message}`;
      hudStatus.textContent = "ready";
    } finally {
      busy = false; btnStoch.disabled = false;
    }
  });

  function showStochastic(frame, { h, v }, inf, where, average) {
      lastFrame = frame;
      // The stochastic model's height function steps by 0 or 1, not +-1, so
      // the DWBC face classifier cannot read it. Keep the arrows and draw the
      // paths from those instead.
      const N = frame.n;
      arrowFrame = {
        n: N,
        h: (i, j) => h[i * (N + 1) + j],     // enters (i,j) from the left
        v: (i, j) => v[i * N + j],           // enters (i,j) from below
      };
      sampler = null;
      viewMode.value = "paths";
      fitCamera(); draw();
      setShown({ model: "stochastic", weights: { b1: inf.b1, b2: inf.b2 },
                 method: "one sequential sweep", seed: inf.seed, average });
      exactInfo.textContent =
        `exact stochastic sample (one sweep, no Markov chain) - ` +
        `b1=${inf.b1}, b2=${inf.b2}, \u0394=${inf.delta.toFixed(3)}` +
        (inf.seed !== null && inf.seed !== undefined ? `, seed ${inf.seed}` : "");
      hudStatus.textContent = "stochastic sample";
      hudDevice.textContent = `${where} (sequential, exact)`;
  }

  // Put a finished exact sample on screen, unless the page has moved on.
  function acceptExact(frame, w, requestedGen, where, average, runs) {
    const inf = frame.info;
    totalSweeps = 0;
    sweepCount.textContent = totalSweeps;
    if (paramGen !== requestedGen) {
      exactInfo.textContent =
        "exact sample discarded: the chain was reset or its parameters changed while it was running";
      hudStatus.textContent = "ready";
      return;
    }
    const approximate = inf.method === "grown";
    if (approximate) {
      exactInfo.textContent =
        `approximate sample, not exact: ${methodName(inf)}. It has agreed ` +
        `with exact samples wherever they were compared, but is not ` +
        `guaranteed to.` + spreadNote(inf.program, w, frame.n);
    } else if (inf.method === "exact-sequential") {
      exactInfo.textContent =
        `exact sample (sequential transfer-matrix method \u2014 valid for all weights)`;
    } else if (/shuffl/.test(inf.method)) {
      exactInfo.textContent =
        `exact sample (domino shuffling on the Aztec diamond \u2014 ` +
        `\u0394 = 0, no Markov chain)`;
    } else {
      exactInfo.textContent =
        `exact sample (CFTP, coalesced after ${inf.sweeps} sweeps, ${inf.attempts} doublings)`;
    }
    // Seed the client-side chain FROM the exact sample rather than
    // discarding it.
    //
    // This used to set `sampler = null`, which left Run silently dead:
    // clicking it flipped the button to "pause" (so it looked live) but
    // localStep() bails on `!sampler`, so the sweep counter sat at 0
    // until the user happened to press Reset. Nothing reported an error.
    //
    // Continuing the chain from an exact draw is also the right thing
    // scientifically: the chain starts in equilibrium, so there is no
    // burn-in to discard.
    const en = frame.n, esize = en + 1;
    const chainSeed = inf.seed >>> 0;
    sampler = new SixVertexJS(en, w, chainSeed);
    sampler.seed = chainSeed;
    arrowFrame = null;
    for (let i = 0; i < esize; i++) {
      for (let j = 0; j < esize; j++) {
        sampler.H[i * esize + j] = frame.get(i, j);
      }
    }
    renderFrame(frameFromSampler(sampler));
    setShown({ ...squareModel(), weights: w, seed: inf.seed,
               method: methodName(inf), average, approximate, runs,
               program: inf.program });
    hudDevice.textContent = where === "the server"
      ? "drawn on the server" : inf.card
      ? "drawn on your graphics card" : window.VERTSIX_HOME ? "drawn on this computer"
        : "drawn in this browser";
    hudStatus.textContent = approximate ? "approximate sample" : "exact sample";
  }

  // --- averages over many exact samples -----------------------------------

  // Small n uses CFTP or shuffling here wherever they are valid, as it did
  // when the sequential method was the server's alone: links to averages
  // depend on it.
  function averageMethod(w, n) {
    if (averageKind.value === "grown" && canGrowHere()) return "grown";
    if (isStochastic())
      return localModule === null || n > LARGEST ? null : "stochastic";
    if (isDomain())
      return localModule !== null && n <= LOCAL_MAX_CFTP_N &&
             domainWeightsOk(w) ? "cftp" : null;
    return averageMethodExact(w, n);
  }
  function averageMethodExact(w, n) {
    return localModule === null || n > LARGEST ? null
      : isBoundary() ? methodFor(w, n) : exactMethod(w, Math.max(n, MAX_EXACT_N + 1));
  }

  function canGrowHere() {
    return localModule !== null && !isStochastic() && !isDomain() &&
           !isBoundary() && Number(nSlider.value) <= LARGEST &&
           canGrow(currentWeights());
  }

  function updateAverageButton() {
    const n = parseInt(nSlider.value, 10);
    averageKind.querySelector("[value=grown]").disabled = !canGrowHere();
    averageKind.querySelector("[value=runs]").disabled =
      !canRunHere(currentWeights(), n);
    const ok = averageMethod(currentWeights(), parseInt(nSlider.value, 10));
    btnAverage.disabled = !ok || exactInFlight;
  }

  averageKind.addEventListener("change", updateAverageButton);

  // More samples from an exact one: only where that is a coupling from the
  // past. Shuffling, at \u0394 = 0, is faster than the steps would be.
  function canRunHere(w, n) {
    return localModule !== null && !isStochastic() && !isDomain() &&
           averageMethodExact(w, n) === "cftp";
  }

  // How `count` samples are shared out in runs: at least 12, so that errors can
  // be worked out from them, and of 50 samples at most.
  function planRuns(count) {
    const least = Math.max(Math.min(count, 12), Math.ceil(count / 50));
    const size = Math.ceil(count / least);
    return { size, runs: Math.ceil(count / size) };
  }

  // "200 independent exact samples", or whichever they are
  function samplesText(count, kind, runs, loud) {
    return runs ? `${count} exact samples in ${runs} runs`
      : `${count} independent ${kind === "exact" ? kind
          : loud ? "APPROXIMATE" : kind} samples`;
  }

  btnAverage.addEventListener("click", async () => {
    if (exactInFlight) return;
    const stoch = isStochastic(), n = parseInt(nSlider.value, 10);
    const w = stoch ? { b1: parseFloat(sb1.value), b2: parseFloat(sb2.value) }
                    : currentWeights();
    const method = averageMethod(w, n);
    if (!method) return;
    const count = Number(averageCount.value);
    if (!Number.isInteger(count) || count < 2 || count > 10000) {
      exactInfo.textContent = "the number of samples must be from 2 to 10000";
      return;
    }
    let domain = null;
    if (isDomain()) {
      try { domain = readDomain(n); }
      catch (e) { exactInfo.textContent = e.message; return; }
    }
    const region = domain ? domain.region : undefined;
    const cells = domain ? region.cells : null;
    cancelPendingRebuild();
    exactInFlight = busy = true;
    playing = false;
    btnPlay.classList.remove("active");
    btnPlay.textContent = "run";
    btnExact.disabled = btnFluct.disabled = btnAverage.disabled = true;
    btnStop.style.display = "";
    hudStatus.textContent = "averaging (this browser)...";
    const requestedGen = paramGen, startTime = Date.now();
    let done = 0;
    try {
      const seed = currentSeed() !== null ? currentSeed()
        : crypto.getRandomValues(new Uint32Array(1))[0] >>> 1;
      const plan = averageKind.value === "runs" && method === "cftp" &&
                   canRunHere(w, n) ? planRuns(count) : null;
      const seeds = runSeeds(seed, plan ? plan.runs : count);
      const job = { n, w, method: program(method), region,
                    edge: region || stoch ? null : boundary.edge,
                    ...(method === "grown" && { program: grownProgram }) };
      const kind = method === "grown" ? "approximate" : "exact";
      const { first, samples, sum, sumSq, cAt, lines, runSq, runLines, withCentre,
              runWithCentre } =
        await tallyMany(job, seeds, (some) => {
        done += some;
        const left = (Date.now() - startTime) / done * (count - done) / 1000;
        btnAverage.textContent = `averaging... ${done} of ${count}`;
        exactInfo.textContent = `still running in this browser: ${done} of ` +
          `${count} samples, about ${left < 90 ? Math.ceil(left) + " s"
            : Math.ceil(left / 60) + " min"} left` +
          (left > 20 && !plan && kind === "exact" && canRunHere(w, n)
            ? ". \u201cExact, in runs\u201d would be much faster" : "");
      }, plan && { ...plan, count });
      if (paramGen !== requestedGen) {
        exactInfo.textContent =
          "discarded: the chain was reset or its parameters changed";
        return;
      }
      const shownFrame = frameFromHeights(n, w, first.H, region);
      shownFrame.info = first.info;
      if (stoch) acceptStochastic(shownFrame, first, w, count);
      else if (domain) acceptDomain(shownFrame, w, domain, count);
      else acceptExact(shownFrame, w, requestedGen, "this browser", count,
                       plan ? plan.runs : undefined);
      // With runs, the usual formula would be too small: the mean square of the
      // mean is taken from pairs of samples in different runs alone, which are
      // independent, so that the variance has no bias.
      const mid = (n >> 1) * (n + 1) + (n >> 1);
      const pairs = plan && count * count - seeds.reduce((a, _, r) =>
        a + Math.min(plan.size, count - r * plan.size) ** 2, 0);
      setAverages({
        n, count, seeds, samples, cells, job, kind,
        lines: lines.length ? lines : null,
        inside: (i, j) => cornerInDomain(shownFrame, i, j),
        mean: sum.map(x => x / count),
        runs: plan && { size: plan.size, lines: runLines },
        variance: sumSq.map(plan
          ? (x, i) => Math.max(0, x / count - (sum[i] ** 2 - runSq[i]) / pairs)
          : (x, i) => (x - sum[i] * sum[i] / count) / (count - 1)),
        cDensity: Float64Array.from(cAt, x => x / count),
        covariance: withCentre.length ? withCentre.map(plan
          ? (x, i) => x / count - (sum[i] * sum[mid] - runWithCentre[i]) / pairs
          : (x, i) => (x - sum[i] * sum[mid] / count) / (count - 1)) : null,
      });
      viewMode.value = "avg-c";
      vertex6Legend.style.display = "none";
      draw();
      const c = samples.map(s => s[4] + s[5]);
      const m = c.reduce((a, b) => a + b) / count;
      const v = c.reduce((a, b) => a + (b - m) ** 2, 0) / (count - 1);
      exactInfo.textContent =
        `${samplesText(count, kind, plan && plan.runs)}. c vertices per ` +
        `sample: ${m.toFixed(2)} \u00b1 ${(plan
          ? overRuns("c", averages, a => a.mean) : Math.sqrt(v / count))
          .toFixed(2)} ` +
        `(standard error), out of ` +
        `${cells ? cells.reduce((a, b) => a + b) : n * n} vertices` +
        (method === "grown" ? spreadNote(job.program, w, n) : "");
      hudStatus.textContent = `average of ${count} ${kind} samples`;
    } catch (err) {
      // A stopped run is thrown away, not averaged over what had finished:
      // CFTP takes longer for some samples than others, so the ones that
      // finish first are not a fair selection.
      exactInfo.textContent = err.stopped ? `averaging ${err.message}`
        : `averaging failed: ${err.message}`;
      hudStatus.textContent = "ready";
    } finally {
      btnAverage.textContent = "average over samples";
      btnStop.style.display = "none";
      exactInFlight = busy = false;
      // not simply back on: the model may have no such view
      btnFluct.disabled = isStochastic() || isDomain();
      updateDeltaDisplay();
      catchUpWithSize();
    }
  });

  // --- how a quantity is distributed over the samples of an average

  const histogramOf = document.getElementById("histogram-of");
  const histogramPlot = document.getElementById("histogram-plot");
  const histogramNote = document.getElementById("histogram-note");
  // Fluctuations of the last two are Tracy-Widom in the limit, long tail to
  // the left: of the edge at Delta = 0 by Johansson, and of the corner height
  // for b1 > b2 by Borodin, Corwin and Gorin. The edge at other Delta is not
  // proved, so far as this page knows.
  const QUANTITIES = {
    c: { of: r => r[4] + r[5] },
    centre: { of: r => r[6] },
    edge: { of: r => r[7], tracyWidom: () => true,
            proved: w => Math.abs(w.a1 * w.a2 + w.b1 * w.b2 - w.c1 * w.c2)
                         < 1e-9 * w.c1 * w.c2 },
    corner: { of: r => r[8], tracyWidom: w => w.b1 > w.b2 },
  };
  // And the steps where line k goes down (countLines in exact-worker.js), as
  // columns 1 to n, over all samples and all four sides. For Delta < 1, less
  // their mean and over a constant times sqrt(n), they are in the limit the
  // eigenvalues of the k x k corner of one GUE matrix: V. Gorin and
  // K. Liechty, arXiv:2310.12735.
  for (const k of [1, 2, 3, 4, 5]) QUANTITIES[`line${k}`] = { line: k };
  // Not a quantity of a sample: drawn against the distance.
  // Kept as a sum, a whole number; shown over the number of heights.
  QUANTITIES.height = { of: r => r[9], per: n => (n - 1) ** 2 };
  QUANTITIES.cov = { against: "distance" };

  // Where the height is flat, as it is at the centre with domain walls, its
  // fluctuations at -1 <= Delta < 1 are expected to be those of a Gaussian free
  // field, with variance log n / (pi arccos Delta) + ..., and covariance
  // -log r / (pi arccos Delta) + ... at distance r: the Luttinger parameter
  // K = pi / (2 arccos Delta) of the XXZ chain, in 2 K / pi^2.
  function freeField(w) {
    const d = (w.a1 * w.a2 + w.b1 * w.b2 - w.c1 * w.c2) /
              (2 * Math.sqrt(w.a1 * w.a2 * w.b1 * w.b2));
    return d >= -1 && d < 1 - 1e-9 ? 1 / (Math.PI * Math.acos(d)) : null;
  }

  // [value, how often] for each sample, or for each column.
  function histogramValues(quantity, of = averages) {
    const { samples, lines, n } = of, k = quantity.line;
    if (!k) return samples.map(r => [quantity.of(r), 1]);
    return Array.from({ length: n }, (_, j) => [j + 1, lines[(k - 1) * n + j]])
      .filter(([, c]) => c > 0);
  }
  function spreadOf(v) {
    const N = v.reduce((a, [, c]) => a + c, 0);
    const mean = v.reduce((a, [b, c]) => a + b * c, 0) / N;
    const moment = (k) => v.reduce((a, [b, c]) => a + c * (b - mean) ** k, 0) / N;
    return { N, mean, moment, sd: Math.sqrt(moment(2)) };
  }

  // Sums of powers of v - about, from which the spread of all but one run is
  // quickly had.
  function powerSums(v, about) {
    const s = [0, 0, 0, 0];
    for (const [b, c] of v) {
      const d = b - about;
      s[0] += c; s[1] += c * d; s[2] += c * d * d; s[3] += c * d * d * d;
    }
    return s;
  }
  function fromSums([N, a, b, c], about) {
    const m = a / N, variance = b / N - m * m;
    return { mean: about + m, sd: Math.sqrt(variance),
             skew: (c / N - 3 * m * b / N + 2 * m ** 3) / variance ** 1.5 };
  }
  // The error of f(spread of a quantity) over an average made of runs: by the
  // jackknife, leaving out a run at a time.
  function overRuns(q, some, f) {
    const { samples, runs, n } = some, quantity = QUANTITIES[q];
    const all = histogramValues(quantity, some), about = all[0][0];
    const total = powerSums(all, about), count = Math.ceil(samples.length / runs.size);
    const got = Array.from({ length: count }, (_, r) => {
      const one = powerSums(histogramValues(quantity, { n, lines: runs.lines[r],
        samples: samples.slice(r * runs.size, (r + 1) * runs.size) }), about);
      return f(fromSums(total.map((t, k) => t - one[k]), about));
    });
    const mid = got.reduce((a, b) => a + b, 0) / count;
    return Math.sqrt((count - 1) / count *
                     got.reduce((a, b) => a + (b - mid) ** 2, 0));
  }
  // How many independent samples would give the mean as well.
  function worth(q, some, sd) {
    const e = overRuns(q, some, a => a.mean);
    return ` For its mean these samples, in runs, are worth about ` +
      `${Number(((sd / e) ** 2).toPrecision(2))} independent ` +
      `${QUANTITIES[q].line ? "values" : "ones"}.`;
  }

  // Means over rings about the centre, against the distance on a logarithmic
  // scale, and a line through those from 3 sites to n / 8 away.
  function drawCovariance() {
    const { covariance: C, n, job, count } = averages, m = n >> 1, rings = [];
    for (let i = 0; i <= n; i++)
      for (let j = 0; j <= n; j++) {
        const r = Math.hypot(i - m, j - m);
        if (r < 1 || r > n / 2 || !averages.inside(i, j)) continue;
        const k = Math.round(4 * Math.log2(r));
        const at = rings[k] || (rings[k] = [0, 0, 0]);
        at[0]++; at[1] += Math.log(r); at[2] += C[i * (n + 1) + j];
      }
    const p = rings.filter(Boolean).map(([c, x, y]) => [x / c, y / c, c]);
    const used = p.filter(([x]) => x >= Math.log(3) && x <= Math.log(n / 8));
    const line = used.length > 2 ? fitLine(used.map(a => a[0]), used.map(a => a[1]),
                                           used.map(() => 1)) : null;
    const W = 240, H = 120, L = 30, B = 16, T = 6;
    const lo = Math.min(0, ...p.map(a => a[1])), hi = Math.max(...p.map(a => a[1]));
    const end = Math.log(n / 2);
    const px = (x) => (L + (W - L - 10) * x / end).toFixed(1);
    const py = (y) => (T + (H - T - B) * (hi - y) / (hi - lo || 1)).toFixed(1);
    const [a, b] = line ? [used[0][0], used[used.length - 1][0]] : [0, 0];
    histogramPlot.innerHTML =
      `<path d="M${L} ${T}V${py(0)}H${W - 4}" class="axis"/>` +
      (line ? `<path d="M${px(a)} ${py(line.level + line.slope * a)}L${px(b)} ` +
              `${py(line.level + line.slope * b)}" class="mean"/>` : "") +
      p.map(([x, y]) => `<circle cx="${px(x)}" cy="${py(y)}" r="2" class="point">` +
        `<title>distance ${Math.exp(x).toFixed(1)}: ${y.toFixed(4)}</title></circle>`)
        .join("") +
      `<text x="${L - 3}" y="${T + 7}" text-anchor="end">${hi.toPrecision(3)}</text>` +
      `<text x="${L}" y="${H - 4}">1</text>` +
      `<text x="${W - 4}" y="${H - 4}" text-anchor="end">${(n / 2).toFixed(0)}</text>`;
    // Only with domain walls is the centre known to be flat.
    const free = job.region || job.edge || job.w.a1 === undefined
      ? null : freeField(job.w);
    histogramNote.textContent = "Covariance of the height with that at the " +
      "centre, in rings about it, against the distance on a logarithmic scale" +
      ` (${count} samples). Variance at the centre itself: ` +
      `${C[m * (n + 1) + m].toFixed(3)}.` + (line
        ? ` Blue: from distance 3 to n/8 it falls by ${(-line.slope).toFixed(3)} ` +
          "for every factor e" + (free
            ? `; ${free.toFixed(3)} is expected close by, 1/(\u03c0 arccos ` +
              "\u0394), if the fluctuations are those of a Gaussian free field."
            : ".") : "");
  }

  // The density of one eigenvalue, picked at random, of a k x k GUE matrix with
  // entries of variance 1, scaled to variance 1 (it is k): the mean square of
  // the first k Hermite functions.
  function eigenvalueDensity(k) {
    return (z) => {
      const x = z * Math.sqrt(k);
      let before = 0, h = Math.exp(-x * x / 4) / (2 * Math.PI) ** 0.25, sum = 0;
      for (let j = 0; j < k; j++) {
        sum += h * h;
        [before, h] = [h, (x * h - Math.sqrt(j) * before) / Math.sqrt(j + 1)];
      }
      return sum / Math.sqrt(k);
    };
  }

  function drawHistogram() {
    if (!averages) return;
    drawGrowth();
    const { job, n } = averages;
    const has = (q) => hasQuantity(q);
    for (const o of histogramOf.options) o.disabled = o.hidden = !has(o.value);
    if (!has(histogramOf.value)) histogramOf.value = "c";
    if (histogramOf.value === "cov") return drawCovariance();
    const quantity = QUANTITIES[histogramOf.value];
    const line = quantity.line, v = histogramValues(quantity);
    const { N, mean, moment, sd } = spreadOf(v);
    const lo = v.reduce((a, [b]) => Math.min(a, b), Infinity);
    const hi = v.reduce((a, [b]) => Math.max(a, b), -Infinity);
    const each = quantity.per ? quantity.per(n) : 1;
    const label = (a) => (each === 1 ? a : (a / each).toFixed(3));
    if (lo === hi) {
      histogramPlot.innerHTML = "";
      histogramNote.textContent = `${label(lo)} in every sample`;
      return;
    }
    // One bar for each value it can take, or for a few of them if many.
    const gcd = (a, b) => (b ? gcd(b, a % b) : a);
    const step = v.reduce((g, [x]) => gcd(g, x - lo), 0);
    const per = Math.ceil(((hi - lo) / step + 1) / 45), width = step * per;
    const bars = new Array(Math.floor((hi - lo) / width) + 1).fill(0);
    for (const [x, c] of v) bars[Math.floor((x - lo) / width)] += c;
    // The bar for the values lo .. lo + width - step is centred on them.
    const left = lo - step / 2, right = left + bars.length * width;
    const tw = quantity.tracyWidom && quantity.tracyWidom(job.w);
    const normal = (z) => Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI);
    const tracy = (z) => {                        // mirrored: tail to the left
      const t = (4 - z) * 10, k = Math.floor(t);
      return k < 0 || k >= 80 ? 0
        : TRACY_WIDOM[k] + (t - k) * (TRACY_WIDOM[k + 1] - TRACY_WIDOM[k]);
    };
    const W = 240, H = 120, B = 16, T = 4;
    const top = 1.08 * Math.max(...bars, N * width / sd * (tw ? 0.42 : line ? 0.46 : 0.4));
    const x = (a) => (4 + (W - 8) * (a - left) / (right - left)).toFixed(1);
    const y = (c) => (T + (H - T - B) * (1 - c / top)).toFixed(1);
    const curve = (f) => "M" + Array.from({ length: 121 }, (_, k) => {
      const a = left + (right - left) * k / 120;
      return `${x(a)} ${y(N * width / sd * f((a - mean) / sd))}`; }).join("L");
    histogramPlot.innerHTML = bars.map((c, k) => {
      const a = lo + k * width, b = a + width - step;
      return `<rect x="${x(left + k * width)}" y="${y(c)}" ` +
        `width="${((W - 8) / bars.length * 0.88).toFixed(2)}" ` +
        `height="${(y(0) - y(c)).toFixed(1)}" class="bar"><title>` +
        `${label(a)}${b > a ? ` to ${label(b)}` : ""}: ${c} ${line ? "times" : "samples"}</title></rect>`;
    }).join("") + `<path d="M4 ${H - B}H${W - 4}" class="axis"/>` +
      `<path d="${curve(normal)}" class="normal"/>` +
      (tw ? `<path d="${curve(tracy)}" class="mean"/>` : "") +
      (line > 1 ? `<path d="${curve(eigenvalueDensity(line))}" class="mean"/>` : "") +
      `<text x="4" y="${H - 4}">${label(lo)}</text>` +
      `<text x="${W - 4}" y="${H - 4}" text-anchor="end">${label(hi)}</text>`;
    const skew = sd ** -3 * moment(3);
    const num = (a, d) => a.toFixed(d).replace("-", "\u2212");
    if (line) {
      const one = spreadOf(histogramValues(QUANTITIES.line1));
      const curveOf = arcticCurve(job.w);     // it touches the top side here
      const touch = curveOf && curveOf.reduce((a, p) => (p[1] < a[1] ? p : a))[0];
      histogramNote.textContent =
        `Where line ${line} in from a side goes down (${line === 1 ? "once"
          : `${line} times`}), over ${averages.count} samples and four sides. ` +
        `Mean ${((mean - 0.5) / n).toFixed(3)} n` +
        (touch ? `; the arctic curve touches at ${touch.toFixed(3)} n` : "") +
        `. s.d. ${(sd / Math.sqrt(n)).toFixed(4)} \u221an. ` +
        (line === 1 ? "Dashed: normal, the limit as n grows."
          : `Variance ${(sd * sd / one.moment(2)).toFixed(2)} times that of ` +
            `line 1; in the limit ${line}. Blue: an eigenvalue of a ` +
            `${line} \u00d7 ${line} GUE matrix, the limit as n grows, with the ` +
            "same mean and s.d. Dashed: normal.") +
        " (Gorin and Liechty, for \u0394 < 1.)" +
        (averages.runs ? worth(histogramOf.value, averages, sd) : "");
      return;
    }
    histogramNote.textContent =
      (each === 1 ? "" : "The mean of all heights inside the square. ") +
      `mean ${num(mean / each, each === 1 ? 2 : 3)}, s.d. ` +
      `${(sd / each * Math.sqrt(N / (N - 1))).toFixed(each === 1 ? 2 : 3)}, ` +
      `skewness ${num(skew, 3)} \u00b1 ${(averages.runs
        ? overRuns(histogramOf.value, averages, a => a.skew)
        : Math.sqrt(6 / N)).toFixed(3)}. ` +
      "Dashed: normal, with the same mean and s.d." +
      (tw ? ` Blue: Tracy\u2013Widom (GUE), skewness ` +
            `${num(-TRACY_WIDOM_SKEWNESS, 3)}, ` +
            (!quantity.proved || quantity.proved(job.w)
              ? "the limit as n grows."
              : "the proved limit at \u0394 = 0, here only for comparison.") : "") +
      (averages.runs ? worth(histogramOf.value, averages, sd) : "");
  }
  histogramOf.addEventListener("input", drawHistogram);

  // --- how the spread of a quantity grows with n
  //
  // The average on screen, and as many samples at each of some smaller sizes,
  // with seeds that follow its own. averages.growth is a list by size, smallest
  // first: { n, of: { quantity: { mean, sd, error } } }, error being that of
  // log sd.

  const btnGrowth = document.getElementById("btn-growth");
  const btnSaveGrowth = document.getElementById("btn-save-growth");
  const growthPlot = document.getElementById("growth-plot");
  const growthNote = document.getElementById("growth-note");

  function hasQuantity(q) {
    if (q === "cov") return averages.covariance !== null;
    return QUANTITIES[q].line ? averages.lines !== null
      : averages.samples.every(r => !Number.isNaN(QUANTITIES[q].of(r)));
  }

  // Even, so that the centre is always on the same kind of site.
  function smallerSizes(n) {
    const out = [];
    for (let k = 1; k <= 6; k++) {
      const m = 2 * Math.round(n * 2 ** (-k / 2) / 2);
      if (m >= 12 && m < n) out.push(m);
    }
    return out;
  }

  function growthAt(some) {
    const of = {}, count = some.samples.length;
    for (const q of Object.keys(QUANTITIES)) {
      if (q === "cov" || !hasQuantity(q)) continue;
      const { N, mean, sd, moment } = spreadOf(histogramValues(QUANTITIES[q], some));
      // The values of a line are several for each sample, and not independent;
      // counted as one, the error is if anything too large.
      const per = QUANTITIES[q].per ? QUANTITIES[q].per(some.n) : 1;
      of[q] = { mean: mean / per,
                sd: sd / per * (N === count ? Math.sqrt(N / (N - 1)) : 1),
                error: some.runs ? overRuns(q, some, a => Math.log(a.sd))
                  : sd > 0 ? Math.sqrt(Math.max(moment(4) / sd ** 4 - 1, 0) /
                                          (4 * count)) : NaN };
    }
    return { n: some.n, of };
  }

  // y = level + slope x by least squares, for errors e of the y.
  function fitLine(x, y, e) {
    const w = e.map(t => 1 / (t * t)), S = w.reduce((a, b) => a + b);
    const mid = x.reduce((a, t, i) => a + w[i] * t, 0) / S;
    const D = x.reduce((a, t, i) => a + w[i] * (t - mid) ** 2, 0);
    const slope = x.reduce((a, t, i) => a + w[i] * (t - mid) * y[i], 0) / D;
    const level = y.reduce((a, t, i) => a + w[i] * t, 0) / S - slope * mid;
    return { slope, level, error: 1 / Math.sqrt(D) };
  }

  // What is known or expected of the growth of a quantity.
  function growthExpected(q, w) {
    if (QUANTITIES[q].line) return "1/2 in the limit (Gorin and Liechty)";
    if (q === "edge") return QUANTITIES.edge.proved(w)
      ? "1/3 in the limit (Johansson)" : "1/3 expected, proved at \u0394 = 0";
    if (q === "corner" && w.b1 > w.b2)
      return "1/3 in the limit (Borodin, Corwin and Gorin)";
    return null;
  }

  function drawGrowth() {
    const { growth, job, count } = averages, q = histogramOf.value;
    const single = q !== "cov";
    btnGrowth.style.display = single && !growth && !job.region && !job.edge &&
      smallerSizes(averages.n).length > 1 ? "" : "none";
    const at = growth ? growth.filter(g => g.of[q] && g.of[q].sd > 0 &&
                                           g.of[q].error > 0) : [];
    for (const el of [growthPlot, growthNote, btnSaveGrowth])
      el.style.display = growth && single ? "" : "none";
    if (!growth || !single) return;
    growthPlot.innerHTML = "";
    if (at.length < 3) {
      growthNote.textContent = "too few sizes at which this varies";
      return;
    }
    // Powers of n on two logarithmic scales; with domain walls the centre's
    // variance, which grows like log n where it grows, on one.
    const flat = (q === "centre" || q === "height") && job.w.a1 !== undefined;
    const x = at.map(g => Math.log(g.n));
    const y = at.map(({ of }) => (flat ? of[q].sd ** 2 : Math.log(of[q].sd)));
    const e = at.map(({ of }) => (flat ? 2 * of[q].sd ** 2 : 1) * of[q].error);
    const { slope, level, error } = fitLine(x, y, e);
    const W = 240, H = 120, L = 30, B = 16, T = 6;
    const lo = Math.min(...y.map((v, i) => v - e[i])),
          hi = Math.max(...y.map((v, i) => v + e[i]));
    const px = (v) => (L + (W - L - 10) * (v - x[0]) / (x[x.length - 1] - x[0])).toFixed(1);
    const py = (v) => (T + (H - T - B) * (hi - v) / (hi - lo || 1)).toFixed(1);
    const label = (v) => (flat ? v : Math.exp(v)).toPrecision(3);
    growthPlot.innerHTML =
      `<path d="M${L} ${T}V${H - B}H${W - 4}" class="axis"/>` +
      `<path d="M${px(x[0])} ${py(level + slope * x[0])}` +
      `L${px(x[x.length - 1])} ${py(level + slope * x[x.length - 1])}" class="mean"/>` +
      at.map((g, i) => `<path d="M${px(x[i])} ${py(y[i] - e[i])}` +
        `V${py(y[i] + e[i])}" class="error"/><circle cx="${px(x[i])}" ` +
        `cy="${py(y[i])}" r="2.6" class="point"><title>n = ${g.n}: s.d. ` +
        `${g.of[q].sd.toPrecision(4)}</title></circle>`).join("") +
      `<text x="${L - 3}" y="${T + 7}" text-anchor="end">${label(hi)}</text>` +
      `<text x="${L - 3}" y="${H - B}" text-anchor="end">${label(lo)}</text>` +
      `<text x="${L}" y="${H - 4}">n = ${at[0].n}</text>` +
      `<text x="${W - 4}" y="${H - 4}" text-anchor="end">${at[at.length - 1].n}</text>`;
    const num = (a, d) => a.toFixed(d).replace("-", "\u2212");
    const w = job.w, delta = flat
      ? (w.a1 * w.a2 + w.b1 * w.b2 - w.c1 * w.c2) /
        (2 * Math.sqrt(w.a1 * w.a2 * w.b1 * w.b2)) : NaN;
    const known = growthExpected(q, w);
    growthNote.textContent = `${count} ${averages.kind} samples at each of ` +
      `${at.length} sizes. ` + (flat
        ? `Variance, against n on a logarithmic scale: ${num(slope, 3)} \u00b1 ` +
          `${error.toFixed(3)} more for every factor e.` +
          (q === "height" ? " Expected to settle as n grows: only the largest " +
            "waves of the height move its mean over the square."
            : freeField(w) ? " A straight line is expected, with " +
            `${freeField(w).toFixed(3)}, that is 1/(\u03c0 arccos \u0394): a ` +
            "Gaussian free field."
            : delta < -1 ? " Expected to stay bounded as n grows." : "")
        : `s.d., both scales logarithmic: it grows like n to the power ` +
          `${num(slope, 3)} \u00b1 ${error.toFixed(3)} over these sizes` +
          (known ? `; ${known}.` : "."));
  }

  btnGrowth.addEventListener("click", async () => {
    if (exactInFlight || !averages) return;
    const mine = averages, { n, count, seeds, job } = mine;
    const each = seeds.length;                   // samples, or runs of them
    const plan = mine.runs && { size: mine.runs.size, count };
    const sizes = smallerSizes(n);
    exactInFlight = true;
    btnGrowth.disabled = btnExact.disabled = btnAverage.disabled = true;
    btnFluct.disabled = btnGrow.disabled = true;
    btnStop.style.display = "";
    try {
      const all = runSeeds(seeds[0], each * (sizes.length + 1));
      const out = [growthAt(mine)];
      for (const [k, m] of sizes.entries()) {
        let done = 0;
        const got = await tallyMany({ ...job, n: m },
          all.slice(each * (k + 1), each * (k + 2)), (some) => {
            done += some;
            btnGrowth.textContent = `n = ${m}: ${done} of ${count}`;
          }, plan);
        if (averages !== mine) return;
        out.unshift(growthAt({ n: m, samples: got.samples,
                               runs: plan && { size: plan.size, lines: got.runLines },
                               lines: got.lines.length ? got.lines : null }));
      }
      mine.growth = out;
      drawGrowth();
    } catch (err) {
      exactInfo.textContent = err.stopped ? `sizes ${err.message}`
        : `the smaller sizes failed: ${err.message}`;
    } finally {
      exactInFlight = false;
      btnGrowth.disabled = false;
      btnGrowth.textContent = "how it grows with n";
      btnStop.style.display = "none";
      btnFluct.disabled = isStochastic() || isDomain();
      updateDeltaDisplay();
      catchUpWithSize();
    }
  });

  btnSaveGrowth.addEventListener("click", () => {
    if (!averages || !averages.growth) return;
    const { growth, count, n } = averages, q = Object.keys(growth[0].of);
    const names = { c: "number of c vertices", centre: "height at the centre",
                    edge: "length of the frozen stretch",
                    corner: "height at the top right corner",
                    height: "mean height inside the square" };
    const lines = [`vertsix growth with n, up to n = ${n}`, ...describeShown(),
      `${count} samples at every size; those at the smaller ones, from the ` +
      "largest down, have the seeds that follow in the same sequence",
      "columns: n, then mean and standard deviation of: " +
      q.map(k => names[k] || `where line ${QUANTITIES[k].line} in from a side ` +
                             "goes down").join("; ")];
    downloadText(`vertsix_growth_n${n}_N${count}.txt`,
      lines.map(l => `# ${l}\n`).join("") + growth.map(g =>
        [g.n, ...q.flatMap(k => [g.of[k].mean, g.of[k].sd])].join("\t"))
        .join("\n") + "\n");
  });

  function averageTable(what) {
    const { n, seeds, samples } = averages;
    const lines = [`vertsix ${what}, n = ${n}`, ...describeShown()];
    let rows;
    if (what === "GUE corners counts") {
      const L = averages.lines.length / n;
      lines.push(
        "line k is the k-th row of heights in from a side; along it the height " +
        "goes down at k steps. How often it does at step j, over all samples " +
        "and all four sides, each turned to the top (exchange of rows and " +
        "columns, half a turn)",
        `columns: j, line 1, ..., line ${L}`);
      rows = Array.from({ length: n }, (_, j) => [j + 1,
        ...Array.from({ length: L }, (_, k) => averages.lines[k * n + j])]);
    } else if (what === "per-sample statistics") {
      lines.push(
        "columns: a1 a2 b1 b2 c1 c2 (numbers of vertices), " +
        `height at corner (${n >> 1}, ${n >> 1}), length of the frozen ` +
        "stretch (domain wall only: how many vertices [0, 0], [1, 1], ... " +
        "are of one type before the first that is not), height at the top " +
        "right corner (stochastic model only), sum of the " +
        "(n - 1)^2 heights not on the boundary",
        averages.runs ? `rows ${averages.runs.size} at a time are a run, ` +
          "which begins at the sample with the seed below in its place; " +
          "exact_run in the Python package draws the same" :
        "row k is the sample with the k-th seed below" +
        (shown.method.startsWith("sequential") && n > MAX_EXACT_N ? ""
          : "; the Python package draws the same one with that seed"),
        `seeds: ${seeds.join(" ")}`);
      rows = samples.map(r => r.map(v => (Number.isNaN(v) ? "nan" : v)));
    } else {
      const field = averages[{ "mean height": "mean",
        "height variance": "variance", "c-vertex density": "cDensity",
        "covariance with the centre": "covariance" }[what]];
      const side = what === "c-vertex density" ? n : n + 1;
      lines.push(`layout: ${side} x ${side}, row i from the TOP of the picture` +
                 (side === n ? ", one value per vertex"
                             : ", one value per height") + ", tab separated");
      if (what === "covariance with the centre")
        lines.push(`with the height at (${n >> 1}, ${n >> 1})`);
      if (/variance/.test(what))
        lines.push("unbiased: " + (averages.runs
          ? "the square of the mean is from pairs in different runs"
          : "divided by the number of samples minus one"));
      rows = Array.from({ length: side }, (_, i) =>
        Array.from(field.subarray(i * side, (i + 1) * side), (v, j) =>
          (side === n ? !averages.cells || averages.cells[i * n + j]
                      : averages.inside(i, j)) ? v : "nan"));
      if (averages.cells) lines.push("nan = outside the domain");
    }
    return lines.map(l => `# ${l}\n`).join("") +
           rows.map(x => x.join("\t")).join("\n") + "\n";
  }
  for (const [id, what, name] of [
    ["btn-avg-mean", "mean height", "mean_height"],
    ["btn-avg-var", "height variance", "height_variance"],
    ["btn-avg-c", "c-vertex density", "c_density"],
    ["btn-avg-cov", "covariance with the centre", "covariance"],
    ["btn-avg-lines", "GUE corners counts", "gue_corners"],
    ["btn-avg-samples", "per-sample statistics", "per_sample"]])
    document.getElementById(id).addEventListener("click", () => {
      if (averages) downloadText(
        `vertsix_${name}_n${averages.n}_N${averages.count}.txt`,
        averageTable(what));
    });

  // Every sample of the average, drawn again from its seed, as one numpy
  // array of 16-bit heights: numpy.load(...)[k] is sample k.
  const MOST_BYTES = 1e9;
  const btnAvgAll = document.getElementById("btn-avg-all");
  btnAvgAll.addEventListener("click", async () => {
    if (exactInFlight || !averages) return;
    const { n, count, seeds, job } = averages, size = n + 1;
    if (2 * count * size * size > MOST_BYTES) {
      exactInfo.textContent = `all ${count} samples would take ` +
        `${(2 * count * size * size / 1e9).toFixed(1)} GB; average fewer than ` +
        `${Math.floor(MOST_BYTES / (2 * size * size)) + 1} to save them`;
      return;
    }
    exactInFlight = true;
    btnAvgAll.disabled = true;
    btnStop.style.display = "";
    try {
      const all = new Array(count);
      let done = 0;
      await drawMany(job, seeds, (k, H) => {
        all[k] = H;
        btnAvgAll.textContent = `drawing again... ${++done} of ${count}`;
      }, averages.runs && { size: averages.runs.size, count });
      // The .npy format, version 1: magic, length of the header, and the
      // header, padded so that the data starts at a multiple of 64.
      const dict = "{'descr': '<i2', 'fortran_order': False, " +
                   `'shape': (${count}, ${size}, ${size}), }`;
      const length = Math.ceil((dict.length + 11) / 64) * 64 - 10;
      const head = new Uint8Array(10 + length);
      head.set([0x93, 78, 85, 77, 80, 89, 1, 0, length & 255, length >> 8]);
      head.set(new TextEncoder().encode(dict.padEnd(length - 1) + "\n"), 10);
      downloadBlob(`vertsix_samples_n${n}_N${count}.npy`,
                   new Blob([head, ...all]));
      exactInfo.textContent = `saved ${count} samples: numpy.load gives heights ` +
        `[sample, row, column]` + (averages && averages.cells
          ? ", 0 outside the domain" : "");
    } catch (err) {
      exactInfo.textContent = err.stopped ? `saving ${err.message}`
        : `saving failed: ${err.message}`;
    } finally {
      exactInFlight = false;
      btnAvgAll.disabled = false;
      btnAvgAll.textContent = "save every sample (.npy)";
      btnStop.style.display = "none";
      updateDeltaDisplay();
    }
  });

  btnStop.addEventListener("click", () => stopLocal("stopped"));

  function updateGrowButton() {
    btnGrow.disabled = exactInFlight || !canGrowHere();
  }

  // Fast and approximate. Everything it writes, on the page and in files, says
  // so: exact samples are what this page is for.
  btnGrow.addEventListener("click", async () => {
    const w = currentWeights();
    if (exactInFlight || btnGrow.disabled) return;
    cancelPendingRebuild();
    exactInFlight = busy = true;
    playing = false;
    btnPlay.classList.remove("active");
    btnPlay.textContent = "run";
    btnExact.disabled = btnFluct.disabled = btnAverage.disabled = true;
    btnGrow.disabled = true;
    btnStop.style.display = "";
    hudStatus.textContent = "approximate sampling (this browser)...";
    exactInfo.textContent = "";
    const requestedGen = paramGen, n = parseInt(nSlider.value, 10);
    try {
      const frame = await drawHere(n, w, currentSeed(), (p) => {
        btnGrow.textContent = `growing... ${Math.floor(100 * p.done)}%`;
      }, undefined, "grown");
      acceptExact(frame, w, requestedGen, "this browser");
    } catch (e) {
      exactInfo.textContent = e.stopped ? e.message : `failed: ${e.message}`;
      hudStatus.textContent = "ready";
    } finally {
      btnGrow.textContent = "fast approximate sample";
      btnStop.style.display = "none";
      exactInFlight = busy = false;
      btnFluct.disabled = isStochastic() || isDomain();
      updateDeltaDisplay();
      catchUpWithSize();
    }
  });

  btnExact.addEventListener("click", async () => {
    if (exactInFlight) return;
    const w = currentWeights();
    if (!isExactSafe(w, parseInt(nSlider.value, 10))) return;
    cancelPendingRebuild();
    exactInFlight = true;
    playing = false;
    btnPlay.classList.remove("active");
    btnPlay.textContent = "run";
    busy = true;
    btnExact.disabled = true;
    const n = parseInt(nSlider.value, 10);
    const here = runsHere(w, n);
    hudStatus.textContent =
      `exact sampling (${here ? "this browser" : "server"})...`;

    const requestedGen = paramGen;
    const startTime = Date.now();

    function updateProgressUI(lastT, attempts) {
      const elapsed = Math.round((Date.now() - startTime) / 1000);
      btnExact.textContent = `coalescing... (${elapsed}s)`;
      if (elapsed > 5) {
        let msg = `still running -- larger n or extreme weights can take a while (${elapsed}s elapsed)`;
        if (lastT) msg += `, currently attempting ${lastT} half-sweeps (doubling ${attempts})`;
        exactInfo.textContent = msg;
      }
    }

    // At strongly negative Delta the number of sweeps grows exponentially.
    const need = here && program(methodFor(w, n)) === "cftp-bits"
      ? sweepsToMeet(n, w, isBoundary() ? 0.6 : 1) : 0;
    const furthest = manyCores() > 1 ? WAY_OUT : MOST_SWEEPS;
    const hopeless = need <= furthest ? "" :
      `At this \u0394 the two chains need some ${need.toExponential(0)
        .replace("e+", "\u00b710^")} sweeps to meet at n = ${n}, and this page ` +
      `stops at ${furthest.toLocaleString("en")}: it will most likely not ` +
      `finish. The number grows exponentially with n, so try a smaller one. `;
    if (hopeless) exactInfo.textContent = hopeless;
    try {
      if (here) {
        btnStop.style.display = "";
        const frame = await drawHere(n, w, currentSeed(), (p) => {
          btnExact.textContent = `sampling... ${Math.floor(100 * p.done / p.T)}%`;
          if (Date.now() - startTime > 2000)
            exactInfo.textContent = hopeless +
              `still running in this browser: ${p.done} of ${p.T} sweeps` +
              (p.attempts > 1 ? `, attempt ${p.attempts}. The two chains had ` +
               `not met, so the window was doubled` : ``);
        });
        acceptExact(frame, w, requestedGen, "this browser");
        return;
      }
      const startRes = await fetch("/api/exact/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        // The seed box was not sent here at all, so the "exact sample"
        // button -- the headline feature -- ignored it: the same seed gave a
        // different configuration every time, while the box's tooltip
        // promised reproducibility. The other exact path (fetchExactSample,
        // used by the fluctuation view) did send one, which is why this went
        // unnoticed; a sample drawn with no seed looks exactly as correct as
        // one drawn with it.
        body: JSON.stringify({ n, c_up: w.c1, c_down: w.c2, a1: w.a1,
                               a2: w.a2, b1: w.b1, b2: w.b2,
                               seed: currentSeed(),
                               program: olderProgram ? 1 : 2 }),
      });
      const startData = await startRes.json();
      if (!startData.ok) {
        exactInfo.textContent = `exact sampling failed to start: ${startData.error}`;
        hudStatus.textContent = "ready";
        return;                       // cleanup runs in `finally`
      }

      const jobId = startData.job_id;
      // Bound the poll loop. If the worker thread ever dies without writing
      // a terminal status (OOM kill, hard restart), the job sits at
      // "running" forever and this loop would poll once a second until the
      // tab is closed -- with the button stuck disabled the whole time.
      const POLL_LIMIT_SECONDS = 45 * 60;
      let finished = false;
      let elapsedPolling = 0;
      let consecutiveFailures = 0;
      // A long job means many polls -- a 16 minute run at one poll a second
      // is about a thousand requests. Previously ANY single failure among
      // them threw out of the loop and abandoned the computation, even
      // though the server was still working on it happily. One hiccup in a
      // thousand requests over a free-tier host behind a proxy is close to
      // certain, and a proxy timeout returns an HTML error page, which makes
      // .json() throw rather than returning {ok:false}.
      //
      // So: tolerate isolated failures, and back the interval off as the job
      // ages so a long run does not hammer the server it is waiting on.
      while (!finished) {
        const interval = pollInterval(elapsedPolling);
        await new Promise(resolve => setTimeout(resolve, interval));
        elapsedPolling += interval / 1000;
        if (elapsedPolling > POLL_LIMIT_SECONDS) {
          exactInfo.textContent =
            "gave up waiting for the server after 45 minutes; the job may " +
            "still be running. Try a smaller n.";
          hudStatus.textContent = "ready";
          break;
        }

        let statusData = null;
        try {
          const statusRes = await fetch(`/api/exact/status/${jobId}`);
          statusData = await statusRes.json();
          consecutiveFailures = 0;
        } catch (pollErr) {
          consecutiveFailures++;
          if (consecutiveFailures >= MAX_CONSECUTIVE_FAILURES) {
            exactInfo.textContent =
              `lost contact with the server after ${consecutiveFailures} ` +
              `consecutive failed status checks; the job may still be ` +
              `running on the server.`;
            hudStatus.textContent = "ready";
            break;
          }
          // transient: keep waiting, the computation is still going
          exactInfo.textContent =
            `still running (status check retrying, ` +
            `${consecutiveFailures}/${MAX_CONSECUTIVE_FAILURES})`;
          continue;
        }

        if (!statusData.ok) {
          exactInfo.textContent = `status check failed: ${statusData.error}`;
          hudStatus.textContent = "ready";
          finished = true;
          break;
        }
        if (statusData.status === "running") {
          updateProgressUI(statusData.last_T, statusData.attempts);
        } else if (statusData.status === "done") {
          const exactFrame = frameFromServerData(statusData.frame);
          exactFrame.info = statusData.info || {};
          acceptExact(exactFrame, w, requestedGen, "the server");
          finished = true;
        } else if (statusData.status === "error") {
          exactInfo.textContent = `exact sampling failed: ${statusData.error}`;
          hudStatus.textContent = "ready";
          finished = true;
        }
      }
    } catch (e) {
      exactInfo.textContent = e.stopped ? `exact sample ${e.message}`
        : here ? `exact sampling failed: ${e.message}`
        : "request to server failed (is it reachable?)";
      hudStatus.textContent = "ready";
    } finally {
      // MUST be `finally`. The early `return` on a refused start skipped this
      // cleanup entirely, so exactInFlight stayed true and the button was
      // disabled permanently -- reachable as soon as the server started
      // returning 429 for too many concurrent jobs. Every exit path has to
      // release the flag, not just the happy one.
      btnExact.textContent = "exact sample";
      btnStop.style.display = "none";
      exactInFlight = false;
      busy = false;
      updateDeltaDisplay();
      catchUpWithSize();
    }
  });

  btnSave.addEventListener("click", () => {
    const link = document.createElement("a");
    link.download = "six-vertex-sample.png";
    link.href = canvas.toDataURL("image/png");
    link.click();
  });

  btnSaveSvg.addEventListener("click", () => {
    if (!lastFrame) return;
    const n = lastFrame.n;
    const cell = 4, SVG_RECTS_UP_TO = 512;
    const size = n * cell;
    let rects = "";
    if (viewMode.value === "paths") {
      rects += `<rect x="0" y="0" width="${size}" height="${size}" fill="#ffffff"/>`;
      const wpx = Math.max(0.4, Math.min(cell * 0.16, 10 * cell / n));
      const d = [];
      pathSegments(lastFrame, (x0, y0, x1, y1) =>
        d.push(`M${x0 * cell} ${y0 * cell}L${x1 * cell} ${y1 * cell}`));
      rects += `<path d="${d.join("")}" stroke="${PATH_INK}" stroke-width="${wpx}" ` +
               `fill="none" stroke-linecap="round" stroke-linejoin="round"/>`;
    } else {
      // Every other view is the raster on the screen, so export that: the
      // file cannot then show anything but what the screen does.
      buildOffscreen(lastFrame, viewMode.value);
      if (n > SVG_RECTS_UP_TO) {
        // Millions of rectangles are more than any program opens.
        rects += `<image width="${size}" height="${size}" ` +
          `style="image-rendering:pixelated" href="${off.toDataURL()}"/>`;
      } else {
        const px = offCtx.getImageData(0, 0, n, n).data, out = [];
        const at = (k) => (px[4 * k] << 16) | (px[4 * k + 1] << 8) | px[4 * k + 2];
        for (let i = 0; i < n; i++)
          for (let j = 0; j < n;) {
            if (!faceInDomain(lastFrame, i, j)) { j++; continue; }
            const colour = at(i * n + j), from = j;
            do j++; while (j < n && at(i * n + j) === colour &&
                           faceInDomain(lastFrame, i, j));
            out.push(`<rect x="${from * cell}" y="${i * cell}" ` +
              `width="${(j - from) * cell}" height="${cell}" ` +
              `fill="#${colour.toString(16).padStart(6, "0")}"/>`);
          }
        rects += `<g shape-rendering="crispEdges">${out.join("")}</g>`;
      }
    }
    const curve = arcticShown();
    if (curve) {
      const d = "M" + curve.map(([x, y]) =>
        `${(x * size).toFixed(2)} ${(y * size).toFixed(2)}`).join("L") + "Z";
      for (const [colour, width] of ARCTIC_STROKES)
        rects += `<path d="${d}" fill="none" stroke="${colour}" ` +
                 `stroke-width="${width * size / 900}" stroke-linejoin="round"/>`;
    }
    // Travels inside the file, so a figure can always be traced and redrawn.
    const about = [`vertsix.com, n = ${n}, view: ${viewMode.value}`,
                   ...describeShown()].join("\n")
      .replace(/&/g, "&amp;").replace(/</g, "&lt;");
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${size}" height="${size}" viewBox="0 0 ${size} ${size}"><desc>${about}</desc>${rects}</svg>`;
    const blob = new Blob([svg], { type: "image/svg+xml" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.download = "six-vertex-sample.svg";
    link.href = url;
    link.click();
    URL.revokeObjectURL(url);
  });

  // Python that draws the heights on screen, by the package the page is made
  // from, or null if no seed gives them. tests/test_page.py runs it.
  function pictureCode() {
    if (!shown || !shown.method || !lastFrame) return null;
    const n = lastFrame.n, w = shown.weights, m = shown.method;
    const out = [], use = new Set();
    const draw = (seed) => {
      const take = (name, rest) => { use.add(name); return `${name}(n, w, ${rest})`; };
      const more = shown.model === "domain" ? ", mask=mask"
        : shown.model === "boundary" ? ", boundary=boundary" : "";
      if (shown.model === "stochastic")
        return `stochastic.height_function(*stochastic.sample(n, ${w.b1}, ` +
               `${w.b2}, seed=${seed}))[::-1]`;
      if (shown.approximate)
        return take("grown_sample", `${seed}, program=${shown.program}`) + "[0]";
      if (/^sequential/.test(m)) {
        use.add("exact_sample");
        return `exact_sample(n, **w, seed=${seed})[0]`;
      }
      if (/shuffling/.test(m))
        return /bit sampler/.test(m) ? take("shuffle_sample", seed) + "[0]"
          : take("free_fermion_sample", `1, master_seed=${seed}`) + "[0]";
      return take(/bit sampler/.test(m) ? "bits_sample" : "cftp_sample",
                  seed + more) + "[0]";
    };
    out.push(`n = ${n}`);
    if (shown.model !== "stochastic")
      out.push("w = dict(" + ["a1", "a2", "b1", "b2", "c1", "c2"]
        .map(k => `${k}=${w[k]}`).join(", ") + ")");
    if (shown.model === "domain") {
      const cuts = (c) => `[0, ${c.join(", ")}, n]`;
      out.push(`mask = domain_mask(${cuts(shown.xCuts)}, ${cuts(shown.yCuts)},`,
               `                   ${JSON.stringify(shown.I)})`);
    }
    if (shown.model === "boundary")
      out.push("boundary = piecewise_boundary(n, " +
        ["top", "right", "bottom", "left"]
          .map(k => `${k}=[${shown.sides[k]}]`).join(",\n    ") + ")");
    if (shown.average && averages) {
      const { runs, count } = averages;
      out.push("", "def seeds(first, count):                  # as the page has them",
        "    M = 2 ** 64 - 1",
        "    def mix(z):",
        "        z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9 & M",
        "        z = (z ^ z >> 27) * 0x94d049bb133111eb & M",
        "        return z ^ z >> 31",
        "    at, words = mix((first ^ first >> 64) & M), []",
        "    for _ in range(2 * count - 2):",
        "        at = at + 0x9e3779b97f4a7c15 & M",
        "        words.append(mix(at))",
        "    return [first] + [a << 64 | b for a, b in zip(words[::2], words[1::2])]",
        "");
      if (runs) {
        use.add("exact_run");
        const more = shown.model === "boundary" ? ", boundary=boundary" : "";
        out.push(`H = np.concatenate([exact_run(n, w, min(${runs.size}, ` +
                 `${count} - k), s${more})`,
                 `    for k, s in zip(range(0, ${count}, ${runs.size}), ` +
                 `seeds(${shown.seed}, ${Math.ceil(count / runs.size)}))])`);
      } else
        out.push(`H = np.array([${draw("s")}`,
                 `              for s in seeds(${shown.seed}, ${count})])`);
      out.push("mean, variance = H.mean(0), H.var(0, ddof=1)" +
               (runs ? "    # within a run samples are not independent" : ""));
    } else if (shown.seed2 !== undefined) {
      out.push(`H, G = (${draw("s")} for s in (${shown.seed}, ${shown.seed2}))`,
               "field = (np.asarray(H, float) - G) / 2 ** .5");
    } else out.push(`H = ${draw(shown.seed)}`);
    const text = out.join("\n");
    const first = [
      "# Heights H[row][column], rows from the top, " + (shown.approximate
        ? "of an APPROXIMATE sample, NOT exact." : "of an exact sample."),
      ...(shown.model === "domain" ? ["# They are 0 outside the domain."] : []),
      "# pip install vertsix"];
    if (/\bnp\./.test(text)) first.push("import numpy as np");
    if (shown.model === "stochastic") use.add("stochastic");
    if (shown.model === "boundary") use.add("piecewise_boundary");
    first.push(`from sixvertex import ${[...use].join(", ")}`);
    if (shown.model === "domain")
      first.push("from sixvertex.domains import domain_mask");
    return [...first, "", text, ""].join("\n");
  }

  document.getElementById("btn-code").addEventListener("click", async () => {
    const out = document.getElementById("link-out");
    const box = document.getElementById("code-out"), code = pictureCode();
    box.style.display = code ? "" : "none";
    if (!code) {
      out.textContent = "Only a sample can be drawn again. This picture is a " +
        "state of the live chain, which a seed alone does not fix.";
      return;
    }
    box.value = code;
    try {
      await navigator.clipboard.writeText(code);
      out.textContent = "Copied:";
    } catch (e) {
      out.textContent = "Copy this:";
      box.select();
    }
  });

  document.getElementById("btn-link").addEventListener("click", async () => {
    document.getElementById("code-out").style.display = "none";
    const out = document.getElementById("link-out");
    const link = pictureLink() && pictureLink() + viewPart();
    if (!link) {
      out.textContent = "Only an exact sample has a link. This picture is a " +
        "state of the live chain, which a seed alone does not fix.";
      return;
    }
    try {
      await navigator.clipboard.writeText(link);
      out.textContent = "Copied. It opens this picture, drawn afresh.";
    } catch (e) {
      out.textContent = link;             // no clipboard here: show it instead
    }
  });

  // Ask the server for the authoritative exact-sampling limit. Non-blocking:
  // the hardcoded default above is used until (or unless) this returns.
  const configured = fetch("/api/config")
    .then(r => r.json())
    .then(cfg => {
      if (cfg && typeof cfg.max_exact_n === "number") {
        MAX_EXACT_N = cfg.max_exact_n;
        if (typeof cfg.max_cftp_n === "number") MAX_CFTP_N = cfg.max_cftp_n;
        if (typeof cfg.max_free_fermion_n === "number")
          MAX_FREE_FERMION_N = cfg.max_free_fermion_n;
        updateDeltaDisplay();
      }
    })
    .catch(() => {});
  // A browser that can draw the samples itself is not held to the server's
  // limits. After the config, which would otherwise overwrite these.
  Promise.all([configured, localReady]).then(() => {
    if (localModule === null) return;
    MAX_CFTP_N = Math.max(MAX_CFTP_N, LOCAL_MAX_CFTP_N);
    MAX_ANY_WEIGHTS_N = MAX_SEQUENTIAL_N;       // from exact-worker.js
    MAX_FREE_FERMION_N = Math.max(MAX_FREE_FERMION_N, LOCAL_MAX_AZTEC_N);
    updateDeltaDisplay();
    document.documentElement.dataset.exact = "browser";
  }).then(openLink).then(openingSample);
  window.addEventListener("hashchange", (e) => {
    // setShown may have cleared the address since, not knowing of the link
    const { hash } = new URL(e.newURL);
    if (hash.length > 1 && location.hash.length < 2)
      history.replaceState(null, "", hash);
    openLink();
  });

  // Not the address: that names a picture.
  const getIt = document.getElementById("get-it-section");
  document.querySelector("header .get-it a").addEventListener("click", (e) => {
    e.preventDefault();
    getIt.scrollIntoView({ block: "center" });
  });
  if (window.VERTSIX_HOME)                 // the app, or the package's page
    for (const el of document.querySelectorAll(".get-it")) el.style.display = "none";

  sizeStage();
  localInit();
  setTimeout(hideLoadingScreen, 8000);
})();
