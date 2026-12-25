// Exact sampling in the visitor's own browser.
//
// The heavy part is static/exact.wasm, compiled from the same C the server
// runs (see wasm/). This file is the part the server does in Python: the
// starting pair, the doubling schedule and the seed handling of
// sixvertex/cftp_exact.py. The two must agree exactly, because a seed has to
// give the same sample wherever it is drawn; tests/test_wasm.py holds them to
// that bit for bit.
"use strict";

const MASK32 = 0xffffffffn, MASK64 = (1n << 64n) - 1n;
const MAX_T = 1 << 21;

// Six weights in the order of the packed face bits (l, t, b, r). Generated
// from sixvertex/faces.py, and tested against it.
const FACE_ORDER = ["a1", null, null, "c2", null, null, "b2", null,
                    null, "b1", null, null, "c1", null, null, "a2"];

// A negative seed means what it means on the server: itself modulo 2^32.
function normaliseSeed(seed) {
  const s = BigInt(seed);
  return s >= 0n ? s : ((s % (1n << 32n)) + (1n << 32n)) % (1n << 32n);
}

function seedWords(s) {
  const words = [];
  do { words.push(Number(s & MASK32)); s >>= 32n; } while (s > 0n);
  return words;
}

// _estimate_T: how many sweeps to try first.
function firstWindow(n, w) {
  if (n < 64) return 8;
  const A = w.a1 * w.a2, B = w.b1 * w.b2, C = w.c1 * w.c2;
  if ((A + B - C) / (2 * Math.sqrt(A * B)) >= -2) return Math.ceil(2.5 * n * n);
  let T = 8;
  while (T < 2.5 * n * n) T *= 2;
  return T;
}

function need(pointer) {
  if (!pointer) throw new Error("this browser ran out of memory for a " +
                                "sample of this size");
  return pointer;
}

// --- boundary conditions other than domain wall ---------------------------
// sixvertex/boundary.py, restated; the reasons are given there. An "edge" is
// an (n+1) x (n+1) array of which only the rim is read.

function parseSide(text, name) {
  const v = text.split(/[\s,;]+/).filter(Boolean).map(t => {
    const m = t.match(/^([-+]?[\d.]+)(?:\/([\d.]+))?$/);
    return m ? Number(m[1]) / (m[2] === undefined ? 1 : Number(m[2])) : NaN;
  });
  if (v.length < 2 || !v.every(Number.isFinite))
    throw new Error(`${name}: give at least two heights, such as 0, 1/2, 1`);
  return v;
}

function boundaryFromSides(n, sides) {
  const s = {};
  for (const [name, v] of Object.entries(sides)) {
    s[name] = Array.from({ length: n + 1 }, (_, t) => {
      const x = t * (v.length - 1) / n;
      const k = Math.min(Math.floor(x), v.length - 2);
      return v[k] + (v[k + 1] - v[k]) * (x - k);
    });
  }
  for (const [a, i, b, j, where] of [
    ["top", 0, "left", 0, "top left"], ["top", n, "right", 0, "top right"],
    ["bottom", 0, "left", n, "bottom left"],
    ["bottom", n, "right", n, "bottom right"]]) {
    if (Math.abs(s[a][i] - s[b][j]) > 1e-9)
      throw new Error(`${a} and ${b} disagree at the ${where} corner: ` +
                      `${+s[a][i].toFixed(6)} and ${+s[b][j].toFixed(6)}`);
  }
  const nearest = (g, parity) => {
    const t = Math.floor(Math.floor(g * n * 1e6 + 0.5) / 1e6 + 1);
    return t - (((t - parity) % 2) + 2) % 2;
  };
  const size = n + 1, H = new Int32Array(size * size);
  for (let k = 0; k <= n; k++) {
    H[k * size] = nearest(s.left[k], k);
    H[k * size + n] = nearest(s.right[k], k + n);
    H[k] = nearest(s.top[k], k);
    H[n * size + k] = nearest(s.bottom[k], k + n);
  }
  return H;
}

// Smallest and largest height functions with this rim. Two passes over the
// grid give the distance bounds exactly for the L1 metric on a square.
function extremesOf(n, edge) {
  const size = n + 1, N = size * size;
  const lo = new Int32Array(N).fill(-1e9), hi = new Int32Array(N).fill(1e9);
  const rim = [];
  for (let k = 0; k <= n; k++) rim.push(k, n * size + k, k * size, k * size + n);
  for (const k of rim) lo[k] = hi[k] = edge[k];
  const pull = (k, m) => {
    if (lo[m] - 1 > lo[k]) lo[k] = lo[m] - 1;
    if (hi[m] + 1 < hi[k]) hi[k] = hi[m] + 1;
  };
  for (let i = 0; i <= n; i++)
    for (let j = 0; j <= n; j++) {
      const k = i * size + j;
      if (i > 0) pull(k, k - size);
      if (j > 0) pull(k, k - 1);
    }
  for (let i = n; i >= 0; i--)
    for (let j = n; j >= 0; j--) {
      const k = i * size + j;
      if (i < n) pull(k, k + size);
      if (j < n) pull(k, k + 1);
    }
  for (const k of rim) {
    if (lo[k] === edge[k] && hi[k] === edge[k]) continue;
    const at = q => [Math.floor(q / size), q % size], [i, j] = at(k);
    let worst = k, excess = -Infinity, dist = 0;
    for (const q of rim) {
      const [a, b] = at(q), d = Math.abs(a - i) + Math.abs(b - j);
      const e = Math.abs(edge[q] - edge[k]) - d;
      if (e > excess) { excess = e; worst = q; dist = d; }
    }
    throw new Error(
      `no configuration has this boundary: the heights at (${i}, ${j}) and ` +
      `(${at(worst).join(", ")}) differ by ${Math.abs(edge[worst] - edge[k])}` +
      `, more than their distance ${dist}`);
  }
  return { lo, hi };
}

// --- general domains: the square with blocks removed ------------------------
// The parts of sixvertex/domains.py that turn cuts and blocks into a starting
// pair. A corner is pinned if it is outside the domain or its height is forced
// by the boundary; every other one must be surrounded by four cells, or the
// coupling is not known to be monotone.
function domainRegion(n, xCuts, yCuts, I) {
  const X = [0, ...xCuts, n], Y = [0, ...yCuts, n], size = n + 1;
  for (const [name, lines] of [["row", I],
                               ["column", I[0].map((_, v) => I.map(r => r[v]))]])
    lines.forEach((line, k) => {
      const at = line.map((x, q) => (x ? q : -1)).filter(q => q >= 0);
      if (at.length && at[at.length - 1] - at[0] + 1 !== at.length)
        throw new Error(`I is not convex: ${name} ${k} = [${line.join(", ")}] ` +
                        "is not a contiguous block of ones");
    });
  const cells = new Uint8Array(n * n);
  for (let u = 0; u < 3; u++)
    for (let v = 0; v < 3; v++)
      if (I[u][v])
        for (let i = Y[v]; i < Y[v + 1]; i++)
          cells.fill(1, i * n + X[u], i * n + X[u + 1]);
  const cell = (i, j) => i >= 0 && j >= 0 && i < n && j < n &&
                         cells[i * n + j] === 1;

  // The four boundary rules, as height steps from corner p to corner q.
  const steps = new Map();
  const force = (p, q, d) => {
    for (const [a, b, e] of [[p, q, d], [q, p, -d]]) {
      if (!steps.has(a)) steps.set(a, []);
      steps.get(a).push([b, e]);
    }
  };
  let first = -1;
  for (let i = 0; i < n; i++) {
    let a = 0, b = n - 1;
    while (a < n && !cell(i, a)) a++;
    if (a === n) throw new Error("every row must contain at least one cell " +
                                 "(a path enters each row)");
    while (!cell(i, b)) b--;
    if (i === 0) first = a;
    force(i * size + a, (i + 1) * size + a, 1);
    force(i * size + b + 1, (i + 1) * size + b + 1, -1);
  }
  for (let j = 0; j < n; j++) {
    let a = 0, b = n - 1;
    while (a < n && !cell(a, j)) a++;
    if (a === n) throw new Error("every column must contain at least one " +
                                 "cell (a path leaves each column)");
    while (!cell(b, j)) b--;
    force(a * size + j, a * size + j + 1, 1);
    force((b + 1) * size + j, (b + 1) * size + j + 1, -1);
  }
  const none = () => new Error(
    "this domain carries no valid configuration -- about half of the convex " +
    "patterns do not, and whether one does depends on the cut positions as " +
    "well as on I. Try moving a cut or filling in a block.");
  const known = new Map([[first, 0]]);
  for (const stack = [first]; stack.length;) {
    const p = stack.pop();
    for (const [q, d] of steps.get(p) || []) {
      const h = known.get(p) + d;
      if (!known.has(q)) { known.set(q, h); stack.push(q); }
      else if (known.get(q) !== h) throw none();
    }
  }

  // lo and hi, along edges that bound a cell. Passes until nothing moves.
  const N = size * size, FAR = 1e9;
  const lo = new Int32Array(N).fill(-FAR), hi = new Int32Array(N).fill(FAR);
  for (const [p, h] of known) lo[p] = hi[p] = h;
  const across = (i, j) => cell(i, j) || cell(i - 1, j);      // to (i, j + 1)
  const down = (i, j) => cell(i, j) || cell(i, j - 1);        // to (i + 1, j)
  let moved = true;
  const pull = (k, m) => {
    if (lo[m] - 1 > lo[k]) { lo[k] = lo[m] - 1; moved = true; }
    if (hi[m] + 1 < hi[k]) { hi[k] = hi[m] + 1; moved = true; }
  };
  while (moved) {
    moved = false;
    for (let i = 0; i <= n; i++)
      for (let j = 0; j <= n; j++) {
        if (i > 0 && down(i - 1, j)) pull(i * size + j, (i - 1) * size + j);
        if (j > 0 && across(i, j - 1)) pull(i * size + j, i * size + j - 1);
      }
    for (let i = n; i >= 0; i--)
      for (let j = n; j >= 0; j--) {
        if (i < n && down(i, j)) pull(i * size + j, (i + 1) * size + j);
        if (j < n && across(i, j)) pull(i * size + j, i * size + j + 1);
      }
  }
  for (const [p, h] of known) if (lo[p] !== h || hi[p] !== h) throw none();

  const fixed = new Uint8Array(N).fill(1);
  for (let i = 0; i <= n; i++)
    for (let j = 0; j <= n; j++) {
      const k = i * size + j;
      const around = cell(i, j) + cell(i - 1, j) + cell(i, j - 1) +
                     cell(i - 1, j - 1);
      if (!around) { lo[k] = hi[k] = 0; continue; }
      if (known.has(k)) continue;
      if (around !== 4 || lo[k] <= -FAR / 2 || hi[k] >= FAR / 2 ||
          lo[k] > hi[k] || (hi[k] - lo[k]) % 2)
        throw new Error("exact sampling is not justified on this domain: " +
          `corner (${i}, ${j}) is free but not surrounded by four cells ` +
          "joined to the boundary");
      fixed[k] = 0;
    }
  return { lo, hi, fixed, cells };
}

// The first coupling-from-the-past program, kept for the links made with it.
function runCftp(x, { n, w, edge, region }, seed, progress) {
  const size = n + 1, N = size * size;
  x.vt_reset();
  const lo = need(x.vt_alloc(N * 8)), hi = need(x.vt_alloc(N * 8));
  const tbl = need(x.vt_alloc(128)), pu = need(x.vt_alloc(128));
  const words = seedWords(seed);
  const sd = need(x.vt_alloc(4 * words.length));
  // Views are made afresh each time: growing the memory detaches old ones.
  const doubles = (p, len) => new Float64Array(x.memory.buffer, p, len);
  new Uint32Array(x.memory.buffer, sd, words.length).set(words);
  doubles(tbl, 16).set(FACE_ORDER.map(k => (k ? w[k] : 0)));
  x.vt_build_pu(tbl, pu);

  const start = region || (edge ? extremesOf(n, edge) : null);
  let fixed = 0;
  if (region) {
    fixed = need(x.vt_alloc(N * 8));
    doubles(fixed, N).set(region.fixed);
  }
  // Domains meet much sooner than the square's first window allows for. The
  // window does not affect the sample, only how long finding it takes.
  const first = region ? Math.max(16, Math.ceil(n * n / 8)) : firstWindow(n, w);
  let count = 64;
  for (let T = first, attempts = 1; T <= MAX_T; T *= 2, attempts++) {
    const L = doubles(lo, N), U = doubles(hi, N);
    if (start) { L.set(start.lo); U.set(start.hi); }
    else for (let i = 0; i <= n; i++) {
      for (let j = 0; j <= n; j++) {
        L[i * size + j] = Math.abs(i - j);
        U[i * size + j] = Math.min(i + j, 2 * n - i - j);
      }
    }
    for (let k = T; k > 0;) {
      const take = Math.min(count, k), t0 = Date.now();
      if (x.vt_sweeps(lo, hi, pu, n, sd, words.length, k, take, fixed)) need(0);
      k -= take;
      // pieces of roughly a tenth of a second, in whole coalescence checks
      const ms = Date.now() - t0;
      if (take === count && ms < 60 && count < 65536) count *= 2;
      else if (ms > 250 && count > 64) count /= 2;
      progress({ T, attempts, done: T - k });
    }
    const a = doubles(lo, N), b = doubles(hi, N);
    let same = true;
    for (let i = 0; i < N && same; i++) same = a[i] === b[i];
    if (same) {
      return { H: Int16Array.from(a),
               info: { sweeps: T, attempts, method: "cftp" } };
    }
  }
  throw new Error(`did not coalesce within ${MAX_T} sweeps`);
}

// The bit sampler: sixvertex/bits.py and _bits.c. A sample at n = 128 takes
// this a few hundredths of a second where the one above takes seconds, but a
// seed names a different sample. That one stays for links made with it.
const BLOCK = 64;                         // sweeps

const MOST_SWEEPS = 1 << 24;
function sweepsToMeet(gap, w, share) {
  const A = w.a1 * w.a2, B = w.b1 * w.b2, C = w.c1 * w.c2;
  const d = (A + B - C) / (2 * Math.sqrt(A * B));
  const kappa = Math.max(0, 0.019 * (-d - 2), 0.036 * (-d - 2.6));
  const level = 0.4 / (1 + 0.3 * Math.max(0, -d - 5)) *
                Math.expm1(Math.min(60, kappa * gap));
  const perSite = 1.2 + 0.12 * Math.max(0, Math.log2(gap / 64)) +
                  2.8 * Math.max(0, d) ** 2 + level;
  return share * perSite * gap * gap;
}
function firstBlocks(gap, w, share) {
  return Math.max(1, Math.min(MOST_SWEEPS / BLOCK,
                              Math.ceil(sweepsToMeet(gap, w, share) / BLOCK)));
}

// How many bands to cut a sample into, found out by trying. The sample is the
// same for any number (wasm/team.c), so they can be timed on the sample itself.
// How many are best depends on the size and the weights, on how many cores are
// real, and on what else the computer is doing; and with too many threads for
// the cores there are, one is several times faster than all.
class Bands {
  constructor(x, z) {
    Object.assign(this, { x, z, met: 0, wait: 100 });
    need(x.vt_team_open(z));
    this.sizes = [1, 2, 3, 4, 6, 8, 12, 16].filter(k =>
      k <= x.threads && x.vt_team_bands(z, k) === k);
    this.cost = {};                                  // ms a block, by size
    this.best = 1;
    this.try();
  }
  try() { this.queue = this.sizes.slice(); this.tried = performance.now(); }

  run(sd, length, from) {
    if (Atomics.load(this.x.halt, 0)) throw new Error("not needed any more");
    // again from time to time, at first soon: helpers may still be starting
    if (!this.queue.length && performance.now() - this.tried > this.wait) {
      this.wait = Math.min(1000, 2 * this.wait);
      this.try();
    }
    const trial = this.queue.length > 0, k = trial ? this.queue.shift() : this.best;
    this.x.vt_team_bands(this.z, k);
    const guess = this.cost[k] || this.cost[this.best] || Infinity;
    const blocks = Math.max(1, Math.min(from, Math.round((trial ? 2 : 50) / guess)));
    const t = performance.now();
    const met = this.x.vt_bits_run(this.z, sd, length, from, blocks);
    this.cost[k] = (performance.now() - t) / blocks;
    // A larger number has to be worth it.
    if (trial && !this.queue.length)
      this.best = this.sizes.reduce((a, b) =>
        this.cost[b] < 0.95 * this.cost[a] ? b : a);
    if (met && !this.met) this.try();                // half the work from here
    this.met = met;
    return { met, blocks };
  }
}

// The sampler opened, with its two extreme configurations.
function openBits(x, { n, w, edge, region, seed }) {
  const size = n + 1, N = size * size;
  x.vt_reset();
  const lo = need(x.vt_alloc(N * 8)), hi = need(x.vt_alloc(N * 8));
  const words = seedWords(seed), sd = need(x.vt_alloc(4 * words.length));
  const fixed = region ? need(x.vt_alloc(N * 8)) : 0;
  const doubles = (p) => new Float64Array(x.memory.buffer, p, N);
  if (region) doubles(fixed).set(region.fixed);
  const z = need(x.vt_bits_open(n, w.a1 * w.a2, w.b1 * w.b2, w.c1 * w.c2,
                                fixed));
  new Uint32Array(x.memory.buffer, sd, words.length).set(words);
  const L = doubles(lo), U = doubles(hi);
  const start = region || (edge ? extremesOf(n, edge) : null);
  if (start) { L.set(start.lo); U.set(start.hi); }
  else for (let i = 0; i <= n; i++)
    for (let j = 0; j <= n; j++) {
      L[i * size + j] = Math.abs(i - j);
      U[i * size + j] = Math.min(i + j, 2 * n - i - j);
    }
  let gap = 1;
  for (let k = 0; k < N; k++) gap = Math.max(gap, U[k] - L[k]);
  Object.assign(x, { seedAt: sd, seedLength: words.length });
  return { z, lo, hi, gap, sd, words };
}

function drawBits(x, job, seed, progress) {
  const { n, w, edge } = job, N = (n + 1) * (n + 1);
  const { z, lo, hi, gap, sd, words } = openBits({ ...x }, { ...job, seed });
  const doubles = (p) => new Float64Array(x.memory.buffer, p, N);
  const team = x.threads > 1 && new Bands(x, z);
  let count = 1, attempts = 1;
  for (let from = firstBlocks(gap, w, edge ? 0.6 : 1); from * BLOCK <= MOST_SWEEPS;
       from *= 2, attempts++) {
    x.vt_bits_start(z, lo, hi);
    let met = 0;
    for (let b = from; b > 0;) {
      const take = Math.min(count, b), t0 = Date.now();
      if (team) {
        const took = team.run(sd, words.length, b);
        met = took.met;
        b -= took.blocks;
        progress({ T: from * BLOCK, attempts, done: (from - b) * BLOCK });
        continue;
      }
      met = x.vt_bits_run(z, sd, words.length, b, take);
      b -= take;
      const ms = Date.now() - t0;
      if (take === count && ms < 60 && count < 65536) count *= 2;
      else if (ms > 250 && count > 1) count /= 2;
      progress({ T: from * BLOCK, attempts, done: (from - b) * BLOCK });
    }
    if (met) {
      x.vt_bits_result(z, lo);
      return { H: Int16Array.from(doubles(lo)),
               info: { sweeps: from * BLOCK, attempts, method: "cftp-bits" } };
    }
  }
  throw new Error(`did not coalesce within ${MOST_SWEEPS} sweeps`);
}

function drawAztec(x, n, w, seed) {
  const N = (n + 1) * (n + 1);
  x.vt_reset();
  const out = need(x.vt_alloc(N * 8));
  const rc = x.vt_aztec(n, BigInt.asIntN(64, seed & MASK64),
                        BigInt.asIntN(64, (seed >> 64n) & MASK64),
                        (w.b1 * w.b2) / (w.c1 * w.c2), out);
  if (rc) throw new Error(`the shuffling sampler failed with code ${rc}`);
  return { H: Int16Array.from(new BigInt64Array(x.memory.buffer, out, N), Number),
           info: { sweeps: 0, attempts: 1, method: "aztec-shuffling" } };
}

// Shuffling with one bit per height: sixvertex/_bits.c.
function drawShuffled(x, { n, w }, seed) {
  const N = (n + 1) * (n + 1);
  x.vt_reset();
  const words = seedWords(seed), sd = need(x.vt_alloc(4 * words.length));
  const out = need(x.vt_alloc(N * 8));
  new Uint32Array(x.memory.buffer, sd, words.length).set(words);
  if (x.vt_shuffle(n, (w.a1 * w.a2) / (w.c1 * w.c2), sd, words.length, out))
    need(0);
  return { H: Int16Array.from(new Float64Array(x.memory.buffer, out, N)),
           info: { sweeps: 0, attempts: 1, method: "shuffle-bits" } };
}

function uniforms(x, seed, count) {
  x.vt_reset();
  const words = seedWords(seed);
  const sd = need(x.vt_alloc(4 * words.length)), out = need(x.vt_alloc(8 * count));
  new Uint32Array(x.memory.buffer, sd, words.length).set(words);
  x.vt_uniforms(sd, words.length, count, out);
  return new Float64Array(x.memory.buffer, out, count).slice();
}

// --- the sequential sampler: any weights, small n --------------------------
// Row by row from the top, each row drawn from its exact conditional law. That
// needs the weight of everything below, for every possible row. A row of
// heights is a string of n steps up or down, kept as the bits of an integer,
// first step highest.
//
// sixvertex/exact.py finds those weights by going through all pairs of rows,
// 30 s at n = 14. Here a row is replaced vertex by vertex, which takes n 2^n
// steps a row, so that n = 20 is a matter of a second. Same law, same random
// numbers, same order of the rows, hence the same samples.
const MAX_SEQUENTIAL_N = 20;
let sequentialTables = null;             // kept for the next sample of a run

function sequentialSetUp(x, n, w, edge) {
  const key = JSON.stringify([n, w]) + (edge ? edge.join() : "");
  if (sequentialTables && sequentialTables.key === key) return sequentialTables;
  const size = n + 1, full = 1 << n;
  if (!edge) {
    edge = new Int32Array(size * size);
    for (let k = 0; k <= n; k++) {
      edge[k] = edge[k * size] = k;
      edge[n * size + k] = edge[k * size + n] = n - k;
    }
  } else extremesOf(n, edge);             // throws if nothing has this rim
  const bitsOf = (i) => {
    let m = 0;
    for (let j = 0; j < n; j++)
      m = 2 * m + (edge[i * size + j + 1] > edge[i * size + j] ? 1 : 0);
    return m;
  };
  // Below row i: 0 or 1 for whether the left and the right side step up.
  const left = [], right = [];
  for (let i = 0; i < n; i++) {
    left.push(edge[(i + 1) * size] > edge[i * size] ? 1 : 0);
    right.push(edge[(i + 1) * size + n] > edge[i * size + n] ? 1 : 0);
  }
  // Row by row from the bottom, by wasm/sequential.c. Only ratios within a
  // row matter, so it scales each row's weights to at most 1.
  x.vt_reset();
  const ws = need(x.vt_alloc(48)), B = need(x.vt_alloc(8 * full));
  const can = need(x.vt_alloc(full));
  const R = need(x.vt_alloc(4 * full)), V = need(x.vt_alloc(8 * full));
  const view = (T, p, len) => new T(x.memory.buffer, p, len);
  view(Float64Array, ws, 6).set([w.a1, w.a2, w.b1, w.b2, w.c1, w.c2]);
  view(Float64Array, B, full).fill(0);
  view(Uint8Array, can, full).fill(0);
  view(Float64Array, B, full)[bitsOf(n)] = 1;
  view(Uint8Array, can, full)[bitsOf(n)] = 1;
  const rows = new Array(size), below = new Array(size);
  for (let i = n; i >= 0; i--) {
    const count = x.vt_seq_row(n, i < n ? 1 : 0, B, can, left[i] || 0,
                               right[i] || 0, ws, R, V);
    if (count === -2) need(0);
    // A row that can occur but whose weight was lost would be left out of the
    // sample without a word.
    if (count < 0)
      throw new Error("these weights are too far apart for the " +
                      "sequential method at this n");
    rows[i] = view(Int32Array, R, count).slice();
    below[i] = view(Float64Array, V, count).slice();
  }
  sequentialTables = { key, edge, left, right, rows, below, start: bitsOf(0) };
  return sequentialTables;
}

function drawSequential(x, { n, w, edge }, seed) {
  if (n > MAX_SEQUENTIAL_N)
    throw new Error(`the sequential method stops at n = ${MAX_SEQUENTIAL_N}`);
  const t = sequentialSetUp(x, n, w, edge), size = n + 1;
  const u = uniforms(x, seed, n), H = new Int16Array(size * size);
  // weight of the vertex with these edges, by (l, t, b, r)
  const weight = new Float64Array(16);
  FACE_ORDER.forEach((k, f) => { if (k) weight[f] = w[k]; });
  let row = t.start;
  const write = (i) => {
    let h = t.edge[i * size];
    H[i * size] = h;
    for (let j = 0; j < n; j++) {
      h += (row >> (n - 1 - j)) & 1 ? 1 : -1;
      H[i * size + j + 1] = h;
    }
  };
  write(0);
  for (let i = 0; i < n; i++) {
    // The rows that fit under this one, in increasing order, with their sums
    // so far. Step by step, since most first steps rule out most rows: a few
    // thousand are left of the 184756 at n = 20.
    const next = t.rows[i + 1], value = t.below[i + 1], end = t.right[i];
    const fits = [], cdf = [];
    let sum = 0;
    const walk = (bit, l, m, p, lo, hi) => {      // next[lo .. hi - 1] match m
      if (lo === hi) return;
      if (bit < 0) {
        if (l === end) { sum += p * value[lo]; fits.push(m); cdf.push(sum); }
        return;
      }
      const up = (row >> bit) & 1, M = m | (1 << bit);
      let a = lo, b = hi;                 // where the rows with this bit start
      while (a < b) {
        const mid = (a + b) >> 1;
        if (next[mid] < M) a = mid + 1; else b = mid;
      }
      for (let dn = 0; dn < 2; dn++) {
        const r = l + dn - up;
        if (r === 0 || r === 1)
          walk(bit - 1, r, dn ? M : m, p * weight[8 * l + 4 * up + 2 * dn + r],
               dn ? a : lo, dn ? hi : a);
      }
    };
    walk(n - 1, t.left[i], 0, 1, 0, next.length);
    let k = 0;
    while (cdf[k] / sum <= u[i]) k++;
    row = fits[k];
    write(i + 1);
  }
  return { H, info: { sweeps: 0, attempts: 1, method: "exact-sequential" } };
}

// --- the stochastic model: one pass, vertex by vertex ----------------------
// wasm/stochastic.c, which is sixvertex/stochastic.py restated. h[i][j] enters
// vertex (i, j) from the left and v[i][j] from below; row 0 is the bottom. H
// has the top row of the picture first.
function drawStochastic(x, { n, w }, seed) {
  if (!(w.b1 > 0 && w.b1 < 1 && w.b2 > 0 && w.b2 < 1))
    throw new Error("b1 and b2 must lie strictly between 0 and 1");
  const size = n + 1, words = seedWords(seed);
  x.vt_reset();
  const sd = need(x.vt_alloc(4 * words.length));
  const h = need(x.vt_alloc(n * size)), v = need(x.vt_alloc(size * n));
  const H = need(x.vt_alloc(2 * size * size));
  new Uint32Array(x.memory.buffer, sd, words.length).set(words);
  x.vt_stochastic(n, w.b1, w.b2, sd, words.length, h, v, H);
  const copy = (T, at, length) => new T(x.memory.buffer, at, length).slice();
  return { H: copy(Int16Array, H, size * size), h: copy(Uint8Array, h, n * size),
           v: copy(Uint8Array, v, size * n),
           info: { method: "stochastic-sequential" } };
}

function draw(x, job, progress) {
  const s = normaliseSeed(job.seed);
  const got = job.method === "aztec" ? drawAztec(x, job.n, job.w, s)
    : job.method === "sequential" ? drawSequential(x, job, s)
    : job.method === "grown" ? drawGrown(x, job, progress || (() => {}))
    : job.method === "stochastic" ? drawStochastic(x, job, s)
    : job.method === "shuffle-bits" ? drawShuffled(x, job, s)
    : job.method === "cftp-bits" ? drawBits(x, job, s, progress || (() => {}))
    : runCftp(x, job, s, progress || (() => {}));
  got.info.seed = Number(s);
  return got;
}

// Seeds for a run of many samples. The first is the seed itself, so sample 0
// is the one the page draws for that seed.
//
// Not seed + 1, seed + 2, ...: the shuffling sampler puts the seed straight
// into the generator's state, and samples drawn from consecutive seeds were
// measured to be biased (see sixvertex/_aztec.py). And a run from seed 7 must
// not share samples with a run from seed 8. So: 128 bits of splitmix64.
function runSeeds(seed, count) {
  const mix = (z) => {
    z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & MASK64;
    z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & MASK64;
    return z ^ (z >> 31n);
  };
  const s = normaliseSeed(seed), GOLDEN = 0x9e3779b97f4a7c15n;
  let at = mix((s ^ (s >> 64n)) & MASK64);
  const next = () => mix(at = (at + GOLDEN) & MASK64);
  const out = [s];
  while (out.length < count) out.push((next() << 64n) | next());
  return out;
}

// Vertex counts of one DWBC sample, [a1, a2, b1, b2, c1, c2], and, if cAt is
// given, a tally of where the c vertices are.
// Vertices on the diagonal from the top left corner before the first that is
// not of the corner's type: where the frozen corner ends.
function frozenDiagonal(H, n) {
  const size = n + 1;
  const same = (k) => {
    const at = k * size + k, h = H[at];
    return H[at + 1] - h === H[1] - H[0] && H[at + size] - h === H[size] - H[0] &&
           H[at + size + 1] - h === H[size + 1] - H[0];
  };
  let k = 1;
  while (k < n && same(k)) k++;
  return k;
}

// A SAMPLE CUT IN TIME, for where the chains take many times n^2 sweeps to meet.
//
// The past is cut in segments, and workers run them side by side, each from the
// two extremes (run). What everything ends up as after segments j, j - 1, ..., 0
// lies between what the two ends of segment j become in segments j - 1, ..., 0.
// Taking a state through a segment (mend) is short work if a path has been run
// there with which it soon falls in, and then stays: where that path ends is
// where it goes. The extremes are not enough for that. There is a flat region
// that can lie at several levels and seldom changes them, so each segment is
// also run from configurations flat at each of the likely ones. All of this
// can be done for all segments at once; and what is left is to follow the ends
// of ever earlier segments through a table, until they come to the same place,
// which is the sample. The random numbers belong to times, so it is the one
// that a single run from far enough back would give.
class Segment {
  constructor(x, job) {
    this.x = x;
    const { z, lo, hi } = openBits(x, { ...job, seed: normaliseSeed(job.seed) });
    Object.assign(this, { z, lo, n: job.n });
    const N = (job.n + 1) ** 2, look = need(x.vt_alloc(4 * 28));
    x.vt_bits_start(z, lo, hi);
    x.vt_bits_look(z, look);
    const [words, stride] = new Uint32Array(x.memory.buffer, look, 2);
    this.size = 4 * (words + 2) * stride;
    // the level in the middle of what is possible, where most is
    const L = new Float64Array(x.memory.buffer, lo, N).slice();
    const U = new Float64Array(x.memory.buffer, hi, N).slice();
    let most = -1, sum = 0, sites = 0;
    for (let i = 0; i < N; i++) {
      if (U[i] - L[i] > most) { most = U[i] - L[i]; sum = sites = 0; }
      if (U[i] - L[i] === most) { sum += U[i] + L[i]; sites++; }
    }
    const middle = Math.round(sum / sites) / 2;    // flat ones are at m and m + 1
    const from = Number.isInteger(middle) ? [-2, -1, 0, 1] : [-1.5, -0.5, 0.5];
    const flat = from.map(d => {
      const m = middle + d;
      return L.map((v, i) => Math.min(U[i],
        Math.max(v, (v - m) % 2 === 0 ? m : m + 1)));
    });
    this.starts = [L, ...flat, U].map((H, c) => {
      need(x.vt_bits_chain(z, c));
      const at = need(x.vt_alloc(8 * N));
      new Float64Array(x.memory.buffer, at, N).set(H);
      x.vt_bits_put(z, c, at);
      return this.chain(c).slice();
    });
  }
  chain(c) {
    return new Uint32Array(this.x.memory.buffer,
                           this.x.vt_bits_chain(this.z, c), this.size);
  }

  // Blocks from, from - 1, ... in `marks` steps of `every`, for some states at
  // once, which after a step in which two are the same go on as one. After each
  // step seen(k, states) says which need not go on.
  go({ from, marks, every }, states, seen) {
    const { x, z, size } = this;
    let where = states.map((_, c) => c), slots = states.map((_, c) => c);
    states.forEach((state, c) => this.chain(c).set(state));
    for (let k = 0; k < marks; k++) {
      x.vt_bits_chains(z, slots.length);
      const met = x.vt_bits_run(z, x.seedAt, x.seedLength, from - k * every, every);
      if (slots.length === 2 && met) this.chain(1).set(this.chain(0));
      let now = slots.map((_, c) => this.chain(c).slice());
      const first = now.map((a, c) => now.findIndex((b, d) =>
        d === c || same(a, b)));
      where = where.map(c => (c < 0 ? c : first[c]));
      const done = seen(k, where.map(c => (c < 0 ? null : now[c])));
      where = where.map((c, i) => (done && done[i] ? -1 : c));
      const kept = [...new Set(where.filter(c => c >= 0))].sort((a, b) => a - b);
      if (!kept.length) return;
      kept.forEach((c, d) => { if (c !== d) this.chain(d).set(now[c]); });
      where = where.map(c => (c < 0 ? c : kept.indexOf(c)));
      slots = kept;
    }
  }

  // All the paths of a segment, as they are at the end of each step.
  run(place) {
    const { starts, size } = this, count = starts.length;
    const paths = new Uint32Array(place.marks * count * size);
    this.go(place, starts, (k, states) => {
      states.forEach((s, c) => paths.set(s, (k * count + c) * size));
    });
    return { paths, count };
  }

  // Where states are at the end of a segment: with which path, or by themselves.
  mend({ paths, count, states, ...place }) {
    const { size } = this, out = states.map(() => null);
    this.go(place, states, (k, now) => now.map((state, i) => {
      if (!state) return true;
      for (let c = 0; c < count; c++)
        if (same(state, paths, (k * count + c) * size)) {
          out[i] = { path: c };
          return true;
        }
      if (k === place.marks - 1) out[i] = { state };
      return false;
    }));
    return out;
  }

  heights(state) {
    const { x, n } = this;
    this.chain(0).set(state);
    x.vt_bits_result(this.z, this.lo);
    return Int16Array.from(
      new Float64Array(x.memory.buffer, this.lo, (n + 1) * (n + 1)));
  }
}

function same(a, b, at = 0) {
  for (let i = 0; i < a.length; i++) if (a[i] !== b[at + i]) return false;
  return true;
}

// The same for an approximate sample (wasm/crew.c), whose steps are few and long:
// two of them for a trial, and the choice at one size is where the next begins.
class Crew {
  constructor(x, s) {
    Object.assign(this, { x, s, size: 0, here: 0, best: 1 });
    need(x.vt_crew_open(s));
    this.all = [1, 2, 4, 6, 8, 12, 16].filter(k => k <= x.threads);
  }
  go() {
    const { x, s } = this;
    if (Atomics.load(x.halt, 0)) throw new Error("not needed any more");
    const size = x.vt_crew_size(s), here = x.vt_crew_here();
    if (!size) return x.vt_crew_go(s, here);       // the chains of the first
    if (size !== this.size || here !== this.here) {
      // Another size, or more helpers than before: try the numbers about the
      // best so far, or, when helpers have come, about two thirds of them all.
      if (here !== this.here)
        this.best = this.all.reduce((a, k) => k <= Math.max(1, here * 2 / 3) ? k : a, 1);
      Object.assign(this, { size, here, cost: {} });
      const at = this.all.indexOf(this.best);
      this.queue = [this.best, this.all[at + 1], this.all[at - 1]]
        .filter(k => k && k <= here).flatMap(k => [k, k]);
    }
    const trial = this.queue.length > 0, k = trial ? this.queue.shift() : this.best;
    const t = performance.now(), rc = x.vt_crew_go(s, k);
    const took = performance.now() - t;
    if (trial && !rc && x.vt_crew_size(s) === size) {
      this.cost[k] = Math.min(this.cost[k] || Infinity, took);
      if (!this.queue.length)
        this.best = Object.keys(this.cost).map(Number)
          .reduce((a, b) => this.cost[b] < 0.95 * this.cost[a] ? b : a);
    }
    return rc;
  }
}

// An approximate sample, grown from a small size (sixvertex/_loops.c). For the
// weights it can do see canGrow.
// program: 6, or 2 to 5 for one that a link from before names.
function drawGrown(x, { n, w, seed, program = 6 }, progress) {
  x.vt_reset();
  const words = seedWords(normaliseSeed(seed));
  const sd = need(x.vt_alloc(4 * words.length));
  new Uint32Array(x.memory.buffer, sd, words.length).set(words);
  const s = need(x.vt_grow_open(n, w.a1 * w.a2, w.b1 * w.b2, w.c1 * w.c2, sd,
                                words.length, program));
  const crew = x.threads > 1 && new Crew(x, s);
  let rc = 0, told = 0;
  while (!rc) {
    rc = crew ? crew.go() : x.vt_grow_go(s);
    if (performance.now() - told > 100) {
      told = performance.now();
      progress({ done: x.vt_grow_share(s), T: 1, attempts: 1 });
    }
  }
  if (rc !== 1) throw new Error("not enough memory for this size");
  return { H: Int16Array.from(new Int32Array(
             x.memory.buffer, x.vt_grow_heights(s), (n + 1) * (n + 1))),
           info: { method: "grown", program,
                   seed: Number(normaliseSeed(seed)) } };
}

// Many exact samples from one (sixvertex/runs.py, _loops.c): the first by the
// method of the job, each other some steps on from the one before, which keep
// the law. Yields { H }, the first with its info.
const runSteps = n => Math.max(1, Math.floor(n * Math.cbrt(n) / 192 + 0.5));
function* drawRun(x, job, seed, count) {
  const { n, w } = job, N = (n + 1) * (n + 1);
  const first = draw(x, { ...job, seed });
  yield first;
  if (count === 1) return;
  x.vt_reset();
  const words = seedWords(normaliseSeed(seed));
  const sd = need(x.vt_alloc(4 * words.length)), at = need(x.vt_alloc(4 * N));
  new Uint32Array(x.memory.buffer, sd, words.length).set(words);
  new Int32Array(x.memory.buffer, at, N).set(first.H);
  const s = need(x.vt_run_open(at, n, w.a1 * w.a2, w.b1 * w.b2, w.c1 * w.c2,
                               sd, words.length));
  for (let k = 1; k < count; k++) {
    const from = x.vt_run_go(s, runSteps(n));
    yield { H: Int16Array.from(new Int32Array(x.memory.buffer, from, N)) };
  }
}

// --- the engine of the app ------------------------------------------------
// The app has the same C as a program of its own (engine/engine.c, which says what
// goes to and fro; app/engine.js runs it), faster than a page can be. The samples
// are the same, so if anything is wrong with it, the module here goes on from the
// sample where it stopped.
let engineHere = typeof location !== "undefined" && typeof fetch !== "undefined" &&
                 /[?&]engine=1/.test(location.search);
const ENGINE_METHODS = ["cftp-bits", "shuffle-bits", "grown"];

// Samples of the job from each of the seeds, or `count` of a run from the one.
async function* samples(x, job, seeds, count = 0, progress = () => {}) {
  let k = 0;
  // shuffling takes no longer than bringing the samples here
  if (engineHere && (job.method === "cftp-bits" || job.method === "grown")) {
    try {
      for await (const got of fromEngine(job, seeds, count, progress)) {
        k++;
        yield got;
      }
      return;
    } catch (err) {
      if (err.final) throw err;
      engineHere = false;
    }
  }
  if (count) {
    for (const got of drawRun(x, job, seeds[0], count)) if (k-- <= 0) yield got;
  } else for (; k < seeds.length; k++)
    yield draw(x, { ...job, seed: seeds[k] }, progress);
}

function engineRequest({ n, w, method, edge, region, program = 6 }, seeds, count) {
  const N = (n + 1) * (n + 1), bits = method === "cftp-bits";
  const ends = !bits ? null : region || (edge ? extremesOf(n, edge) : null);
  let gap = n;                       // of the two extremes, where they are widest
  if (ends) {
    gap = 1;
    for (let k = 0; k < N; k++) gap = Math.max(gap, ends.hi[k] - ends.lo[k]);
  }
  const out = new ArrayBuffer(64 + 20 * seeds.length +
                              (ends ? 4 * N + (region ? N : 0) : 0));
  const head = new DataView(out);
  [0x36787476, ENGINE_METHODS.indexOf(method), n, program, seeds.length, count,
   runSteps(n), !ends ? 0 : region ? 2 : 1,
   bits ? firstBlocks(gap, w, edge ? 0.6 : 1) : 1, MOST_SWEEPS / BLOCK]
    .forEach((v, k) => head.setUint32(4 * k, v, true));
  [w.a1 * w.a2, w.b1 * w.b2, w.c1 * w.c2]
    .forEach((v, k) => head.setFloat64(40 + 8 * k, v, true));
  let at = 64;
  for (const seed of seeds) {
    const words = seedWords(normaliseSeed(seed));
    [words.length, ...words].forEach((v, k) => head.setUint32(at + 4 * k, v, true));
    at += 20;
  }
  if (ends) {
    for (const h of [ends.lo, ends.hi])
      for (let k = 0; k < N; k++, at += 2) head.setInt16(at, h[k], true);
    if (region) new Uint8Array(out, at).set(region.fixed);
  }
  return out;
}

async function* fromEngine(job, seeds, count, progress) {
  const res = await fetch(`engine?threads=${job.threads || 1}`,
                          { method: "POST", body: engineRequest(job, seeds, count) });
  if (!res.ok) throw new Error("no engine");
  const reader = res.body.getReader();
  let chunk = new Uint8Array(0), from = 0, k = 0;
  const read = async (length) => {
    const out = new Uint8Array(length);
    for (let have = 0; have < length;) {
      if (from === chunk.length) {
        const { value, done } = await reader.read();
        if (done) throw new Error("the engine stopped");
        chunk = value;
        from = 0;
      }
      const some = Math.min(length - have, chunk.length - from);
      out.set(chunk.subarray(from, from + some), have);
      have += some;
      from += some;
    }
    return out.buffer;
  };
  const N = (job.n + 1) * (job.n + 1);
  for (;;) {
    const [type, length] = new Uint32Array(await read(8));
    const body = await read(length);
    if (type === 4) break;
    if (type === 1) {
      const [done, T, attempts] = new Float64Array(body);
      progress({ done, T, attempts });
    } else if (type === 2) {
      const [sweeps, attempts] = new Uint32Array(body, 0, 2);
      const seed = Number(normaliseSeed(seeds[count ? 0 : k]));
      yield { H: new Int16Array(body, 8, N), info: job.method === "grown"
        ? { method: "grown", program: job.program || 6, seed, engine: true }
        : { sweeps, attempts, method: job.method, seed, engine: true } };
      k++;
    } else {
      const err = new Error(new TextDecoder().decode(body));
      err.final = /coalesce/.test(err.message);
      throw err;
    }
  }
  if (k !== (count || seeds.length)) throw new Error("the engine stopped");
}

function canGrow(w) {
  const A = w.a1 * w.a2, B = w.b1 * w.b2, C = w.c1 * w.c2;
  const a = Math.sqrt(A), b = Math.sqrt(B), c = Math.sqrt(C);
  return A > 0 && B > 0 && C > 0 && a <= b + c && b <= a + c &&
         A + B - C <= 0.9 * 2 * a * b && A + B - C >= -4 * 2 * a * b * (1 + 1e-9);
}

// Samples added up as an average needs them, by wasm/tally.c. The sums live in
// the module's memory, below what each sample uses and gives up again.
class Tally {
  constructor(x, job) {
    const { n, region } = this.job = job, N = (n + 1) * (n + 1);
    this.x = x;
    x.vt_keep(0);
    x.vt_reset();
    this.sum = need(x.vt_alloc(8 * N));
    this.sumSq = need(x.vt_alloc(8 * N));
    this.cAt = need(x.vt_alloc(4 * n * n));
    this.H = need(x.vt_alloc(2 * N));
    this.types = need(x.vt_alloc(24));
    this.cells = region ? need(x.vt_alloc(n * n)) : 0;
    x.vt_keep(1);
    this.view(Float64Array, this.sum, N).fill(0);
    this.view(Float64Array, this.sumSq, N).fill(0);
    this.view(Int32Array, this.cAt, n * n).fill(0);
    if (region) this.view(Uint8Array, this.cells, n * n).set(region.cells);
    const m = n >> 1;                       // is the centre in the domain?
    // sums of the height times that at the centre
    this.withCentre = null;
    this.lines = job.method === "stochastic" || region || job.edge ? null
      : new Float64Array(LINES * n);
    this.centre = !region || [0, 1].some(a => [0, 1].some(b =>
      region.cells[(m - a) * n + m - b]));
    if (this.centre) this.withCentre = new Float64Array(N);
  }
  // The memory moves when it grows, so a view is good for one use.
  view(T, at, length) { return new T(this.x.memory.buffer, at, length); }

  // Returns the first sample, and for each its row of the per-sample table: vertices of each
  // type, height at the centre, frozen stretch, height at the far corner, and
  // the sum of the heights inside.
  async add(seeds) {
    const rows = [];
    let first = null;
    for await (const got of samples(this.x, this.job, seeds)) {
      first = first || got;
      rows.push(this.record(got.H));
    }
    return { first, rows };
  }

  // The samples of one run, and where its lines go down. The sums over a run,
  // squared, are added up as well: the variance needs them (setAverages).
  async run(seed, count, tell) {
    const { n } = this.job, N = (n + 1) * (n + 1), rows = [];
    const before = this.view(Float64Array, this.sum, N).slice();
    const lines = this.lines && this.lines.slice();
    let first = null, told = performance.now(), quiet = 0;
    for await (const got of samples(this.x, this.job, [seed], count)) {
      first = first || got;
      rows.push(this.record(got.H));
      quiet++;
      if (performance.now() - told > 100) {
        tell(quiet);
        quiet = 0;
        told = performance.now();
      }
    }
    tell(quiet);
    if (!this.runSq) this.runSq = new Float64Array(N);
    const sum = this.view(Float64Array, this.sum, N);
    if (!this.runWithCentre) this.runWithCentre = new Float64Array(N);
    const mid = (n >> 1) * (n + 1) + (n >> 1), own = sum[mid] - before[mid];
    for (let k = 0; k < N; k++) {
      const d = sum[k] - before[k];
      this.runSq[k] += d * d;
      this.runWithCentre[k] += d * own;
    }
    return { first, rows,
             lines: lines && this.lines.map((v, k) => v - lines[k]) };
  }

  record(H) {
    const { n, method, region, edge } = this.job, size = n + 1;
    const stochastic = method === "stochastic";
    this.view(Int16Array, this.H, size * size).set(H);
    if (this.lines) countLines(H, n, this.lines);
    if (this.withCentre) {
      const sum = this.withCentre, own = H[(n >> 1) * size + (n >> 1)];
      for (let k = 0; k < sum.length; k++) sum[k] += own * H[k];
    }
    this.x.vt_tally(this.H, n, stochastic ? 1 : 0, this.cells, this.sum,
                    this.sumSq, this.cAt, this.types);
    return [
      ...this.view(Int32Array, this.types, 6),
      this.centre ? H[(n >> 1) * size + (n >> 1)] : NaN,
      stochastic || region || edge ? NaN : frozenDiagonal(H, n),
      stochastic ? H[n] : NaN,
      region ? NaN : sumInside(H, n)];
  }

  close() {
    const { n } = this.job, N = (n + 1) * (n + 1);
    const out = { sum: this.view(Float64Array, this.sum, N).slice(),
                  sumSq: this.view(Float64Array, this.sumSq, N).slice(),
                  cAt: this.view(Int32Array, this.cAt, n * n).slice(),
                  lines: this.lines || new Float64Array(0),
                  runSq: this.runSq || new Float64Array(0),
                  withCentre: this.withCentre || new Float64Array(0),
                  runWithCentre: this.runWithCentre || new Float64Array(0) };
    this.x.vt_keep(0);
    return out;
  }
}

// Line k, for k = 1, 2, ..., is the k-th row of heights in from a side. With
// domain walls the height goes down along it at exactly k steps, near where the
// arctic curve touches that side. Adds to into[(k - 1) n + j] how many of the
// four sides have line k go down at step j. Exchanging rows and columns, or
// half a turn, takes every side to the top one and leaves the law as it is.
const LINES = 5;
function countLines(H, n, into) {
  const size = n + 1;
  for (let k = 1; k <= LINES && k < n; k++)
    for (const [start, step] of [
      [k * size, 1], [(n - k) * size + n, -1],              // top, bottom
      [k, size], [n * size + n - k, -size]])                // left, right
      for (let j = 0, at = start; j < n; j++, at += step)
        if (H[at + step] < H[at]) into[(k - 1) * n + j]++;
}

// Of the heights that are not on the boundary: a whole number, so exact.
function sumInside(H, n) {
  let sum = 0;
  for (let i = 1; i < n; i++)
    for (let k = i * (n + 1) + 1, end = k + n - 1; k < end; k++) sum += H[k];
  return sum;
}

function countTypes(H, n, cAt, cells, stochastic) {
  const size = n + 1, tally = new Int32Array(16);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      if (cells && !cells[i * n + j]) continue;
      const k = i * size + j;
      const tl = H[k], tr = H[k + 1], bl = H[k + size], br = H[k + size + 1];
      // An edge is occupied where the height goes up along it, rightwards or
      // down the picture; in the stochastic model, where it goes down.
      const f = !stochastic
        ? (bl > tl ? 8 : 0) | (tr > tl ? 4 : 0) |
          (br > bl ? 2 : 0) | (br > tr ? 1 : 0)
        : (bl < tl ? 8 : 0) | (tr < tl ? 4 : 0) |
          (br < bl ? 2 : 0) | (br < tr ? 1 : 0);
      tally[f]++;
      if (cAt && (f === 3 || f === 12)) cAt[i * n + j]++;
    }
  }
  return ["a1", "a2", "b1", "b2", "c1", "c2"]
    .map(t => tally[FACE_ORDER.indexOf(t)]);
}

if (typeof self !== "undefined" && typeof window === "undefined") {
  let ready = null;                   // kept, so one worker can draw many
  // With `memory`, one of several workers on the same memory (wasm/team.c).
  const start = async ({ module, memory, threads, halt }) => {
    const { exports } = await WebAssembly.instantiate(module,
      memory ? { env: { memory } } : {});
    return memory ? { ...exports, memory, threads, halt } : exports;
  };
  let tally = null, segment = null;
  const answer = async (e) => {
    try {
      const progress = p => self.postMessage({ progress: p });
      if (!ready) ready = start(e.data);
      const exports = await ready;
      if (e.data.help) {                // one of a team, from now on
        exports.__stack_pointer.value = exports.vt_help_stack(e.data.help);
        exports.vt_help(e.data.help);
      }
      if (e.data.segment) {
        const { open, run, mend, heights } = e.data.segment;
        if (open) segment = new Segment({ ...exports }, open);
        if (run) {
          const got = segment.run(run);
          self.postMessage({ ran: got }, [got.paths.buffer]);
        }
        if (mend) {
          self.postMessage({ mended: segment.mend(mend) });
        }
        if (heights) self.postMessage({ heights: segment.heights(heights) });
        return;
      }
      if (e.data.tally === "open") {
        tally = new Tally(exports, e.data);
        return;
      }
      if (e.data.tally === "add") {
        const { first, rows } = await tally.add(e.data.seeds);
        self.postMessage({ added: rows, first: e.data.from === 0 ? first : undefined });
        return;
      }
      if (e.data.tally === "run") {
        const { seed, count, from } = e.data;
        const got = await tally.run(seed, count, some => self.postMessage({ some }));
        self.postMessage({ added: got.rows, lines: got.lines,
                           first: from === 0 ? got.first : undefined });
        return;
      }
      if (e.data.run) {                 // the samples themselves
        const { seed, count } = e.data.run;
        let at = 0;
        for await (const got of samples(exports, e.data, [seed], count))
          self.postMessage({ done: got, at: at++, more: at < count });
        return;
      }
      if (e.data.tally === "close") {
        const closed = tally.close();
        tally = null;
        self.postMessage({ closed }, Object.values(closed).map(a => a.buffer));
        return;
      }
      for await (const got of samples(exports, e.data, [e.data.seed], 0, progress))
        self.postMessage({ done: got }, [got.H.buffer]);
    } catch (err) {
      self.postMessage({ error: err.message });
    }
  };
  // One at a time: the first message waits for the module, the next must not
  // overtake it.
  let queue = Promise.resolve();
  self.onmessage = (e) => { queue = queue.then(() => answer(e)); };
}
