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

function drawCftp(x, n, w, seed, progress) {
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

  let count = 64;
  for (let T = firstWindow(n, w), attempts = 1; T <= MAX_T; T *= 2, attempts++) {
    const L = doubles(lo, N), U = doubles(hi, N);
    for (let i = 0; i <= n; i++) {
      for (let j = 0; j <= n; j++) {
        L[i * size + j] = Math.abs(i - j);
        U[i * size + j] = Math.min(i + j, 2 * n - i - j);
      }
    }
    for (let k = T; k > 0;) {
      const take = Math.min(count, k), t0 = Date.now();
      if (x.vt_sweeps(lo, hi, pu, n, sd, words.length, k, take)) need(0);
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
    if (same)
      return { H: Int16Array.from(a),
               info: { sweeps: T, attempts, method: "cftp" } };
  }
  throw new Error(`did not coalesce within ${MAX_T} sweeps`);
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

function draw(x, { n, w, seed, method }, progress) {
  const s = normaliseSeed(seed);
  const got = method === "aztec" ? drawAztec(x, n, w, s)
                                 : drawCftp(x, n, w, s, progress || (() => {}));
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
function countTypes(H, n, cAt) {
  const size = n + 1, tally = new Int32Array(16);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const k = i * size + j;
      const tl = H[k], tr = H[k + 1], bl = H[k + size], br = H[k + size + 1];
      const f = (bl > tl ? 8 : 0) | (tr > tl ? 4 : 0) |
                (br > bl ? 2 : 0) | (br > tr ? 1 : 0);
      tally[f]++;
      if (cAt && (f === 3 || f === 12)) cAt[i * n + j]++;
    }
  }
  return ["a1", "a2", "b1", "b2", "c1", "c2"]
    .map(t => tally[FACE_ORDER.indexOf(t)]);
}

if (typeof self !== "undefined" && typeof window === "undefined") {
  let ready = null;                   // kept, so one worker can draw many
  self.onmessage = async (e) => {
    try {
      if (!ready) ready = WebAssembly.instantiate(e.data.module, {});
      const { exports } = await ready;
      const got = draw(exports, e.data, p => self.postMessage({ progress: p }));
      self.postMessage({ done: got }, [got.H.buffer]);
    } catch (err) {
      self.postMessage({ error: err.message });
    }
  };
}
