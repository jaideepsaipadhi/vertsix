// Coupling from the past on the graphics card, through WebGPU: the same bit
// sampler as sixvertex/_bits.c, with the same random numbers in the same
// order, so a seed gives the same sample here as anywhere else. All of it is
// integer arithmetic, which every card does alike.
//
// Rows of one parity do not touch one another, and each has a random number
// generator of its own, so one invocation takes a row (of each parity) and
// goes along its words. A dispatch costs some microseconds and a sweep about
// as little, so sweeps are not dispatched singly: a workgroup takes a band of
// rows with DEEP more on either side into its own memory, does DEEP sweeps
// there, and writes back the rows that are its own. What goes wrong at the
// edge of a band moves in by a row a sweep and so does not get to those
// (wasm/bands.c does the same for threads).
//
// The page runs this and the processor's cores on the same sample at once and
// takes whichever is done first, so nothing depends on how good the card is.
importScripts(`exact-worker.js${self.location.search}`);

const DEEP = 8;

function shaderFor({ words, busyWords, rows, own, coin, chains, parity, planes }) {
  const size = own + 2 * DEEP, draws = coin ? 1 : 1 + planes;
  return /* wgsl */`
struct Step {
  a: u32, b: u32, c: u32, count: u32,      // the block's generators at the start
  key0: vec2u, key1: vec2u,
  t0: u32, slot: u32, last: u32, pad: u32,
}
struct Weights { bits: vec4u, low: vec4u, high: vec4u, sure: vec4u,
                 flip3: u32 }
@group(0) @binding(0) var<storage, read> before: array<u32>;
@group(0) @binding(1) var<storage, read_write> after: array<u32>;
@group(0) @binding(2) var<storage, read> may: array<u32>;
@group(0) @binding(3) var<storage, read_write> differ: array<atomic<u32>>;
@group(0) @binding(4) var<uniform> weights: Weights;
@group(1) @binding(0) var<uniform> step: Step;

const WORDS = ${words}u;              // of a row, for one parity of column
const BUSY = ${busyWords}u;           // of those, the ones with anything to do
const ROWS = ${rows};
const OWN = ${own};
const DEEP = ${DEEP};
const SIZE = ${size};
const LINE = ${4 * words}u;           // row r: both parities of row, of column
const STATE = ${4 * words * rows}u;   // of one chain; the generators are last
const BAND = ${size * 4 * words}u;
var<workgroup> X: array<u32, ${chains * size * 4 * words}>;   // chain by chain

fn mul64(x: vec2u, y: vec2u) -> vec2u {
  let a0 = x.x & 0xffffu; let a1 = x.x >> 16u;
  let b0 = y.x & 0xffffu; let b1 = y.x >> 16u;
  let p00 = a0 * b0; let p01 = a0 * b1; let p10 = a1 * b0; let p11 = a1 * b1;
  let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
  let hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
  return vec2u((mid << 16u) | (p00 & 0xffffu), hi + x.x * y.y + x.y * y.x);
}
fn add64(x: vec2u, y: vec2u) -> vec2u {
  let lo = x.x + y.x;
  return vec2u(lo, x.y + y.y + select(0u, 1u, lo < x.x));
}
fn shift64(x: vec2u, k: u32) -> vec2u {    // x ^ x >> k, 0 < k < 32
  return x ^ vec2u((x.x >> k) | (x.y << (32u - k)), x.y >> k);
}
fn mix64(v: vec2u) -> vec2u {
  var x = mul64(shift64(v, 30u), vec2u(0x1ce4e5b9u, 0xbf58476du));
  x = mul64(shift64(x, 27u), vec2u(0x133111ebu, 0x94d049bbu));
  return shift64(x, 31u);
}
// bits_rest(z, sweep, i, j) < rest[k]
fn restBelow(sweep: u32, i: u32, j: u32, k: u32) -> bool {
  // sweep << 40 | i << 20 | j
  let at = vec2u((i << 20u) | j, (sweep << 8u) | (i >> 12u));
  let x = mix64(mix64(add64(step.key0, mul64(at, vec2u(0x7f4a7c15u, 0x9e3779b9u))))
                ^ step.key1);
  let hi = weights.high[k];
  return x.y < hi || (x.y == hi && x.x < weights.low[k]);
}

var<private> ra: u32; var<private> rb: u32; var<private> rc: u32;
fn draw(count: u32) -> u32 {
  let o = ra + rb + count;
  ra = rb ^ (rb >> 9u);
  rb = rc + (rc << 3u);
  rc = ((rc << 21u) | (rc >> 11u)) + o;
  return o;
}
${coin ? "" : `
// What V < |q| leaves open after its first bits, at the bits of look, where
// s is against the sign of q. The level is 0, 1, 2 or 3 as neither, .. of:
// even: 0 or 2; high: 2 or 3.
fn settle(up0: u32, look: u32, even: u32, high: u32, sweep: u32, i: u32,
          col: u32) -> u32 {
  var up = up0;
  var m = look;
  while (m != 0u) {
    let b = countTrailingZeros(m);
    let bit = m & (~m + 1u);
    m ^= bit;
    let k = select(1u, 0u, (even & bit) != 0u) + select(0u, 2u, (high & bit) != 0u);
    let hit = weights.sure[k] != 0u || restBelow(sweep, i, col + 2u * b, k);
    up ^= select(0u, bit, hit);          // it was left at s
  }
  return up;
}`}
// (& and not &&, and no early return, here or in update: some compilers take
// minutes over the branches.)
fn word(at: u32, l: i32, part: u32, w: i32) -> u32 {
  let there = (l >= 0) & (l < SIZE) & (w >= 0) & (w < i32(WORDS));
  let k = select(0u, u32(l) * LINE + part * WORDS + u32(w), there);
  return select(0u, X[at + k], there);
}
fn update(at: u32, l: i32, rp: u32, cp: u32, w: i32, fixed: u32, s: u32,
           ${coin ? "" : "E: vec4u, open: vec4u, sweep: u32, "}i: u32) {
  let no = l + i32(rp) - 1;                // the row above, in the other parity
  let vert = (1u - rp) * 2u + cp;
  let side = rp * 2u + (1u - cp);
  let diag = (1u - rp) * 2u + (1u - cp);
  let N = word(at, no, vert, w);
  let S = word(at, no + 1, vert, w);
  let o = word(at, l, side, w);
  let p = word(at, l, side, w + 2 * i32(cp) - 1);
  let near = select((o << 1u) | (p >> 31u), (o >> 1u) | (p << 31u), cp == 1u);
  let can = fixed & ~((N ^ S) | (N ^ o) | (N ^ near));
  let v = N ^ select(0xffffffffu, 0u, ((${parity}u + rp + cp + 1u) & 1u) == 1u);
  var up = s;
  ${coin ? "" : `
  let d0 = word(at, no, diag, w);
  let d1 = word(at, no + 1, diag, w);
  let e0 = word(at, no, diag, w + 2 * i32(cp) - 1);
  let e1 = word(at, no + 1, diag, w + 2 * i32(cp) - 1);
  let f0 = select((d0 << 1u) | (e0 >> 31u), (d0 >> 1u) | (e0 << 31u), cp == 1u);
  let f1 = select((d1 << 1u) | (e1 >> 31u), (d1 >> 1u) | (e1 << 31u), cp == 1u);
  // for cp = 1 the word at hand is the western one, for cp = 0 the eastern
  let NW = v ^ select(f0, d0, cp == 1u); let NE = v ^ select(d0, f0, cp == 1u);
  let SW = v ^ select(f1, d1, cp == 1u); let SE = v ^ select(d1, f1, cp == 1u);
  // As in _bits.c: x and y are 0 where the diagonals differ; which |q| it is,
  // then its sign; and s stands unless V < |q| and it is against the sign.
  let x0 = NW ^ SE; let y0 = NE ^ SW; let both = ~(x0 | y0);
  let apart = NW ^ NE;
  let c0 = y0 & ~x0; let c1 = x0 & ~y0;
  let c2 = both & ~apart; let c3 = both & apart;
  let sign = ((NW & ~x0) | (NE & x0)) ^ (c3 & weights.flip3);
  let against = s ^ sign;
  up = s ^ (against & ((c0 & E.x) | (c1 & E.y) | (c2 & E.z) | (c3 & E.w)));
  let look = can & against & ((c0 & open.x) | (c1 & open.y) | (c2 & open.z)
                              | (c3 & open.w));
  if (look != 0u) {
    up = settle(up, look, c0 | c2, c2 | c3, sweep, i, 64u * u32(w) + cp);
  }`}
  let me = at + u32(l) * LINE + (rp * 2u + cp) * WORDS + u32(w);
  let C = X[me];
  X[me] = C ^ (can & (C ^ up ^ v));
}

@compute @workgroup_size(${size})
fn main(@builtin(workgroup_id) group: vec3u,
        @builtin(local_invocation_index) index: u32) {
  let l = i32(index);
  let r = i32(group.x) * OWN - DEEP + l;
  let real = r >= 0 && r < ROWS;
  var gen: array<vec3u, 2>;
  for (var q = 0u; q < LINE; q++) {
    for (var c = 0u; c < ${chains}u; c++) {
      X[c * BAND + index * LINE + q] =
        select(0u, before[c * STATE + u32(max(r, 0) % ROWS) * LINE + q], real);
    }
  }
  if (step.t0 == 0u) {
    for (var rp = 0u; rp < 2u; rp++) {
      ra = step.a; rb = step.b; rc = step.c + u32(2 * r) + rp;
      for (var k = 0u; k < 16u; k++) { _ = draw(step.count + k); }
      gen[rp] = vec3u(ra, rb, rc);
    }
  } else if (real) {
    for (var q = 0u; q < 6u; q++) {
      gen[q / 3u][q % 3u] = before[2u * STATE + u32(r) * 6u + q];
    }
  }
  workgroupBarrier();
  for (var t = step.t0; t < step.t0 + ${DEEP}u; t++) {
    for (var rp = 0u; rp < 2u; rp++) {
      if (real) {
        ra = gen[rp].x; rb = gen[rp].y; rc = gen[rp].z;
        var count = step.count + 16u + t * ${2 * busyWords * draws}u;
        let i = u32(2 * r) + rp;
        for (var cp = 0u; cp < 2u; cp++) {
          for (var w = 0u; w < BUSY; w++) {
            let s = draw(count);
            count++;
            ${coin ? "" : `
            var E = vec4u(0u); var open = vec4u(0xffffffffu);
            for (var b = 0u; b < ${planes}u; b++) {
              let R = vec4u(draw(count));
              count++;
              let one = vec4u(0u) - ((weights.bits >> vec4u(b)) & vec4u(1u));
              E |= open & ~R & one;
              open &= ~(R ^ one);
            }`}
            let fixed = may[u32(r) * LINE + (rp * 2u + cp) * WORDS + w];
            for (var c = 0u; c < ${chains}u; c++) {
              update(c * BAND, l, rp, cp, i32(w), fixed, s, ${coin ? "" : "E, open, t, "}i);
            }
          }
        }
        gen[rp] = vec3u(ra, rb, rc);
      }
      workgroupBarrier();
    }
  }
  if (real && l >= DEEP && l < DEEP + OWN) {
    var other = 0u;
    for (var q = 0u; q < LINE; q++) {
      for (var c = 0u; c < ${chains}u; c++) {
        after[c * STATE + u32(r) * LINE + q] = X[c * BAND + index * LINE + q];
      }
      ${chains === 2 ? "other |= X[index * LINE + q] ^ X[BAND + index * LINE + q];" : ""}
    }
    for (var q = 0u; q < 6u; q++) {
      after[2u * STATE + u32(r) * 6u + q] = gen[q / 3u][q % 3u];
    }
    if (other != 0u && step.last != 0u) { atomicOr(&differ[step.slot], 1u); }
  }
}`;
}

let device = null;
async function openDevice() {
  if (device) return device;
  const adapter = self.navigator.gpu &&
    await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("no graphics card");
  const { maxComputeWorkgroupStorageSize, maxComputeInvocationsPerWorkgroup,
          maxComputeWorkgroupSizeX } = adapter.limits;
  device = await adapter.requestDevice({ requiredLimits: {
    maxComputeWorkgroupStorageSize, maxComputeInvocationsPerWorkgroup,
    maxComputeWorkgroupSizeX } });
  device.lost.then(() => { device = null; pipelines.clear(); });
  return device;
}

// Compiling one takes a card's driver up to some tenths of a second; they
// depend on the size but not on the weights.
const pipelines = new Map();
async function pipelineFor(d, shape) {
  const key = JSON.stringify(shape);
  if (!pipelines.has(key)) {
    const module = d.createShaderModule({ code: shaderFor(shape) });
    const wrong = (await module.getCompilationInfo()).messages
      .find(m => m.type === "error");
    if (wrong) throw new Error(`line ${wrong.lineNum}: ${wrong.message}`);
    pipelines.set(key, await d.createComputePipelineAsync({
      layout: d.createPipelineLayout({ bindGroupLayouts: d.layouts }),
      compute: { module, entryPoint: "main" } }));
    if (pipelines.size > 12) pipelines.delete(pipelines.keys().next().value);
  }
  return pipelines.get(key);
}

const MOST_BLOCKS = 512;                      // in one submission

async function drawOnCard(x, job, progress, stopped) {
  const { n, w: weight, edge, region, seed } = job;
  const d = await openDevice();
  if (stopped()) return null;
  const { z, lo, hi, gap } = openBits(x, { ...job, seed: normaliseSeed(seed) });
  const look = need(x.vt_alloc(4 * 28));
  x.vt_bits_look(z, look);
  // z->parity is known only once the heights have been split into bits
  x.vt_bits_start(z, lo, hi);
  x.vt_bits_look(z, look);
  const info = new Uint32Array(x.memory.buffer, look, 28).slice();
  const [words, stride, busyWords, busyRows, parity, coin, chain0, chain1, free,
         pad, planes, block] = info;
  const rows = busyRows + 1;                  // and the rim below them
  const limit = d.limits;
  const most = Math.min(job.most || 128, limit.maxComputeInvocationsPerWorkgroup,
    limit.maxComputeWorkgroupSizeX,
    Math.floor(limit.maxComputeWorkgroupStorageSize / (32 * words)));
  const own = Math.min(most - 2 * DEEP, rows);     // job.most is for the tests
  if (own < 4) throw new Error("too large for this card");
  const groups = Math.ceil(rows / own), line = 4 * words, state = line * rows;

  if (!d.layouts) {
    const buffer = (binding, type, hasDynamicOffset = false) => (
      { binding, visibility: 4, buffer: { type, hasDynamicOffset } });
    d.layouts = [
      d.createBindGroupLayout({ entries: [
        buffer(0, "read-only-storage"), buffer(1, "storage"),
        buffer(2, "read-only-storage"), buffer(3, "storage"),
        buffer(4, "uniform")] }),
      d.createBindGroupLayout({ entries: [buffer(0, "uniform", true)] })];
  }
  const shape = { words, busyWords, rows, own, coin, parity, planes };
  const made = [];
  const buffer = (size, usage) => {
    const b = d.createBuffer({ size, usage });
    made.push(b);
    return b;
  };
  const U = GPUBufferUsage;
  try {
    const two = await pipelineFor(d, { ...shape, chains: 2 });
    const one = pipelineFor(d, { ...shape, chains: 1 });
    one.catch(() => {});
    if (stopped()) return null;
    const store = U.STORAGE | U.COPY_DST | U.COPY_SRC;
    const grid = [0, 1].map(() => buffer(4 * (2 * state + 6 * rows), store));
    const may = buffer(4 * state, store), differ = buffer(4 * MOST_BLOCKS, store);
    const answer = buffer(4 * MOST_BLOCKS, U.MAP_READ | U.COPY_DST);
    const steps = buffer(256 * MOST_BLOCKS * (block / DEEP), U.UNIFORM | U.COPY_DST);
    const constants = buffer(80, U.UNIFORM | U.COPY_DST);
    const level = k => info.subarray(12 + 4 * k, 16 + 4 * k);
    const all = f => [0, 1, 2, 3].map(k => f(level(k)));
    d.queue.writeBuffer(constants, 0, new Uint32Array([
      ...all(q => q[0]), ...all(q => q[1]), ...all(q => q[2]),
      ...all(q => q[3] & 1), level(3)[3] >> 1 ? 0xffffffff : 0, 0, 0, 0]));

    // The arrays of _bits.c hold a word of consecutive rows together, these
    // all the words of a row.
    const each = (f) => {
      for (let part = 0; part < 4; part++)
        for (let w = 0; w < words; w++) {
          const from = (part * (words + 2) + w + 1) * stride + pad;
          for (let r = 0; r < rows; r++)
            f(from + r, r * line + part * words + w);
        }
    };
    const memory = () => new Uint32Array(x.memory.buffer);
    const take = (at) => {
      const out = new Uint32Array(state), m = memory();
      each((there, here) => { out[here] = m[at / 4 + there]; });
      return out;
    };
    d.queue.writeBuffer(may, 0, take(free));
    const bind = [0, 1].map(k => d.createBindGroup({ layout: d.layouts[0],
      entries: [grid[k], grid[1 - k], may, differ, constants].map(
        (b, binding) => ({ binding, resource: { buffer: b } })) }));
    const bindStep = d.createBindGroup({ layout: d.layouts[1], entries: [
      { binding: 0, resource: { buffer: steps, size: 48 } }] });
    const words8 = need(x.vt_alloc(32 * MOST_BLOCKS));

    let attempts = 1, blocks = 1;
    for (let from = firstBlocks(gap, weight, edge ? 0.6 : 1);
         from * block <= MOST_SWEEPS; from *= 2, attempts++) {
      x.vt_bits_start(z, lo, hi);
      d.queue.writeBuffer(grid[0], 0, take(chain0));
      d.queue.writeBuffer(grid[0], 4 * state, take(chain1));
      let at = 0, met = false;                // which grid holds the state
      for (let b = from; b > 0;) {
        const count = Math.min(blocks, b), began = performance.now();
        x.vt_bits_words(x.seedAt, x.seedLength, b, count, words8);
        const w8 = new Uint32Array(x.memory.buffer, words8, 8 * count);
        const each64 = block / DEEP, par = new Uint32Array(64 * count * each64);
        for (let k = 0; k < count; k++)
          for (let q = 0; q < each64; q++)
            par.set([w8[8 * k], w8[8 * k + 1], w8[8 * k + 2], w8[8 * k + 3],
                     w8[8 * k + 4], w8[8 * k + 5], w8[8 * k + 6], w8[8 * k + 7],
                     q * DEEP, k, q === each64 - 1 ? 1 : 0],
                    64 * (k * each64 + q));
        d.queue.writeBuffer(steps, 0, par);
        const code = d.createCommandEncoder();
        if (!met) code.clearBuffer(differ, 0, 4 * count);
        const pass = code.beginComputePass();
        pass.setPipeline(met ? await one : two);
        for (let k = 0; k < count * each64; k++) {
          pass.setBindGroup(0, bind[at]);
          pass.setBindGroup(1, bindStep, [256 * k]);
          pass.dispatchWorkgroups(groups);
          at = 1 - at;
        }
        pass.end();
        code.copyBufferToBuffer(differ, 0, answer, 0, 4 * count);
        d.queue.submit([code.finish()]);
        await answer.mapAsync(GPUMapMode.READ, 0, 4 * count);
        const said = new Uint32Array(answer.getMappedRange(0, 4 * count));
        if (!met) met = said.some(v => v === 0);
        answer.unmap();
        if (stopped()) return null;
        b -= count;
        // submissions of about 20 ms, so that the screen is still drawn
        const ms = performance.now() - began;
        blocks = Math.max(1, Math.min(MOST_BLOCKS, 4 * blocks,
                                      Math.round(count * 20 / ms)));
        progress({ T: from * block, attempts, done: (from - b) * block });
      }
      if (!met) continue;
      const result = buffer(4 * state, U.MAP_READ | U.COPY_DST);
      const code = d.createCommandEncoder();
      code.copyBufferToBuffer(grid[at], 0, result, 0, 4 * state);
      d.queue.submit([code.finish()]);
      await result.mapAsync(GPUMapMode.READ);
      const got = new Uint32Array(result.getMappedRange()), m = memory();
      each((there, here) => { m[chain0 / 4 + there] = got[here]; });
      x.vt_bits_result(z, lo);
      const N = (n + 1) * (n + 1);
      return { H: Int16Array.from(new Float64Array(x.memory.buffer, lo, N)),
               info: { sweeps: from * block, attempts, method: "cftp-bits",
                       seed: Number(normaliseSeed(seed)), card: true } };
    }
    throw new Error(`did not coalesce within ${MOST_SWEEPS} sweeps`);
  } finally {
    made.forEach(b => b.destroy());
  }
}

let kernel = null, current = 0;
self.onmessage = async ({ data }) => {
  const mine = ++current;                     // {stop: true} is no more than that
  if (data.stop) return;
  const stopped = () => mine !== current;
  try {
    if (!kernel) kernel = (await WebAssembly.instantiate(data.module, {})).exports;
    const got = await drawOnCard({ ...kernel }, data,
      p => { if (!stopped()) self.postMessage({ progress: p }); }, stopped);
    if (got && !stopped()) self.postMessage({ done: got }, [got.H.buffer]);
  } catch (e) {
    if (!stopped()) self.postMessage({ error: e.message });
  }
};
