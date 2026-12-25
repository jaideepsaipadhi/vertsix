// The samplers as a program of their own (../engine/engine.c), which uses all of
// this processor's vectors where a page has 128 bits of them. The page's workers
// send it requests at vertsix-app://page/engine?threads=K and read the samples as
// they come; what they send and get is described in engine.c. If anything is
// wrong with it, they draw the same samples themselves.
const { app } = require("electron");
const { execFile, spawn } = require("child_process");
const fs = require("fs"), path = require("path");

const SYSTEM = { win32: "win", darwin: "mac" }[process.platform] || "linux";
const EXE = SYSTEM === "win" ? ".exe" : "";
const FOLDER = app.isPackaged ? path.join(process.resourcesPath, "engine")
  : path.join(__dirname, "..", "build", "engine", `${SYSTEM}-${process.arch}`);
const END = 4, RESTS = 60000;

// The best of the builds that this processor can run, or null.
const file = new Promise((resolve) => {
  if (process.env.VERTSIX_ENGINE === "0") return resolve(null);
  const of = (level) => path.join(FOLDER, `engine-${level}${EXE}`);
  execFile(of(1), ["--level"], { timeout: 10000, windowsHide: true }, (error, out) => {
    if (error) return resolve(null);
    resolve([4, 3, 1].filter(v => v <= Number(out)).map(of).find(f => fs.existsSync(f))
            || null);
  });
});

// Each does one request at a time, and waits a minute for the next.
const all = new Set();
async function take(threads) {
  for (const e of all)
    if (e.idle && e.threads === threads) {
      e.idle = false;
      clearTimeout(e.timer);
      return e;
    }
  const program = await file;
  if (!program) return null;
  const child = spawn(program, [String(threads)],
                      { stdio: ["pipe", "pipe", "ignore"], windowsHide: true });
  const e = { child, threads, idle: false, timer: 0, gone: () => {} };
  all.add(e);
  const gone = () => { all.delete(e); e.gone(); };
  child.on("error", gone);
  child.on("exit", gone);
  child.stdin.on("error", () => {});          // it is gone, and says so above
  return e;
}
function rest(e) {
  e.idle = true;
  e.gone = () => {};
  e.child.stdout.removeAllListeners("data");
  e.timer = setTimeout(() => e.child.kill(), RESTS);
  e.timer.unref();
}
app.on("will-quit", () => module.exports.kill());

// Follows the frames as they pass, and says when the last one has.
function follower() {
  const head = Buffer.alloc(8);
  let have = 0, left = 0;
  return (data) => {
    for (let at = 0; at < data.length;) {
      if (left) {
        const some = Math.min(left, data.length - at);
        at += some;
        left -= some;
        continue;
      }
      const some = Math.min(8 - have, data.length - at);
      data.copy(head, have, at, at + some);
      at += some;
      have += some;
      if (have < 8) return false;
      have = 0;
      left = head.readUInt32LE(4);
      if (head.readUInt32LE(0) === END) return true;
    }
    return false;
  };
}

async function answer(request) {
  const asked = Number(new URL(request.url).searchParams.get("threads"));
  const threads = Math.max(1, Math.min(16, Math.floor(asked) || 1));
  const body = Buffer.from(await request.arrayBuffer());
  const e = await take(threads);
  if (!e) return new Response("no engine", { status: 404 });
  const { stdin, stdout } = e.child, ended = follower();
  let over = false;
  return new Response(new ReadableStream({
    start(to) {
      e.gone = () => {
        if (over) return;
        over = true;
        to.error(new Error("the engine stopped"));
      };
      stdout.on("data", (data) => {
        if (over) return;
        to.enqueue(new Uint8Array(data));
        if (ended(data)) {
          over = true;
          module.exports.answered++;
          to.close();
          rest(e);
        } else if (to.desiredSize <= 0) stdout.pause();
      });
      stdout.resume();
      stdin.write(body);
    },
    pull() { if (!over) stdout.resume(); },
    cancel() {                       // nobody waits for it any more
      if (over) return;
      over = true;
      e.child.kill();
    }
  }, new ByteLengthQueuingStrategy({ highWaterMark: 1 << 22 })),
  { headers: { "Content-Type": "application/octet-stream",
               "Cross-Origin-Embedder-Policy": "require-corp" } });
}

module.exports = { answer, file, answered: 0, running: () => [...all].filter(e => !e.idle).length,
                   kill: () => all.forEach(e => e.child.kill()) };
