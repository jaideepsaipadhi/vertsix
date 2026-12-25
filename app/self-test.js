// vertsix --self-test: draw samples whose heights are known, save them as a
// person would, and compare. Run on every system by .github/workflows/build.yml.
const crypto = require("crypto"), fs = require("fs"), os = require("os"),
      path = require("path");

// tests/test_vertsix.py draws the same with the Python package.
const W = "&a1=1&a2=1&b1=1&b2=1.2&c1=1.6&c2=1.7&seed=11";
const KNOWN = require("./known.json");
const AVERAGE = "v=2&model=dwbc&n=60&average=60", KNOWN_MEAN = "1046.40";
const { app } = require("electron"), engine = require("./engine.js");
const until = async (what) => {
  while (!what()) await new Promise(r => setTimeout(r, 20));
};

module.exports = async (open, bad, good) => {
  // a Windows program with a window has no console: then to a file as well
  const log = process.env.VERTSIX_TEST_LOG;
  const say = (text) => {
    process.stdout.write(text + "\n");
    if (log) fs.appendFileSync(log, text + "\n");
  };
  let shown = async () => "";
  setTimeout(async () => {
    const late = new Promise(r => setTimeout(r, 5000, "no answer"));
    const now = await Promise.race([late, shown().catch(e => e.message)]);
    say(`FAILED: it took too long; engines at work: ${engine.running()}, ` +
        `answers: ${engine.answered}, shows: ${now}`);
    bad();
  }, app.runningUnderARM64Translation ? 600000 : 120000);
  try {
    const there = await engine.file;
    const win = open(), page = win.webContents;
    await new Promise(r => page.once("did-finish-load", r));
    const run = (code) => page.executeJavaScript(code, true);
    shown = () => run("document.getElementById('hud-status').textContent + ' / ' + " +
                      "document.getElementById('btn-average').textContent + ' / ' + " +
                      "document.getElementById('exact-info').textContent");
    const wait = async (code) => {
      while (!await run(code)) await new Promise(r => setTimeout(r, 50));
    };
    await wait("document.documentElement.dataset.exact === 'browser' && " +
               "document.getElementById('hud-status').textContent === 'exact sample'");
    say(`shared memory: ${await run("crossOriginIsolated")}, ` +
        `cores: ${await run("navigator.hardwareConcurrency")}`);
    if (!await run("crossOriginIsolated")) throw new Error("no shared memory");
    for (const [link, want] of Object.entries(KNOWN)) {
      const status = link.includes("grown") ? "approximate sample" : "exact sample";
      const start = Date.now();
      await run(`document.getElementById('hud-status').textContent = "";
                 location.hash = ${JSON.stringify("#" + link + W)}; 0`);
      await wait(`document.getElementById('hud-status').textContent === '${status}'`);
      const took = Date.now() - start;
      const file = path.join(os.tmpdir(), `vertsix-self-test-${process.pid}.txt`);
      const saved = new Promise((yes, no) => page.session.once("will-download", (e, item) => {
        item.setSavePath(file);
        item.once("done", (e, state) => (state === "completed" ? yes() : no(new Error(state))));
      }));
      await run("document.getElementById('btn-save-heights').click(); 0");
      await saved;
      const rows = fs.readFileSync(file, "utf8").replace(/\r/g, "").split("\n")
        .filter(l => l && !l.startsWith("#")).join("\n");
      fs.unlinkSync(file);
      const got = crypto.createHash("sha256").update(rows).digest("hex").slice(0, 16);
      say(`${got === want ? "right" : "WRONG"} ${took} ms  ${link}`);
      if (got !== want) throw new Error(`${got} for ${want}`);
    }
    // An average, by many at a time, and one stopped in the middle.
    const status = (t) => wait(`document.getElementById('hud-status').textContent === '${t}'`);
    const go = (hash) => run(`document.getElementById('hud-status').textContent = "";
                              location.hash = ${JSON.stringify(hash)}; 0`);
    const text = () => run("document.getElementById('exact-info').textContent");
    let start = Date.now();
    await go("#" + AVERAGE + W);
    await status("average of 60 exact samples");
    const mean = (await text()).match(/sample: ([\d.]+)/)[1];
    say(`${mean === KNOWN_MEAN ? "right" : "WRONG"} ${Date.now() - start} ms  ${AVERAGE}`);
    if (mean !== KNOWN_MEAN) throw new Error(`${mean} for ${KNOWN_MEAN}`);
    await go("#v=2&model=dwbc&n=200&average=2000" + W);
    await wait("/ of 2000/.test(document.getElementById('btn-average').textContent)");
    if (there) await until(() => engine.running() > 0);
    await run("document.getElementById('btn-stop').click(); 0");
    await status("ready");
    await until(() => engine.running() === 0);
    say("right  stopped");
    // The engines die in the middle, and the page goes on without them.
    if (there) {
      await go("#" + AVERAGE + W);
      await until(() => engine.running() > 0);
      engine.kill();
      await status("average of 60 exact samples");
      const again = (await text()).match(/sample: ([\d.]+)/)[1];
      say(`${again === KNOWN_MEAN ? "right" : "WRONG"}  without the engine half way`);
      if (again !== KNOWN_MEAN) throw new Error(`${again} for ${KNOWN_MEAN}`);
    }
    // and that it was the engine, where there is one
    say(`engine: ${there ? path.basename(there) : "none"}, answers: ${engine.answered}`);
    if (app.isPackaged && process.env.VERTSIX_ENGINE !== "0" && !there)
      throw new Error("the engine is not there");
    if (there && !engine.answered) throw new Error("the engine was not used");
    say("all right");
    good();
  } catch (e) {
    say(`FAILED: ${e.message}`);
    bad();
  }
};
