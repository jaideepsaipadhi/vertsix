// vertsix --self-test: draw samples whose heights are known, save them as a
// person would, and compare. Run on every system by .github/workflows/build.yml.
const crypto = require("crypto"), fs = require("fs"), os = require("os"),
      path = require("path");

// tests/test_vertsix.py draws the same with the Python package.
const W = "&a1=1&a2=1&b1=1&b2=1.2&c1=1.6&c2=1.7&seed=11";
const KNOWN = require("./known.json");

module.exports = async (open, bad, good) => {
  // a Windows program with a window has no console: then to a file as well
  const log = process.env.VERTSIX_TEST_LOG;
  const say = (text) => {
    process.stdout.write(text + "\n");
    if (log) fs.appendFileSync(log, text + "\n");
  };
  setTimeout(() => { say("FAILED: it took too long"); bad(); }, 120000);
  try {
    const win = open(), page = win.webContents;
    await new Promise(r => page.once("did-finish-load", r));
    const run = (code) => page.executeJavaScript(code, true);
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
    say("all right");
    good();
  } catch (e) {
    say(`FAILED: ${e.message}`);
    bad();
  }
};
