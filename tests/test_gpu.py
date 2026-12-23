"""The sampler on the graphics card (static/gpu-worker.js) draws what the
others draw. The card is Chrome's emulated one, SwiftShader, which is slow and
needs no hardware."""
import pathlib
import re
import time

import pytest

import test_page as T
from test_page import base_url  # noqa: F401  (a fixture)

sync_api = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        b = p.chromium.launch(executable_path=T.CHROME, args=[
            "--no-sandbox", "--enable-unsafe-webgpu",
            "--use-webgpu-adapter=swiftshader"])
        yield b
        b.close()


def sym(a, b, c):
    return {"a1": a, "a2": a, "b1": b, "b2": b, "c1": c, "c2": c}


JOBS = {
    "a = b = c": dict(n=40, w=sym(1, 1, 1), seed=1),
    "a = b": dict(n=41, w=sym(1, 1, 1.4), seed=2),
    "a < b": dict(n=65, w=sym(1, 1.25, 1.3), seed=3),
    "a > b": dict(n=38, w=sym(1.3, .7, 1.5), seed=4),
    "a = c": dict(n=39, w=sym(1.2, .9, 1.2), seed=5),
    "all six": dict(n=30, w=dict(a1=1, a2=1.1, b1=.8, b2=1, c1=1.5, c2=1.2), seed=6),
    "a long seed": dict(n=30, w=sym(1, 1, 2), seed=2 ** 52 + 12345),
    "in many bands": dict(n=101, w=sym(1, 1, 1.5), seed=7, most=24),
    "in thin bands": dict(n=64, w=sym(1, .9, 1.1), seed=8, most=21),
    "a domain": dict(n=48, w=sym(1, 1, 1.2), seed=9, most=30,
                     cut=[[16, 32], [16, 32], [[1, 1, 1], [1, 1, 1], [1, 1, 0]]]),
}

RUN = """async ([job]) => {
  if (!self.domainRegion) {
    const s = document.createElement("script");
    s.src = "/exact-worker.js";
    await new Promise(r => { s.onload = r; document.head.append(s); });
  }
  const module = await WebAssembly.compile(
    await (await fetch("/exact.wasm")).arrayBuffer());
  const region = job.cut ? domainRegion(job.n, ...job.cut) : null;
  const run = (file) => new Promise((ok, no) => {
    const w = new Worker(file);
    w.onerror = e => no(new Error(e.message));
    w.onmessage = ({ data }) => {
      if (data.error) no(new Error(data.error));
      if (data.done) { w.terminate(); ok(data.done); }
    };
    w.postMessage({ module, method: "cftp-bits", edge: null, ...job, region });
  });
  const a = await run("/exact-worker.js"), b = await run("/gpu-worker.js");
  return [a.info, b.info, a.H.length, a.H.every((h, i) => h === b.H[i])];
}"""


@pytest.mark.parametrize("name", JOBS)
def test_the_card_draws_the_same_sample(browser, base_url, name):  # noqa: F811
    tab = browser.new_page()
    tab.goto(base_url + "style.css")
    a, b, size, same = tab.evaluate(RUN, [JOBS[name]])
    tab.close()
    assert same and size == (JOBS[name]["n"] + 1) ** 2
    assert b.pop("card") and a == b


def test_the_widest_rows(browser, base_url):  # noqa: F811
    """n = 1024, where a row is 17 words: a few blocks of sweeps, which is all
    there is time for, by way of a job that is stopped."""
    tab = browser.new_page()
    tab.goto(base_url + "style.css")
    said = tab.evaluate("""async () => {
      const module = await WebAssembly.compile(
        await (await fetch("/exact.wasm")).arrayBuffer());
      const w = new Worker("/gpu-worker.js");
      return new Promise(ok => {
        w.onmessage = ({ data }) => { w.terminate(); ok(data); };
        w.postMessage({ module, method: "cftp-bits", edge: null, region: null,
          n: 1024, seed: 1, w: {a1: 1, a2: 1, b1: 1, b2: 1, c1: 2, c2: 2} });
      });
    }""")
    tab.close()
    assert said.get("progress", {}).get("done", 0) > 0, said


def opened(browser, base_url, edits=(), init=""):
    tab = browser.new_page()
    script = (pathlib.Path(__file__).parent.parent / "static/draw.js").read_text()
    for old, new in [("const CARD_N = 256;", "const CARD_N = 64;"), *edits]:
        assert script.count(old) == 1
        script = script.replace(old, new)
    tab.route("**/draw.js*", lambda r: r.fulfill(
        body=script, content_type="text/javascript"))
    if init:
        tab.add_init_script(init)
    errors = []
    tab.on("pageerror", lambda e: errors.append(str(e)))
    tab.goto(base_url + "?blank", wait_until="domcontentloaded")
    tab.wait_for_function("document.documentElement.dataset.exact")
    tab.wait_for_load_state("networkidle")
    p = T.Page(tab)
    p.errors = errors
    p.set("seed", 5)
    return p


def picture(p):
    return p.page.evaluate("document.querySelector('canvas').toDataURL()")


# Workers of the ordinary kind that are given samples and never draw them.
IDLE = """{ const W = Worker; window.asked = 0;
  window.Worker = class extends W {
    constructor(url) { super(url); this.url = String(url); }
    postMessage(m, ...rest) {
      if (this.url.startsWith("exact-worker") && m.method === "cftp-bits"
          && !m.tally && window.asleep) { window.asked++; return; }
      super.postMessage(m, ...rest);
    } }; }"""


def test_the_page_takes_whichever_is_first(browser, base_url):  # noqa: F811
    p = opened(browser, base_url, init=IDLE)
    p.size(70)
    p.sample()                                        # an emulated card loses
    assert "this browser" in p.text("hud-device")
    cores = picture(p), p.text("exact-info")
    p.page.evaluate("window.asleep = true")
    p.sample()
    assert p.page.evaluate("window.asked") == 1
    assert "graphics card" in p.text("hud-device")
    assert (picture(p), p.text("exact-info")) == cores
    p.page.evaluate("window.asleep = false")          # and both go on working
    p.size(80)
    p.sample()
    assert "this browser" in p.text("hud-device") and not p.errors
    p.page.close()


def test_the_team_is_free_again_after_the_card_wins(browser, base_url):  # noqa: F811
    """The card is made to win by holding back what the leader says."""
    p = opened(browser, base_url, edits=[
        ("const TEAM_N = 160;", "const TEAM_N = 64;"),
        ("        else finish(data.done);\n",
         "        else if (!window.deaf) finish(data.done);\n")],
        init="Object.defineProperty(navigator, 'hardwareConcurrency',"
             "{ get: () => 3 });")
    p.size(75)
    p.sample()
    first = picture(p)
    p.page.evaluate("window.deaf = true")
    p.sample()
    assert "graphics card" in p.text("hud-device")
    assert picture(p) == first
    p.page.evaluate("window.deaf = false")
    time.sleep(.3)
    p.sample()
    assert "this browser" in p.text("hud-device")
    assert picture(p) == first and not p.errors
    p.page.close()


def test_a_card_that_fails_is_not_missed(browser, base_url):  # noqa: F811
    p = opened(browser, base_url)
    p.page.route("**/gpu-worker.js*", lambda r: r.fulfill(
        body="self.onmessage = () => { throw new Error('broken'); };",
        content_type="text/javascript"))
    p.size(70)
    for _ in range(2):
        p.sample()
        assert "coalesced" in p.text("exact-info")
        assert "this browser" in p.text("hud-device")
    assert not p.errors
    p.page.close()


def test_stopping_stops_the_card(browser, base_url):  # noqa: F811
    p = opened(browser, base_url, init=IDLE)
    p.page.evaluate("window.asleep = true")
    p.size(90)
    p.click("btn-exact")
    time.sleep(1.5)
    p.click("btn-stop")
    p.size(66)
    p.sample()
    assert re.search("coalesced after", p.text("exact-info"))
    assert "graphics card" in p.text("hud-device") and not p.errors
    p.page.close()
