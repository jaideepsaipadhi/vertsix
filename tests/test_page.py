"""The page itself, driven in a real browser against the real server.

The API tests cannot see any of what is checked here: each of these was a bug
on the page while every endpoint behaved correctly. Needs playwright and a
Chrome or Chromium; without them the file is reported as skipped, visibly.
"""
import io
import math
import os
import pathlib
import re
import subprocess
import shutil
import sys
import threading
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sync_api = pytest.importorskip("playwright.sync_api")
CHROME = (shutil.which("google-chrome") or shutil.which("chromium")
          or shutil.which("chromium-browser"))
if CHROME is None:
    pytest.skip("no Chrome or Chromium to drive", allow_module_level=True)

import server as srv  # noqa: E402
from sixvertex.bits import bits_sample  # noqa: E402

SET = """([id, v]) => { const e = document.getElementById(id); e.value = v;
  e.dispatchEvent(new Event('input', {bubbles: true})); return e.value; }"""


class Page:
    def __init__(self, page):
        self.page = page

    def set(self, el, value):
        return self.page.evaluate(SET, [el, str(value)])

    def click(self, el):
        self.page.evaluate("id => document.getElementById(id).click()", el)

    def text(self, el):
        return self.page.evaluate(
            "id => document.getElementById(id).textContent", el)

    def value(self, el):
        return float(self.page.evaluate(
            "id => document.getElementById(id).value", el))

    def disabled(self, el="btn-exact"):
        return self.page.evaluate(
            "id => document.getElementById(id).disabled", el)

    def download(self, el):
        with self.page.expect_download() as d:
            self.click(el)
        with open(d.value.path()) as f:
            return f.read()

    def wait_text(self, el, fragment, timeout=30):
        end = time.time() + timeout
        while fragment not in self.text(el):
            assert time.time() < end, f"{el} says {self.text(el)!r}"
            time.sleep(0.02)

    def size(self, n):
        self.set("n", n)
        time.sleep(0.4)               # the slider rebuilds after 200 ms

    def sample(self, during=None, timeout=60):
        self.page.evaluate(
            "document.getElementById('exact-info').textContent = ''")
        self.click("btn-exact")
        if during:
            during()
        end = time.time() + timeout
        while time.time() < end:
            text = self.text("exact-info")
            if text and "still running" not in text:
                return text
            time.sleep(0.02)
        raise AssertionError("no result")


@pytest.fixture(scope="module")
def base_url():
    from socketserver import ThreadingMixIn
    from wsgiref.simple_server import (WSGIRequestHandler, WSGIServer,
                                       make_server)

    class Threaded(ThreadingMixIn, WSGIServer):
        daemon_threads = True

    class Quiet(WSGIRequestHandler):
        def log_message(self, *a):
            pass

    httpd = make_server("127.0.0.1", 0, srv.app, Threaded, Quiet)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/"
    httpd.shutdown()


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        b = p.chromium.launch(executable_path=CHROME, args=["--no-sandbox"])
        yield b
        b.close()


def pretend_cores(tab, count):
    tab.add_init_script("Object.defineProperty(navigator, 'hardwareConcurrency',"
                        f" {{ get: () => {count} }})")


def _open(browser, base_url, local):
    tab = browser.new_page()
    if os.environ.get("VERTSIX_CORES"):            # to try all of it with a team
        pretend_cores(tab, int(os.environ["VERTSIX_CORES"]))
    errors, posts = [], []
    tab.on("pageerror", lambda e: errors.append(str(e)))
    tab.on("request", lambda r: posts.append(r.url)
           if r.method == "POST" else None)
    if not local:
        tab.route("**/exact.wasm*", lambda route: route.abort())
    with tab.expect_response("**/api/config"):
        tab.goto(base_url + "?blank", wait_until="domcontentloaded")
    if local:
        tab.wait_for_function("document.documentElement.dataset.exact")
    time.sleep(0.3)
    p = Page(tab)
    p.posts = posts
    yield p
    tab.close()
    assert not errors, errors


@pytest.fixture(params=["browser", "server"])
def page(browser, base_url, request):
    """The page drawing its own samples, and the page with exact.wasm
    unavailable, which falls back on the server. Both must behave alike."""
    yield from _open(browser, base_url, request.param == "browser")


@pytest.fixture
def server_page(browser, base_url):
    yield from _open(browser, base_url, False)


@pytest.fixture
def local_page(browser, base_url):
    yield from _open(browser, base_url, True)


@pytest.mark.parametrize("slider", ["a1-weight", "a2-weight", "b1-weight",
                                    "b2-weight", "c1-weight", "c2-weight"])
def test_moving_any_weight_discards_the_sample_in_flight(
        server_page, monkeypatch, slider):
    """a2, b2 and c2 did not: a sample drawn at the old weights was displayed
    under the new ones, a wrong picture with nothing to say so."""
    page, real = server_page, srv._bits.bits_sample

    def slow(*a, **k):
        time.sleep(0.8)
        return real(*a, **k)

    monkeypatch.setattr(srv._bits, "bits_sample", slow)
    page.set("c1-weight", 2)
    page.size(20)
    assert "discarded" in page.sample(during=lambda: page.set(slider, 1.2))


def test_ticking_symmetric_discards_the_sample_in_flight(
        server_page, monkeypatch):
    page, real = server_page, srv._bits.bits_sample

    def slow(*a, **k):
        time.sleep(0.8)
        return real(*a, **k)

    monkeypatch.setattr(srv._bits, "bits_sample", slow)
    page.click("symmetric-check")
    page.set("c1-weight", 2)
    page.set("c2-weight", 2.4)
    page.size(20)
    text = page.sample(during=lambda: page.click("symmetric-check"))
    assert "discarded" in text


def test_an_undisturbed_sample_is_shown(page):
    """The other half: the checks above must not pass by discarding all."""
    page.set("c1-weight", 2)
    page.size(20)
    assert "CFTP, coalesced" in page.sample()


def test_delta_zero_is_reachable_and_named_for_what_it_is(page):
    """The sliders' 0.02 grid misses c = sqrt(2), so the fast route could not
    be reached at a = b = 1, and where it could it was reported as CFTP
    "coalesced after 0 sweeps"."""
    page.click("btn-delta0")
    assert math.isclose(page.value("c1-weight"), math.sqrt(2), rel_tol=1e-14)
    assert page.text("c1-weight-out") == "1.4142"
    page.size(512)
    assert not page.disabled()
    assert "domino shuffling" in page.sample()
    page.set("c1-weight", 1.4)        # dragging returns to the grid
    assert page.value("c1-weight") == page.value("c2-weight") == 1.4


def test_delta_zero_keeps_an_asymmetric_c_ratio(page):
    page.click("symmetric-check")
    page.set("a2-weight", 1.5)
    page.set("c1-weight", 1)
    page.set("c2-weight", 2)
    page.click("btn-delta0")
    c1, c2 = page.value("c1-weight"), page.value("c2-weight")
    assert math.isclose(c1 * c2, 2.5, rel_tol=1e-12)
    assert math.isclose(c2 / c1, 2.0, rel_tol=1e-12)
    page.size(30)
    assert "domino shuffling" in page.sample()


def test_delta_zero_past_the_end_of_the_slider(page):
    page.set("a1-weight", 3)
    page.set("b1-weight", 3)
    page.click("btn-delta0")
    assert abs(page.value("c1-weight") - 18 ** .5) < 1e-12
    page.size(20)
    assert "shuffling" in page.sample()


def test_the_page_offers_exactly_what_the_server_accepts(server_page):
    """It offered CFTP up to n = 400 and the server refused above 250."""
    page = server_page
    page.set("c1-weight", 2)
    page.size(srv.MAX_CFTP_N)
    assert not page.disabled()
    page.size(srv.MAX_CFTP_N + 1)
    assert page.disabled()
    assert f"{srv.MAX_CFTP_N}" in page.text("exact-gate-note")


def test_small_samples_do_not_wait_a_second_to_be_noticed(page):
    page.set("c1-weight", 2)
    page.size(20)
    page.sample()
    start = time.time()
    page.sample()
    assert time.time() - start < 0.8


# --- what the page says about the picture must be true of the picture -------

CODE = {"a1": 1, "a2": 2, "b1": 3, "b2": 4, "c1": 5, "c2": 6}


def table(text):
    return np.genfromtxt(io.StringIO(text), delimiter="\t")


def types_of(H):
    from sixvertex import faces
    H = np.asarray(H).astype(int)
    up = lambda x, y: int(y - x == 1)
    n = H.shape[0] - 1
    return np.array([[CODE[faces.FACE[(
        up(H[i, j], H[i + 1, j]), up(H[i, j], H[i, j + 1]),
        up(H[i + 1, j], H[i + 1, j + 1]), up(H[i, j + 1], H[i + 1, j + 1]))]]
        for j in range(n)] for i in range(n)])


def draw_exact(page, n=20, c=2, seed=7):
    page.set("c1-weight", c)
    page.set("seed", seed)
    page.size(n)
    page.sample()
    w = dict(a1=1, a2=1, b1=1, b2=1, c1=c, c2=c)
    return bits_sample(n, w, seed)[0].astype(int)


def test_exports_are_the_sample(page):
    H = draw_exact(page)
    assert (table(page.download("btn-save-heights")) == H).all()
    assert (table(page.download("btn-save-types")) == types_of(H)).all()


def test_exports_describe_the_picture_not_the_sliders(page):
    """The header read the sliders: a sample drawn at c = 2 was exported as
    c = 1.2 if the slider had been touched since."""
    H = draw_exact(page)
    page.set("c1-weight", 1.2)
    for el in ("btn-save-heights", "btn-save-types", "btn-save-svg"):
        text = page.download(el)
        assert "c1 = 2, c2 = 2" in text and "1.2" not in text[:900], el
        assert "seed: 7" in text and "exact sample: coupling" in text, el
    assert (table(page.download("btn-save-heights")) == H).all()
    assert "sliders have moved" in page.text("shown-info")


def test_reset_and_run_withdraw_the_claim_to_be_exact(page):
    """After Reset the page still said "exact sample" over a fresh chain."""
    draw_exact(page)
    page.click("btn-step")
    assert "exact sample" not in page.text("exact-info")
    text = page.download("btn-save-heights")
    assert "NOT an exact sample: 20 sweeps from the exact sample with seed 7" \
        in text
    page.sample()
    page.click("btn-init")
    assert page.text("exact-info") == ""
    assert "NOT an exact sample: 0 sweeps" in page.download("btn-save-heights")


def test_a_run_whose_weights_changed_says_so(page):
    page.click("btn-init")
    page.click("btn-step")
    assert "weights were changed" not in page.download("btn-save-heights")
    page.set("c1-weight", 2)
    page.click("btn-step")
    text = page.download("btn-save-heights")
    assert "weights were changed" in text and "c1 = 2" in text


@pytest.mark.parametrize("weights,n", [((1, 1, 1), 10), ((1, 1, 2), 20),
                                       ((0.6, 0.8, 1), 20)])
def test_a_blank_seed_is_reported_and_reproduces(page, weights, n):
    """With the box blank the server's own seed was never shown, so a figure
    drawn that way could not be drawn again. One case per exact method."""
    for k, v in zip("abc", weights):
        page.set(f"{k}1-weight", v)
    page.set("seed", "")
    page.size(n)
    page.sample()
    first = page.download("btn-save-heights")
    seed = re.search(r"seed: (\d+)", first).group(1)
    page.set("seed", seed)
    page.sample()
    assert page.download("btn-save-heights") == first


def stochastic(page, n=20):
    page.page.select_option("#model", "stochastic")
    page.size(n)
    page.click("btn-stoch")
    page.wait_text("exact-info", "stochastic sample")


def test_blank_stochastic_seed_reproduces(page):
    stochastic(page)
    first = page.download("btn-save-types")
    page.set("seed", re.search(r"seed: (\d+)", first).group(1))
    page.page.evaluate(
        "document.getElementById('exact-info').textContent = ''")
    page.click("btn-stoch")
    page.wait_text("exact-info", "stochastic sample")
    assert page.download("btn-save-types") == first


def test_a_stochastic_sample_leaves_nothing_behind(page):
    """The views read the stochastic model's arrows whenever they are present
    and the size matches, so they must be gone by the next picture. A guard,
    not a regression: switching models has always cleared them."""
    page.set("c1-weight", 2)
    page.set("seed", 7)
    page.size(20)
    stochastic(page)
    page.page.select_option("#model", "dwbc")
    time.sleep(0.4)
    page.sample()
    H = bits_sample(20, dict(a1=1, a2=1, b1=1, b2=1, c1=2, c2=2),
                    7)[0]
    assert (table(page.download("btn-save-types")) == types_of(H)).all()


def test_domain_exports_after_a_stochastic_sample(page):
    from sixvertex.domains import domain_mask
    page.set("c1-weight", 2)
    page.set("seed", 7)
    page.size(24)
    stochastic(page, 24)
    page.page.select_option("#model", "domain")
    page.click("btn-domain")
    page.wait_text("domain-msg", "exact sample")
    text = page.download("btn-save-types")
    assert "column cuts 12, 18; row cuts 6, 12" in text and "seed: 7" in text
    I = [[1, 1, 1], [0, 1, 1], [0, 0, 1]]
    mask = domain_mask([0, 12, 18, 24], [0, 6, 12, 24], I)
    H = bits_sample(24, dict(a1=1, a2=1, b1=1, b2=1, c1=2, c2=2), 7,
                    mask=mask)[0].astype(int)
    got = table(text)
    for i, j in np.argwhere(mask):
        assert got[i, j] == types_of(H[i:i + 2, j:j + 2])[0, 0]
    assert np.isnan(got[~mask]).all()


def test_a_refused_domain_does_not_relabel_the_old_picture(page):
    H = draw_exact(page, n=24)
    page.page.select_option("#model", "domain")
    page.page.evaluate(
        "document.querySelectorAll('#domain-grid button')[2].click()")
    page.click("btn-domain")
    page.wait_text("domain-msg", "not convex")
    text = page.download("btn-save-heights")
    assert "domain wall boundary" in text and "general domain" not in text
    assert (table(text) == H).all()


def test_the_fluctuation_view_names_both_samples(page):
    page.set("c1-weight", 2)
    page.set("seed", "")
    page.size(20)
    page.click("btn-fluct")
    page.wait_text("exact-info", "height fluctuations")
    svg = page.download("btn-save-svg")
    assert "view: fluct" in svg
    a = re.search(r"\nseed: (\d+)", svg).group(1)
    b = re.search(r"field: seed (\d+)", svg).group(1)
    assert a != b


# --- samples drawn in the visitor's browser ----------------------------------

def test_the_browser_and_the_server_draw_the_same_sample(
        local_page, browser, base_url):
    texts = []
    for w, n in (((1, 1, 2), 30), ((0.6, 0.8, 1), 40)):
        for k, v in zip("abc", w):
            local_page.set(f"{k}1-weight", v)
        local_page.set("seed", 7)
        local_page.size(n)
        assert local_page.sample().startswith("exact sample")
        texts.append(local_page.download("btn-save-types"))
    assert not any("/api/exact" in u for u in local_page.posts), (
        "the server was asked for a sample the browser can draw")
    remote = next(_open(browser, base_url, False))
    for (w, n), mine in zip((((1, 1, 2), 30), ((0.6, 0.8, 1), 40)), texts):
        for k, v in zip("abc", w):
            remote.set(f"{k}1-weight", v)
        remote.set("seed", 7)
        remote.size(n)
        assert remote.sample().startswith("exact sample")
        assert remote.download("btn-save-types") == mine
    assert any("/api/exact" in u for u in remote.posts)
    remote.page.close()


def test_small_n_is_the_sequential_method_with_the_old_samples(local_page):
    from sixvertex.exact import exact_sample
    p = local_page
    p.set("a1-weight", 2)
    p.set("seed", 7)
    p.size(10)
    assert "sequential" in p.sample()
    H = exact_sample(10, a1=2, a2=2, seed=7)[0]
    assert (table(p.download("btn-save-heights")) == H).all()


def test_any_weights_up_to_twenty(local_page):
    """a1 a2 > c1 c2: no CFTP, and the server stops at 14."""
    p = local_page
    p.set("a1-weight", 2)
    p.set("seed", 7)
    p.size(21)
    assert p.disabled() and "20" in p.text("exact-gate-note")
    p.size(20)
    assert not p.disabled()
    assert "sequential" in p.sample()
    p.set("average-count", 6)
    p.click("btn-average")
    p.wait_text("exact-info", "independent exact samples", timeout=60)
    with_boundary(p, "steps", n=18, c=1)
    assert "sequential" in p.sample()
    text = p.download("btn-save-heights")
    assert "fixed boundary" in text


@pytest.fixture(scope="module")
def files_only():
    """The page as plain files, with no server behind it."""
    import functools
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass

    root = os.path.join(os.path.dirname(__file__), "..", "static")
    httpd = ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(Quiet, directory=root))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/"
    httpd.shutdown()


def test_every_model_works_without_a_server(files_only, browser, local_page):
    """Same pictures from plain files, so the site can be hosted as files:
    a server that sleeps shows its visitors an error page first."""
    tab = browser.new_page()
    errors = []
    tab.on("pageerror", lambda e: errors.append(str(e)))
    tab.goto(files_only + "?blank", wait_until="domcontentloaded")
    tab.wait_for_function("document.documentElement.dataset.exact")
    p = Page(tab)
    strip = lambda text: re.sub(r"^# link: .*$", "", text, flags=re.M)
    for kind in ("exact", "delta0", "small", "boundary", "domain",
                 "stochastic"):
        q = local_page
        for page in (p, q):
            page.page.reload(wait_until="domcontentloaded")
            page.page.wait_for_function(
                "document.documentElement.dataset.exact")
            time.sleep(0.2)
            draw_a(page, kind)
        a, b = (strip(x.download("btn-save-types")) for x in (p, q))
        assert a == b, kind
    assert not local_page.posts, "something still asked the server to compute"
    assert not errors, errors
    tab.close()


@pytest.mark.parametrize("button", ["btn-exact", "btn-fluct"])
def test_a_long_sample_can_be_stopped(local_page, button):
    p = local_page
    p.set("c1-weight", 2)
    p.size(500)                       # half a minute; beyond the server
    before = p.text("shown-info")
    assert not p.disabled("btn-exact")
    p.click(button)
    time.sleep(1)
    visible = "document.getElementById('btn-stop').style.display !== 'none'"
    assert p.page.evaluate(visible)
    p.click("btn-stop")
    p.wait_text("exact-info", "stopped", timeout=2)
    assert not p.page.evaluate(visible)
    assert p.text("shown-info") == before
    assert not p.disabled("btn-exact") and not p.disabled("btn-fluct")
    p.size(20)
    assert p.sample().startswith("exact sample")


@pytest.mark.parametrize("change", ["c2-weight", "n", "reset"])
def test_a_change_ends_a_sample_at_once(local_page, change):
    p = local_page
    p.set("c1-weight", 2)
    p.size(500)
    p.click("btn-exact")
    time.sleep(0.5)
    if change == "reset":
        p.click("btn-init")
    else:
        p.set(change, 40 if change == "n" else 1.2)
    p.wait_text("exact-info", "discarded", timeout=2)
    time.sleep(0.4)
    assert not p.disabled("btn-exact")


def test_the_page_stays_responsive_while_sampling(local_page):
    p = local_page
    p.size(300)
    p.click("btn-exact")
    time.sleep(1)
    gap = p.page.evaluate("""() => new Promise(done => {
      let worst = 0, last = performance.now(), k = 0;
      const tick = () => { const t = performance.now();
        worst = Math.max(worst, t - last); last = t;
        ++k < 40 ? setTimeout(tick, 10) : done(worst); };
      tick(); })""")
    p.click("btn-stop")
    assert gap < 200, gap


def test_run_continues_from_an_exact_sample(page):
    page.set("c1-weight", 2)
    page.size(20)
    page.sample()
    page.click("btn-play")
    time.sleep(0.4)
    page.click("btn-play")
    assert int(page.text("sweep-count")) > 0


# --- averages over many exact samples ----------------------------------------

def average(p, count, n=20, c=2, seed=7):
    p.set("c1-weight", c)
    p.set("seed", seed)
    p.size(n)
    p.set("average-count", count)
    p.click("btn-average")
    p.wait_text("exact-info", "independent exact samples", timeout=60)


def test_averages_are_the_averages(local_page):
    """Recomputed in Python from the seeds in the export."""
    p = local_page
    average(p, 30)
    assert p.page.evaluate(
        "document.getElementById('viewmode').value") == "avg-c"
    stats = p.download("btn-avg-samples")
    seeds = [int(x) for x in
             re.search(r"^# seeds: (.*)$", stats, re.M).group(1).split()]
    assert len(set(seeds)) == 30 and seeds[0] == 7
    w = dict(a1=1, a2=1, b1=1, b2=1, c1=2, c2=2)
    H = np.array([bits_sample(20, w, s)[0] for s in seeds]).astype(int)
    T = np.array([types_of(h) for h in H])
    assert np.allclose(table(p.download("btn-avg-mean")), H.mean(0), atol=1e-12)
    assert np.allclose(table(p.download("btn-avg-var")), H.var(0, ddof=1),
                       atol=1e-9)
    assert np.allclose(table(p.download("btn-avg-c")), (T >= 5).mean(0),
                       atol=1e-12)
    rows = table(stats)
    assert (rows[:, :6] == [[(t == k).sum() for k in range(1, 7)]
                            for t in T]).all()
    assert (rows[:, 6] == H[:, 10, 10]).all()
    c = rows[:, 4] + rows[:, 5]
    assert (f"{c.mean():.2f} \u00b1 {c.std(ddof=1) / 30 ** .5:.2f}"
            in p.text("exact-info"))
    for text in (stats, p.download("btn-avg-c"), p.download("btn-save-svg")):
        assert "over 30 independent exact samples" in text


@pytest.mark.parametrize("n,c,name", [(10, 2, "coupling"), (24, 2 ** .5, "")])
def test_averages_repeat_for_the_same_seed(local_page, n, c, name):
    p = local_page
    texts = []
    for _ in range(2):
        average(p, 12, n=n, c=c)
        texts.append(p.download("btn-avg-samples"))
    assert texts[0] == texts[1] and name in texts[0]


@pytest.mark.parametrize("then", ["btn-exact", "btn-init", "btn-step",
                                  "btn-fluct"])
def test_another_picture_takes_the_averages_away(local_page, then):
    """Left behind, they would be exported under the next picture's weights."""
    p = local_page
    average(p, 5)
    p.click(then)
    time.sleep(1)
    state = p.page.evaluate("""() => [
      document.getElementById('viewmode').value,
      document.getElementById('average-results').style.display,
      document.querySelector('option[value="avg-c"]').disabled]""")
    assert not state[0].startswith("avg") and state[1:] == ["none", True]
    assert "independent exact samples" not in p.download("btn-save-heights")


def test_a_stopped_average_is_discarded(local_page):
    p = local_page
    p.set("c1-weight", 2)
    p.size(60)
    p.set("average-count", 10000)
    before = p.text("shown-info")
    p.click("btn-average")
    p.wait_text("exact-info", "samples, about")
    p.click("btn-stop")
    p.wait_text("exact-info", "averaging stopped", timeout=2)
    assert p.text("shown-info") == before
    assert not p.disabled("btn-average") and not p.disabled("btn-exact")


@pytest.mark.parametrize("bad", ["", "1", "2.5", "10001"])
def test_a_bad_sample_count_is_refused(local_page, bad):
    local_page.set("average-count", bad)
    local_page.click("btn-average")
    assert "from 2 to 10000" in local_page.text("exact-info")


def test_averaging_is_off_where_it_cannot_work(server_page, local_page):
    """Without the browser's sampler there is nothing to average with."""
    for p, off in ((server_page, True), (local_page, False)):
        for model in ("dwbc", "stochastic", "boundary"):
            p.page.select_option("#model", model)
            time.sleep(0.3)
            assert p.disabled("btn-average") == off, (model, off)
    p.page.select_option("#model", "dwbc")
    p.set("n", 60)
    p.set("a1-weight", 3)                     # Delta > 1 at this size
    assert p.disabled("btn-average")


def test_each_average_exports_as_the_picture_on_screen(local_page):
    p = local_page
    average(p, 10)
    bodies = set()
    for view in ("avg-c", "avg-mean", "avg-var"):
        p.page.select_option("#viewmode", view)
        fills = [tuple(bytes.fromhex(colour)) for width, colour in re.findall(
                     r'width="(\d+)" height="4" fill="#(\w{6})"',
                     p.download("btn-save-svg"))
                 for _ in range(int(width) // 4)]
        assert len(fills) == 400
        bodies.add(tuple(fills))
        shown = p.page.evaluate("""() => {
          const c = document.querySelector('canvas'), g = c.getContext('2d');
          const s = Math.min(c.width, c.height) / 20;
          const x0 = (c.width - 20 * s) / 2, y0 = (c.height - 20 * s) / 2;
          return Array.from({length: 400}, (_, k) => Array.from(g.getImageData(
            x0 + (k % 20 + .5) * s, y0 + (Math.floor(k / 20) + .5) * s,
            1, 1).data.slice(0, 3))); }""")
        off = np.abs(np.array(shown) - np.array(fills).astype(int)).max(1)
        assert (off <= 2).mean() > 0.95, (view, np.sort(off)[-30:])
    assert len(bodies) == 3


# --- boundary conditions other than domain wall ------------------------------

STEPS = ([0, 0, 1 / 3, 1 / 3], [1 / 3, 1 / 3, 0, 0],
         [1 / 3, 1 / 3, 0, 0], [0, 0, 1 / 3, 1 / 3])


def with_boundary(p, preset, n=20, c=2, seed=7):
    p.set("c1-weight", c)
    p.set("seed", seed)
    p.size(n)
    p.page.select_option("#model", "boundary")
    p.page.select_option("#bnd-preset", preset)
    time.sleep(0.1)


def test_a_boundary_sample_is_the_package_s(local_page):
    from sixvertex import piecewise_boundary
    p = local_page
    with_boundary(p, "steps")
    assert p.sample().startswith("exact sample")
    B = piecewise_boundary(20, *STEPS)
    w = dict(a1=1, a2=1, b1=1, b2=1, c1=2, c2=2)
    H = bits_sample(20, w, 7, boundary=B)[0]
    text = p.download("btn-save-heights")
    assert (table(text) == H).all()
    assert (table(p.download("btn-save-types")) == types_of(H)).all()
    assert "square with a fixed boundary" in text and "domain wall" not in text
    assert "top 0, 0, 1/3, 1/3; right 1/3, 1/3, 0, 0" in text
    # averages: the first sample is this one, and the rim never moves
    p.set("average-count", 6)
    p.click("btn-average")
    p.wait_text("exact-info", "independent exact samples")
    mean = table(p.download("btn-avg-mean"))
    assert (mean[0] == B[0]).all() and (mean[:, -1] == B[:, -1]).all()
    seeds = re.search(r"^# seeds: (.*)$", p.download("btn-avg-samples"),
                      re.M).group(1).split()
    mine = [bits_sample(20, w, int(s), boundary=B)[0] for s in seeds]
    assert np.allclose(mean, np.mean(mine, 0), atol=1e-12)
    p.click("btn-fluct")
    p.wait_text("exact-info", "height fluctuations")
    assert "fixed boundary" in p.download("btn-save-svg")


def test_the_domain_wall_preset_is_domain_wall(local_page):
    H = draw_exact(local_page)
    with_boundary(local_page, "wall")
    local_page.sample()
    assert (table(local_page.download("btn-save-heights")) == H).all()


def test_the_live_chain_keeps_the_boundary(page):
    """With and without the exact sampler; the chain needs neither."""
    from sixvertex import piecewise_boundary
    with_boundary(page, "steps")
    for _ in range(10):
        page.click("btn-step")
    text = page.download("btn-save-heights")
    H, B = table(text), piecewise_boundary(20, *STEPS)
    for a, b in ((H[0], B[0]), (H[-1], B[-1]), (H[:, 0], B[:, 0]),
                 (H[:, -1], B[:, -1])):
        assert (a == b).all()
    assert (abs(np.diff(H, axis=0)) == 1).all()
    assert (abs(np.diff(H, axis=1)) == 1).all()
    assert "NOT an exact sample" in text and "fixed boundary" in text


def test_an_impossible_boundary_stops_everything_and_says_why(local_page):
    p = local_page
    with_boundary(p, "half")
    p.sample()
    before = p.download("btn-save-heights")
    for value, message in (("0, 2", "disagree at the top right"),
                           ("0, 5, 1/2", "more than their distance"),
                           ("0, x", "at least two heights")):
        p.set("bnd-top", value)
        time.sleep(0.5)
        assert message in p.text("boundary-msg")
        assert p.disabled("btn-exact") and p.disabled("btn-average")
        for el in ("btn-step", "btn-fluct"):
            p.click(el)
        assert p.download("btn-save-heights") == before
    p.set("bnd-top", "0, 0.5")
    time.sleep(0.5)
    assert p.text("boundary-msg") == "" and not p.disabled("btn-exact")
    assert p.sample().startswith("exact sample")


def test_switching_models_ends_the_sample_and_changes_the_chain(local_page):
    p = local_page
    with_boundary(p, "flat", n=300)
    p.click("btn-exact")
    time.sleep(0.5)
    p.page.select_option("#model", "dwbc")
    p.wait_text("exact-info", "", timeout=2)
    time.sleep(0.5)
    assert not p.disabled("btn-exact")
    text = p.download("btn-save-heights")
    assert "domain wall" in text and table(text)[0, -1] == 300


def test_an_edited_boundary_ends_the_sample(local_page):
    p = local_page
    with_boundary(p, "flat", n=300)
    p.click("btn-exact")
    time.sleep(0.5)
    p.set("bnd-top", "0, 1/4, 0")
    p.wait_text("exact-info", "discarded", timeout=2)


def test_without_the_module_only_the_chain_is_offered(server_page):
    with_boundary(server_page, "half")
    assert server_page.disabled("btn-exact")
    assert "could not load" in server_page.text("boundary-msg")


def test_delta_zero_with_another_boundary_does_not_shuffle(local_page):
    """The shuffling sampler only knows the domain wall boundary."""
    p = local_page
    with_boundary(p, "steps")
    p.click("btn-delta0")
    assert "CFTP" in p.sample()


def test_run_works_after_coming_back_from_the_stochastic_model(page):
    stochastic(page)
    page.page.select_option("#model", "dwbc")
    page.click("btn-play")
    time.sleep(0.4)
    page.click("btn-play")
    assert int(page.text("sweep-count")) > 0


# --- general domains in the browser ------------------------------------------

STAIRCASE = [[1, 1, 1], [0, 1, 1], [0, 0, 1]]


def on_domain(p, n=24, c=2, seed=7):
    p.set("c1-weight", c)
    p.set("seed", seed)
    p.size(n)
    p.page.select_option("#model", "domain")
    p.set("dom-xcuts", f"{n // 3}, {2 * n // 3}")
    p.set("dom-ycuts", f"{n // 3}, {2 * n // 3}")


def test_domain_samples_stay_in_the_browser_and_match(local_page, browser,
                                                      base_url):
    on_domain(local_page)
    local_page.click("btn-domain")
    local_page.wait_text("domain-msg", "exact sample")
    assert not any("/api/domain" in u for u in local_page.posts)
    remote = next(_open(browser, base_url, False))
    on_domain(remote)
    remote.click("btn-domain")
    remote.wait_text("domain-msg", "exact sample")
    assert any("/api/domain" in u for u in remote.posts)
    for el in ("btn-save-types", "btn-save-heights", "btn-save-svg"):
        assert local_page.download(el) == remote.download(el), el
    remote.page.close()


def test_averages_on_a_domain(local_page):
    from sixvertex.domains import corner_mask, domain_mask
    p = local_page
    on_domain(p)
    p.set("average-count", 12)
    p.click("btn-average")
    p.wait_text("exact-info", "independent exact samples")
    stats = p.download("btn-avg-samples")
    assert "general domain" in stats and "over 12 independent" in stats
    cuts = [0, 8, 16, 24]
    mask = domain_mask(cuts, cuts, STAIRCASE)
    assert f"out of {mask.sum()} vertices" in p.text("exact-info")
    w = dict(a1=1, a2=1, b1=1, b2=1, c1=2, c2=2)
    seeds = re.search(r"^# seeds: (.*)$", stats, re.M).group(1).split()
    H = np.array([bits_sample(24, w, int(s), mask=mask)[0]
                  for s in seeds]).astype(float)
    inside = corner_mask(mask)
    for el, want in (("btn-avg-mean", H.mean(0)),
                     ("btn-avg-var", H.var(0, ddof=1))):
        got = table(p.download(el))
        assert np.isnan(got[~inside]).all()
        assert np.allclose(got[inside], want[inside], atol=1e-9)
    c = ((H[:, :-1, :-1] == H[:, 1:, 1:])
         & (H[:, :-1, 1:] == H[:, 1:, :-1])) & mask
    got = table(p.download("btn-avg-c"))
    assert np.isnan(got[~mask]).all()
    assert np.allclose(got[mask], c.mean(0)[mask], atol=1e-12)
    rows = table(stats)
    assert (rows[:, 4] + rows[:, 5] == c.sum((1, 2))).all()
    assert (rows[:, :6].sum(1) == mask.sum()).all()
    # only the domain is drawn
    # the rectangles cover the domain and nothing else, once
    covered = np.zeros_like(mask, dtype=int)
    for x, y, width in re.findall(
            r'<rect x="(\d+)" y="(\d+)" width="(\d+)" height="4"',
            p.download("btn-save-svg")):
        covered[int(y) // 4, int(x) // 4:(int(x) + int(width)) // 4] += 1
    assert (covered == mask).all()


FILL_ALL_BUT_ONE = """[...document.querySelectorAll('#domain-grid button')]
  .filter((b, k) => k !== 6 && b.getAttribute('aria-pressed') !== 'true')
  .forEach(b => b.click())"""


def test_a_domain_sample_can_be_stopped_or_superseded(local_page):
    p = local_page
    on_domain(p, n=510)
    # one block missing: slow, where a staircase falls apart into squares
    p.page.evaluate(FILL_ALL_BUT_ONE)
    for how, says in ((lambda: p.click("btn-stop"), "stopped"),
                      (lambda: p.set("dom-xcuts", "100, 200"), "discarded")):
        p.click("btn-domain")
        time.sleep(0.6)
        how()
        p.wait_text("domain-msg", says, timeout=2)
        assert not p.disabled("btn-domain")


def test_a_domain_outside_the_region_is_refused(local_page):
    p = local_page
    on_domain(p, c=1)
    p.set("a1-weight", 2)
    p.click("btn-domain")
    assert "c1c2 >= a1a2" in p.text("domain-msg")
    assert p.disabled("btn-average")


def test_tooltips_survive_changing_models(page):
    title = "document.getElementById('btn-average').title"
    before = page.page.evaluate(title)
    assert "Stopping discards" in before
    for m in ("stochastic", "dwbc", "domain", "boundary"):
        page.page.select_option("#model", m)
        time.sleep(0.05)
    assert page.page.evaluate(title) == before


def test_the_default_domain_works_at_every_size(local_page):
    p = local_page
    p.page.select_option("#model", "domain")
    for n in (8, 9, 10, 11, 13, 50, 51):
        p.size(n)
        p.click("btn-domain")
        p.wait_text("domain-msg", "exact sample", timeout=5)
        assert f"n = {n}" in p.download("btn-save-types")
        p.page.evaluate(
            "document.getElementById('domain-msg').textContent = ''")


def test_averaging_a_domain_does_not_enable_the_square_s_buttons(local_page):
    """Height fluctuations came back on, and would have sampled the square."""
    p = local_page
    on_domain(p)
    p.set("average-count", 3)
    p.click("btn-average")
    p.wait_text("exact-info", "independent exact samples")
    time.sleep(0.2)
    for el in ("btn-exact", "btn-fluct", "btn-init", "btn-play", "btn-step"):
        assert p.disabled(el), el
        assert float(p.page.evaluate(
            "id => getComputedStyle(document.getElementById(id)).opacity",
            el)) <= 0.5, el


# --- links that reopen a picture ---------------------------------------------

def link_of(p):
    """From an export, which is where most people will meet one."""
    text = p.download("btn-save-heights")
    return re.search(r"^# link: (.*)$", text, re.M).group(1), text


def opened(browser, url, local=True):
    tab = browser.new_page()
    errors = []
    tab.on("pageerror", lambda e: errors.append(str(e)))
    if not local:
        tab.route("**/exact.wasm*", lambda route: route.abort())
    tab.goto(url, wait_until="domcontentloaded")
    p = Page(tab)
    p.errors = errors
    return p


def wait_drawn(p, fragment, timeout=40):
    end = time.time() + timeout
    while True:
        said = p.text("exact-info") + p.text("domain-msg")
        if fragment in said and "Markov" not in p.text("shown-info"):
            return
        assert time.time() < end, said
        time.sleep(0.05)


def draw_a(p, kind):
    p.set("seed", 7)
    p.size(20)
    if kind in ("exact", "average", "fluctuations"):
        p.page.evaluate("document.getElementById('symmetric-check').click()")
        for k, v in (("a1", .7), ("a2", 1.3), ("c1", 1.5), ("c2", 2.3)):
            p.set(f"{k}-weight", v)
    if kind == "exact":
        p.sample()
    elif kind == "delta0":
        p.click("btn-delta0")
        p.sample()
    elif kind == "small":
        p.set("a1-weight", 2.5)
        p.size(9)
        p.sample()
    elif kind == "average":
        p.set("average-count", 5)
        p.click("btn-average")
        p.wait_text("exact-info", "independent exact samples")
    elif kind == "fluctuations":
        p.click("btn-fluct")
        p.wait_text("exact-info", "height fluctuations")
    elif kind == "boundary":
        with_boundary(p, "steps")
        p.sample()
    elif kind == "domain":
        p.page.select_option("#model", "domain")
        p.page.evaluate(
            "document.querySelectorAll('#domain-grid button')[1].click()")
        p.set("dom-xcuts", "6, 13")
        p.set("dom-ycuts", "5, 11")
        p.click("btn-domain")
        p.wait_text("domain-msg", "exact sample")
    elif kind == "stochastic":
        p.set("sb1", 0.3)
        stochastic(p)


KINDS = {"exact": "exact sample", "delta0": "domino shuffling",
         "small": "sequential", "average": "independent exact samples",
         "fluctuations": "height fluctuations", "boundary": "exact sample",
         "domain": "exact sample", "stochastic": "stochastic sample"}


@pytest.mark.parametrize("kind", KINDS)
def test_a_link_reopens_the_picture(local_page, browser, kind):
    p = local_page
    draw_a(p, kind)
    url, text = link_of(p)
    assert url.startswith("http://127.0.0.1") and "seed=7" in url
    svg = p.download("btn-save-svg")
    q = opened(browser, url)
    wait_drawn(q, KINDS[kind])
    time.sleep(0.2)
    assert link_of(q) == (url, text)         # heights, header and link alike
    if kind != "stochastic":
        assert q.download("btn-save-svg") == svg
    if kind == "average":
        assert q.download("btn-avg-samples") == p.download("btn-avg-samples")
    assert q.page.url == url                 # and it can be copied again
    # moving on takes the link out of the address bar
    if kind == "exact":
        q.click("btn-step")
        assert "#" not in q.page.url
        q.click("btn-link")
        assert "Only an exact sample" in q.text("link-out")
    assert not q.errors
    q.page.close()


def test_a_link_works_without_the_module(local_page, browser):
    draw_a(local_page, "exact")
    url, text = link_of(local_page)
    q = opened(browser, url, local=False)
    wait_drawn(q, "exact sample")
    assert link_of(q) == (url, text)
    q.page.close()


GOOD = ("v=2&model=dwbc&n=20&a1=1&a2=1&b1=1&b2=1&c1=2&c2=2&seed=7")


@pytest.mark.parametrize("change,message", [
    (("n=20", "n=9999"), "outside the range"), (("n=20", "n=20.5"), "outside"),
    (("c1=2", "c1=50"), "outside the range"), (("c1=2&", ""), "c1 is missing"),
    (("c1=2", "c1=abc"), "not a number"), (("seed=7", "seed=x"), "seed"),
    (("v=2", "v=3"), "newer version"), (("dwbc", "other"), "model is unknown"),
    (("seed=7", "seed=7&average=1"), "from 2 to 10000"),
    (("n=20&a1=1&a2=1", "n=24&a1=3&a2=2"), "cannot draw it"),
    (("model=dwbc", "model=boundary&top=0,1&right=1,0&bottom=1,0&left=0,2"),
     "disagree"),
    (("model=dwbc", "model=domain&x=6,12&y=6,12&blocks=11"), "malformed"),
    (("model=dwbc", "model=%3Cimg%20src%3Dx%20onerror%3Dalert(1)%3E"),
     "model is unknown")])
def test_a_bad_link_draws_nothing_and_says_why(browser, base_url, change,
                                               message):
    assert change[0] in GOOD
    q = opened(browser, f"{base_url}#{GOOD.replace(*change)}")
    q.wait_text("exact-info", "could not be opened", timeout=20)
    assert message in q.text("exact-info")
    assert "Markov chain" in q.text("shown-info") and "#" not in q.page.url
    # and the page still works
    q.page.select_option("#model", "dwbc")
    for k in ("a1", "a2", "b1", "b2"):
        q.set(f"{k}-weight", 1)
    q.set("c1-weight", 2)
    q.set("seed", 7)
    q.size(20)
    assert q.sample().startswith("exact sample")
    assert not q.errors
    q.page.close()


def test_following_a_second_link_in_the_same_tab(browser, base_url):
    q = opened(browser, f"{base_url}#{GOOD.replace('n=20', 'n=500')}")
    q.wait_text("exact-info", "still running", timeout=20)
    q.page.evaluate("h => { location.hash = h; }", GOOD)
    wait_drawn(q, "exact sample")
    assert "n=20" in q.text("shown-info")
    q.page.close()


OLD = "v=1" + GOOD[3:]


def test_the_live_chain_is_the_package_s(local_page):
    """Its export names the sample it left and how far it has gone; with the
    chain's own seed that is enough to run it again in Python."""
    from sixvertex.bits import chain
    p = local_page
    H = draw_exact(p, n=30)
    p.set("speed", 50)
    for _ in range(3):
        p.click("btn-step")
    text = p.download("btn-save-heights")
    seed = int(re.search(r"^# seed: (-?\d+)$", text, re.M).group(1))
    w = dict(a1=1, a2=1, b1=1, b2=1, c1=2, c2=2)
    assert "150 sweeps" in text
    assert (table(text) == chain(H, w, seed % 2 ** 32, 0, 150)).all()


def test_an_old_delta_zero_link(browser, base_url):
    from sixvertex import free_fermion_sample
    c = 1.414213562373                   # as many digits as a slider holds
    w = dict(a1=1, a2=1, b1=1, b2=1, c1=c, c2=c)
    q = opened(browser, f"{base_url}#v=1&model=dwbc&n=30&a1=1&a2=1&b1=1&b2=1"
                        f"&c1={c!r}&c2={c!r}&seed=7")
    wait_drawn(q, "domino shuffling")
    assert (table(q.download("btn-save-heights"))
            == free_fermion_sample(30, w, 1, master_seed=7)[0]).all()
    q.set("seed", 7)
    q.sample()
    from sixvertex import shuffle_sample
    assert (table(q.download("btn-save-heights"))
            == shuffle_sample(30, w, 7)[0]).all()
    assert "v=2" in link_of(q)[0]
    q.page.close()


@pytest.mark.parametrize("local", [True, False])
def test_an_old_link_draws_the_old_picture(browser, base_url, local):
    """Links made before the bit sampler say v=1, and name the sample that
    cftp_sample draws. Whatever is drawn next is the new one again."""
    from sixvertex.cftp_exact import cftp_sample
    w = dict(a1=1, a2=1, b1=1, b2=1, c1=2, c2=2)
    q = opened(browser, f"{base_url}#{OLD}", local=local)
    wait_drawn(q, "exact sample")
    assert (table(q.download("btn-save-heights"))
            == cftp_sample(20, w, master_seed=7)[0]).all()
    url, text = link_of(q)
    assert url.endswith(OLD) and "bit sampler" not in text
    q.set("seed", 7)
    q.sample()
    assert (table(q.download("btn-save-heights"))
            == bits_sample(20, w, 7)[0]).all()
    url, text = link_of(q)
    assert url.endswith(GOOD) and "bit sampler" in text
    q.page.close()


def test_an_old_link_to_an_average(browser, base_url):
    from sixvertex.cftp_exact import cftp_sample
    q = opened(browser, f"{base_url}#{OLD}&average=5")
    wait_drawn(q, "independent exact samples")
    stats = q.download("btn-avg-samples")
    seeds = re.search(r"^# seeds: (.*)$", stats, re.M).group(1).split()
    w = dict(a1=1, a2=1, b1=1, b2=1, c1=2, c2=2)
    want = np.mean([cftp_sample(20, w, master_seed=int(s))[0]
                    for s in seeds], 0)
    assert np.allclose(table(q.download("btn-avg-mean")), want, atol=1e-12)
    assert link_of(q)[0].endswith(OLD + "&average=5")
    q.page.close()


def test_a_large_sample_can_be_stopped(local_page):
    p = local_page
    p.set("c1-weight", 2)
    p.size(500)
    p.click("btn-exact")
    p.wait_text("exact-info", "still running")
    p.click("btn-stop")
    p.wait_text("exact-info", "stopped", timeout=2)


# --- the arctic curve ---------------------------------------------------------

def test_the_arctic_curve_is_drawn_for_the_picture_not_the_sliders(local_page):
    p = local_page
    draw_exact(p)
    plain = p.download("btn-save-svg")
    canvas = "document.querySelector('canvas').toDataURL()"
    before = p.page.evaluate(canvas)
    p.click("arctic-check")
    assert p.page.evaluate(canvas) != before
    svg = p.download("btn-save-svg")
    assert "Z\" fill=\"none\"" in svg and svg.count("<path") == 2
    assert plain.count("<path") == 0
    path = re.search(r'<path d="([^"]+)"', svg).group(1)
    p.set("c1-weight", 1.2)                # moves the slider, not the picture
    assert re.search(r'<path d="([^"]+)"',
                     p.download("btn-save-svg")).group(1) == path
    p.sample()
    assert re.search(r'<path d="([^"]+)"',
                     p.download("btn-save-svg")).group(1) != path
    p.click("arctic-check")
    assert "<path" not in p.download("btn-save-svg")


def test_the_arctic_curve_says_where_it_is_not_known(local_page):
    p = local_page
    p.size(20)
    p.click("arctic-check")
    assert p.text("arctic-note") == ""
    with_boundary(p, "steps")
    assert "domain wall" in p.text("arctic-note")
    assert "<path" not in p.download("btn-save-svg")
    p.page.select_option("#model", "dwbc")
    p.set("a1-weight", 3)
    p.set("c1-weight", 1)
    p.click("btn-init")
    assert "none at" in p.text("arctic-note")
    stochastic(p)
    assert "domain wall" in p.text("arctic-note")


# --- opening the page ---------------------------------------------------------

def test_the_page_opens_on_an_exact_sample(browser, base_url):
    tab = browser.new_page()
    posts = []
    tab.on("request", lambda r: posts.append(r.url)
           if r.method == "POST" else None)
    tab.goto(base_url)
    p = Page(tab)
    p.wait_text("exact-info", "exact sample (")
    types = np.loadtxt(io.StringIO(p.download("btn-save-types")))
    assert types.shape == (80, 80)
    # The starting state has one c vertex in each row; a sample has far more.
    assert (types >= 5).sum() > 800
    assert posts == []
    tab.close()


def test_a_visitor_who_acts_first_is_not_interrupted(browser, base_url):
    tab = browser.new_page()
    held = []
    tab.route("**/exact.wasm*", lambda route: held.append(route))
    tab.goto(base_url, wait_until="domcontentloaded")
    p = Page(tab)
    p.size(30)
    while not held:
        tab.wait_for_timeout(20)
    held[0].continue_()
    tab.unroute("**/exact.wasm*")
    tab.wait_for_function("document.documentElement.dataset.exact")
    tab.wait_for_timeout(700)
    assert p.text("exact-info") == ""
    assert p.value("n") == 30
    tab.close()


# --- looking closer -----------------------------------------------------------

ZOOM = "document.getElementById('hud-zoom').textContent"


def test_the_zoom_survives_the_next_sample_but_not_a_new_size(local_page):
    p = local_page
    p.size(30)
    p.sample()
    box = p.page.locator("#canvas").bounding_box()
    p.page.mouse.move(box["x"] + box["width"] / 2, box["y"] + 200)
    for _ in range(5):
        p.page.mouse.wheel(0, -100)
    p.page.wait_for_function(ZOOM + " === '161%'")
    p.sample()
    assert p.page.evaluate(ZOOM) == "161%"
    p.size(40)
    assert p.page.evaluate(ZOOM) == "100%"


def test_two_fingers_zoom_and_one_scrolls(browser, base_url):
    ctx = browser.new_context(viewport={"width": 390, "height": 844},
                              is_mobile=True, has_touch=True)
    tab = ctx.new_page()
    errors = []
    tab.on("pageerror", lambda e: errors.append(str(e)))
    tab.goto(base_url + "?blank")
    tab.wait_for_selector("#loading-screen", state="detached")
    cdp = ctx.new_cdp_session(tab)

    def touch(kind, *points):
        cdp.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": [
            {"x": x, "y": y, "id": i} for i, (x, y) in enumerate(points)]})

    action = "getComputedStyle(document.getElementById('canvas')).touchAction"
    zoom = lambda: int(tab.evaluate(ZOOM)[:-1])  # noqa: E731
    assert tab.evaluate(action) == "pan-y"

    touch("touchStart", (195, 260), (195, 300))
    for d in range(5, 45, 5):
        touch("touchMove", (195, 260 - d), (195, 300 + d))
    touch("touchEnd")
    assert 280 <= zoom() <= 320                    # 40 apart, then 120
    assert tab.evaluate(action) == "none"
    assert tab.evaluate("scrollY") == 0

    touch("touchStart", (195, 200), (195, 380))    # and back out
    for d in range(5, 85, 5):
        touch("touchMove", (195, 200 + d), (195, 380 - d))
    touch("touchEnd")
    assert zoom() == 100
    assert tab.evaluate(action) == "pan-y"

    touch("touchStart", (195, 400))
    for d in range(20, 220, 20):
        touch("touchMove", (195, 400 - d))
        tab.wait_for_timeout(16)
    touch("touchEnd")
    tab.wait_for_timeout(300)
    assert tab.evaluate("scrollY") > 50
    assert zoom() == 100
    assert not errors
    ctx.close()


# --- typing values, and larger sizes ------------------------------------------

def type_over(p, el, text, key="Enter"):
    p.page.focus(f"#{el}")
    p.page.keyboard.type(text)
    p.page.keyboard.press(key)
    time.sleep(0.4)


def test_numbers_can_be_typed(local_page):
    p = local_page
    type_over(p, "n-out", "33")
    assert p.value("n") == 33 and p.text("n-out") == "33"
    type_over(p, "c1-weight-out", "1.2345")
    assert p.value("c1-weight") == p.value("c2-weight") == 1.2345
    assert p.text("c1-weight-out") == p.text("c2-weight-out") == "1.2345"
    p.set("seed", 7)
    p.sample()
    text = p.download("btn-save-heights")
    w = dict(a1=1, a2=1, b1=1, b2=1, c1=1.2345, c2=1.2345)
    assert (table(text) == bits_sample(33, w, 7)[0]).all()
    assert "c1 = 1.2345" in text
    # beyond the slider's end, and the link still opens it
    type_over(p, "c1-weight-out", "4,5")
    assert p.value("c1-weight") == 4.5 and "-9.13" in p.text("delta-display")
    for text, key in (("abc", "Enter"), ("0", "Enter"), ("50", "Enter"),
                      ("", "Enter"), ("2", "Escape")):
        type_over(p, "c1-weight-out", text, key)
        assert p.value("c1-weight") == 4.5 and p.text("c1-weight-out") == "4.50"
    type_over(p, "n-out", "30.5")
    assert p.value("n") == 33 and "whole number" in p.text("exact-info")


def test_a_typed_weight_travels_in_a_link(local_page, browser):
    p = local_page
    type_over(p, "n-out", "24")
    type_over(p, "c1-weight-out", "3.75")
    p.set("seed", 7)
    p.sample()
    url, text = link_of(p)
    q = opened(browser, url)
    wait_drawn(q, "exact sample")
    assert link_of(q) == (url, text)
    q.page.close()


def test_dragging_returns_to_the_grid(local_page):
    p = local_page
    type_over(p, "a1-weight-out", "1.2345")
    p.page.focus("#a1-weight")
    p.page.keyboard.press("ArrowRight")
    x = p.value("a1-weight")
    assert abs((x - .1) / .02 - round((x - .1) / .02)) < 1e-6 and x != 1.2345


def test_any_delta_can_be_set(local_page):
    p = local_page
    p.set("a1-weight", 1.2)
    p.set("b1-weight", .8)
    for d in ("-1", "0.3", "\u22123", "0"):
        p.page.fill("#delta-value", d)
        p.click("btn-delta")
        w = {k: p.value(f"{k}-weight") for k in ("a1", "b1", "c1", "c2")}
        got = ((w["a1"] ** 2 + w["b1"] ** 2 - w["c1"] * w["c2"])
               / (2 * w["a1"] * w["b1"]))
        assert abs(got - float(d.replace("\u2212", "-"))) < 1e-9
    for d, says in (("2", "must be below"), ("x", "type a number"),
                    ("-9999", "outside the range")):
        p.page.fill("#delta-value", d)
        p.click("btn-delta")
        assert says in p.text("exact-info")
        assert abs(p.value("c1-weight") ** 2 - 2.08) < 1e-9


def test_a_large_free_fermion_sample(local_page):
    from sixvertex import shuffle_sample
    p = local_page
    p.click("btn-delta0")
    p.set("seed", 7)
    type_over(p, "n-out", "1500")
    p.sample()
    c = p.value("c1-weight")
    H = shuffle_sample(1500, dict(a1=1, a2=1, b1=1, b2=1, c1=c, c2=c), 7)[0]
    assert (table(p.download("btn-save-heights")) == H).all()
    svg = p.download("btn-save-svg")         # a picture, not 2 million squares
    assert "<image" in svg and len(svg) < 2e7


@pytest.mark.parametrize("view", ["height", "active", "vertex6"])
def test_the_svg_has_the_colours_of_the_screen(local_page, view):
    p = local_page
    draw_exact(p)
    p.page.select_option("#viewmode", view)
    svg = p.download("btn-save-svg")
    got = {}
    for x, y, width, colour in re.findall(
            r'<rect x="(\d+)" y="(\d+)" width="(\d+)" height="4" '
            r'fill="#(\w{6})"', svg):
        for j in range(int(x) // 4, (int(x) + int(width)) // 4):
            assert (int(y) // 4, j) not in got
            got[int(y) // 4, j] = colour
    assert len(got) == 400
    if view != "height":                     # that one is smoothed on screen
        shot = p.page.evaluate("""() => {
          const c = document.getElementById('canvas'), x = c.getContext('2d');
          const m = Math.min(c.width, c.height), s = m / 20;
          return Array.from({length: 400}, (_, k) => [...x.getImageData(
            (c.width - m) / 2 + ((k % 20) + .5) * s,
            (c.height - m) / 2 + (Math.floor(k / 20) + .5) * s, 1, 1).data]
            .slice(0, 3).map(v => v.toString(16).padStart(2, '0')).join('')) }""")
        assert shot == [got[i, j] for i in range(20) for j in range(20)]


# --- reading numbers off the picture ------------------------------------------

def point_at(p, x, y, n):
    """Move the pointer to (x, y) in units of the lattice."""
    box = p.page.locator("#canvas").bounding_box()
    s = min(box["width"], box["height"]) / n
    p.page.mouse.move(box["x"] + (box["width"] - n * s) / 2 + x * s,
                      box["y"] + (box["height"] - n * s) / 2 + y * s)
    return p.text("hud-probe")


def test_the_pointer_reads_the_exported_tables(local_page):
    p = local_page
    H = draw_exact(p)
    T = table(p.download("btn-save-types")).astype(int)
    names = ["", "a1", "a2", "b1", "b2", "c1", "c2"]
    for i, j in ((0, 0), (3, 11), (9, 10), (19, 4)):
        assert point_at(p, j + .2, i + .3, 20) == (
            f"vertex [{i}, {j}] {names[T[i, j]]} \u00b7 "
            f"height [{i}, {j}] = {H[i, j]}")
        assert f"height [{i + 1}, {j + 1}] = {H[i + 1, j + 1]}" in point_at(
            p, j + .8, i + .9, 20)
    average(p, 10)
    mean = table(p.download("btn-avg-mean"))
    var = table(p.download("btn-avg-var"))
    dens = table(p.download("btn-avg-c"))
    says = point_at(p, 11.2, 9.3, 20)
    assert f"c density {dens[9, 11]:.3f}" in says
    assert f"s.d. {var[9, 11] ** .5:.3f}" in says
    assert abs(float(re.search(r"mean ([-.\d]+)", says).group(1))
               - mean[9, 11]) < .00051


@pytest.mark.parametrize("line", ["row", "column", "down", "up"])
def test_a_cross_section_is_that_line_of_the_table(local_page, line):
    p = local_page
    average(p, 10)
    H = table(p.download("btn-save-heights"))
    mean = table(p.download("btn-avg-mean"))
    sd = table(p.download("btn-avg-var")) ** .5
    p.click("section-check")
    p.page.select_option("#section-line", line)
    p.set("section-at", 25)
    got = table(p.download("btn-section"))
    t = np.arange(21)
    i, j = {"row": (0 * t + 5, t), "column": (t, 0 * t + 5), "down": (t, t),
            "up": (20 - t, t)}[line]
    want = np.array([t, i, j, H[i, j], mean[i, j], sd[i, j]]).T
    assert np.allclose(got, want, atol=1e-12)
    drawn = p.page.evaluate(
        "document.querySelector('#section-plot .sample').getAttribute('d')")
    ys = np.array(re.findall(r"[ML][-.\d]+ ([-.\d]+)", drawn), float)
    assert len(ys) == 21
    assert abs(np.corrcoef(ys, H[i, j])[0, 1] + 1) < 1e-3   # y points down


def test_a_cross_section_leaves_out_what_is_outside(local_page):
    p = local_page
    p.click("section-check")
    on_domain(p)
    p.click("btn-domain")
    p.wait_text("domain-msg", "exact sample")
    p.page.select_option("#section-line", "up")
    H = np.genfromtxt(io.StringIO(p.download("btn-save-heights")),
                      delimiter="\t")
    got = table(p.download("btn-section"))
    t = np.arange(25)
    inside = ~np.isnan(H[24 - t, t])
    assert 5 < inside.sum() < 25
    assert (got[:, 0] == t[inside]).all()
    assert (got[:, 3] == H[24 - t, t][inside]).all()


def saved_array(p):
    with p.page.expect_download() as d:
        p.click("btn-avg-all")
    return np.load(d.value.path())


@pytest.mark.parametrize("old", [False, True])
def test_every_sample_can_be_saved(browser, base_url, old):
    """Also those of an old link, which the other program draws."""
    from sixvertex.cftp_exact import cftp_sample
    q = opened(browser, f"{base_url}#{OLD if old else GOOD}&average=5")
    wait_drawn(q, "independent exact samples")
    text = q.download("btn-avg-samples")
    seeds = re.search(r"^# seeds: (.*)$", text, re.M).group(1).split()
    A = saved_array(q)
    assert A.shape == (5, 21, 21) and A.dtype == np.int16
    w = dict(a1=1, a2=1, b1=1, b2=1, c1=2, c2=2)
    for k, s in enumerate(seeds):
        H = (cftp_sample(20, w, master_seed=int(s))[0] if old
             else bits_sample(20, w, int(s))[0])
        assert (A[k] == H).all()
    assert np.allclose(A.mean(0), table(q.download("btn-avg-mean")))
    q.page.close()


def test_saving_too_much_is_refused(local_page):
    p = local_page
    p.click("btn-delta0")
    p.set("average-count", 300)
    type_over(p, "n-out", "1300")
    p.click("btn-average")
    p.wait_text("exact-info", "independent", timeout=120)
    p.click("btn-avg-all")
    assert "1.0 GB" in p.text("exact-info")


def test_saving_right_after_a_size_change(local_page):
    """The save is of the picture there was; the new size still arrives."""
    p = local_page
    average(p, 5)
    before = table(p.download("btn-avg-mean"))
    with p.page.expect_download() as d:
        p.page.evaluate("""() => {
          const n = document.getElementById('n'); n.value = 30;
          n.dispatchEvent(new Event('input', {bubbles: true}));
          document.getElementById('btn-avg-all').click(); }""")
    assert np.allclose(np.load(d.value.path()).mean(0), before)
    time.sleep(0.5)
    assert table(p.download("btn-save-heights")).shape == (31, 31)
    assert p.sample().startswith("exact sample")


# --- examples, and links that carry the view ----------------------------------

def example_links():
    import html as H
    text = (pathlib.Path(__file__).parent.parent
            / "static" / "index.html").read_text()
    box = text[text.index('<select id="examples"'):]
    return [H.unescape(v) for v in re.findall(
        r'<option value="(#[^"]+)"', box[:box.index("</select>")])]


@pytest.mark.parametrize("k", range(len(example_links())))
def test_every_example_opens(local_page, k):
    from urllib.parse import parse_qs
    p, link = local_page, example_links()[k]
    want = {a: b[0] for a, b in parse_qs(link[1:]).items()}
    grown = want.get("draw") == "grown"
    said = ("exact samples in" if want.get("draw") == "runs"
            else "independent approximate" if "average" in want and grown
            else "independent exact" if "average" in want
            else "approximate sample" if grown else "exact stochastic"
            if want["model"] == "stochastic" else "exact sample")
    p.page.select_option("#examples", link)
    wait_drawn(p, said)
    p.page.wait_for_function(
        "v => document.getElementById('viewmode').value === v",
        arg=want["view"], timeout=5000)
    assert p.page.is_checked("#arctic-check") == ("arctic" in want)
    assert p.page.is_checked("#section-check") == ("section" in want)
    assert p.value("n") == int(want["n"])
    assert f"seed {want['seed']}" in p.text("shown-info")
    assert "could not" not in p.text("exact-info")
    assert re.search("#v=[26]&", p.page.url)                       # still names the picture
    assert p.page.evaluate("document.getElementById('examples').value") == ""
    if want.get("c1", "").startswith("1.414"):
        assert "shuffling" in p.download("btn-save-types")   # really Delta = 0
    # and it can be chosen a second time
    before = p.download("btn-save-types")
    p.page.select_option("#examples", link)
    time.sleep(0.2)
    wait_drawn(p, said)
    assert p.download("btn-save-types") == before


def test_a_copied_link_brings_the_view(local_page, browser):
    p = local_page
    average(p, 5)
    p.page.select_option("#viewmode", "avg-mean")
    p.click("arctic-check")
    p.click("section-check")
    p.page.select_option("#section-line", "column")
    p.set("section-at", 25)
    p.page.evaluate("""() => {
        navigator.clipboard.writeText = () => Promise.reject(); }""")
    p.click("btn-link")
    time.sleep(0.2)
    url = p.text("link-out")
    q = opened(browser, url)
    wait_drawn(q, "independent exact samples")
    q.page.wait_for_function(
        "document.getElementById('viewmode').value === 'avg-mean'")
    assert q.page.is_checked("#arctic-check")
    assert q.download("btn-section") == p.download("btn-section")
    assert q.page.url == url
    assert q.page.evaluate("document.querySelector('canvas').toDataURL()") \
        == p.page.evaluate("document.querySelector('canvas').toDataURL()")
    # drawing something else clears the address
    q.page.select_option("#viewmode", "height")
    q.set("seed", 8)
    q.sample()
    assert "#" not in q.page.url
    q.page.close()


def test_a_view_the_picture_does_not_have_is_passed_over(browser, base_url):
    q = opened(browser, f"{base_url}#{GOOD}&view=avg-var&section=up:900")
    wait_drawn(q, "exact sample")
    time.sleep(0.3)
    assert q.page.input_value("#viewmode") == "height"
    assert q.page.is_checked("#section-check") and not q.errors
    q.page.close()


@pytest.mark.parametrize("model", ["boundary", "dwbc"])
def test_leaving_a_domain_link_before_it_has_drawn(local_page, model):
    """Found by tests/monkey.py: the size was the link's and the boundary was
    still that of the size before."""
    p = local_page
    p.set("c1-weight", 2)
    p.size(20)
    p.page.select_option("#model", model)
    p.sample()
    p.page.evaluate("""([link, model]) => {
        location.hash = link;
        const wait = setInterval(() => {
          if (document.getElementById('n').value !== '500') return;
          clearInterval(wait);
          const e = document.getElementById('model'); e.value = model;
          e.dispatchEvent(new Event('change')); }, 1); }""",
        ["#v=2&model=domain&n=500&a1=1&a2=1&b1=1&b2=1&c1=2&c2=2&x=160,330"
         "&y=160,330&blocks=111111110&seed=1", model])
    p.page.wait_for_function("document.getElementById('n').value === '500'")
    time.sleep(0.5)
    p.set("seed", 7)
    p.set("n", 500)                  # what the slider says already
    assert "n=500" in p.text("shown-info")
    p.size(20)
    assert p.sample().startswith("exact sample")


QUICK = """([n, button]) => { const e = document.getElementById('n');
  e.value = n; e.dispatchEvent(new Event('input', {bubbles: true}));
  document.getElementById(button).click(); }"""


@pytest.mark.parametrize("button,says", [
    ("btn-exact", "exact sample ("), ("btn-average", "independent"),
    ("btn-fluct", "fluctuations")])
def test_a_new_size_and_a_sample_at_once(local_page, button, says):
    """With a boundary of one's own the sample got the old size's."""
    from sixvertex import piecewise_boundary
    p = local_page
    with_boundary(p, "steps")
    p.set("average-count", 3)
    p.page.evaluate(QUICK, [32, button])
    p.wait_text("exact-info", says)
    H = table(p.download("btn-save-heights"))
    assert (H[0] == piecewise_boundary(32, *STEPS)[0]).all()
    assert "n=32" in p.text("shown-info")


@pytest.mark.parametrize("button", ["btn-exact", "btn-average", "btn-fluct"])
def test_a_new_size_a_sample_and_a_stop(local_page, button):
    """Nothing was drawn, so the new size has to appear by itself."""
    p = local_page
    p.set("c1-weight", 2)
    p.page.evaluate(QUICK, [450, button])
    time.sleep(0.6)
    p.click("btn-stop")
    p.wait_text("exact-info", "stopped", timeout=5)
    assert "n=450" in p.text("shown-info")
    assert "Markov chain" in p.text("shown-info")
    p.size(20)
    assert p.sample().startswith("exact sample")


# --- averages of the stochastic model -----------------------------------------

def average_stochastic(p, count, n=20, b1=.7, b2=.3, seed=7):
    p.set("n", n)
    p.page.select_option("#model", "stochastic")
    p.set("sb1", b1)
    p.set("sb2", b2)
    p.set("seed", seed)
    p.set("average-count", count)
    time.sleep(0.4)
    p.click("btn-average")
    p.wait_text("exact-info", "independent exact samples")


def test_stochastic_averages_are_the_package_s(local_page, browser):
    from sixvertex import stochastic as S
    p = local_page
    average_stochastic(p, 12)
    per = p.download("btn-avg-samples")
    seeds = re.search(r"^# seeds: (.*)$", per, re.M).group(1).split()
    assert len(set(seeds)) == 12
    drawn = [S.sample(20, .7, .3, seed=int(s)) for s in seeds]
    H = np.array([S.height_function(h, v)[::-1] for h, v in drawn])
    assert np.allclose(table(p.download("btn-avg-mean")), H.mean(0), atol=1e-12)
    assert np.allclose(table(p.download("btn-avg-var")), H.var(0, ddof=1),
                       atol=1e-12)
    # vertex types straight from the arrows: in from the left, out at the top...
    names = {(1, 1, 1, 1): 0, (0, 0, 0, 0): 1, (1, 0, 0, 1): 2,
             (0, 1, 1, 0): 3, (1, 1, 0, 0): 4, (0, 0, 1, 1): 5}
    counts, c = np.zeros((12, 6), int), np.zeros((20, 20))
    for k, (h, v) in enumerate(drawn):
        for i in range(20):
            for j in range(20):
                t = names[h[i, j], v[i + 1, j], v[i, j], h[i, j + 1]]
                counts[k, t] += 1
                c[19 - i, j] += t >= 4
    got = table(per)[:, :6].astype(int)
    # a1 and a2 are told apart by the page's own table for one sample
    assert (np.sort(got[:, :2]) == np.sort(counts[:, :2])).all()
    assert (np.sort(got[:, 2:4]) == np.sort(counts[:, 2:4])).all()
    assert (got[:, 4:].sum(1) == counts[:, 4:].sum(1)).all()
    assert np.allclose(table(p.download("btn-avg-c")), c / 12, atol=1e-12)
    T = table(p.download("btn-save-types")).astype(int)
    assert (np.bincount(T.ravel(), minlength=7)[1:] == got[0]).all()
    assert (table(p.download("btn-save-heights")) == H[0]).all()
    assert (saved_array(p) == H).all()
    # and by its link
    url = link_of(p)[0]
    q = opened(browser, url)
    wait_drawn(q, "independent exact samples")
    assert q.download("btn-avg-mean") == p.download("btn-avg-mean")
    q.page.close()


def test_moving_b_discards_a_stochastic_average(local_page):
    p = local_page
    p.page.select_option("#model", "stochastic")
    p.set("n", 300)
    p.set("average-count", 5000)
    time.sleep(0.4)
    p.click("btn-average")
    p.wait_text("exact-info", "still running")
    p.set("sb1", 0.5)
    p.wait_text("exact-info", "discarded", timeout=5)
    p.set("average-count", 4)
    p.click("btn-average")
    p.wait_text("exact-info", "independent")
    assert "b1 = 0.5," in p.download("btn-avg-mean")


def test_b1_is_described_as_what_it_is(local_page):
    """The page called it the probability of a turn. It is that of going
    straight on: measured here on what the page draws."""
    p = local_page
    average_stochastic(p, 40, n=60, b1=.9, b2=.2)
    a1, a2, b1, b2, c1, c2 = table(p.download("btn-avg-samples"))[:, :6].sum(0)
    label = p.page.inner_text("label[for=sb1]")
    assert "right" in label and "straight" in label and "turn" not in label
    # b1 vertices: a path going right that meets no other and goes straight on;
    # the c's among those met alone from the left turned up
    shares = sorted([b1 / (b1 + c) for c in (c1, c2)], key=lambda x: abs(x - .9))
    assert abs(shares[0] - .9) < .02


# --- distributions ------------------------------------------------------------

def bars(p):
    return [(int(a), int(b or a), int(c)) for a, b, c in p.page.evaluate("""() =>
      [...document.querySelectorAll('#histogram-plot title')].map(t =>
        t.textContent.match(/^(-?\\d+)(?: to (-?\\d+))?: (\\d+)/).slice(1))""")]


def frozen(H):
    types = types_of(H).astype(int)
    d = np.diag(types)
    other = np.flatnonzero(d != d[0])
    return other[0] if len(other) else len(d)


def test_histograms_count_the_samples(local_page):
    from scipy import stats
    p = local_page
    average(p, 60)
    A = saved_array(p).astype(int)
    per = table(p.download("btn-avg-samples"))
    want = {"c": per[:, 4] + per[:, 5], "centre": A[:, 10, 10],
            "edge": np.array([frozen(H) for H in A])}
    inside = A[:, 1:-1, 1:-1]
    assert (per[:, 9] == inside.sum((1, 2))).all()
    p.page.select_option("#histogram-of", "height")
    m = inside.mean((1, 2))
    note = p.text("histogram-note")
    assert f"mean {m.mean():.3f}, s.d. {m.std(ddof=1):.3f}" in note, note
    assert (per[:, 7] == want["edge"]).all() and np.isnan(per[:, 8]).all()
    for name, v in want.items():
        p.page.select_option("#histogram-of", name)
        got = bars(p)
        assert sum(c for *_, c in got) == 60
        for a, b, c in got:
            assert ((v >= a) & (v <= b)).sum() == c, name
        note = p.text("histogram-note").replace("\u2212", "-")
        skew = float(re.search(r"skewness ([-.\d]+)", note).group(1))
        assert abs(skew - stats.skew(v)) < .00051
        assert f"mean {v.mean():.2f}, s.d. {v.std(ddof=1):.2f}" in note
        assert ("Tracy" in note) == (name == "edge")
        assert ("only for comparison" in note) == (name == "edge")  # not Delta = 0
    assert p.page.evaluate(
        "document.querySelector('#histogram-of [value=corner]').disabled")


def test_the_stochastic_corner_height(local_page):
    p = local_page
    average_stochastic(p, 50, b1=.8, b2=.2)
    p.page.select_option("#histogram-of", "corner")
    v = saved_array(p)[:, 0, 20]
    assert (table(p.download("btn-avg-samples"))[:, 8] == v).all()
    assert sum(c for *_, c in bars(p)) == 50
    assert "Tracy" in p.text("histogram-note")
    average_stochastic(p, 5, b1=.3, b2=.6)       # no fan there, no such law
    p.page.select_option("#histogram-of", "corner")
    assert "Tracy" not in p.text("histogram-note")


def test_the_tracy_widom_table():
    """The file against the determinant it comes from, and that against the
    known mean, variance and skewness."""
    pytest.importorskip("scipy")
    here = pathlib.Path(__file__).parent.parent
    sys.path.insert(0, str(here / "experiments"))
    from tracy_widom import density
    q = np.array(re.findall(r"\d\.\d{6}",
                            (here / "static" / "tracy-widom.js").read_text()), float)
    assert len(q) == 81
    mean, sd = -1.7710868074, .8131947928 ** .5
    for k in range(0, 81, 5):
        assert abs(q[k] - sd * density(mean + sd * (k - 40) / 10)) < 1e-6
    x = np.arange(-9, 6, .05)
    f = np.array([density(t) for t in x]) * .05
    assert abs((f * x).sum() - mean) < 1e-7
    assert abs((f * (x - mean) ** 2).sum() - sd ** 2) < 1e-7
    assert abs((f * (x - mean) ** 3).sum() / sd ** 3 - .2240842) < 1e-6


def test_a_link_carries_the_histogram(browser, base_url):
    q = opened(browser, f"{base_url}#{GOOD}&average=20&view=avg-c&histogram=edge")
    wait_drawn(q, "independent exact samples")
    q.page.wait_for_function(
        "document.getElementById('histogram-of').value === 'edge'")
    assert "Tracy" in q.text("histogram-note")
    q.page.evaluate("""() => {
        navigator.clipboard.writeText = () => Promise.reject(); }""")
    q.click("btn-link")
    time.sleep(0.2)
    assert q.text("link-out").endswith("&view=avg-c&histogram=edge")
    q.page.close()


def test_the_edge_law_is_claimed_at_delta_zero_only(local_page):
    p = local_page
    p.page.select_option("#examples", index=9)
    p.page.wait_for_function(
        "/limit/.test(document.getElementById('histogram-note').textContent)",
        timeout=90000)
    note = p.text("histogram-note")
    assert "the limit as n grows" in note and "comparison" not in note


def test_a_large_sample_is_shared_between_workers(browser, base_url):
    """And is what one worker draws; and can be stopped, and drawn again."""
    seen = {}
    for cores in (1, 5):
        tab = browser.new_page()
        pretend_cores(tab, cores)
        workers, errors = [], []
        tab.on("worker", lambda w: "exact-worker" in w.url and workers.append(w))
        tab.on("pageerror", lambda e: errors.append(str(e)))
        tab.goto(base_url + "?blank", wait_until="domcontentloaded")
        tab.wait_for_function("document.documentElement.dataset.exact")
        assert tab.evaluate("crossOriginIsolated")
        tab.wait_for_load_state("networkidle")
        p = Page(tab)
        p.set("seed", 3)
        p.size(300)
        p.click("btn-exact")
        time.sleep(0.3)
        p.click("btn-stop")
        p.size(170)
        p.sample()
        seen[cores] = [p.text("exact-info"), tab.evaluate(
            "document.querySelector('canvas').toDataURL()")]
        assert ("coalesced" in seen[cores][0]) and not errors
        assert len(workers) == 2 * cores              # stopped, so twice
        tab.close()
    assert seen[1] == seen[5]


ROOT = pathlib.Path(__file__).parent.parent
STILL = """(() => { const c = document.querySelector("canvas");
                  return c.toDataURL(); })()"""


def follow_link(tab, n, c, seed):
    tab.evaluate(f"location.hash = '#v=2&model=dwbc&n={n}&a1=1&a2=1&b1=1&b2=1"
                 f"&c1={c}&c2={c}&seed={seed}&view=vertex6'")


@pytest.mark.parametrize("n, c, long", [
    (40, 12 ** .5, "4"), (30, 4, "4"), (64, 8 ** .5, "0"), (50, 1, "0"),
    (45, 2.2, "0")])
def test_a_sample_cut_in_time_is_the_same(browser, base_url, n, c, long):
    """Delta = -5, -7, -3, 1/2 and -1.4. The last three would not be cut."""
    script = (ROOT / "static/draw.js").read_text()
    assert script.count("const LONG = 4;") == 1
    seen = {}
    for cores in (1, 3, 6):
        tab = browser.new_page()
        pretend_cores(tab, cores)
        tab.route("**/draw.js*", lambda r: r.fulfill(
            body=script.replace("const LONG = 4;", f"const LONG = {long};"),
            content_type="text/javascript"))
        workers = []
        tab.on("worker", lambda w: workers.append(w))
        tab.goto(base_url + "?blank", wait_until="domcontentloaded")
        tab.wait_for_function("document.documentElement.dataset.exact")
        p = Page(tab)
        for seed in (1, 2, 3):
            follow_link(tab, n, c, seed)
            tab.wait_for_function("/coalesced after/.test("
                                  "document.getElementById('exact-info').textContent)")
            tab.wait_for_function(                   # the link's view is set last
                "document.getElementById('viewmode').value === 'vertex6'")
            seen.setdefault(seed, []).append(tab.evaluate(STILL))
            tab.evaluate("document.getElementById('viewmode').value = 'height'")
            tab.evaluate("document.getElementById('exact-info').textContent = ''")
        # some may have been let go in the middle of something, and replaced
        assert len(workers) == 1 if cores == 1 else len(workers) >= cores - 1
        tab.close()
    assert all(len(set(v)) == 1 for v in seen.values())
    assert len({v[0] for v in seen.values()}) == 3


def test_a_sample_cut_in_time_can_be_stopped(browser, base_url):
    tab = browser.new_page()
    pretend_cores(tab, 4)
    tab.goto(base_url + "?blank", wait_until="domcontentloaded")
    tab.wait_for_function("document.documentElement.dataset.exact")
    p = Page(tab)
    follow_link(tab, 120, 4, 1)                       # Delta = -7: hopeless
    time.sleep(.6)
    assert "exponentially" in p.text("exact-info")
    p.click("btn-stop")
    follow_link(tab, 30, 2, 1)
    tab.wait_for_function("/coalesced after/.test("
                          "document.getElementById('exact-info').textContent)")
    assert "exponentially" not in p.text("exact-info")
    tab.close()


@pytest.mark.parametrize("link", [
    "model=domain&n=48&a1=1&a2=1&b1=1&b2=1&c1=2.5&c2=2.5&x=16,32&y=16,32"
    "&blocks=111111110",
    "model=boundary&n=45&a1=1&a2=1&b1=1&b2=1&c1=2.5&c2=2.5&top=0,0,1/3,1/3"
    "&right=1/3,1/3,0,0&bottom=1/3,1/3,0,0&left=0,0,1/3,1/3"])
def test_other_shapes_cut_in_time_are_the_same(browser, base_url, link):
    script = (ROOT / "static/draw.js").read_text()
    seen = []
    for cores in (1, 4):
        tab = browser.new_page()
        pretend_cores(tab, cores)
        tab.route("**/draw.js*", lambda r: r.fulfill(
            body=script.replace("const LONG = 4;", "const LONG = 0;"),
            content_type="text/javascript"))
        workers = []
        tab.on("worker", lambda w: workers.append(w))
        tab.goto(f"{base_url}#v=2&{link}&seed=4&view=vertex6",
                 wait_until="domcontentloaded")
        tab.wait_for_function("/coalesced after/.test(document.body.textContent)")
        tab.wait_for_function(
            "document.getElementById('viewmode').value === 'vertex6'")
        time.sleep(.2)
        seen.append(tab.evaluate(STILL))
        assert (len(workers) > 1) == (cores > 1)
        tab.close()
    assert seen[0] == seen[1]


def test_a_link_with_more_digits_than_are_kept_sets_the_view(local_page):
    tab = local_page.page
    follow_link(tab, 30, 8 ** .5, 1)
    tab.wait_for_function("document.getElementById('viewmode').value === 'vertex6'")
    tab.wait_for_function("location.hash.includes('c1=2.82')")


PIXEL = """([x, y]) => { const c = document.getElementById("canvas");
  const k = Math.min(c.width, c.height) * 0.7;
  return Array.from(c.getContext("2d").getImageData(
    Math.round(c.width / 2 + (x - 0.5) * k),
    Math.round(c.height / 2 + (y - 0.5) * k), 1, 1).data).slice(0, 3); }"""
COLOURS = {1: (0xe8, 0x5c, 0x5c), 2: (0xe8, 0xa0, 0x5c), 3: (0xe8, 0xdc, 0x5c),
           4: (0xb4, 0x5c, 0xe8), 5: (0x7f, 0xd8, 0xe8), 6: (0x5c, 0x8c, 0xe8)}


def look(tab, extra):
    tab.evaluate("document.getElementById('exact-info').textContent = ''")
    tab.evaluate("h => { location.hash = h; }",
                 "#v=2&model=dwbc&n=24&a1=1&a2=1&b1=1&b2=1&c1=1&c2=1&seed=3&" + extra)
    tab.wait_for_function("/coalesced after/.test("
                          "document.getElementById('exact-info').textContent)")
    time.sleep(.3)


def test_the_surface_from_above_is_the_picture(local_page):
    p, tab = local_page, local_page.page
    look(tab, "view=vertex6&surface=0,0,0.5")
    types = table(p.download("btn-save-types")).astype(int)
    for i in range(24):
        for j in range(0, 24, 3):
            got = tab.evaluate(PIXEL, [(j + .5) / 24, (i + .5) / 24])
            assert np.abs(np.subtract(got, COLOURS[types[i, j]])).max() <= 2
    # a quarter turn takes the top left corner to the top right
    look(tab, "view=vertex6&surface=90,0,0.5")
    for i, j in ((2, 5), (20, 3), (11, 12)):
        got = tab.evaluate(PIXEL, [1 - (i + .5) / 24, (j + .5) / 24])
        assert np.abs(np.subtract(got, COLOURS[types[i, j]])).max() <= 2


def test_the_surface_stands_as_high_as_the_heights(local_page):
    """Seen from the side it is a profile: along the edge j = 0 of the picture
    the height is i, and nothing in the back is above n."""
    p, tab = local_page, local_page.page
    look(tab, "surface=0,88,1")
    lit = tab.evaluate("""() => { const c = document.getElementById("canvas");
      const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
      let top = c.height, bottom = 0;
      for (let y = 0; y < c.height; y++) for (let x = 0; x < c.width; x++) {
        const k = 4 * (y * c.width + x);
        if (d[k] + d[k + 1] + d[k + 2] > 90) {
          top = Math.min(top, y); bottom = Math.max(bottom, y); } }
      return (bottom - top) / Math.min(c.width, c.height); }""")
    assert .6 < lit < .78                             # 0.7 of the picture's side


def test_turning_the_surface(local_page):
    p, tab = local_page, local_page.page
    look(tab, "view=height")
    flat = tab.evaluate(STILL)
    tab.check("#surface-check")
    first = tab.evaluate(STILL)
    box = tab.locator("#canvas").bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    tab.mouse.move(x, y)
    tab.mouse.down()
    tab.mouse.move(x + 50, y - 25)
    tab.mouse.up()
    assert "turned 305" in p.text("hud-zoom") and "tilted 60" in p.text("hud-zoom")
    assert len({flat, first, tab.evaluate(STILL)}) == 3
    tab.select_option("#viewmode", "paths")           # which stay flat
    assert "%" in p.text("hud-zoom") and p.text("hud-drag") == "pan"
    tab.select_option("#viewmode", "height")
    assert p.text("hud-drag") == "turn"
    tab.locator("#canvas").dblclick()
    assert tab.evaluate(STILL) == first
    tab.uncheck("#surface-check")
    assert tab.evaluate(STILL) == flat


def test_the_approximate_sample_says_so_everywhere(local_page):
    p, tab = local_page, local_page.page
    p.size(70)
    p.set("seed", 9)
    p.click("btn-grow")
    tab.wait_for_function("document.getElementById('hud-status').textContent "
                          "=== 'approximate sample'")
    assert "not exact" in p.text("exact-info")
    assert "APPROXIMATE" in p.text("shown-info")
    for button in ("btn-save-heights", "btn-save-types"):
        text = p.download(button)
        assert "APPROXIMATE sample, NOT exact" in text and "exact sample:" not in text
    assert "NOT exact" in p.download("btn-save-svg")
    from sixvertex import grown_sample
    want = grown_sample(70, dict(a1=1, a2=1, b1=1, b2=1, c1=1, c2=1), master_seed=9)
    assert (table(p.download("btn-save-heights")) == want[0]).all()
    # the chain goes on from it, and no longer calls itself a sample
    p.click("btn-step")
    assert "from the approximate sample" in p.download("btn-save-heights")
    p.sample()
    assert "exact sample:" in p.download("btn-save-heights")


def test_a_link_to_an_approximate_sample(local_page):
    tab = local_page.page
    tab.evaluate("location.hash = '#v=2&model=dwbc&n=80&a1=1&a2=1&b1=1&b2=1&c1=0.7"
                 "&c2=0.7&seed=4&draw=grown&view=vertex6'")         # Delta = 0.755
    tab.wait_for_function("document.getElementById('hud-status').textContent "
                          "=== 'approximate sample'")
    tab.wait_for_function("document.getElementById('viewmode').value === 'vertex6'")
    assert "draw=grown" in tab.evaluate("location.hash")
    assert local_page.page.is_disabled("#btn-exact")                # none there


@pytest.mark.parametrize("extra", ["", "&average=12"])
def test_approximate_averages_and_samples_from_old_links(local_page, extra):
    """v=2 with an average, and below Delta = -4, where they were wrong."""
    from sixvertex import grown_sample
    p, tab = local_page, local_page.page
    link = ("#v=2&model=dwbc&n=70&a1=1&a2=1&b1=1&b2=1&c1={0}&c2={0}&seed=4"
            "&draw=grown" + extra)
    tab.evaluate("h => { location.hash = h; }", link.format(4))
    p.wait_text("exact-info", "were wrong")
    tab.evaluate("h => { location.hash = h; }", link.format(2))
    wait_drawn(p, "independent approximate" if extra else "approximate sample")
    H = grown_sample(70, dict(a1=1, a2=1, b1=1, b2=1, c1=2, c2=2), 4, program=2)[0]
    assert (table(p.download("btn-save-heights")) == H).all()
    assert "v=2" in p.download("btn-save-heights")
    p.click("btn-grow")                             # the next is a new one
    time.sleep(1)
    assert "v=6" in p.download("btn-save-heights")


def test_when_there_is_an_approximate_sample(local_page):
    p, tab = local_page, local_page.page
    grow = lambda: tab.is_enabled("#btn-grow")
    assert grow()
    p.set("c1-weight", 3)
    assert grow()                                                   # Delta = -3.5
    p.set("a1-weight", .6)
    assert not grow()                                               # Delta = -6.4
    p.set("a1-weight", 1)
    p.set("c1-weight", .3)                                          # Delta = 0.955
    assert not grow()
    p.set("c1-weight", 1)
    for model in ("stochastic", "domain", "boundary"):
        tab.select_option("#model", model)
        assert not grow(), model
    tab.select_option("#model", "dwbc")
    assert grow()
    follow = "#v=2&model=dwbc&n=2048&a1=1&a2=1&b1=1&b2=1&c1=2&c2=2&seed=4&draw=grown"
    tab.evaluate("h => { location.hash = h; }", follow)             # and stopped
    tab.wait_for_function("document.getElementById('btn-grow').textContent"
                          ".includes('growing')")
    p.click("btn-stop")
    time.sleep(.3)
    assert "stopped" in p.text("exact-info")
    p.size(30)
    assert grow() and "coalesced" in p.sample()


def test_an_approximate_sample_for_old_weights_is_dropped(local_page):
    p, tab = local_page, local_page.page
    tab.evaluate("location.hash = '#v=2&model=dwbc&n=1024&a1=1&a2=1&b1=1&b2=1&c1=2"
                 "&c2=2&seed=4&draw=grown'")
    tab.wait_for_function("document.getElementById('btn-grow').textContent"
                          ".includes('growing')")
    p.set("c1-weight", 1.5)
    tab.wait_for_function("document.getElementById('btn-grow').textContent"
                          " === 'fast approximate sample'", timeout=60000)
    time.sleep(.3)
    assert p.text("hud-status") != "approximate sample"
    assert "APPROXIMATE" not in p.text("shown-info")


def lines_of(H, k):
    """The columns where line k in from each side goes down, side by side."""
    n = len(H) - 1
    return [np.flatnonzero(np.diff(np.asarray(r, int)) < 0) + 1 for r in
            (H[k], H[n - k][::-1], H[:, k], H[:, n - k][::-1])]


def test_the_gue_corners_counts(local_page):
    p = local_page
    p.page.uncheck("#symmetric-check")
    for k, x in dict(a1=1, a2=2, b1=1.5, b2=1, c1=2, c2=2).items():
        p.set(f"{k}-weight", x)
    p.set("seed", 3)
    p.size(16)
    p.set("average-count", 25)
    p.click("btn-average")
    p.wait_text("exact-info", "independent exact samples")
    A = saved_array(p)
    text = p.download("btn-avg-lines")
    T = table(text)
    assert T.shape == (16, 6) and (T[:, 0] == np.arange(1, 17)).all()
    for k in range(1, 6):
        at = [x for H in A for x in lines_of(H, k)]
        assert all(len(x) == k for x in at)           # a monotone triangle
        at = np.concatenate(at)
        assert (T[:, k] == np.bincount(at, minlength=17)[1:]).all()
        p.page.select_option("#histogram-of", f"line{k}")
        assert sum(c for *_, c in bars(p)) == 100 * k
        note = p.text("histogram-note")
        assert f"Mean {(at.mean() - .5) / 16:.3f} n" in note
        assert ("times that of" in note) == (k > 1)
    assert "over 25 independent exact samples" in text


def test_the_gue_curves(local_page):
    """As drawn, against eigenvalues of random matrices and the variance k."""
    p = local_page
    average(p, 200, n=40, c=2)
    rng = np.random.default_rng(1)
    for k in (2, 3, 5):
        p.page.select_option("#histogram-of", f"line{k}")
        d = p.page.evaluate("document.querySelector('#histogram-plot "
                            ".mean').getAttribute('d')")
        xy = np.array([q.split() for q in d[1:].split("L")], float)
        T = table(p.download("btn-avg-lines"))
        N, m = T[:, k].sum(), (T[:, 0] * T[:, k]).sum() / T[:, k].sum()
        sd = (T[:, k] * (T[:, 0] - m) ** 2).sum() / N
        got = bars(p)
        lo, hi = got[0][0] - .5, got[-1][1] + .5
        z = (lo + (xy[:, 0] - 4) / 232 * (hi - lo) - m) / sd ** .5
        f = 104 - xy[:, 1]                         # height above the axis
        f /= (f[1:] + f[:-1]).sum() / 2 * (z[1] - z[0])
        X = rng.normal(size=(200000, k, k)) + 1j * rng.normal(size=(200000, k, k))
        e = np.linalg.eigvalsh((X + X.conj().transpose(0, 2, 1)) / 2).ravel()
        assert abs(e.var() - k) < .03 * k
        edges = np.linspace(-2, 2, 21)
        inside = (z[0] < -2) and (z[-1] > 2)
        assert inside
        want = np.histogram(e / k ** .5, edges)[0] / len(e) / .2
        assert np.abs(np.interp((edges[1:] + edges[:-1]) / 2, z, f) - want).max() < .02


def test_no_gue_corners_without_domain_walls(local_page):
    p = local_page
    average_stochastic(p, 5)
    assert p.page.evaluate(
        "document.querySelector('#histogram-of [value=line1]').disabled")
    assert not p.page.is_visible("#btn-avg-lines")


def kind_off(p, kind):
    return p.page.evaluate(
        "k => document.querySelector(`#average-kind [value=${k}]`).disabled", kind)


def test_averages_of_approximate_samples(local_page, browser):
    from sixvertex import grown_sample
    p = local_page
    p.set("c1-weight", .7)                           # Delta = 0.755: only these
    p.size(40)
    assert p.disabled("btn-average") and not kind_off(p, "grown")
    assert kind_off(p, "runs")
    p.page.select_option("#average-kind", "grown")
    assert not p.disabled("btn-average")
    p.set("seed", 5)
    p.set("average-count", 12)
    p.click("btn-average")
    p.wait_text("exact-info", "12 independent approximate samples", timeout=60)
    assert p.text("hud-status") == "average of 12 approximate samples"
    assert "12 APPROXIMATE samples" in p.text("shown-info")
    stats = p.download("btn-avg-samples")
    assert "over 12 independent APPROXIMATE samples" in stats
    assert "NOT exact" in stats and "exact sample:" not in stats
    seeds = re.search(r"^# seeds: (.*)$", stats, re.M).group(1).split()
    w = dict(a1=1, a2=1, b1=1, b2=1, c1=.7, c2=.7)
    H = np.array([grown_sample(40, w, int(s))[0] for s in seeds]).astype(int)
    assert np.allclose(table(p.download("btn-avg-mean")), H.mean(0), atol=1e-12)
    assert (saved_array(p) == H).all()
    # its link draws it again, elsewhere, where the box is not ticked
    p.page.evaluate("() => { navigator.clipboard.writeText = "
                    "() => Promise.reject(); }")
    p.click("btn-link")
    time.sleep(.2)
    assert "&average=12&draw=grown" in p.text("link-out")
    q = opened(browser, p.text("link-out"))
    wait_drawn(q, "independent approximate")
    assert q.download("btn-avg-mean") == p.download("btn-avg-mean")
    # and a link to exact ones unticks it
    q.page.evaluate("h => { location.hash = h; }", "#" + GOOD + "&average=5")
    wait_drawn(q, "5 independent exact samples")
    assert q.page.input_value("#average-kind") == "exact"
    assert not q.errors
    q.page.close()


def test_a_ticked_box_does_nothing_where_it_does_not_apply(local_page):
    p = local_page
    p.page.select_option("#average-kind", "grown")
    average_stochastic(p, 5)
    assert kind_off(p, "grown") and kind_off(p, "runs")


def wait_growth(p, timeout=60):
    p.page.wait_for_function("""() => document.getElementById('growth-note')
        .textContent.includes('sizes') && document.getElementById('growth-note')
        .offsetParent !== null""", timeout=1000 * timeout)


def test_growth_with_n(local_page):
    """The table against the package, the fit against numpy."""
    p = local_page
    count = 40
    average(p, count, n=48, c=2)
    assert not p.page.is_visible("#growth-plot")
    p.click("btn-growth")
    wait_growth(p)
    text = p.download("btn-save-growth")
    T = table(text)
    assert T[:, 0].tolist() == [12, 16, 24, 34, 48]
    assert "over 40 independent exact samples" in text
    first = re.search(r"^# seeds: (.*)$", p.download("btn-avg-samples"),
                      re.M).group(1).split()
    script = """const vm = require("vm");
      vm.runInThisContext(require("fs").readFileSync(process.argv[1], "utf8"));
      console.log(runSeeds(BigInt(process.argv[2]), 200).join(" "));"""
    seeds = subprocess.run(
        ["node", "-e", script, str(pathlib.Path(__file__).parent.parent /
                                   "static" / "exact-worker.js"), first[0]],
        capture_output=True, text=True, check=True).stdout.split()
    assert seeds[:count] == first
    w = dict(a1=1, a2=1, b1=1, b2=1, c1=2, c2=2)
    names = ["c", "centre", "edge"] + [f"line{k}" for k in range(1, 6)]
    for row, n in enumerate([48, 34, 24, 16, 12]):
        A = [bits_sample(n, w, int(s))[0].astype(int)
             for s in seeds[count * row: count * (row + 1)]]
        want = [np.array([(types_of(H) >= 5).sum() for H in A]),
                np.array([H[n // 2, n // 2] for H in A]),
                np.array([frozen(H) for H in A])]
        want += [np.concatenate([x for H in A for x in lines_of(H, k)])
                 for k in range(1, 6)]
        got = T[len(T) - 1 - row, 1:].reshape(-1, 2)
        for v, (mean, sd), name in zip(want, got, names):
            assert abs(v.mean() - mean) < 1e-9, (n, name)
            one = 1 if name in ("c", "centre", "edge") else 0
            assert abs(v.std(ddof=one) - sd) < 1e-9, (n, name)
    # the exponent shown is a weighted fit, so near the plain one
    p.page.select_option("#histogram-of", "line1")
    said = float(re.search(r"power ([\d.]+)", p.text("growth-note")).group(1))
    plain = np.polyfit(np.log(T[:, 0]), np.log(T[:, 2 + 2 * 3]), 1)[0]
    assert abs(said - plain) < .1 and "Gorin and Liechty" in p.text("growth-note")
    assert len(p.page.query_selector_all("#growth-plot circle")) == 5
    p.page.select_option("#histogram-of", "centre")
    assert "Variance" in p.text("growth-note")
    # another average has none yet
    average(p, 5, n=48, c=2)
    assert not p.page.is_visible("#growth-plot")
    assert p.page.is_visible("#btn-growth")


def test_growth_stops_and_leaves_the_average(local_page):
    p = local_page
    p.page.select_option("#average-kind", "grown")
    p.set("seed", 1)
    p.size(200)
    p.set("average-count", 10)
    p.click("btn-average")
    p.wait_text("exact-info", "10 independent approximate", timeout=60)
    before = p.download("btn-avg-mean")
    p.click("btn-growth")
    p.page.wait_for_function(
        "document.getElementById('btn-growth').textContent.startsWith('n = ')")
    p.click("btn-stop")
    p.wait_text("exact-info", "sizes stopped")
    assert not p.page.is_visible("#growth-plot")
    assert not p.disabled("btn-growth") and not p.disabled("btn-exact")
    assert p.download("btn-avg-mean") == before
    p.click("btn-growth")
    p.set("c1-weight", 1.3)                       # given up with the average
    time.sleep(.5)
    assert not p.page.is_visible("#growth-plot")
    assert not p.disabled("btn-exact")


def test_growth_only_where_sizes_compare(local_page):
    p = local_page
    average(p, 5, n=12)
    assert not p.page.is_visible("#btn-growth")            # nothing smaller
    p.page.select_option("#model", "boundary")
    p.size(40)
    p.click("btn-average")
    p.wait_text("exact-info", "independent exact samples", timeout=60)
    assert not p.page.is_visible("#btn-growth")
    average_stochastic(p, 30, n=40, b1=.8, b2=.2)
    p.click("btn-growth")
    wait_growth(p)
    p.page.select_option("#histogram-of", "corner")
    assert "Borodin" in p.text("growth-note")
    p.page.select_option("#histogram-of", "centre")
    assert "power" in p.text("growth-note")


def test_a_link_in_another_order_with_growth(browser, base_url):
    """A link written by hand has its parameters in any order."""
    q = opened(browser, f"{base_url}#growth=1&histogram=edge&view=avg-var&average=20"
                        "&seed=7&c2=2&c1=2&b2=1&b1=1&a2=1&a1=1&n=40&model=dwbc&v=2")
    wait_growth(q)
    assert q.page.input_value("#viewmode") == "avg-var"
    assert q.page.input_value("#histogram-of") == "edge"
    q.page.evaluate("""() => {
        navigator.clipboard.writeText = () => Promise.reject(); }""")
    q.click("btn-link")
    time.sleep(0.2)
    assert q.text("link-out").endswith("&view=avg-var&histogram=edge&growth=1")
    assert not q.errors
    q.page.close()


def test_averages_in_runs(local_page, browser):
    """Everything recomputed from the package's runs with the seeds given."""
    from sixvertex import exact_run
    p = local_page
    p.set("c1-weight", 2)
    p.set("seed", 5)
    p.size(24)
    p.set("average-count", 70)
    p.page.select_option("#average-kind", "runs")
    p.click("btn-average")
    p.wait_text("exact-info", "70 exact samples in 12 runs", timeout=60)
    said = p.text("exact-info")
    assert "70 exact samples in 12 runs" in p.text("shown-info")
    stats = p.download("btn-avg-samples")
    assert "not independent" in stats and "rows 6 at a time are a run" in stats
    assert "independent exact samples" not in stats
    seeds = re.search(r"^# seeds: (.*)$", stats, re.M).group(1).split()
    assert len(seeds) == 12
    w = dict(a1=1, a2=1, b1=1, b2=1, c1=2, c2=2)
    A = [exact_run(24, w, min(6, 70 - 6 * r), int(s)) for r, s in enumerate(seeds)]
    H = np.concatenate(A).astype(int)
    assert (saved_array(p) == H).all()
    assert np.allclose(table(p.download("btn-avg-mean")), H.mean(0), atol=1e-12)
    # over pairs in different runs, written out
    run = np.arange(70) // 6
    apart = (run[:, None] != run).astype(float)
    X = H.reshape(70, -1).astype(float)
    cross = np.einsum("ik,ij,jk->k", X, apart, X) / apart.sum()
    want = (X ** 2).mean(0) - cross
    assert np.allclose(table(p.download("btn-avg-var")).ravel(), want, atol=1e-8)
    rows = table(stats)
    c = rows[:, 4] + rows[:, 5]
    assert (c == [(types_of(h) >= 5).sum() for h in H]).all()
    left = np.array([c[run != r].mean() for r in range(12)])
    error = (11 / 12 * ((left - left.mean()) ** 2).sum()) ** .5
    assert f"{c.mean():.2f} \u00b1 {error:.2f}" in said
    p.page.select_option("#histogram-of", "line2")
    T = table(p.download("btn-avg-lines"))
    at = np.concatenate([x for h in H for x in lines_of(h, 2)])
    assert (T[:, 2] == np.bincount(at, minlength=25)[1:]).all()
    v = [np.concatenate([x for h in H[run == r] for x in lines_of(h, 2)])
         for r in range(12)]
    left = np.array([np.concatenate(v[:r] + v[r + 1:]).mean() for r in range(12)])
    error = (11 / 12 * ((left - left.mean()) ** 2).sum()) ** .5
    n_eff = int(re.search(r"worth about (\d+)", p.text("histogram-note")).group(1))
    assert abs(n_eff / (at.std() / error) ** 2 - 1) < .06
    # the link
    p.page.evaluate("() => { navigator.clipboard.writeText = "
                    "() => Promise.reject(); }")
    p.click("btn-link")
    time.sleep(.2)
    assert "&average=70&draw=runs" in p.text("link-out")
    q = opened(browser, p.text("link-out"))
    wait_drawn(q, "in 12 runs")
    assert q.download("btn-avg-var") == p.download("btn-avg-var")
    # and how it grows, in runs as well
    q.click("btn-growth")
    wait_growth(q)
    q.page.select_option("#histogram-of", "line1")
    assert re.search(r"power 0\.\d+ \u00b1 0\.\d+", q.text("growth-note"))
    assert not q.errors
    q.page.close()


@pytest.mark.parametrize("cores", [1, 7])
def test_runs_do_not_depend_on_the_cores(browser, base_url, cores):
    import hashlib
    q = browser.new_page()
    pretend = f"Object.defineProperty(navigator, 'hardwareConcurrency', " \
              f"{{ get: () => {cores} }})"
    q.add_init_script(pretend)
    q.goto(f"{base_url}#{GOOD}&average=60&draw=runs")
    q = Page(q)
    wait_drawn(q, "60 exact samples in 12 runs")
    got = [q.download(f"btn-avg-{x}") for x in ("mean", "var", "samples", "lines")]
    got = hashlib.sha256("".join(got).encode()).hexdigest()
    seen = test_runs_do_not_depend_on_the_cores.__dict__.setdefault("seen", got)
    assert seen == got
    q.page.close()


def test_where_there_are_runs(local_page):
    p = local_page
    assert not kind_off(p, "runs")
    p.click("btn-delta0")                          # shuffled, which is faster
    assert kind_off(p, "runs") and not kind_off(p, "grown")
    p.set("c1-weight", 1.5)
    assert not kind_off(p, "runs")
    for model in ("domain", "stochastic"):
        p.page.select_option("#model", model)
        time.sleep(.3)
        assert kind_off(p, "runs"), model
    p.page.select_option("#model", "dwbc")
    p.page.select_option("#average-kind", "runs")
    p.set("average-count", 2)
    p.size(12)
    p.click("btn-average")
    p.wait_text("exact-info", "2 exact samples in 2 runs", timeout=60)


def test_the_covariance_with_the_centre(local_page):
    p = local_page
    average(p, 50, n=20, c=2)
    H = saved_array(p).astype(float)
    X = H.reshape(50, -1)
    x = H[:, 10, 10]
    want = ((X - X.mean(0)) * (x - x.mean())[:, None]).sum(0) / 49
    text = p.download("btn-avg-cov")
    C = table(text)
    assert np.allclose(C.ravel(), want, atol=1e-9)
    assert "with the height at (10, 10)" in text and "unbiased" in text
    assert abs(C[10, 10] - table(p.download("btn-avg-var"))[10, 10]) < 1e-9
    p.page.select_option("#viewmode", "avg-cov")
    p.page.select_option("#histogram-of", "cov")
    note = p.text("histogram-note").replace("\u2212", "-")
    assert f"centre itself: {C[10, 10]:.3f}" in note
    # the rings, from the titles of the points
    i, j = np.indices((21, 21)) - 10
    r = np.hypot(i, j)
    ring = np.floor(4 * np.log2(np.where(r > 0, r, 1)) + .5)
    seen = dict(p.page.evaluate("""() =>
        [...document.querySelectorAll('#histogram-plot circle title')].map(t =>
          t.textContent.match(/distance ([\\d.]+): (-?[\\d.]+)/).slice(1))"""))
    for k in np.unique(ring[(r >= 1) & (r <= 10)]):
        at = (ring == k) & (r >= 1) & (r <= 10)
        got = float(seen[f"{np.exp(np.log(r[at]).mean()):.1f}"])
        assert abs(got - C[at].mean()) < 6e-5


def test_the_free_field_constant(local_page):
    p = local_page
    average(p, 20, n=40, c=1)
    p.page.select_option("#histogram-of", "cov")
    assert "0.304 is expected" in p.text("histogram-note")       # 3 / pi^2
    assert not p.page.is_visible("#btn-growth")       # it is no one quantity
    p.page.select_option("#histogram-of", "c")
    p.click("btn-growth")
    wait_growth(p)
    p.page.select_option("#histogram-of", "centre")
    assert "with 0.304" in p.text("growth-note")
    p.page.select_option("#histogram-of", "cov")
    assert not p.page.is_visible("#growth-plot")
    average(p, 20, n=40, c=3)                                    # Delta = -3.5
    p.page.select_option("#histogram-of", "cov")
    assert "expected" not in p.text("histogram-note")


def test_runs_on_a_boundary_typed_in(local_page):
    from sixvertex import exact_run
    from sixvertex.boundary import piecewise_boundary
    p = local_page
    p.page.select_option("#model", "boundary")       # slope 1/2 on every side
    p.set("seed", 3)
    p.size(24)
    p.page.select_option("#average-kind", "runs")
    p.set("average-count", 40)
    p.click("btn-average")
    p.wait_text("exact-info", "40 exact samples in 10 runs", timeout=60)
    A = saved_array(p)
    stats = p.download("btn-avg-samples")
    seeds = re.search(r"^# seeds: (.*)$", stats, re.M).group(1).split()
    edge = piecewise_boundary(24, [0, .5], [.5, 0], [.5, 0], [0, .5])
    w = dict(a1=1, a2=1, b1=1, b2=1, c1=1, c2=1)
    want = np.concatenate([exact_run(24, w, 4, int(s), boundary=edge) for s in seeds])
    assert (A == want).all()
    X = want.reshape(40, -1).astype(float)
    run = np.arange(40) // 4
    apart = (run[:, None] != run).astype(float)
    x = X[:, 12 * 25 + 12]
    cov = (X * x[:, None]).mean(0) - x @ apart @ X / apart.sum()
    assert np.allclose(table(p.download("btn-avg-cov")).ravel(), cov, atol=1e-8)
    assert not p.page.is_visible("#btn-avg-lines")
    p.page.select_option("#histogram-of", "centre")
    assert "worth about" in p.text("histogram-note")
    p.page.select_option("#histogram-of", "cov")
    assert "expected" not in p.text("histogram-note")


def test_the_live_chain_in_uneven_frames(local_page):
    """Kept in the module between frames, and still the package's chain: also
    when its place is taken by others in between, or its weights move."""
    from sixvertex.bits import chain
    p = local_page
    p.set("c1-weight", 1.5)
    p.set("seed", 11)
    p.size(70)
    p.click("btn-init")
    H = np.abs(np.subtract.outer(np.arange(71), np.arange(71))).astype(float)
    w, at = dict(a1=1, a2=1, b1=1, b2=1, c1=1.5, c2=1.5), 0
    for k in (1, 1, 20, 63, 64, 7, 130):
        p.set("speed", k)
        p.click("btn-step")
        H = chain(H, w, 11, at, k)
        at += k
        assert (table(p.download("btn-save-heights")) == H).all(), at
    p.set("c1-weight", 2.2)
    w = dict(w, c1=2.2, c2=2.2)
    p.click("btn-step")
    assert (table(p.download("btn-save-heights")) == chain(H, w, 11, at, k)).all()


def pixel(p, x, y):
    return p.page.evaluate("""([x, y]) => [...document.getElementById('canvas')
        .getContext('2d').getImageData(x, y, 1, 1).data]""", [x, y])


def test_the_kept_picture_is_never_an_old_one(local_page):
    """The colours are worked out once a picture; whatever changes it must be
    seen. Compared with the export, which reads the heights."""
    p, tab = local_page, local_page.page
    p.set("seed", 3)
    p.size(12)
    def body():
        return tab.evaluate("""() => { const c = document.getElementById('canvas'),
          d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
          let h = 0; for (let k = 0; k < d.length; k += 4)
            h = (Math.imul(h, 31) + (d[k] << 16 | d[k + 1] << 8 | d[k + 2])) | 0;
          return h; }""")
    p.sample()
    seen = {}
    for view in ("height", "active", "vertex6", "paths"):
        tab.select_option("#viewmode", view)
        time.sleep(.1)
        seen[view] = body()
    assert len(set(seen.values())) == 4
    tab.select_option("#viewmode", "vertex6")
    time.sleep(.1)
    assert body() == seen["vertex6"]
    tab.evaluate("""() => { const c = document.getElementById('color-c1');
        c.value = '#010203'; c.dispatchEvent(new Event('input', {bubbles: true})); }""")
    time.sleep(.1)
    painted = body()
    assert painted != seen["vertex6"]
    p.click("btn-reset-colors")
    time.sleep(.1)
    assert body() == seen["vertex6"]
    p.set("speed", 50)
    p.click("btn-step")                          # the same heights array, moved
    time.sleep(.1)
    assert body() != seen["vertex6"]
    p.sample()
    time.sleep(.1)
    assert body() == seen["vertex6"]
    average(p, 5, n=12, c=2)
    first = body()
    average(p, 6, n=12, c=2)
    assert body() != first


def test_every_vertex_as_a_png(local_page):
    from matplotlib.image import imread
    p = local_page
    p.set("seed", 4)
    p.size(30)
    p.sample()
    p.page.select_option("#viewmode", "vertex6")
    with p.page.expect_download() as d:
        p.click("btn-save-full")
    im = np.rint(imread(d.value.path(), format='png')[..., :3] * 255).astype(int)
    k = 2048 // 30
    assert im.shape == (30 * k, 30 * k, 3)
    small = im[k // 2::k, k // 2::k]
    assert (np.kron(small[..., 0], np.ones((k, k), int)) == im[..., 0]).all()
    T = table(p.download("btn-save-types"))
    colours = {int(t): {tuple(c) for c in small[T == t]} for t in np.unique(T)}
    assert all(len(c) == 1 for c in colours.values())
    assert len(set.union(*colours.values())) == len(colours)
    p.page.select_option("#viewmode", "paths")
    p.click("btn-save-full")
    assert "SVG" in p.text("exact-info")


def test_beyond_2048(local_page):
    """Shuffled samples at Delta = 0, and nothing else."""
    from sixvertex import shuffle_sample
    p, tab = local_page, local_page.page
    tab.evaluate("location.hash = '#v=2&model=dwbc&n=2100&a1=1&a2=1&b1=1&b2=1"
                 "&c1=1.414213562373&c2=1.414213562373&seed=8&view=vertex6'")
    tab.wait_for_function("document.getElementById('hud-status').textContent"
                          " === 'exact sample'", timeout=60000)
    c = 1.414213562373
    H = shuffle_sample(2100, dict(a1=1, a2=1, b1=1, b2=1, c1=c, c2=c), 8)[0]
    T = types_of(H)
    with tab.expect_download() as d:
        p.click("btn-save-full")
    from matplotlib.image import imread
    im = np.rint(imread(d.value.path(), format='png')[..., :3] * 255).astype(int)
    assert im.shape == (2100, 2100, 3)
    code = im @ [65536, 256, 1]
    assert all(len(np.unique(code[T == t])) == 1 for t in np.unique(T))
    assert len(np.unique(code)) == len(np.unique(T))
    assert p.disabled("btn-average") and p.disabled("btn-grow")
    p.set("c1-weight", 2)
    assert p.disabled("btn-exact") and p.disabled("btn-grow")


def test_files_are_kept_by_the_browser_only_as_long_as_they_are_right(monkeypatch):
    import hashlib
    import re as R
    c = srv.app.test_client()
    page = c.get("/")
    assert page.headers["Cache-Control"] == "no-cache"
    html = page.get_data(as_text=True)
    here = pathlib.Path(srv.app.static_folder)
    named = R.findall(r'(?:src|href)="([\w.-]+)\?v=(\w+)"', html)
    assert {f for f, _ in named} >= {"draw.js", "style.css", "exact-worker.js",
                                     "exact.wasm"}
    for f, v in named:
        assert hashlib.sha256((here / f).read_bytes()).hexdigest().startswith(v)
        r = c.get(f"/{f}?v={v}")
        assert "immutable" in r.headers["Cache-Control"]
        assert r.headers["Cross-Origin-Opener-Policy"] == "same-origin"
        for other in (f"/{f}", f"/{f}?v=1"):       # not by that name
            assert "immutable" not in c.get(other).headers["Cache-Control"]
    for f in ("gpu-worker.js", "exact-mt.wasm"):   # those draw.js asks for
        assert f'"{f}": "{srv._file_version(f)}"' in html
    again = c.get("/", headers={"If-None-Match": page.headers["ETag"]})
    assert again.status_code == 304
    monkeypatch.setitem(srv._versions, "draw.js", (0, "old"))
    assert srv._file_version("draw.js") != "old"        # written to since


def test_paths_are_moved_at_once_and_then_drawn_again(local_page):
    """At large n the last picture is moved while the view does; at rest it must
    be what drawing afresh gives."""
    p, tab = local_page, local_page.page
    p.click("btn-delta0")
    p.set("seed", 2)
    p.size(900)
    p.sample()
    tab.select_option("#viewmode", "paths")
    time.sleep(1)
    look = """() => { const c = document.getElementById('canvas'),
      d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
      let h = 0; for (let k = 0; k < d.length; k += 4) h = (Math.imul(h, 31) + d[k]) | 0;
      return h; }"""
    whole = tab.evaluate(look)
    box = tab.query_selector("#canvas").bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    tab.mouse.move(x, y)
    tab.mouse.wheel(0, -100)
    tab.mouse.wheel(0, -100)
    tab.mouse.down()
    tab.mouse.move(x + 60, y + 25, steps=4)
    tab.mouse.up()
    time.sleep(1.5)
    rested = tab.evaluate(look)
    assert rested != whole
    # the same again without anything to move: another view and back
    tab.select_option("#viewmode", "vertex6")
    time.sleep(.2)
    tab.select_option("#viewmode", "paths")
    time.sleep(1)
    assert tab.evaluate(look) == rested


def test_a_shared_approximate_sample_is_the_package_s(browser, base_url):
    from sixvertex import grown_sample
    link = f"{base_url}#v=2&model=dwbc&n=420&a1=1&a2=1&b1=1&b2=1&c1=2&c2=2&seed=6&draw=grown"
    w = dict(a1=1, a2=1, b1=1, b2=1, c1=2, c2=2)
    q = opened(browser, link)
    wait_drawn(q, "approximate sample", timeout=60)
    # a link from before names the sample it did then, and stays as it is
    assert "v=2" in q.page.evaluate("location.hash")
    H = grown_sample(420, w, master_seed=6, program=2)[0]
    assert (table(q.download("btn-save-heights")) == H).all()
    q.page.close()
    for v, b in ((3, 1), (3, 1.5), (4, 1.5), (5, 1.5), (6, 1.5)):
        q = opened(browser, link.replace("v=2", f"v={v}").replace(
            "b1=1&b2=1", f"b1={b}&b2={b}"))
        wait_drawn(q, "approximate sample", timeout=60)
        assert f"v={v}" in q.page.evaluate("location.hash")
        H = grown_sample(420, dict(w, b1=b, b2=b), master_seed=6, program=v)[0]
        said = q.download("btn-save-heights")
        assert (table(said) == H).all()
        assert ("far too much" in said) == (v < 4 and b != 1)
        assert ("far too much" in q.text("exact-info")) == (v < 4 and b != 1)
        assert ("three times too much" in said) == (v == 4 or v == 3 and b == 1)
        if v < 6: q.page.close()
    # and stopped half way, the team is there for the next
    q.page.evaluate("location.hash = '#v=2&model=dwbc&n=2000&a1=1&a2=1&b1=1&b2=1"
                    "&c1=2&c2=2&seed=6&draw=grown'")
    q.page.wait_for_function("document.getElementById('btn-grow').textContent"
                             ".includes('growing')")
    q.click("btn-stop")
    time.sleep(.5)
    q.set("seed", 7)
    q.size(420)
    q.click("btn-grow")
    wait_drawn(q, "approximate sample", timeout=60)
    H = grown_sample(420, dict(a1=1, a2=1, b1=1, b2=1, c1=2, c2=2), master_seed=7)[0]
    assert (table(q.download("btn-save-heights")) == H).all()
    assert not q.errors
    q.page.close()


def test_a_link_that_comes_as_the_page_tidies_its_address(local_page):
    """The event for a new address comes a moment after the address, and in
    between the page can take away one that does not name its picture."""
    p, tab = local_page, local_page.page
    tab.evaluate("h => { location.hash = h; }", "#" + GOOD)
    wait_drawn(p, "exact sample")
    link = GOOD.replace("seed=7", "seed=8")
    tab.evaluate("""h => { location.hash = h;
        document.getElementById("btn-step").click(); }""", "#" + link)
    time.sleep(1.5)
    assert "seed=8" in tab.evaluate("location.hash")
    assert "seed: 8" in p.download("btn-save-heights")


def test_the_python_code_draws_the_picture(browser, base_url):
    """Run it, and compare with the heights the page saves."""
    w = "&a1=1&a2=1&b1=1&b2=1.2&c1=1.6&c2=1.7"
    third = "&top=0,0,1/3,1/3&right=1/3,1/3,0,0&bottom=1/3,1/3,0,0&left=0,0,1/3,1/3"
    links = {
        "v=2&model=dwbc&n=40" + w: "exact sample",
        "v=1&model=dwbc&n=30" + w: "exact sample",
        "v=2&model=dwbc&n=10" + w: "exact sample",
        "v=2&model=dwbc&n=40&a1=1&a2=1&b1=1&b2=1&c1=1&c2=2": "exact sample",
        "v=1&model=dwbc&n=30&a1=1&a2=1&b1=1&b2=1&c1=1&c2=2": "exact sample",
        "v=3&model=dwbc&n=70&draw=grown" + w: "approximate sample",
        "v=6&model=dwbc&n=70&draw=grown" + w: "approximate sample",
        "v=2&model=boundary&n=30" + w + third: "exact sample",
        "v=2&model=domain&n=30&x=10,20&y=10,20&blocks=111111110" + w: "exact sample",
        "v=2&model=stochastic&n=30&b1=0.8&b2=0.3": "exact stochastic",
        "v=2&model=dwbc&n=30&draw=fluctuations" + w: "",
        "v=2&model=dwbc&n=30&average=5" + w: "5 independent exact samples",
        "v=2&model=dwbc&n=30&average=30&draw=runs" + w: "30 exact samples in",
        "v=6&model=dwbc&n=30&average=4&draw=grown" + w: "independent approximate",
        "v=2&model=stochastic&n=30&b1=0.8&b2=0.3&average=4": "4 independent exact"}
    for link, said in links.items():
        q = opened(browser, f"{base_url}#{link}&seed=11")
        wait_drawn(q, said)
        time.sleep(.3)
        q.click("btn-code")
        code = q.page.evaluate("document.getElementById('code-out').value")
        got = {}
        exec(code, got)
        H = np.asarray(got["H"])
        if "average" in link:
            assert (saved_array(q) == H).all(), link
            assert np.allclose(table(q.download("btn-avg-mean")), got["mean"]), link
        else:
            page = table(q.download("btn-save-heights"))
            inside = ~np.isnan(page)
            assert inside.mean() > .8 and (page == H)[inside].all(), link
        assert ("NOT exact" in code) == ("draw=grown" in link)
        assert not q.errors
        q.page.close()


def test_there_is_no_code_for_a_state_of_the_chain(local_page):
    local_page.sample()
    local_page.click("btn-step")
    local_page.click("btn-code")
    assert "Only a sample" in local_page.text("link-out")
    assert not local_page.page.is_visible("#code-out")


def test_where_to_get_the_app_and_the_package(browser, base_url):
    q = opened(browser, f"{base_url}#{GOOD}")
    wait_drawn(q, "exact sample")
    before = q.page.evaluate("location.hash")
    q.page.click("header .get-it a")
    assert q.page.is_visible("#get-it-section")
    assert q.page.evaluate("location.hash") == before     # which names the picture
    links = q.page.eval_on_selector_all("#get-it-section a", "l => l.map(a => a.href)")
    assert links == ["https://github.com/jaideepsaipadhi/vertsix/releases/latest",
                     "https://pypi.org/project/vertsix/"]
    q.page.close()
    # not in the app itself
    tab = browser.new_page()
    tab.add_init_script("window.VERTSIX_HOME = 'https://www.vertsix.com/'")
    tab.goto(base_url)
    tab.wait_for_function("document.documentElement.dataset.exact === 'browser'")
    assert not tab.is_visible("#get-it-section") and not tab.is_visible("header .get-it")
    tab.close()


def shows(p, el):
    return p.page.evaluate("id => document.getElementById(id).value", el)


def settle(p):
    p.page.wait_for_timeout(150)
    p.page.wait_for_function("document.getElementById('btn-stop').style.display === "
                            "'none' && document.getElementById('btn-exact').disabled"
                            " === false")
    p.page.wait_for_timeout(150)


def picture(p):
    return p.page.evaluate("document.querySelector('canvas').toDataURL()")


def test_a_sample_after_fluctuations_is_what_is_shown(local_page):
    """Reported by V. Gorin: the difference of two samples stayed on screen after
    another sample was drawn, with that one's name on it."""
    p = local_page
    for change in (None, ("c", 3), ("n", 30), ("n", 12)):
        p.set("seed", 7)
        p.click("btn-fluct")
        settle(p)
        assert shows(p, "viewmode") == "fluct"
        if change and change[0] == "n":
            p.set("n", change[1])
        elif change:
            p.set("c1-weight", change[1])
        p.set("seed", 8)
        p.click("btn-exact")
        settle(p)
        assert shows(p, "viewmode") == "height"
        assert p.page.evaluate("document.getElementById('opt-fluct').disabled")
        got = picture(p)
        p.click("btn-exact")
        settle(p)
        assert picture(p) == got, change


def test_samples_after_a_link_are_new_ones(local_page):
    """Reported by V. Gorin: "exactly the same picture all the time". The seed of
    a link or an example stayed in the box."""
    p = local_page
    p.page.evaluate(f"location.hash = '#{GOOD}'")
    settle(p)
    assert shows(p, "seed") == ""
    seen = {picture(p)}
    for _ in range(3):
        p.click("btn-exact")
        settle(p)
        seen.add(picture(p))
    assert len(seen) == 4
    p.set("seed", 7)                      # one that was typed stays, and says so
    p.click("btn-exact")
    settle(p)
    assert shows(p, "seed") == "7"
    assert p.page.evaluate("document.getElementById('seed-note').offsetParent !== null")
    p.click("btn-random")
    assert shows(p, "seed") == ""


def test_fluctuations_can_be_had_wherever_a_sample_can(local_page):
    """After the stochastic model or a domain the button stayed off for good; and
    where no exact sample can be had it was on, and did nothing."""
    p = local_page
    for model, button in (("stochastic", "btn-stoch"), ("domain", "btn-domain")):
        p.page.select_option("#model", model)
        p.click(button)
        settle_any(p)
        assert p.disabled("btn-fluct")
        p.page.select_option("#model", "dwbc")
        time.sleep(0.4)
        assert not p.disabled("btn-exact") and not p.disabled("btn-fluct")
    p.set("n", 100)
    p.set("a1-weight", 3)
    time.sleep(0.4)
    assert p.disabled("btn-exact") and p.disabled("btn-fluct")


def settle_any(p):
    time.sleep(0.2)
    p.page.wait_for_function("!/\\.\\.\\.$/.test(document.getElementById("
                             "'hud-status').textContent)")
    time.sleep(0.2)
