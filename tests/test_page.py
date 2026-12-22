"""The page itself, driven in a real browser against the real server.

The API tests cannot see any of what is checked here: each of these was a bug
on the page while every endpoint behaved correctly. Needs playwright and a
Chrome or Chromium; without them the file is reported as skipped, visibly.
"""
import io
import math
import os
import re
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


def _open(browser, base_url, local):
    tab = browser.new_page()
    errors, posts = [], []
    tab.on("pageerror", lambda e: errors.append(str(e)))
    tab.on("request", lambda r: posts.append(r.url)
           if r.method == "POST" else None)
    if not local:
        tab.route("**/exact.wasm*", lambda route: route.abort())
    with tab.expect_response("**/api/config"):
        tab.goto(base_url, wait_until="domcontentloaded")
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
    page, real = server_page, srv.cftp_exact_sample

    def slow(*a, **k):
        time.sleep(0.8)
        return real(*a, **k)

    monkeypatch.setattr(srv, "cftp_exact_sample", slow)
    page.set("c1-weight", 2)
    page.size(20)
    assert "discarded" in page.sample(during=lambda: page.set(slider, 1.2))


def test_ticking_symmetric_discards_the_sample_in_flight(
        server_page, monkeypatch):
    page, real = server_page, srv.cftp_exact_sample

    def slow(*a, **k):
        time.sleep(0.8)
        return real(*a, **k)

    monkeypatch.setattr(srv, "cftp_exact_sample", slow)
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


def test_delta_zero_outside_the_slider_range_says_so(page):
    page.set("a1-weight", 3)
    page.set("b1-weight", 3)
    before = page.value("c1-weight")
    page.click("btn-delta0")
    assert "outside the sliders" in page.text("exact-info")
    assert page.value("c1-weight") == before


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
    from sixvertex.cftp_exact import cftp_sample
    w = dict(a1=1, a2=1, b1=1, b2=1, c1=c, c2=c)
    return np.asarray(cftp_sample(n, w, master_seed=seed)[0]).astype(int)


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
    assert "NOT an exact sample: 6 sweeps from the exact sample with seed 7" \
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
    from sixvertex.cftp_exact import cftp_sample
    H = cftp_sample(20, dict(a1=1, a2=1, b1=1, b2=1, c1=2, c2=2),
                    master_seed=7)[0]
    assert (table(page.download("btn-save-types")) == types_of(H)).all()


def test_domain_exports_after_a_stochastic_sample(page):
    from sixvertex.domains import cftp_sample, domain_mask
    page.set("c1-weight", 2)
    page.set("seed", 7)
    page.size(24)
    stochastic(page, 24)
    page.page.select_option("#model", "domain")
    page.click("btn-domain")
    page.wait_text("domain-msg", "exact sample")
    text = page.download("btn-save-types")
    assert "column cuts 8, 16; row cuts 8, 16" in text and "seed: 7" in text
    I = [[1, 1, 1], [0, 1, 1], [0, 0, 1]]
    mask = domain_mask([0, 8, 16, 24], [0, 8, 16, 24], I)
    H = np.asarray(cftp_sample(mask, dict(a1=1, a2=1, b1=1, b2=1, c1=2, c2=2),
                               master_seed=7)[0]).astype(int)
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


def test_small_n_still_goes_to_the_server(local_page):
    """The sequential method, valid for all weights, exists only there."""
    local_page.set("a1-weight", 2)
    local_page.size(10)
    assert "sequential" in local_page.sample()
    assert any("/api/exact" in u for u in local_page.posts)


@pytest.mark.parametrize("button", ["btn-exact", "btn-fluct"])
def test_a_long_sample_can_be_stopped(local_page, button):
    p = local_page
    p.size(300)                       # minutes of work; beyond the server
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
    p.size(300)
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
