"""The page itself, driven in a real browser against the real server.

The API tests cannot see any of what is checked here: each of these was a bug
on the page while every endpoint behaved correctly. Needs playwright and a
Chrome or Chromium; without them the file is reported as skipped, visibly.
"""
import math
import os
import shutil
import sys
import threading
import time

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


@pytest.fixture
def page(browser, base_url):
    tab = browser.new_page()
    errors = []
    tab.on("pageerror", lambda e: errors.append(str(e)))
    with tab.expect_response("**/api/config"):
        tab.goto(base_url, wait_until="domcontentloaded")
    time.sleep(0.3)
    yield Page(tab)
    tab.close()
    assert not errors, errors


@pytest.mark.parametrize("slider", ["a1-weight", "a2-weight", "b1-weight",
                                    "b2-weight", "c1-weight", "c2-weight"])
def test_moving_any_weight_discards_the_sample_in_flight(
        page, monkeypatch, slider):
    """a2, b2 and c2 did not: a sample drawn at the old weights was displayed
    under the new ones, a wrong picture with nothing to say so."""
    real = srv.cftp_exact_sample

    def slow(*a, **k):
        time.sleep(0.8)
        return real(*a, **k)

    monkeypatch.setattr(srv, "cftp_exact_sample", slow)
    page.set("c1-weight", 2)
    page.size(20)
    assert "discarded" in page.sample(during=lambda: page.set(slider, 1.2))


def test_ticking_symmetric_discards_the_sample_in_flight(page, monkeypatch):
    real = srv.cftp_exact_sample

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


def test_the_page_offers_exactly_what_the_server_accepts(page):
    """It offered CFTP up to n = 400 and the server refused above 250."""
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
