"""The package `vertsix`: its samples are those of the page, and those of
`sixvertex`, and what it carries for other computers is right."""
import json
import re
import subprocess
import sys
import urllib.error
import urllib.request

import numpy as np
import pytest

import sixvertex
import vertsix
from sixvertex import _cbuild
from vertsix import _links, _serve
from vertsix.__main__ import main

W = "&a1=1&a2=1&b1=1&b2=1.2&c1=1.6&c2=1.7"
FREE = "&a1=1&a2=1&b1=1&b2=1&c1=1&c2=2"
SIDES = "&top=0,0,1/3,1/3&right=1/3,1/3,0,0&bottom=1/3,1/3,0,0&left=0,0,1/3,1/3"
LINKS = {
    "v=2&model=dwbc&n=40" + W: "exact sample",
    "v=1&model=dwbc&n=30" + W: "exact sample",
    "v=1&model=dwbc&n=10" + W: "exact sample",
    "v=2&model=dwbc&n=40" + FREE: "exact sample",
    "v=1&model=dwbc&n=30" + FREE: "exact sample",
    "v=3&model=dwbc&n=70&draw=grown" + W: "approximate sample",
    "v=6&model=dwbc&n=70&draw=grown" + W: "approximate sample",
    "v=2&model=boundary&n=30" + W + SIDES: "exact sample",
    "v=2&model=domain&n=30&x=10,20&y=10,20&blocks=111111110" + W: "exact sample",
    "v=2&model=stochastic&n=30&b1=0.8&b2=0.3": "exact stochastic",
    "v=2&model=dwbc&n=30&average=5" + W: "5 independent exact samples",
    "v=2&model=dwbc&n=10&average=5" + W: "5 independent exact samples",
    "v=2&model=dwbc&n=30&average=30&draw=runs" + W: "30 exact samples in",
    "v=2&model=boundary&n=30&average=30&draw=runs" + W + SIDES: "30 exact samples in",
    "v=6&model=dwbc&n=30&average=4&draw=grown" + W: "independent approximate",
    "v=2&model=stochastic&n=30&b1=0.8&b2=0.3&average=4": "4 independent exact"}


def test_a_link_gives_what_the_page_draws():
    page = pytest.importorskip("test_page")
    pytest.importorskip("playwright.sync_api")
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         page.__file__.replace("test_page.py", "page_links.py")],
        capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stdout[-3000:]


def test_what_a_sample_has():
    s = vertsix.sample(30, delta=-1, seed=5)
    w = dict(a1=1.0, a2=1.0, b1=1.0, b2=1.0, c1=2.0, c2=2.0)
    assert s.exact and s.n == 30 and s.weights == w and s.method == "bits_sample"
    assert (s.heights == sixvertex.bits_sample(30, w, 5)[0]).all()
    assert sum(s.counts.values()) == 900 and s.counts["c1"] - s.counts["c2"] == 30
    assert vertsix.sample(12, delta=.2).method == "exact_sample"
    assert vertsix.sample(40, delta=0).method == "shuffle_sample"
    assert "APPROXIMATE" in repr(vertsix.sample(40, delta=.8, approximate=True))
    assert (vertsix.sample(9, seed=1, c=1).heights
            == vertsix.sample(9, dict.fromkeys(w, 1), seed=1).heights).all()


def test_links_lead_back():
    for s in (vertsix.sample(40, delta=-1, b=1.3, seed=2),
              vertsix.sample(12, delta=.9, seed=2),
              vertsix.sample(80, delta=.8, seed=2, approximate=True)):
        t = vertsix.from_link(s.link)
        assert (t.heights == s.heights).all() and t.exact == s.exact
        assert t.weights == s.weights and t.seed == s.seed
    for more in ({}, {"approximate": True}):
        s = vertsix.samples(20, 6, delta=-1, seed=3, **more)
        t = vertsix.from_link(s.link)
        assert (t.heights == s.heights).all() and t.seeds == s.seeds
        assert len({H.tobytes() for H in s.heights}) == 6
    H, G = vertsix.from_link("#v=2&model=dwbc&n=20&seed=4&draw=fluctuations" + W)
    assert (H.heights != G.heights).any()


def test_the_variance_from_runs_has_no_bias():
    """Runs of samples that hardly differ: the plain formula is far too low."""
    rng = np.random.default_rng(1)
    got = []
    for _ in range(300):
        H = np.repeat(rng.normal(size=(12, 1, 1)), 5, 0) + .01 * rng.normal(size=(60, 1, 1))
        got.append(vertsix.Samples(H, {}, [], "", run_length=5).variance[0, 0])
    assert abs(np.mean(got) - 1) < 4 * np.std(got) / 300 ** .5


def test_what_cannot_be_done_is_refused():
    for bad in (dict(), dict(c=1, delta=0), dict(delta=1.5), dict(c=-1), dict(c=1, a=0)):
        with pytest.raises(ValueError):
            vertsix.sample(10, **bad)
    with pytest.raises(ValueError, match="no exact method"):
        vertsix.sample(40, delta=.8)
    with pytest.raises(ValueError, match="six weights|weights are"):
        vertsix.sample(10, {"a1": 1})
    good = "v=2&model=dwbc&n=20&seed=4" + W
    for old, new, said in (("v=2", "v=3", "newer"), ("dwbc", "other", "unknown model"),
                           ("&seed=4", "", "no seed")):
        with pytest.raises(ValueError, match=said):
            vertsix.from_link("https://www.vertsix.com/#" + good.replace(old, new))


def test_files(tmp_path):
    image = pytest.importorskip("matplotlib.image")
    from vertsix._image import COLOURS
    s = vertsix.sample(20, delta=0, seed=1)
    s.save(tmp_path / "a.png", scale=3)
    s.save(tmp_path / "a.npy")
    s.save(tmp_path / "a.txt")
    got = (image.imread(tmp_path / "a.png")[1::3, 1::3, :3] * 255).round().astype(int)
    assert (got == COLOURS[s.types]).all()
    assert (np.load(tmp_path / "a.npy") == s.heights).all()
    assert (np.loadtxt(tmp_path / "a.txt") == s.heights).all()
    assert s.link in (tmp_path / "a.txt").read_text()


def test_the_command_line(tmp_path, capsys):
    out = tmp_path / "h.npy"
    assert main(["sample", "30", "--delta", "-1", "--seed", "4", "-o", str(out)]) == 0
    said = capsys.readouterr().out
    link = re.search(r"https://\S+", said).group(0)
    assert (np.load(out) == vertsix.from_link(link).heights).all()
    assert main(["link", link, "-o", str(tmp_path / "b.txt")]) == 0
    assert (np.loadtxt(tmp_path / "b.txt") == np.load(out)).all()
    assert main(["sample", "20", "--count", "3", "-o", str(out)]) == 0
    assert np.load(out).shape == (3, 21, 21)
    capsys.readouterr()
    assert main(["sample", "40", "--delta", "0.8"]) == 1
    assert "no exact method" in capsys.readouterr().err


def test_the_page_without_the_network():
    import threading
    server, address = _serve.start()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with urllib.request.urlopen(address) as r:
            text = r.read().decode()
            assert r.headers["Cross-Origin-Opener-Policy"] == "same-origin"
        assert "VERTSIX_HOME" in text
        for file in re.findall(r'(?:src|href)="([\w./-]+)(?:\?[^"]*)?"', text):
            with urllib.request.urlopen(address + file) as r:
                assert r.status == 200
        for bad in ("../pyproject.toml", "%2e%2e/pyproject.toml", "icons", "nothing.js"):
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(address + bad)
    finally:
        server.shutdown()
        server.server_close()


def test_versions_agree():
    text = (_cbuild.NATIVE.parent.parent / "pyproject.toml").read_text()
    assert f'version = "{vertsix.__version__}"' in text
    worker = (_serve.folder() / "exact-worker.js").read_text()
    assert f"program = {_links.PROGRAM} }}" in worker


def test_a_library_of_another_source_is_not_used(tmp_path, monkeypatch):
    """One made from other code could draw other samples and nobody would know."""
    source = _cbuild.NATIVE.parent / "_bits.c"
    monkeypatch.setattr(_cbuild, "NATIVE", tmp_path)
    for right in (False, True):
        manifest = {"target": "here", "ending": ".so", "levels": [1],
                    "sources": {"bits": _cbuild.source_hash(source) if right else "x"}}
        monkeypatch.setattr(_cbuild, "_native", lambda m=manifest: (m, 1))
        lib, why = _cbuild.prebuilt(source, "bits", lambda lib: None)
        assert lib is None and ("another source" in why) == (not right)
    monkeypatch.undo()
    monkeypatch.setenv("VERTSIX_COMPILE", "1")
    _cbuild._native.cache_clear()
    assert _cbuild._native() is None
    _cbuild._native.cache_clear()


def test_what_the_app_tests_itself_with():
    """app/known.json, which every system compares its own samples with, and
    tools/check_wheel.py too."""
    import hashlib
    app = _cbuild.NATIVE.parent.parent / "app"
    known = json.loads((app / "known.json").read_text())
    for link, want in known.items():
        H = vertsix.from_link(link + W + "&seed=11").heights
        text = "\n".join("\t".join(map(str, row)) for row in H.tolist())
        assert hashlib.sha256(text.encode()).hexdigest()[:16] == want, link
    assert json.loads((app / "package.json").read_text())["version"] == vertsix.__version__
