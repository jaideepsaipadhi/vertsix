"""Use the page at random and check that it stays right.

    python tests/monkey.py [seconds] [seed] [1 to leave the sampling to the server]

Not collected by pytest: it is for hunting, and prints the actions that led to
a failure. After every burst of actions the page must come to rest, with no
error, the sampling buttons back, and a picture whose exported heights are
what its own link and header say, drawn again here in Python.

Samples are mostly too quick to be overtaken by the next action, so it does
not notice when a sample whose settings have changed is shown all the same;
planted, that bug got past it. tests/test_page.py has tests for it.
"""
import io
import pathlib
import random
import re
import sys
import time
from urllib.parse import parse_qs

import numpy as np

sys.path[:0] = [str(pathlib.Path(__file__).parent.parent),
                str(pathlib.Path(__file__).parent)]
import test_page as T  # noqa: E402
from sixvertex import (bits_sample, piecewise_boundary, shuffle_sample)  # noqa: E402
from sixvertex.domains import domain_mask  # noqa: E402

CHECKED = {"redrawn": 0, "chain": 0, "other": 0}


def redraw(link):
    """The heights a link names, or None for a method not repeated here."""
    q = {k: v[0] for k, v in parse_qs(link.split("#")[1]).items()}
    if q["model"] != "stochastic" and int(q["n"]) <= 14:
        q["v"] = "1"                    # the sequential method
    if q["v"] != "2" or "average" in q or "draw" in q:
        return None
    n, seed = int(q["n"]), int(q["seed"])
    w = {k: float(q[k]) for k in ("a1", "a2", "b1", "b2", "c1", "c2")}
    if q["model"] == "domain":
        cut = lambda s: [0, *map(int, s.split(",")), n]  # noqa: E731
        I = np.array(list(q["blocks"]), int).reshape(3, 3)
        return bits_sample(n, w, seed, mask=domain_mask(
            cut(q["x"]), cut(q["y"]), I.tolist()))[0]
    if q["model"] == "boundary":
        side = lambda s: [eval(x) for x in s.split(",")]  # noqa: E731
        B = piecewise_boundary(n, *[side(q[k]) for k in
                                    ("top", "right", "bottom", "left")])
        return bits_sample(n, w, seed, boundary=B)[0]
    d = w["a1"] * w["a2"] + w["b1"] * w["b2"] - w["c1"] * w["c2"]
    return (shuffle_sample if abs(d) < 1e-9 else bits_sample)(n, w, seed)[0]


def actions(r, p):
    g = p.page
    slider = lambda i, lo, hi: (  # noqa: E731
        f"{i}", lambda: p.set(i, round(r.uniform(lo, hi), 2)))
    pick = lambda i, vs: (i, lambda: g.evaluate(  # noqa: E731
        """([i, v]) => { const e = document.getElementById(i);
           const o = [...e.options].find(o => o.value === v);
           if (!o || o.disabled) return; e.value = v;
           for (const k of ['input', 'change'])
             e.dispatchEvent(new Event(k, {bubbles: true})); }""",
        [i, r.choice(vs)]))
    press = lambda i: (f"press {i}", lambda: g.evaluate(  # noqa: E731
        "i => { const e = document.getElementById(i); if (e.offsetParent) e.click(); }", i))
    n = r.choice([8, 9, 14, 15, 20, 21, 33, 40, 64, 65, 90])
    ex = r.randrange(1, 9)
    return [
        (f"n = {n}", lambda: p.set("n", n)),
        *[slider(f"{k}-weight", .1, 3) for k in ("a1", "b1", "c1", "c2")],
        ("c = 2.4", lambda: p.set("c1-weight", 2.4)),
        press("symmetric-check"), press("btn-delta0"), press("btn-grow"), pick("average-kind", ["exact", "runs", "grown"]), press("btn-growth"), press("btn-exact"),
        press("btn-exact"), press("btn-exact"), press("btn-play"),
        press("btn-step"), press("btn-init"), press("btn-average"),
        press("btn-stop"), press("btn-fluct"), press("btn-domain"),
        press("btn-stoch"), press("arctic-check"), press("section-check"),
        pick("model", ["dwbc", "dwbc", "boundary", "domain", "stochastic"]),
        ("surface", lambda: p.page.evaluate(
            "document.getElementById('surface-check').click()")),
        pick("viewmode", ["height", "active", "vertex6", "paths", "fluct",
                          "avg-c", "avg-mean", "avg-var"]),
        pick("section-line", ["row", "column", "down", "up"]),
        pick("bnd-preset", ["half", "flat", "steps", "corner", "wall"]),
        ("seed", lambda: p.set("seed", r.choice(["", "7", "123456789012"]))),
        ("grid", lambda: g.evaluate(
            "k => document.querySelectorAll('#domain-grid button')[k].click()",
            r.randrange(9))),
        (f"example {ex}", lambda: g.evaluate(
            """k => { const e = document.getElementById('examples');
               e.selectedIndex = k; e.dispatchEvent(new Event('change')); }""", ex)),
        ("pause", lambda: time.sleep(r.choice([0, .05, .25, .5]))),
    ]


def rest(p, timeout=100):
    """Stop the chain, wait for the work, and let the debounced rebuild land."""
    end, calm = time.time() + timeout, 0
    while calm < 3:
        if p.page.evaluate("document.getElementById('btn-play')"
                           ".classList.contains('active')"):
            p.click("btn-play")
        quiet = p.page.evaluate(
            "document.getElementById('btn-stop').style.display === 'none' && "
            "!/coalescing|averaging|drawing|sampling \\(|initializing/.test("
            "document.getElementById('hud-status').textContent + "
            "document.getElementById('btn-average').textContent)")
        calm = calm + 1 if quiet else 0
        assert time.time() < end, "never came to rest: " + p.text("hud-status")
        time.sleep(.12)


def check(p):
    assert not p.errors, p.errors
    assert not p.page.evaluate(
        "[...document.body.children].some(e => /ERROR/.test(e.textContent) && "
        "e.style.position === 'fixed')"), "the page logged an error"
    text = p.download("btn-save-heights")
    H = np.genfromtxt(io.StringIO(text), delimiter="\t")
    n = len(H) - 1
    assert f"n = {n}" in text and f"n={n}," in p.text("shown-info"), "size"
    # At rest a square is the size and the model the controls say; a sample
    # overtaken by a change of either must not have been shown.
    if (model := p.page.input_value("#model")) in ("dwbc", "boundary"):
        assert n == p.value("n"), f"the picture has n = {n}"
        assert ("fixed boundary" in text) == (model == "boundary"), "model"
        assert "general domain" not in text and "stochastic" not in text.split(
            "note:")[0].lower(), "model"
    step = {0, 1} if "stochastic six-vertex" in text else {1}
    for axis in (0, 1):
        d = np.abs(np.diff(H, axis=axis))
        assert set(np.unique(d[~np.isnan(d)])) <= step, "not a configuration"
    F = np.genfromtxt(io.StringIO(p.download("btn-save-types")), delimiter="\t")
    assert F.shape == (n, n) and not (F == 0).any(), "an impossible vertex"
    link = re.search(r"^# link: (.*)$", text, re.M)
    if not link:
        CHECKED["chain"] += 1
        assert "NOT an exact" in text or "starting state" in text, text[:600]
        return
    want = redraw(link.group(1))
    if want is None:
        CHECKED["other"] += 1
        return
    inside = ~np.isnan(H)
    assert (H[inside] == want[inside]).all(), "its link names another sample"
    CHECKED["redrawn"] += 1


def main(seconds=60, seed=None, server_only=0):
    seed = int(time.time()) if seed is None else seed
    r = random.Random(seed)
    server = T.base_url.__wrapped__()
    base = next(server)
    with T.sync_api.sync_playwright() as pw:
        chrome = pw.chromium.launch(executable_path=T.CHROME,
                                    args=["--no-sandbox"])
        p = T.opened(chrome, base, local=not server_only)
        if server_only:
            time.sleep(1.5)
        else:
            p.page.wait_for_function("document.documentElement.dataset.exact")
        p.set("average-count", 6)
        end, bursts, log = time.time() + seconds, 0, []
        while time.time() < end:
            log.append("|")
            try:
                if p.value("n") > 130 and r.random() < .5:
                    p.set("n", 25)
                p.set("average-count", 6)
                for _ in range(r.randint(1, 7)):
                    name, act = r.choice(actions(r, p))
                    log.append(name)
                    act()
                rest(p)
                check(p)
                if p.value("n") > 130:
                    log.append("(n = 30)")     # as it stands may take minutes
                    p.set("n", 30)
                    rest(p)
                if not p.disabled() and p.page.is_visible("#btn-exact"):
                    log.append("(sample)")
                    p.click("btn-exact")       # everything still works
                    rest(p)
                    said = p.text("exact-info")
                    assert "exact sample (" in said, said
                    check(p)
            except Exception as e:
                print(f"seed {seed}, burst {bursts}: {e}\n  after:",
                      ", ".join(log[-30:]))
                print("  page:", p.text("exact-info"), "/", p.text("shown-info"))
                return 1
            bursts += 1
        print(f"seed {seed}: {bursts} bursts, nothing wrong; pictures {CHECKED}")
        chrome.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(*map(int, sys.argv[1:])))
