"""Every action of the page after every other: is the page then as it would be had
the second been the first thing done?

    python tests/pairs.py [settled|hurried|overlays] [part of parts]

The two bugs that V. Gorin reported were of this kind, and no test of an action
by itself can find them. Not collected by pytest; takes some minutes.
    settled   the second action after the first has ended
    hurried   the second while the first may still be at work
    overlays  the first with the surface, cross section and arctic curve on, which
              are taken off again before the second
"""
import hashlib
import pathlib
import sys
import threading

sys.path[:0] = [str(pathlib.Path(__file__).parent.parent),
                str(pathlib.Path(__file__).parent)]
import test_page as T  # noqa: E402
from vertsix import _serve  # noqa: E402

R2 = 2 ** .5
JS = """
window.$ = id => document.getElementById(id);
window.put = (id, v) => { const e = $(id); if (e.type === 'checkbox') { if (e.checked !== v) e.click(); return; }
  if (e.type === 'range') { if (+v < +e.min) e.min = v; if (+v > +e.max) e.max = v; e.step = 'any'; }
  e.value = v; for (const t of ['input', 'change']) e.dispatchEvent(new Event(t, { bubbles: true })); };
window.settled = () => { const l = $('hud-status').textContent; return $('btn-stop').style.display === 'none' &&
  !/\\.\\.\\.$/.test(l); };
window.look = async () => {
  const out = {}, clean = s => s.replace(/\\s+/g, ' ').trim();
  for (const id of ['hud-status', 'shown-info', 'exact-info', 'average-info', 'histogram-note'])
    if ($(id) && $(id).offsetParent) out[id] = clean($(id).textContent);
  const vm = $('viewmode'), first = vm.value;
  if (vm.selectedOptions[0].disabled) out.view = 'a view that is off: ' + first;
  out.views = [...vm.options].filter(o => !o.disabled).map(o => o.value).join();
  out.buttons = [...document.querySelectorAll('button')].filter(b => b.offsetParent && !b.disabled && b.id).map(b => b.id).join();
  for (const o of [...vm.options].filter(o => !o.disabled)) {
    put('viewmode', o.value); await new Promise(r => requestAnimationFrame(() => setTimeout(r, 30)));
    [...document.querySelectorAll('canvas')].filter(c => c.offsetParent && c.width > 40).forEach((c, k) => {
      out['picture ' + o.value + ' ' + (c.id || k)] = c.toDataURL(); });
  }
  put('viewmode', 'height');
  return out;
};
"""
BASE = {"symmetric-check": False, "viewmode": "height"}


def settings(model="dwbc", n=30, a=1, b=1, c=1.5, seed=3, count=20, kind="exact", **more):
    s = {"symmetric-check": False, "model": model, "n": n, "a1-weight": a, "a2-weight": a,
         "b1-weight": b, "b2-weight": b, "c1-weight": c, "c2-weight": c, "seed": seed,
         "average-count": count, "average-kind": kind, "histogram-of": "c"}
    if model == "stochastic":
        s |= {"sb1": .8, "sb2": .3}
    if model == "boundary":
        s |= {"bnd-preset": "steps"}
    if model == "domain":
        s |= {"dom-xcuts": "12, 20", "dom-ycuts": "8, 20"}
    return {**s, **more}


ACTIONS = {
    "exact": (settings(), "btn-exact"),
    "exact, odd n, other weights": (settings(n=21, a=1.2, b=.8, c=2, seed=4), "btn-exact"),
    "exact, Delta 0": (settings(n=44, c=R2, seed=5), "btn-exact"),
    "exact, any weights": (settings(n=10, a=2, c=.7, seed=5), "btn-exact"),
    "approximate": (settings(n=130, seed=6), "btn-grow"),
    "fluctuations": (settings(n=26, seed=7), "btn-fluct"),
    "average": (settings(n=16, seed=8), "btn-average"),
    "average in runs": (settings(n=18, seed=8, kind="runs", count=30), "btn-average"),
    "average, approximate": (settings(n=70, seed=8, kind="grown", count=4), "btn-average"),
    "stochastic": (settings("stochastic", n=25, seed=9), "btn-stoch"),
    "stochastic average": (settings("stochastic", n=19, seed=9), "btn-average"),
    "domain": (settings("domain", n=28, seed=10), "btn-domain"),
    "domain average": (settings("domain", n=28, seed=11), "btn-average"),
    "boundary": (settings("boundary", n=24, seed=12), "btn-exact"),
    "boundary average": (settings("boundary", n=24, seed=13), "btn-average"),
    "reset": (settings(n=20, seed=14), "btn-init"),
    "link": "#v=2&model=dwbc&n=22&a1=1&a2=1&b1=1&b2=1.4&c1=2&c2=1.6&seed=15",
    "link to an average": "#v=2&model=dwbc&n=15&a1=1&a2=1&b1=1&b2=1&c1=2&c2=2&seed=16&average=12",
}


def do(g, name, wait=True):
    a = ACTIONS[name]
    if isinstance(a, str):
        g.evaluate("h => { location.hash = h; }", a)
    else:
        values, button = a
        for k, v in values.items():
            g.evaluate("([k, v]) => put(k, v)", [k, v])
        g.wait_for_timeout(260)               # the sliders rebuild after 200 ms
        g.wait_for_function("id => !$(id).disabled", arg=button, timeout=20000)
        g.evaluate("id => $(id).click()", button)
    if wait:
        g.wait_for_timeout(120)
        g.wait_for_function("settled()", timeout=30000)
        g.wait_for_timeout(120)


def overlays(g, on):
    for k in ("arctic-check", "surface-check", "section-check"):
        g.evaluate("([k, v]) => put(k, v)", [k, on])


def fresh(b, address):
    g = b.new_page(viewport=dict(width=1100, height=900))
    g.wrong = []
    g.on("pageerror", lambda e: g.wrong.append(str(e)))
    g.goto(address + "?blank")
    g.wait_for_function("document.documentElement.dataset.exact")
    g.evaluate(JS)
    return g


def short(x):
    return "#" + hashlib.md5(x.encode()).hexdigest()[:6] if x.startswith("data:") else x[:150]


def main(mode="settled", part="1", parts="1"):
    server, address = _serve.start()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    bad = done = 0
    with T.sync_api.sync_playwright() as p:
        b = p.chromium.launch(executable_path=T.CHROME, args=["--no-sandbox"])
        for m, second in enumerate(ACTIONS):
            if m % int(parts) != int(part) - 1:
                continue
            g = fresh(b, address)
            do(g, second)
            want = g.evaluate("look()")
            g.close()
            for first in ACTIONS:
                g = fresh(b, address)
                try:
                    if mode == "overlays":
                        overlays(g, True)
                    do(g, first, wait=mode != "hurried")
                    if mode == "overlays":
                        overlays(g, False)
                    do(g, second)
                    got = g.evaluate("look()")
                    differ = [f"{k}: {short(str(got.get(k)))} for {short(str(want.get(k)))}"
                              for k in sorted({*got, *want}) if got.get(k) != want.get(k)]
                except Exception as e:
                    differ = [f"{type(e).__name__}: {str(e)[:200]}"]
                differ += g.wrong
                done += 1
                if differ:
                    bad += 1
                    print(f"{first}  ->  {second}")
                    for d in differ[:6]:
                        print("     ", d)
                    sys.stdout.flush()
                g.close()
    print(f"{mode}: {done} pairs, {bad} differ")
    return bad


if __name__ == "__main__":
    sys.exit(bool(main(*sys.argv[1:])))
