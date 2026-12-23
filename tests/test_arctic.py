"""The arctic curve against its closed forms, and samples against the curve."""
import json
import math
import subprocess

import numpy as np
import pytest

from sixvertex import free_fermion_sample
from sixvertex.cftp_exact import cftp_sample
from test_wasm import NODE, ROOT, needs_node, weights

pytestmark = needs_node


def curves(ws, points=60):
    script = ("const fs=require('fs');require('vm').runInThisContext("
              "fs.readFileSync(process.argv[1]+'/static/arctic.js','utf8'));"
              "const [ws,p]=JSON.parse(fs.readFileSync(0,'utf8'));"
              "console.log(JSON.stringify(ws.map(w=>arcticCurve(w,p))));")
    r = subprocess.run([NODE, "-e", script, str(ROOT)], text=True,
                       input=json.dumps([ws, points]), capture_output=True)
    assert r.returncode == 0, r.stderr
    return [None if c is None else np.array(c) for c in json.loads(r.stdout)]


def sym(a, b, delta):
    c = math.sqrt(a * a + b * b - 2 * a * b * delta)
    return weights(a, a, b, b, c, c)


def test_closed_forms():
    half, circle, ellipse, q4, deep = curves(
        [sym(1, 1, .5), sym(1, 1, 0), sym(.6, .8, 0), sym(1, 1, -1),
         sym(1, 1, -20000)])
    corner = lambda c: c[(c[:, 0] <= .5 + 1e-9) & (c[:, 1] <= .5 + 1e-9)][:61]
    x, y = corner(half).T                         # 0907.1264, eq. (7.5)
    assert np.allclose((2*x-1)**2 + (2*y-1)**2 - 4*x*y, 1, atol=1e-3)
    x, y = circle.T
    assert np.allclose((2*x-1)**2 + (2*y-1)**2, 1, atol=1e-3)
    # the arctic ellipse, eq. (7.3), with b/a = tan(lambda - pi/4)
    lam = math.atan(.8 / .6) + math.pi / 4
    z = np.linspace(0, 3 * math.pi / 4 - lam, 400)
    exact = np.array([(1 + np.sin(2*z + 2*lam)) / 2, (1 - np.cos(2*z)) / 2]).T
    assert max(np.hypot(*(exact - q).T).min() for q in ellipse[:61]) < 2e-3
    assert abs(ellipse[:61, 0].max() - .36) < 2e-3            # a^2 / c^2
    # Delta = -1, eq. (7.10) with v = 0
    p = np.linspace(.01, .99, 50)
    Y = lambda p: (2-p)**2/(4*((1-p)+p*p)) * (
        1 - np.pi*p**3/(np.sin(np.pi*p/2)*np.cos(np.pi*p/2))
        - np.pi**2*p*p*(1-p*p)*np.cos(np.pi*p)
        / (4*np.sin(np.pi*p/2)**2*np.cos(np.pi*p/2)**2))
    exact = np.array([Y(1 - p), Y(p)]).T
    mine = corner(q4)
    far = [np.hypot(*(mine - e).T).min() for e in exact]
    assert max(far) < .015                        # spacing of the points
    x, y = corner(deep).T                         # a straight segment
    assert np.allclose(x + y, .5, atol=.02)


@pytest.mark.parametrize("a,b", [(1, 1), (.7, 1.1), (2, .5)])
def test_the_two_formulas_meet_at_minus_one(a, b):
    left, mid, right = curves([sym(a, b, -1.0003), sym(a, b, -1),
                               sym(a, b, -.9997)])
    assert np.abs(left - mid).max() < 1e-3
    assert np.abs(right - mid).max() < 1e-3


def test_it_is_a_closed_curve_for_every_slider_position():
    grid = (.1, .7, 1, 2, 3)
    ws = [weights(a, a, b, b, c, c) for a in grid for b in grid for c in grid]
    ws.append(weights(.7, 1.3, .5, 1.6, 1.1, 2.3))
    drawn = 0
    for w, c in zip(ws, curves(ws)):
        A, B, C = w["a1"]*w["a2"], w["b1"]*w["b2"], w["c1"]*w["c2"]
        if (A + B - C) / (2 * math.sqrt(A * B)) >= 1 - 1e-9:
            assert c is None
            continue
        drawn += 1
        assert np.isfinite(c).all() and (c > -1e-6).all() and (c < 1 + 1e-6).all()
        step = np.hypot(*(np.roll(c, -1, 0) - c).T)
        assert step.max() < .12, (w, step.max())
    assert drawn > 60


@pytest.mark.parametrize("w", [sym(1, 1, .5), sym(.6, 1, .2), sym(1.2, .8, 0),
                               sym(1, .7, -1), sym(1, 1.3, -3),
                               weights(.7, 1.3, .5, 1.6, 1.1, 2.3)])
def test_samples_are_frozen_outside_it_and_not_inside(w):
    """This also checks which corner is which: with a and b exchanged the
    asymmetric cases fail."""
    n, count = 60, 60
    A, B, C = w["a1"]*w["a2"], w["b1"]*w["b2"], w["c1"]*w["c2"]
    if abs(A + B - C) < 1e-12:
        H = free_fermion_sample(n, w, count, master_seed=1)
    else:
        H = np.array([cftp_sample(n, w, master_seed=s)[0]
                      for s in range(count)])
    H = np.asarray(H).astype(int)
    c = ((H[:, :-1, :-1] == H[:, 1:, 1:])
         & (H[:, :-1, 1:] == H[:, 1:, :-1])).mean(0)
    curve = curves([w])[0]
    mid = (np.arange(n) + .5) / n
    X, Y = np.meshgrid(mid, mid)
    far = np.sqrt(((X[..., None] - curve[:, 0]) ** 2
                   + (Y[..., None] - curve[:, 1]) ** 2)).min(-1)
    nxt = np.roll(curve, -1, 0)               # ray casting
    inside = np.zeros((n, n), bool)
    for (x0, y0), (x1, y1) in zip(curve, nxt):
        hit = (y0 > Y) != (y1 > Y)
        with np.errstate(divide="ignore", invalid="ignore"):
            inside ^= hit & (X < (x1 - x0) * (Y - y0) / (y1 - y0) + x0)
    # The edge fluctuates on the scale n^(1/3); allow about two of those.
    margin = 2 * n ** (1 / 3) / n
    outer, inner = ~inside & (far > margin), inside & (far > margin)
    assert outer.sum() > 40 and inner.sum() > 400
    assert c[outer].max() <= 2 / count, c[outer].max()
    assert c[outer].mean() < 2e-3
    assert c[inner].mean() > .05 and (c[inner] > 0).mean() > .95
