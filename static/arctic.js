// The arctic curve of the six-vertex model with domain wall boundary
// conditions: where, in the limit of large n, the frozen corners end.
//
// Disordered regime, -1 <= Delta < 1: F. Colomo and A. G. Pronko, "The arctic
// curve of the domain-wall six-vertex model", arXiv:0907.1264, eq. (6.16).
// Antiferroelectric, Delta < -1: Colomo, Pronko and P. Zinn-Justin,
// arXiv:1001.2189, eq. (4.11). Their derivation rests on a hypothesis they
// support but do not prove. Below Delta = -1 there is also an inner curve,
// around the antiferroelectric centre, which is not this one.
//
// The measure depends on the weights only through a1 a2, b1 b2 and c1 c2, so
// the symmetric weights with those products stand for any others.
"use strict";

// One quarter, around the top left corner, as [x, y] in the unit square with
// y downwards, from the top side to the left one. a > b makes it larger.
function arcticQuarter(a, b, c, points) {
  let delta = (a * a + b * b - c * c) / (2 * a * b);
  // Both formulas are 0/0 at -1, and agree in the limit.
  if (Math.abs(delta + 1) < 1e-4) delta = -1 + 1e-4;
  const cot = x => 1 / Math.tan(x), csc2 = x => 1 / Math.sin(x) ** 2;
  let end, terms;
  if (delta > -1) {
    const eta = Math.acos(delta) / 2;
    const lam = Math.atan2((a + b) / Math.cos(eta), (a - b) / Math.sin(eta));
    const al = Math.PI / (Math.PI - 2 * eta);
    end = Math.PI - lam - eta;
    // phi(u) = cot(u - eta) - cot(u + eta), and its derivative
    const phi = u => [cot(u - eta) - cot(u + eta), csc2(u + eta) - csc2(u - eta)];
    terms = z => [phi(z + lam), phi(z + eta), [
      cot(z) - cot(z + lam + eta) - al * cot(al * z) +
        al * cot(al * (z + lam - eta)),
      -csc2(z) + csc2(z + lam + eta) + al * al * csc2(al * z) -
        al * al * csc2(al * (z + lam - eta))]];
  } else {
    const eta = Math.acosh(-delta) / 2;
    const lam = Math.atanh((b - a) / Math.cosh(eta) * Math.sinh(eta) / (a + b));
    const al = Math.PI / (2 * eta), q = Math.exp(-(Math.PI ** 2) / (2 * eta));
    end = eta - lam;
    const coth = x => 1 / Math.tanh(x), csch2 = x => 1 / Math.sinh(x) ** 2;
    const phi = u => [coth(eta - u) + coth(eta + u),
                      csch2(eta - u) - csch2(eta + u)];
    // theta_1'/theta_1 with nome q, and its derivative
    const theta = u => {
      let v = cot(u), d = -csc2(u);
      for (let k = 1, p = q * q; p > 1e-18 && k < 400; k++, p *= q * q) {
        const t = p / (1 - p);
        v += 4 * t * Math.sin(2 * k * u);
        d += 8 * k * t * Math.cos(2 * k * u);
      }
      return [v, d];
    };
    terms = z => {
      const s = theta(al * z), t = theta(al * (z + lam + eta));
      return [phi(z + lam), phi(z - eta), [
        coth(z) - coth(z + lam - eta) - al * s[0] + al * t[0],
        -csch2(z) + csch2(z + lam - eta) - al * al * s[1] + al * al * t[1]]];
    };
  }
  const at = z => {
    const [[f, df], [g, dg], [h, dh]] = terms(z), det = f * dg - g * df;
    return [(dg * h - g * dh) / det, (f * dh - df * h) / det];
  };
  // The ends are 0/0 as well; stop short of them and finish on the sides.
  const out = [];
  for (let k = 0; k <= points; k++) {
    const s = (1 - Math.cos(Math.PI * k / points)) / 2;       // denser at ends
    out.push(at(end * (2e-4 + (1 - 4e-4) * s)));
  }
  out[0][1] = 0;
  out[points][0] = 0;
  return out;
}

// The whole curve as a closed list of points, or null if Delta >= 1, where no
// disordered region is left.
function arcticCurve(w, points = 60) {
  const a = Math.sqrt(w.a1 * w.a2), b = Math.sqrt(w.b1 * w.b2),
        c = Math.sqrt(w.c1 * w.c2);
  if (!((a * a + b * b - c * c) / (2 * a * b) < 1 - 1e-9)) return null;
  const A = arcticQuarter(a, b, c, points), B = arcticQuarter(b, a, c, points);
  return [
    ...A.map(([x, y]) => [x, y]).reverse(),           // left side to top
    ...B.map(([x, y]) => [1 - x, y]),                 // top to right side
    ...A.map(([x, y]) => [1 - x, 1 - y]).reverse(),   // right side to bottom
    ...B.map(([x, y]) => [x, 1 - y]),                 // bottom to left side
  ];
}
