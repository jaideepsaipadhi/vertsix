"""The Tracy-Widom GUE density, for static/tracy-widom.js.

F(s) = det(1 - K) on L^2(s, oo), K the Airy kernel, by Gauss-Legendre
quadrature (Bornemann, Math. Comp. 79 (2010)). Prints the moments, which are
known: mean -1.7710868074, variance 0.8131947928, skewness 0.2240842036,
excess kurtosis 0.0934480876.

    python experiments/tracy_widom.py > static/tracy-widom.js
"""
import sys

import numpy as np
from scipy.special import airy

X, W = np.polynomial.legendre.leggauss(60)


def F(s, length=16.0):
    x = s + (X + 1) * length / 2
    w = np.sqrt(W * length / 2)
    a, da = airy(x)[:2]
    d = x[:, None] - x[None, :]
    np.fill_diagonal(d, 1)
    K = (a[:, None] * da[None, :] - da[:, None] * a[None, :]) / d
    np.fill_diagonal(K, da ** 2 - x * a ** 2)
    return np.linalg.det(np.eye(len(x)) - w[:, None] * K * w[None, :])


def density(s, h=2e-2):
    f = [F(s + k * h) for k in (-3, -2, -1, 1, 2, 3)]
    return (-f[0] + 9 * f[1] - 45 * f[2] + 45 * f[3] - 9 * f[4] + f[5]) / (60 * h)


if __name__ == "__main__":
    fine = np.arange(-9, 6.0001, 0.02)
    p = np.array([density(s) for s in fine])
    m = [(p * fine ** k).sum() * 0.02 for k in range(5)]
    mean, var = m[1], m[2] - m[1] ** 2
    c3 = (p * (fine - mean) ** 3).sum() * 0.02 / var ** 1.5
    c4 = (p * (fine - mean) ** 4).sum() * 0.02 / var ** 2 - 3
    print("total %.10f mean %.10f variance %.10f skewness %.8f excess %.8f"
          % (m[0], mean, var, c3, c4), file=sys.stderr)
    sd = var ** 0.5
    z = np.arange(-40, 41) / 10
    q = [sd * density(mean + sd * t) for t in z]
    print("// The Tracy-Widom GUE density scaled to mean 0 and variance 1, at -4, -3.9,\n"
          "// ..., 4. Made by experiments/tracy_widom.py, which says how.\n"
          "const TRACY_WIDOM = [")
    for i in range(0, 81, 9):
        print("  " + ", ".join(f"{abs(v):.6f}" for v in q[i:i + 9]) + ",")
    print("];\nconst TRACY_WIDOM_SKEWNESS = %.4f;" % c3)
