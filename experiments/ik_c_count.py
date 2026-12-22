"""The number of c vertices, sampled and exact, at full size.

The other exactness checks enumerate configurations, which stops at n = 5 or
so. This one does not stop: with a = b = 1 the partition function is

    Z_n(x) = sum over configurations of x^(number of c vertices),

so the mean and variance of that number are (x d/dx) log Z and
(x d/dx)^2 log Z, and Z_n is the Izergin-Korepin determinant. In the
homogeneous limit, with a = sin(g - t), b = sin(g + t), c = sin(2g),

    Z = (ab)^(n^2) / (prod_{k<n} k!)^2 * det[ phi^(i+j)(t) ],
    phi = c / (ab) = cot(g - t) + cot(g + t),

taken at t = 0, where c/a = 2 cos g and Delta = -cos 2g. For Delta < -1, g is
imaginary, which mpmath does not mind.

    python3 experiments/ik_c_count.py [n] [samples]
"""
import pathlib
import sys

import mpmath as mp
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from sixvertex import free_fermion_sample, is_free_fermion  # noqa: E402
from sixvertex.cftp_exact import cftp_sample  # noqa: E402


def log_Z(n, x):
    g = mp.acos(mp.mpf(x) / 2)
    # Taylor coefficients of cot(g + t), from y' = -(1 + y^2)
    y = [mp.cot(g)]
    for k in range(2 * n - 1):
        s = mp.fsum(y[i] * y[k - i] for i in range(k + 1))
        y.append(-(s + (1 if k == 0 else 0)) / (k + 1))
    fact = [mp.factorial(k) for k in range(2 * n)]
    d = [2 * y[k] * fact[k] if k % 2 == 0 else mp.mpf(0) for k in range(2 * n)]
    M = mp.matrix(n, n)
    for i in range(n):
        for j in range(n):
            M[i, j] = d[i + j] / (fact[i] * fact[j])
    # a = b = 1 divides Z by a^(n^2), leaving (ab)^(n^2) / a^(n^2) = a^(n^2)
    return mp.log(mp.re(mp.sin(g) ** (n * n) * mp.det(M)))


def exact_moments(n, x):
    # Neither point is x itself: at Delta = -1, g = 0 and the formula is 0/0.
    h = mp.mpf(10) ** -12
    f = {k: log_Z(n, x * mp.exp(k * h)) for k in (-3, -1, 1, 3)}
    return (float((f[1] - f[-1]) / (2 * h)),
            float((f[3] - f[1] - f[-1] + f[-3]) / (8 * h ** 2)))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    mp.mp.dps = 150 + 20 * n
    # 7 alternating sign matrices at n = 3: six with 3 c vertices, one with 5
    assert abs(mp.exp(log_Z(3, 1.5)) - (6 * 1.5 ** 3 + 1.5 ** 5)) < 1e-9
    print(f"n = {n}, {count} samples, a = b = 1")
    print("  Delta   mean exact  sampled          sigmas   sd exact  sampled")
    for delta in (0.5, 0.0, -0.5, -1.0, -2.0, -3.0):
        x = mp.sqrt(2 - 2 * mp.mpf(delta))
        mean, var = exact_moments(n, x)
        c = float(x)
        w = dict(a1=1., a2=1., b1=1., b2=1., c1=c, c2=c)
        if is_free_fermion(w):
            H = free_fermion_sample(n, w, count, master_seed=1)
        else:
            H = np.array([cftp_sample(n, w, master_seed=s)[0]
                          for s in range(count)])
        H = np.asarray(H).astype(int)
        k = ((H[:, :-1, :-1] == H[:, 1:, 1:])
             & (H[:, :-1, 1:] == H[:, 1:, :-1])).sum((1, 2))
        se = k.std(ddof=1) / count ** .5
        print(f"  {delta:5.1f}  {mean:10.3f}  {k.mean():9.3f} +- {se:.3f}  "
              f"{(k.mean() - mean) / se:6.2f}   {var ** .5:8.3f}  "
              f"{k.std(ddof=1):8.3f}", flush=True)


if __name__ == "__main__":
    main()
