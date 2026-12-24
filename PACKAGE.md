# vertsix

Exact samplers for the six-vertex model with domain-wall boundary conditions.

```bash
pip install vertsix
```

```python
import vertsix

s = vertsix.sample(200, delta=-1, seed=1)   # a = b = 1, domain walls; exact
s.heights                                   # (201, 201), row 0 at the top
s.types                                     # (200, 200), 1..6 = a1 a2 b1 b2 c1 c2
s.save("picture.png")                       # also .npy, and .txt with the seed
s.link                                      # the same picture on vertsix.com

vertsix.from_link("https://www.vertsix.com/#v=2&model=dwbc&n=...")
many = vertsix.samples(100, 500, delta=0)   # many.mean, many.variance
big = vertsix.sample(1000, delta=0.8, approximate=True)     # NOT exact, and says so
```

A seed gives the same sample here and on the page. From a shell:

```bash
vertsix sample 300 --delta 0 -o circle.png
vertsix link "https://www.vertsix.com/#..." -o heights.npy
vertsix app          # the page itself, in your browser, without the network
```

There are wheels with everything built for Windows, macOS and Linux, on Intel and
ARM processors. Elsewhere it compiles its C parts at first use.

`vertsix` is the short way in. The samplers one by one, and more of them, are in
`sixvertex`, which comes along:

```python
import math, sixvertex as sv

w = dict(a1=1., a2=1., b1=1., b2=1., c1=math.sqrt(8), c2=math.sqrt(8))
H, info = sv.bits_sample(80, w, master_seed=1)
print(sv.delta(w))             # -3.0
```

## What is exact, and where

The point of the package is that it will not hand you a configuration it
cannot justify. These methods cover complementary regimes:

| method | valid for | cost |
|---|---|---|
| `exact_sample` | **any** positive weights | `C(n, n/2)`, so `n <= 14` |
| `cftp_sample` | `c1*c2 >= a1*a2` and `c1*c2 >= b1*b2` | `~n^4`, steeper below `Delta ~ -5` |
| `bits_sample` | the same, no weight zero | the same growth, some thirty times faster; its own seeds |
| `shuffle_sample` | `a1*a2 + b1*b2 = c1*c2`, no weight zero | `n^3 / 128`, about 2 ms at `n = 512` |
| `grown_sample` | `-4 <= Delta <= 0.9`; **approximate, not exact** | `n^2` |
| `stochastic.sample` | stochastic weights, free exit, `Delta >= 1` | `O(n^2)` |

`vertsix.sample(...)` takes the fastest that applies and **raises** if none does, rather than silently falling back on a Markov chain.

The CFTP condition is not a convenience bound. The single-site update has two
outcomes, so a monotone coupling exists only if the two chains' flip-up
marginals are ordered; outside that region they are not, and therefore *no*
coupling of the update is monotone, however it is constructed. That region is
the antiferroelectric-favouring one, so `Delta < -1` is inside it and exactly
samplable.

## The Markov chain, if you want it

```python
s = sv.SixVertexSampler(n=64, a1=1, a2=1, b1=1, b2=1, c_up=1, c_down=1)
s.step(sweeps=1000)
H = s.height_array()
```

Correct for arbitrary weights, but it is a Markov chain and in the ordered
phases it mixes slowly. A configuration drawn from it is not guaranteed to be
a sample from the measure. If you need that guarantee, use the exact methods
above.

## The stochastic model

```python
h, v = sv.stochastic.sample(n=300, b1=0.3, b2=0.8, seed=1)
```

Vertex weights are conditional probabilities, so one sweep of the lattice
produces an exact sample -- no Markov chain, no mixing time. Its anisotropy is
`(b1 + b2) / (2 sqrt(b1 b2)) >= 1` by AM-GM, so it covers the ferroelectric
regime.

## Conventions

Standard six-vertex labelling. With `A = a1*a2`, `B = b1*b2`, `C = c1*c2`,

    Delta = (A + B - C) / (2 sqrt(A B))

Only the products matter: `a1` and `a2` never appear separately in the
measure, which is a conservation law of the boundary conditions rather than a
modelling choice.

The labelling is pinned to the Izergin-Korepin determinant for DWBC, itself
validated by reproducing the alternating-sign-matrix numbers 1, 2, 7, 42, 429,
7436, 218348 at the ice point.

## Optional extras

```bash
pip install vertsix[torch]   # GPU/torch backend for the MCMC engine
pip install vertsix[web]     # the Flask demo app
```

## Links

- The page, and the app for Windows, macOS and Linux: <https://www.vertsix.com>
- Source and full notes: <https://github.com/jaideepsaipadhi/vertsix>

MIT licensed.
