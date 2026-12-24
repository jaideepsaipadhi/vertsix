# six-vertex sampler

A sampler and viewer for the six-vertex model with domain-wall boundary
conditions (DWBC) — in the spirit of Leonid Petrov's
[domino-draw](https://lpetrov.cc/domino-draw/) and
[lozenge-draw](https://lpetrov.cc/lozenge-draw/), for the six-vertex / ASM
case that (per Vadim Gorin) didn't yet have an easily accessible
implementation.

## What it does

The six-vertex model with DWBC is in exact bijection with integer **height
functions** on an (n+1)x(n+1) grid (the same bijection used for alternating
sign matrices). Live sampling runs a **corner-flip / heat-bath Markov
chain** on this height function, correctly weighted for the full general
model (all six vertex weights a1, a2, b1, b2, c1, c2):

- every interior grid point that is a strict local max or local min of its
  four neighbours can flip to the other value,
- flipping a site changes the classification of up to 4 surrounding
  vertices at once, so the acceptance ratio is computed from the actual
  local neighbourhood at flip time, using all six weights correctly,
- parallel updates use a 4-coloring of the grid (`(i%2, j%2)`), not the
  simpler 2-coloring `(i+j)%2` — under this dynamics, diagonal neighbours
  of the same `(i+j)%2` parity can share a face, so 2-coloring introduces a
  small but real, measurable sampling bias. This was caught and fixed by
  comparing against exact brute-force distributions for small n.

The real anisotropy parameter is (matching the standard literature
convention, e.g. Gorin & Nicoletti's *Six-vertex model and random matrix
distributions*):

```
Delta = (a1*a2 + b1*b2 - c1*c2) / (2 * sqrt(a1*a2*b1*b2))
```

The UI exposes all six weights individually (a1, a2, b1, b2, c1, c2), with
a **symmetric** checkbox that links a1=a2, b1=b2, c1=c2 for the common
case. Delta is computed and displayed live. Note: uniform weights (all = 1)
give Delta = 0.5, *not* 0 — Delta = 0 is a different, specific point (the
free-fermion locus, where a1a2 + b1b2 = c1c2).

**Live sampling runs entirely client-side**, in `static/sixvertex.js` —
there is no server round-trip per step. The Python/Flask backend
(`sixvertex/sampler.py`, with PyTorch + NumPy fallback) exists for
**exact sampling (CFTP) only** — see below.

The viewer supports three view modes: a height-function color map, a
liquid/frozen (arctic boundary) view, and a **six vertex types**
view that colors every face by its actual vertex type, with a legend —
useful for visually checking the simulation against theory independent of
the smoothed color gradient.

## Correction: the MCMC is NOT stuck at |Delta| > 1

Earlier versions of this file, and an email to a collaborator, claimed that
local sampling fails to equilibrate in the ordered phases -- citing that at
`a=b=1, c=sqrt(8)` (`Delta=-3`) the flippable-site fraction sat near 3% while
"exact" samples showed ~25%.

**That comparison was invalid.** The ~25% came from the old `cftp.py`, which
used `p_up = c1/(c1+c2)` and therefore sampled the wrong measure entirely at
these weights (it is off by 64% at `c=sqrt(8)`; see the correction notice in
ALGORITHM.md). The MCMC was being measured against a broken reference.

With a correct reference -- the sequential transfer-matrix sampler, which is
exact for arbitrary weights -- the true equilibrium flippable fraction at
`Delta=-3` is

| `n` | exact flippable fraction | `n x fraction` |
|---|---|---|
| 8 | 0.1456 | 1.165 |
| 10 | 0.1154 | 1.154 |
| 12 | 0.0935 | 1.122 |
| 14 | 0.0795 | 1.113 |

i.e. it scales as about `1.14/n` and *decreases* with system size. Predicted
at `n = 64`: `0.0178`. Measured by MCMC at `n = 64`: `0.0164`. At `n = 128`:
predicted `0.0089`, measured `0.0081`.

So the chain equilibrates. A low flippable fraction in the antiferroelectric
phase is the *correct* equilibrium behaviour, not evidence of being stuck: the
zig-zag structure that dominates there leaves very few local extrema, which is
exactly what a "flippable site" is. The c-vertex fraction, a better diagnostic,
reaches 0.98 within 2000 sweeps at `n = 64` and 0.988 at `n = 128`.

The visual impression of a "frozen" picture is likewise correct physics rather
than a failure -- compare Figure 17 of arXiv:2309.12495, whose caption notes
that in the gaseous region "the paths form a regular zig-zag pattern, with
only occasional defects".

## The package and the app

`PACKAGE.md` is about the Python package: `vertsix.sample(200, delta=-1)`,
`vertsix.from_link(...)` for what a link of the page names, and a command line.
It is on PyPI, and the app is under
[releases](https://github.com/jaideepsaipadhi/vertsix/releases/latest):

```bash
pip install vertsix
```

`tools/native.py` builds the C parts for Windows, macOS and Linux, on Intel and ARM
processors, from any one system, and `VERTSIX_TARGET=win-x64 python -m build -w`
makes the wheel that carries them, for which nobody needs a compiler. Before one is
loaded its source is compared with the source installed, so that it cannot draw
other samples unnoticed.

`app/` is the page as an app for the three systems, without the network.
`.github/workflows/build.yml` builds both, installs them on every system, and
compares samples there with known ones. To release: the same new version in
`pyproject.toml`, `sixvertex/__init__.py` and `app/package.json`, then on
GitHub Actions, build, "Run workflow", which makes a draft of a release with
everything in it. Publishing that makes the tag and sends the Python files to PyPI (`.github/workflows/pypi.yml`).

## Setup

```bash
cd six-vertex-sampler
python3 -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` is CPU-only (flask, numpy, gunicorn) since the deployed
server only needs to run CFTP, which is fast enough on CPU in typical
regimes (capped at n<=250 specifically for this reason). If you want to
experiment with the Python/torch MCMC engine directly (e.g. from a
notebook, not through the web UI), `pip install torch` separately.

## Run

```bash
python server.py
```

Then open **http://127.0.0.1:5000** in a browser.

Controls:
- **size n** — grid dimension (n x n vertices). Reduced automatically to 40
  on narrow/touch-only devices for performance.
- **symmetric** checkbox — link a1=a2, b1=b2, c1=c2 (the common case).
  Uncheck to set all six weights independently.
- **a1, a2, b1, b2, c1, c2 weight sliders** — the six vertex weights.
- **Delta** — computed live from the current weights, with regime label
  (ferroelectric / disordered / antiferroelectric). A note appears when
  |Delta|>1 explaining the mixing tradeoffs above.
- **sweeps per frame** — how many full 4-color sweeps run between each
  redraw while playing.
- **reset** — reinitialize with current n/weights.
- **run / pause** — continuously sample, client-side.
- **step** — advance one batch of sweeps manually.
- **exact sample** — see below. Enabled for *any* weights at n ≤ 14 (the
  sequential sampler), and beyond that whenever `c1c2 >= a1a2` and
  `c1c2 >= b1b2`, where CFTP is valid; disabled with an explanation outside
  both. (This line used to read "disabled unless a1=a2=b1=b2=1 exactly",
  which was the gate before CFTP was corrected to cover the whole monotone
  region, and told readers the headline feature was far narrower than it
  is.) Shows live elapsed time while running.
- **save PNG / save SVG** — export. PNG is a screenshot and honours the
  current zoom and pan, so a zoomed-in view exports a crop; SVG exports the
  complete configuration regardless of zoom or pan. See Pan / zoom / export
  below.

## Files

```
sixvertex/__init__.py      public API: sample(), delta(), MAX_EXACT_N
sixvertex/faces.py         THE (l,t,b,r) -> weight labelling. Single source; the rest derive
sixvertex/exact.py         sequential exact sampler (transfer matrix); ANY weights, n <= MAX_EXACT_N
sixvertex/cftp_exact.py    CFTP on DWBC, general weights inside c1c2 >= a1a2, c1c2 >= b1b2
sixvertex/_sweep.c         one sweep in C; bit-identical to the numpy reference
sixvertex/_csweep.py       builds _sweep.c on first use and binds it; numpy fallback
sixvertex/_sweep2.c        the whole CFTP loop in C: 16-entry p_up table, parity-split
                           layout, AVX2 scan, early second-chain drop
sixvertex/_csweep2.py      builds _sweep2.c, seeds its schedule from numpy's PCG64
sixvertex/_cbuild.py       shared build-and-cache machinery for both C accelerators
sixvertex/domains.py       general Gorin-Kenyon domains: masks, boundary heights, CFTP
sixvertex/stochastic.py    stochastic six-vertex model, exact in one sweep, Delta >= 1
sixvertex/sampler.py       general-weight MCMC engine (torch + numpy fallback); the live view
sixvertex/cftp.py          LEGACY. Correct at c1 = c2 = 1 and nowhere else; nothing calls it.
                           Kept only because tests pin the defect it documents.
server.py                  Flask app: /api/init, /api/step, /api/config,
                           /api/exact/start, /api/domain/start, /api/stochastic
static/sixvertex.js        client-side live chain (independent of sampler.py)
static/draw.js             rendering, views, exports, the equilibration badge
static/exact-worker.js     exact sampling in the browser, over static/exact.wasm
wasm/                      the C behind exact.wasm, and its build script
static/index.html, style.css   browser UI
experiments/               measurement campaigns, the brute-force oracles,
                           and bench_sweep.py (the speed table above)
tests/test_sampler.py      the suite
requirements.txt
```

This list was stale for a long time: it named two of the six modules and two
of the six endpoints, and called cftp.py "the CFTP exact sampler" when that is
the legacy one nothing calls.

## Exact sampling

**Correction, August 2026:** this tool previously claimed CFTP produced
exact samples whenever a1=a2=b1=b2=1, for any c1, c2. That was wrong. CFTP's
move uses `p_up = c1/(c1+c2)`, which only targets the correct measure at the
uniform point (all weights 1); away from it the sampled distribution
deviates from the truth by 4% at c1=1.2, 21% at c1=2.0, and 64% at
c1=c2=sqrt(8) (measured against brute-force enumeration at n=4). The bug
went unnoticed because the error vanishes smoothly at the uniform point, and
because MCMC and CFTP were checked against each other while sharing the same
flawed move.

Exact sampling now works as follows:

- **n <= 14, any weights:** exact *sequential* sampling via a
  transfer-matrix decomposition (`sixvertex/exact.py`). Rows are drawn one
  at a time from their exact conditional distributions. No Markov chain, so
  no mixing time and no monotonicity requirement -- it is exact even deep in
  the ferroelectric/antiferroelectric regimes where local MCMC freezes.
  Verified against brute force to machine precision.
- **n > 14, with `c1c2 >= a1a2` and `c1c2 >= b1b2`:** CFTP
  (`sixvertex/cftp_exact.py`), using the correct four-face heat-bath rule.
  The shared-uniform coupling of the extremal chains is monotone exactly on
  this region, so CFTP is valid throughout it — not merely at the uniform
  point, which lies on its boundary.
- **n > 14, outside that region:** *no exact method is available.* This is not
  a gap in the implementation: outside the region no monotone coupling of the
  single-site update exists at all, since a monotone coupling forces the two
  chains' flip-up marginals to be ordered and they are not. Sequential
  sampling costs `C(n, n/2)`, so it cannot cover large n either. The tool
  refuses rather than returning a number it cannot justify.

See [ALGORITHM.md](ALGORITHM.md) for the full specification of both methods.

## The fast approximate sample

**This one is not exact.** "fast approximate sample" on the page, and
`grown_sample` in Python (`sixvertex/_loops.c`), give up the guarantee for
speed. The page, the link and every file saved from it say so.

It flips whole loops of arrows (the algorithm of Evertz, Lana and Marcu, 1993)
with single flips in between. Loops settle fluctuations of every size in a few
steps but move the mean shape slowly, so the shape is found at size 64 or less
and doubled until it reaches n, with more steps at every size. The work grows
like `n^2`, against `n^4` for coupling from the past. One thread, in a browser's
engine, seconds:

| n | Δ | exact | approximate |
|---|---|---|---|
| 128 | 1/2 | 0.03 | 0.06 |
| 256 | 1/2 | 0.39 | 0.06 |
| 400 | 1/2 | 3.2 | 0.14 |
| 256 | -1 | 2.2 | 0.20 |

So below n = 150 or so, and at any n when Δ = 0 (where the exact shuffle is much
faster), use the exact sample. n = 1000 takes 0.8 s at Δ = 1/2 and 2 s at
Δ = -1; n = 2048 takes 5 and 12 s. It covers `|a - b| <= c` for Δ from -4 to 0.9,
part of which no exact method reaches; at Δ = 0.95 it did not agree with long
runs, so it is refused.

The mean shape at the smallest size is that of eight separate chains, each from
an exact sample (for c < a or c < b, from one state found by a long run). Links to
such samples say `v=6`. **Those that say `v=2`** name samples of the program
before, which began one chain at the lowest state; they are still drawn as they
were (`grown_sample(..., program=2)`), but for Δ < -4. There the chain had not
settled, and heights were too low: for a = b, where their mean must be n / 2, by
0.25 at Δ = -5, 1.2 at -7 and 4.3 at -17 (n = 64). Such samples, and averages of
them, should not be used, and both programs refuse those weights now. Near
Δ = 0.75 the old one spreads heights up to a fifth too much (n = 100, b = 1.5 a,
against 2500 long runs); the new one by up to 6%.

**Links with `v=2` or `v=3` and a ≠ b** name samples whose heights, as a whole, go
up and down together far too much from one to the next: at Δ = 0, b = 1.5 a the
mean height had a standard deviation of 1.24 at n = 1024, against 0.21 in exact
samples, and 0.42 against 0.26 at n = 256. Its average was right. Variances and
covariances of heights from averages of such samples are wrong. If a = b none of
this holds, and `v=3` and `v=4` are the same. The mean height is now not found
again for every sample but known (`loops_mu` in `sixvertex/_loops.c`): a fit in
b / a and Δ, made once from long runs at n = 64, which exact samples at n = 2048
agree with to 0.02. 
**Links with `v=4`, and `v=2` and `v=3` for a = b**, name samples in which other
slow waves of the height, sin(πpi/n) sin(πqj/n) with p and q small, spread too
much at large n: at Δ = 0 and n = 1024 those with (p, q) = (2, 4) and (4, 4) 2.2 to
2.4 times, and for b = 1.5 a also (1, 3), (3, 3) and (1, 5), 2.3 to 3 times. At
n = 200 and 256 nothing was off, at Δ = -1 to -2.5 with a ≠ b. All such waves up to
p, q = 8 are now carried up from the smallest size and weighed against what is
seen on the way (`loops_waves`). **`v=5`** did so with weights that were still not
right: at n = 2048 (2, 4) and (4, 4) spread 1.5 to 1.6 times too much. In samples
drawn now, with `v=6`, of the five waves of this kind that were compared none
spreads more than 1.2 times the right amount at n = 1024, 160 samples against 400
exact ones, for a = b and b = 1.5 a; and 1.26 at n = 2048, 80 against 150. Their
means are within 0.25 of a spread at n = 1024 and 0.5 at 2048. All this is at
Δ = 0, the only place with exact samples of that size.

From n = 300 the page shares one sample between the cores (`wasm/crew.c`): the
flips by the bands of rows that an exact sample is cut in, the loops by bands whose
labels are joined afterwards. Most of the flips are near the frozen edge, so the
bands are cut to have as much of it each, not as many rows. It is the sample one
thread draws, bit for bit. The eight chains of the smallest size are a thread's
work each.

Two things settle more slowly than the steps allow, and are seen to by
themselves. The first version did not, and at n = 1024 had the frozen edge a
quarter of its spread too far in, and the whole shape swelling 2.4 times as much
from sample to sample as it should:

- *the frozen edge*, which only single flips move, in some `n^(4/3)` sweeps. It
  is doubled by the scaling of the Airy process instead of by two, and gets many
  more sweeps than the rest;
- *the swell* of the whole shape. Its mean is measured at the smallest size and
  carried up, with a correction `0.46 / n` found from exact samples.

What was checked (partly in `tests/test_loops.py`):

- one step keeps the law: against all 42 configurations at n = 4;
- whole samples against exact ones: the numbers of vertices, the heights at the
  centre and quarter points, the frozen edge, and the spread of each. At Δ = 0
  with 1500 samples at n = 180 and 256 everything is within 0.06 standard
  deviations. At n = 1024 with 600 the edge and the heights are within 0.1, but
  the number of c vertices is 0.2 low (3 in 10,000), which is more than chance;
  the spread of the swell is some 15% too large there and at n = 2048;
- where no exact sample can be had: going on from a sample for 200 steps moves
  none of these means, for Δ = 0.6, 0.8, 0.9, -1, -2 and -3 at n = 256.

What was not: finer statistics, such as the law of the edge; and anything but the
swell beyond n = 1024. For Δ well below -2 the height of the flat middle is
decided at the small size and hardly changes afterwards, so that going on from a
sample does not test it. For a result in print, use the exact sample.

## CFTP details

For a precise, line-by-line-checkable specification of exactly what this
computes (state space, move set, transition probability, coupling,
doubling scheme, and exactly what's proven vs. empirically verified), see
[ALGORITHM.md](ALGORITHM.md).

The **exact sample (CFTP)** button runs Coupling From The Past
(Propp-Wilson): two coupled copies of the corner-flip chain start from the
pointwise-minimal and pointwise-maximal valid height functions and run
backward from time -T to 0 with *identical* randomness. If they coalesce
(agree everywhere) by time 0, the common result is a mathematically exact
sample from the true stationary distribution — not an MCMC approximation,
no burn-in, no mixing-time guesswork. If they haven't coalesced, T doubles
and the whole run repeats from further back (reusing the same near-present
randomness, so work isn't wasted).

**This is only implemented, and only proven safe, for a1=a2=b1=b2=1**
(c1, c2 free to differ, including deep ferroelectric/antiferroelectric
values). The general-weight dynamics used for live MCMC sampling does
*not* preserve the monotone coupling this relies on — this was checked
directly by simulation (a shared-seed coupling of the general dynamics
broke pointwise ordering within ~50 sweeps), not just assumed. The UI
enforces this by disabling the button whenever a1, a2, b1, or b2 move
away from 1.

To be precise about how strong a claim this actually is: monotonicity at
a1=a2=b1=b2=1 is based on extensive empirical verification (thousands of
coupled half-sweeps with zero ordering violations, plus cross-checking
CFTP's center-height statistics against long-run MCMC), not a cited
theorem. If you know of a formal proof (or counterexample) for this
specific case, please open an issue.

`/api/exact/start` limits n to 250 for interactive use (512 at Δ = 0, where
it uses domino shuffling instead of CFTP), with
up to 2^21 half-sweeps allowed per coalescence attempt (raised from an
earlier, smaller cap after finding it could cut off large-n runs in the
antiferroelectric regime before they finished). At n=80, uniform weights,
this takes well under a second with the compiled kernel (n=250 at Δ=-1:
about 8 s on two cores); in the deep antiferroelectric regime
it can take substantially longer at large n. The UI shows live elapsed
time and an expectation-setting note past 5 seconds so this isn't mistaken
for the tool being broken.

## Seeing the arctic boundary

At large n, the "height field" color view can look smooth even though the
liquid region is really there — the overall boundary range (0 to n) dwarfs
the local fluctuations, so they wash out visually. Switch **view mode** to
**liquid / frozen (arctic boundary)** to see it directly, or **6 vertex
types (colored)** to see the actual underlying vertex configuration.

## Pan / zoom / export

- **scroll** on the canvas to zoom, **drag** to pan.
- **save PNG** is a screenshot: it captures *exactly what is on screen*,
  including the current zoom and pan. If you are zoomed in, the PNG contains
  only the visible crop — verified: at 1083% zoom on an n=40 lattice the PNG
  held a fraction of the configuration. Nothing about the file looks wrong,
  so this is easy to miss. Reset the view (double-click) before exporting if
  you want the whole lattice.
- **save SVG** exports the complete configuration regardless of zoom or pan —
  the same n=40 case produced all 40 cells. This is the one to use for a
  figure. It writes one `<rect>` per lattice face, so file size grows with
  n^2: fine through a few hundred n, unwieldy much beyond that.

## Extending

- `SixVertexSampler.to_binary_frame()` / `.height_array()` can be used
  directly in a notebook if you just want the raw samples without the web
  UI.
- Exact sampling for the fully general (a1, a2, b1, b2, c1, c2) model is an
  open problem in this codebase, not just an engineering gap — see the
  CFTP section above before attempting to extend it.
- A genuinely fast algorithm for the ordered (|Delta|>1) phase would need
  non-local moves — see "Known limitation" above before attempting this;
  it's real research, not a quick fix.

## Deployment: the server must run as a single worker

`Procfile` pins `--workers 1`. That is a correctness requirement, not a
performance choice.

Exact sampling keeps state in process memory: the background job store, the
per-client session store, and the transfer-matrix cache. None of it is shared
across processes, so with two or more workers a load balancer can start a job
on one worker and route the client's status poll to another. Verified: the
poll returns `404 unknown or expired job`, and a session created on one worker
is rejected by the other.

Raising the worker count will silently break exact sampling for every user.
The correct way to get concurrency is to move that state into Redis or a
database.

## HTTP API

The browser UI does live sampling entirely client-side and only calls
`/api/config` and the exact-sampling endpoints. The rest are here for
scripting.

### Exact samples in the browser

CFTP and the Δ = 0 shuffling sampler run on the visitor's machine, in
`static/exact.wasm`, compiled by `wasm/build.sh` from the same `_sweep2.c` and
`_aztec.c` the server uses. **The same seed gives the same sample** in the
browser, on the server and in the Python package; `tests/test_wasm.py` checks
that bit for bit, retries and multi-word seeds included. The hosted server has
a tenth of a CPU, so this is what makes the page usable:

| a = b = c | hosted server | browser (2.3 GHz Xeon, one core) |
|---|---|---|
| n = 64 | 1.7 s | 0.3 s |
| n = 128 | 23-25 s | 3.3 s |
| n = 200 | -- | 20 s |

It also raises the page's CFTP limit from 250 to 400, with progress shown and
a stop button. The sequential method and the stochastic model run in the browser as well, so
with the module loaded the page asks a server for nothing but its files, and a
test drives every model from plain files. The API remains for scripts, and for
browsers that cannot load the module.

**Any weights, up to n = 20.** Outside the region where CFTP applies, the
sequential method is the only exact one. In Python it goes through pairs of
rows and stops at n = 14, which takes about 30 s; the page replaces a row one
vertex at a time and draws n = 20 in under 2 s, for any fixed boundary. Up to
n = 14 its samples are those of `sixvertex/exact.py`. Past that they are
checked against the determinant's mean at n = 16, Delta = 0.875.

**Opening the page.** It opens on an exact sample drawn by the visitor's own
browser; `?blank` opens it on the state the Markov chain starts from.

**The arctic curve.** "show the arctic curve" draws the limiting edge of the
frozen corners over any view, for domain wall and Delta < 1: Colomo and Pronko
(arXiv:0907.1264, eq. 6.16) for Delta >= -1, and with Zinn-Justin
(arXiv:1001.2189, eq. 4.11) below. Their derivation rests on a hypothesis they
support but do not prove. `tests/test_arctic.py` checks it against their closed
forms at Delta = 1/2, 0 and -1, and against samples at n = 60 for six sets of
weights: the corners outside are frozen and the inside is not, beyond a margin
of 2 n^(1/3) sites. The inner curve below Delta = -1 is not drawn.

**Links.** "copy link to this picture" gives an address that draws the same
picture again: model, size, weights, boundary or domain, seed, and whether it
was a sample, an average or a fluctuation field. Every text and SVG export
carries it. Only exact samples have one, since a state of the live chain also
depends on what was changed while it ran. A link that cannot be honoured
exactly draws nothing and says why. The settings follow a `#`, so they are not
sent to the server.

**Python.** "copy Python that draws it" gives a few lines that draw the same
heights with this package: one sample, the two of a fluctuation field, or every
sample of an average, with its mean and variance. `tests/test_page.py` runs such
code for fifteen links, of every model and method, and compares it with what the
page saves.

**Other boundary conditions.** "six-vertex, your own boundary" samples the
square with any piecewise linear boundary height, typed in side by side. CFTP
only uses the domain wall boundary for its two starting configurations, so it
is exact for every fixed boundary that has a configuration, on the same region
of weights and at the same speed. In Python, `piecewise_boundary` rounds such
a boundary to the lattice and `cftp_sample(..., boundary=edge)` takes that or
any other valid rim. `tests/test_boundary.py` checks four boundaries against
their enumerated laws at n = 4, and the page against Python.

**General domains** run in the browser too, up to n = 400 rather than 160, and
can be averaged. The kernel is told which corners are pinned; seeds give the
samples `sixvertex/domains.py` gives. On one 2.3 GHz core, a = b = c, the
default staircase (cuts at n/2, 3n/4 and n/4, n/2) takes 1.1 s at n = 96 and
12 s at n = 160, against 3.7 s and 47 s for that module with numba. With all
cuts at thirds the staircase falls apart into three domain wall squares.
`tests/test_domain_wasm.py` compares the two over all 512 block patterns at
four pairs of cuts.

**Averages.** "average over samples" draws 2 to 10000 independent exact
samples in the browser, one worker per spare core, and shows the density of c
vertices, the mean height and its variance. Each saves as a table, along with
the vertex counts and centre height of every sample and its seed, so any one
can be redrawn in Python. The seeds are 128-bit and derived from the one in
the box: consecutive seeds bias the shuffling sampler, and a chi-squared test
against all 42 configurations at n = 4 fails with them and passes with these.
A stopped run is discarded rather than averaged as far as it got, because CFTP
is slower for some samples than others. Each worker adds up its own share of
the samples in C (`wasm/tally.c`) and the shares are added at the end; the
sums are of integers and exact, so the result does not depend on the number of
cores. On two cores, 200 samples at n = 64,
a = b = c take 0.6 s and 2000 take 6 s; 200 at n = 128 take 8 s.

**Checked against the Izergin-Korepin determinant.** With a = b = 1 the exact
mean and variance of the number of c vertices are derivatives of log Z in c,
so samples can be tested at sizes no enumeration reaches.
`experiments/ik_c_count.py`, n = 64, 400 samples a row:

| Δ | exact mean | sampled | exact sd | sampled |
|---|---|---|---|---|
| 0.5 | 895.73 | 895.91 ± 1.25 | 24.75 | 24.98 |
| 0 | 1121.20 | 1120.59 ± 1.34 | 26.16 | 26.76 |
| -0.5 | 1263.04 | 1264.25 ± 1.33 | 26.70 | 26.67 |
| -1 | 1366.59 | 1365.14 ± 1.35 | 26.94 | 27.08 |
| -2 | 1514.09 | 1515.24 ± 1.33 | 26.89 | 26.64 |
| -3 | 1615.51 | 1617.08 ± 1.38 | 26.03 | 27.68 |

The browser build has its own sweep driver, `wasm/lazy.c`. A sweep has one
random number per site but only a site that can flip uses its own, and an LCG
can jump to any position in one multiplication, so only the numbers needed are
computed. That is 2.4x at n = 128 there, and no gain on a CPU with AVX-512.

That is the older of two coupling-from-the-past programs. It draws the links
that say `v=1` and is what `cftp_sample` runs, so recorded seeds keep their
samples.

**The bit sampler.** Everything else is drawn by `sixvertex/_bits.c`, in the
browser, on the server and as `sixvertex.bits_sample` in Python, with the same
sample for the same seed in all three. Two observations make it fast:

- Neighbouring heights differ by one, so given its position a height modulo 4
  is one bit, and that is all the heat bath looks at. One instruction then
  updates 128 sites in the browser and up to 512 on a server.
- P(up) = (1 + tanh(xA + yB)) / 2, with A = log(c1c2/a1a2)/2,
  B = log(c1c2/b1b2)/2 and x, y in {-1, 0, 1} read from the four diagonals. So
  a site needs a fair coin and at most one comparison with one of four fixed
  numbers. At a = b = c it needs the coin alone.

One core of the 2.1 GHz test machine, browser build, average of five seeds up
to n = 128 and one above; the older program has not been timed where it says -:

| n | weights | older | bit sampler |
|---|---|---|---|
| 64 | a = b = c | 0.32 s | 0.003 s |
| 128 | a = b = c | 4.3 s | 0.022 s |
| 128 | Δ = -1 | 4.1 s | 0.12 s |
| 128 | a = 1, b = 1.2, c = 1.7 | 4.5 s | 0.3 s |
| 256 | a = b = c | - | 0.3 s |
| 512 | a = b = c | - | 6 s |
| 512 | Δ = -1 | - | 34 s |

`tests/test_bits.py` checks the heat bath against the table of face weights,
the order of the coupling at every step taken, the law by enumeration for
eight sets of weights and five boundaries, and the mean and variance of the
number of c vertices against the determinant up to n = 100. It needs all
weights positive. The first window is set
by the largest gap between the two starting heights, which serves other
boundaries and general domains as well. Several threads on one sample were tried and dropped: a pass
over the lattice takes microseconds, less than it takes two threads to agree
that it is over.

**Shuffling, the same way.** At Δ = 0 a step of domino shuffling is a rule on
the heights: the new height over a face is forced unless the face is a c vertex
of one kind, and then it is a coin with probability a1a2/c1c2. In bits that is
a handful of operations for 128 faces. The derivation is in `_bits.c`; a test
puts the exact law through a step and gets the exact law one size up, to 1e-14.
`sixvertex.shuffle_sample` in Python.

**The page itself** keeps the picture it has made, a pixel for a vertex, until
something in it changes, so that zooming, moving and drawing lines over it do not
make it again (62 ms at n = 2048, now none), and works out what only some views
need when one asks. Lattice paths are
lines, and slow to draw at large n; there the last picture is moved while the view
does, and drawn again when it rests. "save every vertex (.png)" writes the picture
whole. The
server ends the address of every file with a hash of its contents, and lets a
browser keep for good what was asked for by the right one, so a second visit asks
for the page alone.

**The live chain** runs the same kernel, for any positive weights, since a
Markov chain does not need the order that coupling from the past does.
`static/sixvertex.js` remains for browsers without WebAssembly.
Its heights are 16-bit integers, and the module keeps its generators from one
frame to the next: it used to begin the block of 64 sweeps again in every frame to
find where they were. A frame of one sweep at n = 1024 went from 67 ms to 20, with
the same states.

**One sample on several cores.** From n = 160 a single CFTP sample in the
browser is shared between the cores, up to sixteen. A sweep takes microseconds,
too little to divide, so the rows are cut in bands (`wasm/bands.c`): a band
that has its neighbours' nearest 4 to 16 rows as well can go that many sweeps
on by itself, giving up a row at each edge every sweep, and then they exchange
again. Each band is in memory of its own; with all in one array the cores took
cache lines from one another, and two threads were slower than one. The random
numbers belong to rows and times, so the sample is the same whatever the number
of threads, which `tests/test_team.py` checks. Which number is fastest depends
on n, on the weights and on what the computer has to spare, so the sampler
times 1, 2, 3, 4, 6, ... on the sample as it goes and keeps the best; helpers
are never waited for unless they have begun something.

This needs shared memory, which browsers allow only to a page sent with the
headers Cross-Origin-Opener-Policy and Cross-Origin-Embedder-Policy.
`server.py` and `render.yaml` set them. Without them, or on a
single core, one thread draws the same samples.

**Cut in time, below Δ = -2.** There a flat region appears whose level single
flips change only by moving a wall across it, and the number of sweeps the two
chains need to meet grows exponentially: at Δ = -3 on average 1.6, 2.8, 4.0 and
7.1 times n^2 at n = 64, 96, 128 and 160, and at Δ = -5 it is 57 at n = 64
(`experiments/meeting_time.c`). The first window follows a fit to this, and the
page says beforehand when a sample is out of reach. The waiting is done by all
cores at once: the past is cut in segments, run side by side from the two
extremes and from configurations flat at each likely level, and what the ends of
one become in the next is worked out side by side too, because they soon fall
in with a path already run (`Segment` in `static/exact-worker.js`, `inSegments`
in `static/draw.js`). It is the same sample as a single run gives, which
`tests/test_segments.py` checks against Python. The growth stays exponential.

What did not help: flipping loops of arrows (Evertz, Lana and Marcu), which
keeps the measure. The flat region is nearly always tied to the boundary by
some cluster, and at n = 256, Δ = -3 its level changed 3 times in 2000 steps.
It would not have been exact either, as nothing says when to stop.

**As a surface.** "show as a surface" lays the flat picture, in whatever colours
it has, over the heights, or over the fluctuations or the mean if it shows
those (`static/surface.js`, WebGL). From straight above it is the flat picture,
and a test compares the two. Links carry its angles, and the .png is as seen.

**On the graphics card.** From n = 256 the page also gives a CFTP sample to
the graphics card, through WebGPU (`static/gpu-worker.js`), while the cores
work on it, and shows whichever is done first; the corner of the picture says
which. The program is `_bits.c` again, integers only, with the same random
numbers, so the samples are the same, and `tests/test_gpu.py` compares them on
Chrome's emulated card. An invocation takes a row, and a workgroup a band of
them for eight sweeps at a time. Without WebGPU, or if anything goes wrong
there, the cores do it as before. How much faster it is on a real card has not
been measured.

**The sequential method** has its backward pass in `wasm/sequential.c`, and
walks only the rows that fit under the one above, a few thousand of 184756.

On the page, two cores, including the drawing:

| | before | now |
|---|---|---|
| Δ = 0, n = 512 | 0.98 s | 0.06 s |
| Δ = 0, average of 300 at n = 200 | 17.9 s | 0.55 s |
| sequential, n = 20, first sample | 1.4 s | 0.47 s |
| sequential, n = 20, average of 200 | 6.2 s | 0.13 s |
| live chain at n = 400, sweeps per second | 185 | 1200 |

**Exact values.** The numbers beside the sliders can be typed over: weights
from 0.01 to 20, and n up to 4096. At Δ = 0 shuffling draws that, sixteen
million vertices, in two or three seconds, and 2048 in half a second; beyond 2048
there are single samples at Δ = 0 and the live chain only;
coupling from the past is offered up to 1024. "set Δ" scales c1 and c2 together
to any Δ the other weights allow. An SVG of a raster view is made from the
raster on the screen, as rectangles up to n = 512 and as an image above.

**The stochastic model, averaged.** Its averages, variance and cross sections
come from the same buttons. A check against theory
(`experiments/kpz_corner.js`), at b1 = 0.8, b2 = 0.2, for the height at the top right
corner of the picture: its mean over n is 0.386, 0.367, 0.355, 0.347 at
n = 50, 100, 200, 400, with limit (sqrt(1 - b2) - sqrt(1 - b1))^2 / (b1 - b2)
= 1/3 (Borodin, Corwin and Gorin), and its standard deviation grows with
exponents 0.32, 0.28, 0.32 per doubling, where 1/3 is expected.

**Histograms.** Under an average, the samples' own values are plotted: the
number of c vertices, the height at the centre, the mean of all heights inside
the square, the length of the frozen
stretch along the diagonal from the top left corner, and in the stochastic
model the height at the top right corner. The last two are drawn with a normal
curve and the Tracy-Widom (GUE) curve, both at the samples' mean and standard
deviation, so only the shape is compared. The curve is computed in
`experiments/tracy_widom.py`. The limit is a theorem for the edge at Δ = 0
(Johansson) and for the stochastic corner (Borodin, Corwin and Gorin); at
other Δ the page draws the curve and claims nothing. Convergence is slow: with
2000 samples the skewness is -0.204 ± 0.055 at the Δ = 0 edge, n = 200, and
-0.134 ± 0.055 at the stochastic corner, n = 150, against -0.224 in the limit.
Both are among the examples and take 1.3 s and 1.2 s on two cores.

**GUE corners.** With domain walls, the k-th row of heights in from a side goes
down at exactly k steps, near where the arctic curve touches that side. V. Gorin
and K. Liechty (arXiv:2310.12735) proved that for every Δ < 1 these positions,
centred and over a constant times √n, tend to the eigenvalues of the corners of
one GUE matrix. An average counts them for k = 1 to 5 over all samples and all
four sides, which have the same law, and the histogram draws the density of an
eigenvalue of a k × k GUE matrix over them, at the counts' own mean and standard
deviation. Two things are left to compare besides the shape: the mean with the
point where the arctic curve touches, and the variance, which should be k times
that of line 1. At Δ = 1/2 and n = 100, 2000 samples give 1.86, 2.67, 3.45 and
4.20 for k = 2 to 5, and the k separate bumps are plain to see. "save GUE corners
counts" has the numbers.

**Covariance with the centre.** An average also adds up the height at every site
times that at the centre, and shows the covariance as a view and, among the
histograms, as means over rings against the logarithm of the distance. Near the
centre, where the height is flat, its fluctuations for -1 <= Δ < 1 are expected to
be those of a Gaussian free field, whose covariance falls by 1/(π arccos Δ) for
every factor e of distance. (That is 2K/π² with K = π/(2 arccos Δ), the Luttinger
parameter of the XXZ chain, put together here rather than quoted; for domain walls
the coupling is expected to vary with the slope, so this is for the centre only.
See Granet, Budzynski, Dubail and Jacobsen, arXiv:1807.07927, and for these
correlations Belov and Reshetikhin, arXiv:2012.05182.) From distance 3 to n/8:

| Δ | n | samples | measured | 1/(π arccos Δ) |
|---|---|---|---|---|
| 1/2 | 128 | 4000 in runs | 0.305 | 0.304 |
| 0 | 200 | 8000 | 0.199 | 0.203 |
| -1/2 | 128 | 4000 in runs | 0.153 | 0.152 |

No error is given for the measured slope: the rings are strongly correlated.

**How it grows with n.** Under an average, this button draws as many samples at
up to six smaller sizes, each 1/√2 of the one before and at least 12, with the
same weights and with seeds that follow the average's, and fits the growth of the
standard deviation of whichever quantity the histogram shows. Smaller sizes are
quick, so it takes no longer than the average did. At Δ = 0, n = 26 to 200 with
2000 samples each, two and a half seconds on two cores give a power 0.324 ± 0.009
for the frozen edge, where 1/3 is the limit, and 0.512 ± 0.009 for line 1 at the
sides, where it is 1/2; the stochastic corner at b = 0.8, 0.2 gives 0.314 ± 0.009,
where it is 1/3. The errors are of the sampling alone: at sizes like these the
power is still on its way to its limit, more so for lines further in (0.531 for
line 5). With domain walls the centre is fitted as a variance against log n,
where the same constant is expected. A
link carries it as `growth=1`.

**Exact samples in runs.** An average of independent exact samples begins a new
coupling from the past for each. But the loop moves of the approximate sampler,
and single flips, keep the law. Begun at an exact sample they lead to others that
have exactly the right law too, for a few steps each: so "exact, in runs" draws a
run of up to 50 samples from each exact one, some n^(4/3) sweeps apart (at least
12 runs, if there are 12 samples). 1000 samples at n = 100, Δ = -1 take 3.3 s
instead of 70 s in one worker; one more sample at n = 128 takes 1.8 ms and not
48 ms. `exact_run` in Python draws the same runs.

The samples of one run are not independent, and the page does not treat them as if
they were. Errors are found by leaving out one run at a time, and it says how many
independent samples they are worth for the mean of what is shown: for the case
above some 590 for the number of c vertices, 500 for the frozen edge, 320 for the
height at the centre, which forgets slowest. Means are unbiased as always; for the
variance the square of the mean is taken from pairs of samples in different runs
only, so that it is unbiased too. It is not offered at Δ = 0, where shuffling a new
sample is faster; it is for boundaries typed in as well. `tests/test_runs.py` compares three samples of each of 15,000
runs with the 42 configurations at n = 4, and looks for any drift in twenty steps
from 2500 exact samples at n = 40.

**Averages of approximate samples.** With "approximate" chosen instead, an
average is over samples of the kind above, which are not exact, and it says so
everywhere. It is for Δ from 1/2 to 0.9, where there are no exact ones, and for n
so large that not even a dozen exact samples can be had. The systematic errors
listed above do not average away.

**Examples.** The list at the top of the panel holds ordinary links, in
`static/index.html`; a test opens each. "copy link" also carries the view, the
arctic curve, the cross section and the histogram (`view`, `arctic`,
`section`, `histogram`, `surface`, `growth`), which are not
part of the picture, so the links inside exported files leave them out.

**Reading numbers.** The pointer shows the vertex type and nearest height, and
after an average the c density, mean and standard deviation there, indexed as
in the exported tables. "show a cross section" plots the height along a row, a
column or a diagonal, with the mean and two standard deviations of a single
sample after an average, and saves it as text. "save every sample (.npy)" gives
all the heights of an average as one array, `numpy.load(f)[k, i, j]`, up to
1 GB; the samples are drawn again from their seeds.

After editing any of the C, run `wasm/build.sh` (clang and wasm-ld) and raise
`LOCAL_VERSION` in `static/draw.js`. A test fails if the build is stale.

**`GET /api/config`** — authoritative client-facing constants.
```json
{"ok": true, "max_exact_n": 14, "max_cftp_n": 250, "max_free_fermion_n": 512,
 "sweep_threads": 1}
```

`sweep_threads` is how many threads the CFTP sweep uses on this host: two,
or one where a container's CPU quota would make a second one a loss. Set
`VERTSIX_THREADS` to override it. It never affects a sample.

**`POST /api/init`** — build a sampler and open a session.
Body: `n`, and any of `a1 a2 b1 b2 c_up c_down` (default 1.0), optional `seed`.
Returns `session_id`, `max_exact_n`, `exact_available`, `device`,
`using_torch`, `using_gpu`, and a `frame`.

`using_gpu` is derived from the device actually in use. `using_torch` only
reports that the optional torch backend imported; torch on a CPU-only host
is `using_torch: true` with `using_gpu: false`. The deployed instance runs
neither — `requirements.txt` is CPU-only by design, and live sampling
happens in the browser.

**`POST /api/step`** — advance a session's chain.
Body: `session_id` (**required**), `sweeps`.
Rejects with `400` if `session_id` is missing/expired, or if
`n^2 * sweeps` exceeds the per-request work budget — the endpoint runs
synchronously on a single worker, so an unbounded request would stall the
whole server. The error names a sweep count that will work.

**`POST /api/stochastic`** — the stochastic six-vertex model with step
initial condition and free exit. Body: `n`, `b1`, `b2`, optional `seed`.
Synchronous, because the vertex weights are conditional probabilities and a
configuration is generated in one sweep: exact, `O(n^2)`, no Markov chain
(`n=300` in about 40 ms). `b1` and `b2` must lie strictly in `(0,1)` -- they
are probabilities, not Boltzmann weights, and out-of-range values are refused.
Its anisotropy is `(b1+b2)/(2 sqrt(b1 b2)) >= 1` by AM-GM, so this covers the
ferroelectric regime, which is the hardest one under DWBC.

**`POST /api/exact/start`** — begin exact sampling; returns `job_id`
immediately. Long computations must not sit on an open HTTP request.
Returns `429` if `_MAX_CONCURRENT_JOBS` are already running.

**`POST /api/domain/start`** — exact sampling on a general
Gorin–Kenyon domain (arXiv:2408.14446 §2.1): the DWBC square with blocks
removed. Body: `n`, the six weights, optional `seed`, plus `x_cuts` and
`y_cuts` (two interior cut positions each) and `I` (a 3×3 array of 0/1
saying which blocks are kept). Returns `job_id`; poll
`/api/exact/status/<job_id>` as for `/api/exact/start`, and the frame
carries an extra `domain_b64` mask of `n²` bytes marking which cells belong
to the region.

`n` must lie in `6..160` here (CFTP on a general domain is the `~n^4` path,
and the mask makes each sweep dearer than on the square); `/api/exact/start`
allows `4..250` (`4..512` on `c1c2 = a1a2 + b1b2`) and `/api/stochastic`
`4..512`.

Fixed at `k = l = 3`, which is where Gorin suggested starting: the awkward
part for general `k` and `l` is the interface, not the algorithm. Rejections
are specific and up-front — a non-convex `I`, cuts that are not strictly
increasing, weights outside the monotone region where no exact method
exists, and in particular a domain that carries **no configuration at all**.
That last one matters: roughly half of the convex patterns are empty, and
whether a given one is depends on the cut positions as well as on `I`, so
the server decides it in one relaxation pass rather than letting CFTP spin
forever.

**`GET /api/exact/status/<job_id>`** — poll. `status` is
`running` | `done` | `error`. On `done` the body carries `frame` and `info`
(`info.method` is `exact-sequential` or `cftp`). Jobs stuck in `running`
past a watchdog threshold are reaped and reported as `error`.

### Reproducibility

Every sampling endpoint accepts an optional integer `seed`. Fixing it makes a
sample reproducible: the same seed, `n` and weights give the same
configuration, which is what lets someone else regenerate a figure. The UI has
a seed box; leaving it blank draws a random one, which the server reports as
`info.seed`. The page shows it, and every text and SVG export records it with
the weights and method of the picture itself, not of the sliders.

### Out-of-range values are rejected, not clamped

`n` and `sweeps` outside their supported ranges return `400` rather than
being silently adjusted. Quietly running 500 sweeps for a request that asked
for 9999 -- as this did previously -- leaves the caller believing the chain
is far more equilibrated than it is, which is the same silent-wrong-data
failure as a picture labelled with parameters it was not drawn from.

### Breaking changes

Two changes to `/api/init` and `/api/step` will break older scripts:

* **`/api/step` now requires `session_id`.** State used to be a single
  module-level sampler shared by every caller, so two clients clobbered each
  other and `/api/step` could return the *other* client's model. Sessions are
  scoped, TTL-bounded, and capped.
* **`/api/init` no longer returns `is_symmetric_regime`.** It tested
  `a1=a2=b1=b2=1` — the superseded CFTP criterion, which ignored `c1,c2` and
  matched no decision the server actually makes. `/api/exact/status` also
  hardcoded it to `true`, so the two endpoints contradicted each other for
  identical weights. Use `exact_available` instead.

## Convention correction (important)

The face labels `b` and `c` were previously swapped relative to the standard
six-vertex convention. Three independent checks establish this:

* the single DWBC configuration at `N = 1` is a `c`-vertex in the standard
  convention; this code classified it as `b1`;
* the conserved count under DWBC sits on the `c`-types in the standard
  convention (minimum `c`-count is `n`, attained by exactly `n!`
  configurations, the permutation matrices); this code had it on the
  `b`-types;
* the Izergin-Korepin determinant for DWBC -- validated here by reproducing
  the ASM numbers 1, 2, 7, 42, 429, 7436, 218348 at the ice point -- matched
  this code's partition function only with `b` and `c` exchanged.

This was not cosmetic. The monotone region derived by hand read
`b1b2 >= a1a2` and `b1b2 >= c1c2` in the old labels. In standard labels the
same theorem reads

    c1c2 >= a1a2   and   c1c2 >= b1b2

which is the *antiferroelectric-favouring* direction. So the earlier claim
that the region "never reaches the antiferroelectric phase" was exactly
backwards: `Delta = -3` (`a = b = 1`, `c = sqrt(8)`, Figure 17 bottom of
arXiv:2309.12495) lies **inside** the region and is exactly samplable by
CFTP -- measured, `n = 80` in 52 seconds with zero monotonicity violations.

The labels are now corrected in all four engines (`sampler.py`, `exact.py`,
`cftp_exact.py`, `static/sixvertex.js`) and in the test classifier. This is a
breaking change: a given set of slider values means something different than
it did before.

## Performance of exact sampling

CFTP cost scales as `n^4` **while `Delta` stays above about `-5`**: sweeps to
coalescence grow like `n^2`, and each sweep touches `O(n^2)` sites. Below
that, `Delta` becomes the dominant factor and the `n^4` picture stops being
the whole story. Median sweeps to coalescence, `a = b = 1` with `c` set from
`Delta`:

| | `+0.5` | `-3` | `-6` | `-10` | `-15` | `-20` |
|---|---|---|---|---|---|---|
| `n=10` | 64 | 64 | 256 | 512 | 4096 | 4096 |
| `n=16` | 256 | 256 | 1024 | 2048 | 16384 | `>2^16` |
| `n=24` | 2048 | 1024 | 4096 | `>2^16` | `>2^16` | `>2^16` |

The two compound: `n=24` at `Delta=-10` already exceeds a budget that `n=96`
meets at `Delta=0`. This is a cost, not a correctness limit -- the region is
still the region -- but deep in the antiferroelectric phase the sampler can
exhaust its doubling budget and report that it did not coalesce.

Three optimisations, all found by profiling rather than guesswork:

1. **Packed-bit weight lookup.** The face classifier was a chain of six
   full-array `np.where` calls invoked 32 times per sweep -- 79% of runtime.
   Packing `(l,t,b,r)` into a 4-bit index and taking from a 16-entry table
   replaces it with one gather.

2. **Restriction to the active colour class.** Each sweep updates one colour,
   so three quarters of every array the classifier touched was discarded
   immediately. Per-sweep cost at `n=200` fell from 14.4 ms to 0.51 ms.

3. **Compiled sweep**, in four tiers. All four produce **bit-for-bit
   identical output** -- the same random values are consumed at the same
   positions, so they are the same computation rather than an approximation,
   and the suite checks that at whole-sample, per-sweep and random-stream
   level. Any seed on record reproduces its sample whichever tier runs.

   1. **Vectorised driver** (`sixvertex/_sweep2.c`), the default where a
      compiler exists. It runs the entire CFTP loop in C rather than one
      sweep at a time, and rests on three observations:

      - At a flippable site all four von Neumann neighbours equal some `v`,
        so each diagonal is forced to `v+-1` and `p_up` depends on just four
        sign bits -- **sixteen possible values**, tabulated once per weight
        table. That replaces eight table lookups, eight multiplications and
        thirty-two comparisons per site with four comparisons and one load.
      - Storing the grid **split by column parity** makes every neighbour
        access unit stride, which lets the update run **four sites per
        instruction** under AVX2. This is exact rather than close: a scan
        performs only equality and ordering comparisons on heights and
        `v+-1` on small integers, none of which round. All the rounding is
        in the sixteen-entry table, which is scalar.
      - Once the two chains agree they stay equal, so the **second chain is
        dropped** for the rest of the run.
      - All four colour classes are done inside a **four-row window** rather
        than four passes over the grid, with the odd rows trailing the even
        ones by exactly one row -- which reproduces the class order exactly.
        Worth 1.08x at `n=64` rising to 1.15x at `n=192`.

      - Each sweep's **PCG64 seed is derived in C too**, reimplementing
        numpy's `SeedSequence` mixing. Through numpy that cost 7.15 us per
        sweep -- 20% of a run at `n=128` -- and profiling showed almost none
        of it was the arithmetic: numpy builds a `SeedSequence` and a
        `PCG64` object per sweep, down to an `RLock` and an `errstate`
        context manager each time. In C it is 0.03 us, a 269x difference.

      Throughout, the randomness is still numpy's own PCG64 stream, which is
      what keeps every recorded seed reproducing its sample. `SeedSequence`
      is stream-stable by numpy's documentation, and a test pins the C
      derivation against numpy's across a spread of seeds, so a change there
      would fail loudly rather than drift.
   2. **numba**, if installed (`pip install vertsix[fast]`).
   3. **C** (`sixvertex/_sweep.c`), a direct transcription of one sweep,
      needing only a compiler. Compiled on first use into a hash-keyed cache
      and loaded with ctypes -- no build step, no wheels, nothing that can
      stop the package importing.
   4. **numpy**, always available, and the reference the other three are
      checked against.

End to end through `cftp_sample` at `Delta = -1`, from
`python3 experiments/bench_sweep.py`, on a two-core container with an
Intel Xeon at 2.30 GHz with AVX-512:

| `n` | sweeps | numpy | numba | C | vectorised | vs C | vs numpy |
|---|---|---|---|---|---|---|---|
| 16 | 256 | 0.25 s | 0.01 s | 0.01 s | 0.00 s | 4.8x | -- |
| 32 | 1024 | 1.08 s | 0.06 s | 0.08 s | 0.01 s | 7.1x | -- |
| 64 | 10240 | 6.80 s | 0.86 s | 1.21 s | 0.09 s | 13.1x | 76x |
| 128 | 40960 | 49.99 s | 13.09 s | 17.76 s | 0.79 s | 22.4x | 63x |

An earlier run of the same script, on an earlier container, put the
vectorised column at 0.06 s and 0.62 s, i.e. 19.7x and 29.6x over the C
tier. That is not reproducible here, and the reason is not known: checking
out the exact commit that produced it and re-running gives 0.095 s at
`n=64`, the same as the current code, and its numpy, numba and C columns
reproduce to within 2% (6.80 s against 6.80 s, 49.99 against 50.86). So the
difference is not a change in this repository -- it was verified by
bisection not to be -- but something about the machine that moves the
vectorised tier by 1.4x while leaving the other three alone. The obvious
candidates were ruled out: the box is idle, the clock is fixed at 2.30 GHz,
its two CPUs are separate physical cores rather than hyperthreads, and 40
repetitions show no warm-up ramp.

**The cause is now known: cross-process variance on this host is 1.83x and
bimodal.** The same measurement at `n=512`, run in eight separate processes,
gave 403, 253, 221, 403, 399, 400, 399 and 395 us per sweep -- two modes, not
a spread. Within one process the same measurement repeats to 1.03%. So a
figure recorded in one process is a coin flip between the modes, which is
exactly the shape of the discrepancy: the 0.06 s recorded for the vectorised
column was a process that landed in the fast mode, and today's 0.09 s is one
that did not. The other three columns run long enough to average over
whatever varies.

Two attempts to pin the fast mode both failed, and are recorded so nobody
repeats them: aligning the driver's buffers to 2 MiB narrowed the spread from
1.83x to 1.25x but settled on the *slower* mode (302-377 us), and adding
`MADV_HUGEPAGE` made it almost perfectly consistent (362-375 us, 1.03x) and
consistently slow. Huge pages are a pessimisation here. Both changes were
reverted.

Two further measurements make the old figure doubtful rather than merely
unreproducible. First, the scan kernel itself is unchanged: a fixed number
of sweeps through `_csweep2.run` on two threads takes 0.041 s at `n=128` and
0.025 s at `n=256` here, against 0.042 s and 0.028 s on the old container.
Second, 99% of the end-to-end time at `n=64` is inside one `run` call --
91.1 ms of 91.6 ms, with 0.3 ms building the seed schedule and 0.3 ms of
everything else -- so there is no per-call or Python-side overhead for the
difference to hide in. An unchanged kernel and an unchanged sweep count
cannot produce a 1.4x change in end-to-end time, which means the old 0.06 s
is not consistent with the old container's own kernel timings either. It was
most likely taken under conditions that were not recorded and cannot now be
reconstructed. The table above is what this hardware does today, and it was
taken with the build warmed in a separate process.

These are end-to-end, not per-sweep, and that distinction has earned its
place twice. A micro-benchmark that reuses one random field drives `H` to a
near-fixed point where almost nothing flips, and one taken from the frozen
start sees a 1% active fraction where a real run has 14-40%. Both made a
change look worthwhile that measured as nothing once fixed -- a lagged
wavefront over the colour classes "gained" 1.5x and actually gained 0.98x.
`_sweep2.c` records what was tried and rejected alongside what works.

Two more traps, both about *how* the timing is taken rather than what is
timed, and both of which produced a confident and completely wrong diagnosis
before being caught:

- **Never time a run that just compiled.** The loader caches the built object
  by source hash, so an edited file compiles on first use and an unedited one
  loads from cache. Timing straight afterwards makes the freshly compiled
  variant look about 40% slower -- which means *every* edit appears to be a
  regression and the pristine file always appears fastest. This invented a
  1.5x "regression" from a thread clamp, a 1.36x cost for a dead no-op the
  compiler folds away, and a whole story about the hot loops being
  alignment-fragile. With the cache cleared for both sides, or warmed for
  both, every one of those differences vanished. Build in a separate process,
  then measure.
- **Absolute numbers do not carry between containers, and barely between
  hours.** The same unmodified code measured 0.060 s and 0.095 s at `n=64` on
  two different containers, and the gap survived every attempt to attribute it
  to the code. Compare variants alternately, within minutes, on one machine;
  never a number taken now against one written down earlier.

**Threading is on by default**, with two threads: 39.8 -> 22.8 us per sweep at
`n=128`, 76.8 -> 41.8 at `n=192`. The threaded path also fuses the four colour
classes into two passes over the rows -- classes 0 and 1 share the even rows,
2 and 3 the odd ones, and neither pair needs a barrier between its members. Serial and threaded take *different*
traversals in C -- windowed when serial, row-split class-by-class when
threaded, because the window cannot be divided across threads -- so a test
pins the two against each other rather than assuming they agree.

A thread count above the machine's core count is clamped down to it. The row split does divide more than two ways,
but each of its two passes ends at a barrier, so an oversubscribed run spends
every pass waiting for a descheduled thread: on two cores at `n=256`, 512
sweeps took 26.9 ms on two threads and 89.2 ms on eight before the clamp, and
27.8 ms after it. The sample is bit-identical at any thread count, clamped or
not, and a test checks that with 64 threads on a two-core machine.

Getting any gain from threading took four wrong turns, all recorded in
`_sweep2.c`:

- it looked like a loss while the random fill was still a serial LCG, which
  is latency-bound on its own dependent multiply and leaves a second thread
  nothing to do;
- the OpenMP barriers were blamed (they cost 0.42 us);
- numpy's OpenBLAS spin-wait was blamed (it was not the cause);
- the obvious split, one chain per thread, scaled only 1.18x, because each
  thread filled half the random field and then scanned a whole chain, so it
  had to pull the other half across cores. Splitting by *rows* instead means
  a thread reads back only the field it wrote: handing each thread the half
  the other one scans costs 24.6 -> 28.1 us at `n=128` and 42.7 -> 56.5 at
  `n=192`, which is that transfer, measured directly.

4. **Adaptive starting window**, now a function of the weights and not only
   of `n`, because the coalescence time is. The doubling multiplies `T` by two
   until the chains meet, so total work is about twice the first `T` that
   works; the only lever is the quality of the first guess, since a factor of
   two is already the optimal growth rate.

   The quantity to estimate is the smallest `T` the doubling accepts, which is
   *not* the forward coalescence time -- a run of length `s` uses the **last**
   `s` random fields, not the first `s`, so watching the chains meet partway
   through a long run tells you nothing about whether a short run would have
   coalesced. So it was measured by doing what `cftp_sample` does: try 8, 16,
   32, ... and record the first `T` that works, over five seeds a point.

   | `T*/n^2`, median of 5 seeds | n=32 | n=48 | n=64 | n=96 | n=128 | n=160 |
   |---|---|---|---|---|---|---|
   | Δ = 0 | | | 1.00 | 1.78 | 1.00 | |
   | Δ = −1 | | | 1.00 | 1.78 | 2.00 | |
   | Δ = −2 | | | 1.00 | 1.78 | 2.00 | |
   | Δ = −2.5 | 2.00 | 1.78 | 2.00 | 1.78 | 2.00 | 2.56 |
   | Δ = −3 | 2.00 | 1.78 | 2.00 | 3.56 | **8.00** | **10.24** |
   | Δ = −4 | 2.00 | 3.56 | **16.00** | **28.44** | | |

   For `Δ >= -2` every one of sixty runs had `T* <= 2n^2`, with no trend in
   `n`, so the window is `2.5n^2` -- a 25% margin, and deliberately *not*
   rounded up to a power of two, since the doubling sequence does not need
   powers of two and the rounding alone wastes up to 2x.

   Measured end to end: **1.42x to 1.60x fewer sweeps** for `Δ >= -2`,
   unchanged below it, identical samples throughout.

   **Below `Δ = -2` the window is wrong and is deliberately left alone.**
   `2.5n^2` undershoots from n=128 at `Δ = -3` and from n=64 at `Δ = -4`, and
   the doubling then costs about 1.75x what a correct guess would. The
   crossover was then characterised -- fitting
   `T* = 2n^2 max(1, (n/n_c)^α)` with `n_c = A exp(B/λ)`, `Δ = -cosh λ`, gives
   `A = 0.30`, `B = 9.75`, `α = 2.5` to within 1.25x on T*, and `B` against
   `π² = 9.8696` says `n_c` is tracking the correlation length, since
   `exp(-π²/λ)` is the nome in Baxter's antiferroelectric parametrisation.

   **And it does not help.** Scored against the measured per-seed `T*`, as
   expected sweeps relative to a perfect oracle:

   | window rule | × oracle |
   |---|---|
   | perfect oracle (unattainable: `T*` depends on the seed) | 1.00x |
   | best fixed window per (n, Δ), with hindsight | 1.21x |
   | the window in place | 1.68x |
   | the fitted model, used directly | 2.08x |
   | the fitted model, best variant found | 1.50x |

   The fitted model is *worse* than the crude window it would replace, because
   the cost is asymmetric: undershooting by a few percent buys a whole extra
   doubling, so a systematically high guess beats an accurate one. The ceiling
   is 1.39x and needs hindsight, because the binding constraint is that `T*`
   varies by 2-4x *across seeds* at fixed (n, Δ), which no function of n and Δ
   can predict. Δ is not the whole story either: these were all measured at
   `a1=a2=b1=b2=1`, where Δ fixes `c`.

   This affects efficiency only -- coalescence certifies the sample, so any
   window is exact, and a sample is independent of `T` once the chains have
   met. Verified directly: at `n=64` the windows 10240, 16384 and 1048576 all
   produce the identical configuration.

### What is left, and what the literature says cannot be

The per-sweep cost is finished: at `n=64`, 91.1 ms of a 91.6 ms sample is
inside one `run` call, so there is nothing left outside the kernel to recover.
That leaves the sweep count, and the two regimes are not in the same
situation.

In the **disordered phase** (`|Δ| < 1`), `T*` sits at about `2n²` and the
remaining headroom is the 1.68x-to-1.39x gap in the table above, i.e. roughly
1.2x, bounded by per-seed variance rather than by anything implementable.
Worth noting that rapid mixing of Glauber dynamics here is *conjectured* for
the whole disordered phase but proved only at the uniform point -- so `2n²`
being enough is an empirical fact about this sampler, not a theorem.

In the **antiferroelectric phase** (`Δ < -1`), the blow-up is not an
implementation defect and will not yield to one. Slow mixing of local dynamics
in the ordered phases is a theorem (Fahrbach-Randall, arXiv:1904.01495, which
also extends the known slow region in the antiferroelectric phase for free
boundary conditions), and Liu (arXiv:1809.02703) proves torpid mixing on `Z²`
for Glauber dynamics *and for the directed-loop algorithm*. That second result
matters most here: a loop or cluster update is the standard escape from a
slowly mixing local chain, and in this model it is provably not one. Both
results are for free or periodic boundaries rather than DWBC, so they do not
literally cover this sampler, but together with `n_c ~ exp(π²/λ)` tracking the
correlation length they say the obstruction is the phase transition itself.

So for `Δ < -1` at large `n`, nothing that updates configurations locally --
however well vectorised -- will do, and the two directions that remain both
leave CFTP behind:

- **Special loci where the model is exactly solvable without MCMC** -- done,
  and worth 200x. On the free-fermion locus `a1a2 + b1b2 = c1c2` (`Δ = 0`) the
  DWBC model corresponds to domino tilings of the Aztec diamond (Ferrari-Spohn,
  arXiv:cond-mat/0605406), which domino shuffling samples with no chain and no
  coalescence wait. `experiments/aztec_shuffle.c` does that and pushes the
  tiling forward to a height function; against the vectorised CFTP tier at
  `Δ = 0`:

  | `n` | CFTP | shuffling | |
  |---|---|---|---|
  | 64 | 0.082 s | 0.001 s | 60x |
  | 128 | 0.695 s | 0.012 s | 58x |
  | 256 | 8.18 s | 0.063 s | 130x |
  | 512 | 127.8 s | 0.470 s | 272x |

  The gap widens because shuffling is cubic in `n` and CFTP quartic, so this
  is the asymptotic gain and not a constant factor. `/api/exact` uses it when
  the weights qualify, reported as `method: aztec-shuffling`, and its size cap
  rises from 250 to 512 there -- the 250 is a CFTP cap, and at `n = 512` the
  two methods are 128 s and 0.6 s. Weights it cannot sample are still capped
  at 250. The measure is exact, not
  approximate: enumerating every tiling at `n = 2, 3, 4` shows the fibre
  fractions equal the Boltzmann probabilities to 0, 0 and 1.4e-17.

  It covers the whole symmetric curve `a^2 + b^2 = c^2`, not just `a = b`.
  Tilings weighted `x^(vertical dominoes)` turn out to come from a *constant*
  creation coin `p(vertical) = x^2/(1+x^2)` -- no weight propagation through
  the levels, because destruction removes two dominoes of one orientation and
  creation adds two, so the bookkeeping survives sliding. The push-forward of
  that measure is this model at `x = a/b`, exact to 1e-16 at four points
  tested, giving

      p(vertical) = a^2/c^2.

  At `a = b` that is the uniform measure, where a `c1` vertex answers to two
  domino patches and both `c` types carry `sqrt(2)`; dividing the multiplicity
  by `2^n` there leaves the classical 2-enumeration
  `sum over ASMs of 2^m = 2^(n(n-1)/2)`.

  Asymmetric weights are covered too, which costs nothing: under DWBC every
  configuration has `#a1 = #a2`, `#b1 = #b2` and `#c1 - #c2 = n`, so a
  configuration's weight is `A^α B^β C^γ` times a factor independent of the
  configuration, and the measure depends on `A = a1a2`, `B = b1b2`,
  `C = c1c2` alone. Splitting `a1 = 1/2, a2 = 2` moves no probability at all --
  checked, max discrepancy 0. So the condition is just `A + B = C` and the
  coin is `B/C`, and the whole `Δ = 0` locus goes through shuffling.
- **Integrability for the general case** -- which turns out to be blocked, and
  blocked in the same place. The idea is a sequential exact sampler: fix the
  configuration row by row from exact conditionals, no Markov chain and so no
  mixing time to be torpid. Following it through says precisely what would be
  needed, and the literature says none of it is available off the free-fermion
  point.

  After `k` rows are fixed, the rest is an `(n-k) × n` region whose top
  boundary carries an arbitrary arrow pattern `S`, so the conditional weights
  are `W(S)`, the partition function of that region. In algebraic Bethe ansatz
  terms `W(S)` is a *component* of the off-shell vector `B(x_1)...B(x_k)|0>`;
  DWBC is the one full contraction, and that is what Izergin-Korepin
  evaluates. Sampling needs the components, not the contraction, and the two
  are not the same problem.

  The nearest thing available is the partial domain wall partition function
  (Kostov; Foda-Wheeler, arXiv:1205.4400), an `n × n` or `N × N` determinant.
  But partial DWBC fixes the left and right boundaries inward and *sums over*
  the remaining boundary arrows, so the pDWPF is `Σ_S W(S)` -- the normaliser,
  not the terms. Summing is the easy direction.

  What a sequential sampler actually wants at each step is the top boundary
  fixed on a prefix and summed over the rest, i.e. boundary multi-point
  correlation functions at pDWBC. Only the one-point function is known
  explicitly (Pronko et al., arXiv:2108.06190), <q>limiting ourselves by the
  case of rational weights</q> -- and those rational weights have `Δ = 1` and
  <q>belong to the ferroelectric regime on the phase diagram</q>. For the
  trigonometric weights that `Δ < -1` requires, that paper records that
  <q>even finding a closed expression for the partition function in the case
  of pDWBC is still an open problem in general</q>, and that for general
  symmetric weights <q>it seems no general determinant formula for the
  partition function exists</q> beyond the free-fermion case.

  So the integrable route reaches exactly as far as domino shuffling does and
  stops at the same locus. Closing the gap would mean producing boundary
  multi-point correlations at pDWBC with trigonometric weights, a step past an
  open problem in integrability rather than an implementation. For `Δ < -1` at
  large `n`, monotone CFTP as implemented here is the state of the art, and
  its cost is a property of the model.

Through the server, `n=80` at `Delta=-3` completed in **6.0 s** with the
compiled sweep alone (16384 sweeps), against 52 s on the numpy path; with the
adaptive window it was **2.5 s** locally. On the vectorised tier the same
sample takes **0.17 s**.

Coalescence time is itself random and the spread is large: `n=80` runs with
identical settings have needed 8192, 16384 and 32768 sweeps. Two runs on the
deployed instance took 484 s and 982 s before the compiled sweep landed.

**Memory.** numba costs about 139 MB resident (llvmlite dominates). Measured
worst case for this app -- numba loaded, JIT warm, and the exact-sampler cache
full -- is 263 MB against the 512 MB free tier, leaving roughly 249 MB of
headroom. That is why it is a hard requirement for the deployed app rather
than an optional extra.

**GPU.** Not implemented. A port would be untestable in the environments
available here and undeployable on the current host, and shipping unverified
numerical code is exactly how the original CFTP weight bug survived for
months. The compiled CPU sweep above was taken instead because its output can
be checked against the numpy reference exactly.

## Tests

```bash
python3 tests/test_sampler.py        # no pytest needed
python3 -m pytest tests/ -v          # or with pytest
```

Every correctness test compares against **brute-force enumeration**, not
against the other sampler. That matters: this project has shipped two subtle
correctness bugs that survived for months precisely because the MCMC and
CFTP paths were validated against each other while sharing the same flawed
assumption. Cross-checking two implementations of the same mistake proves
nothing.

The suite also pins down a *non*-bug: under DWBC the differences
N(a1)-N(a2), N(b1)-N(b2), N(c1)-N(c2) are conserved, so swapping a1 and a2
leaves the distribution exactly unchanged. Naive "boost one weight and see
which vertex type grows" tests flag this as a wiring error. It isn't.

## Contributing

Issues and pull requests are welcome. Please include your `n`, weights,
and device (desktop/mobile) when filing a bug.

## License

MIT — see [LICENSE](LICENSE).
