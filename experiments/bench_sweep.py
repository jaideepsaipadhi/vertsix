#!/usr/bin/env python3
"""Benchmark the sweep backends, end to end.

Quoting a speedup from a micro-benchmark of the kernel is how this file came
to exist. Timing _sweep() in a tight loop over five reused random fields on
one evolved state gave 49x at n=16 and 12x at n=64 for C over numpy; the same
comparison through cftp_sample gives 13x and 5.2x. The kernel loop is
cache-hot and reuses its fields, where the real loop allocates a fresh
(n+1)^2 field every iteration and runs two chains that are far apart. The
in-situ cost per sweep at n=64 is ~51us against the 22us the micro-benchmark
reported.

So the numbers quoted in cftp_exact.py are the end-to-end ones this script
produces, because they are what a caller experiences.

    python3 experiments/bench_sweep.py [--sizes 16,32,64] [--delta -1.0]

Each backend is forced by disabling the tiers above it, so every one runs the
identical code path a user would get. Any tier added to cftp_exact must be
added to only() as well -- otherwise it silently shadows the tier being
measured and the script reports a backend against itself.

Two cautions if you edit the C and then run this to see what changed:

1. The first use of an edited source compiles it; the loader caches by source
   hash, so an unedited file loads instead. Timing a run that just compiled
   reads about 40% slow, which makes every edit look like a regression and the
   unedited file look fastest. Warm the build in a separate process first.
2. Absolute timings on a small shared machine drift by about 2x over hours.
   Compare variants alternately within minutes of each other, never a number
   taken now against one written down earlier.
"""
from __future__ import annotations

import argparse
import contextlib
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from experiments.mixing import weights_for_delta          # noqa: E402


@contextlib.contextmanager
def only(backend):
    """cftp_exact with just `backend` enabled, restored afterwards.

    Flags are swapped rather than the module reloaded. importlib.reload
    rebinds every function to a new object while sixvertex/__init__.py keeps
    the old one, which breaks `sixvertex.cftp_sample is
    cftp_exact.cftp_sample` elsewhere -- it cost a suite failure a thousand
    lines from its cause before this was written the other way.
    """
    import sixvertex.cftp_exact as m
    saved = (m._HAS_NUMBA, m._csweep, m._csweep2)
    try:
        if backend != "numba":
            m._HAS_NUMBA = False
        if backend != "c":
            m._csweep = None
        if backend != "c2":
            m._csweep2 = None
        yield m
    finally:
        m._HAS_NUMBA, m._csweep, m._csweep2 = saved


def run(n, w, seed, backend):
    with only(backend) as m:
        if backend == "c" and (m._csweep is None or not m._csweep.available()):
            return None, None
        if backend == "c2" and (m._csweep2 is None
                                or not m._csweep2.available()):
            return None, None
        if backend == "numba" and not m._HAS_NUMBA:
            return None, None
        # One throwaway call so a JIT compile or a C build is not timed.
        m.cftp_sample(8, w, master_seed=seed)
        t0 = time.perf_counter()
        H, info = m.cftp_sample(n, w, master_seed=seed)
        return time.perf_counter() - t0, (H, info)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="16,32,64")
    ap.add_argument("--delta", type=float, default=-1.0)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    w = weights_for_delta(args.delta)
    sizes = [int(s) for s in args.sizes.split(",")]

    print(f"end-to-end cftp_sample, Delta={args.delta}, seed={args.seed}")
    print(f"{'n':>5} {'sweeps':>8} {'numpy':>9} {'numba':>9} {'C':>9} "
          f"{'C/vec':>9} {'vec vs C':>10} {'identical':>10}")
    for n in sizes:
        out = {}
        for backend in ("numpy", "numba", "c", "c2"):
            el, res = run(n, w, args.seed, backend)
            out[backend] = (el, res)

        ref = out["numpy"][1]
        same = all(
            res is None or (np.array_equal(res[0], ref[0])
                            and res[1]["sweeps"] == ref[1]["sweeps"])
            for _, res in out.values())

        def fmt(b):
            el = out[b][0]
            return f"{el:7.2f}s" if el is not None else "      --"

        tc, t2 = out["c"][0], out["c2"][0]
        ratio = f"{tc / t2:8.1f}x" if (tc and t2) else "      --"
        print(f"{n:5d} {ref[1]['sweeps']:8d} {fmt('numpy'):>9} "
              f"{fmt('numba'):>9} {fmt('c'):>9} {fmt('c2'):>9} "
              f"{ratio:>10} {str(same):>10}")

    print("\nidentical compares the SAMPLE and the sweep count across "
          "backends;\nevery tier is bit-for-bit the same computation, so "
          "anything but True is a bug.")


if __name__ == "__main__":
    main()
