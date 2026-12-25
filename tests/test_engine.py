"""The app's engine (engine/engine.c): the samples of the package, whatever the
processor's vectors and however many threads. Needs it built:
python tools/native.py --engine linux-x64"""
import pathlib
import platform
import struct
import subprocess
import sys

import numpy as np
import pytest

import sixvertex
from sixvertex.domains import domain_mask

ROOT = pathlib.Path(__file__).parent.parent
HERE = {"linux": "linux", "darwin": "mac", "win32": "win"}[sys.platform] + (
    "-arm64" if platform.machine().lower() in ("arm64", "aarch64") else "-x64")
FOLDER = ROOT / "build" / "engine" / HERE
EXE = ".exe" if sys.platform == "win32" else ""
CFTP, SHUFFLE, GROWN = range(3)
MAGIC = 0x36787476


def able():
    if not (FOLDER / f"engine-1{EXE}").exists():
        return []
    said = subprocess.run([FOLDER / f"engine-1{EXE}", "--level"], capture_output=True)
    return [v for v in (1, 3, 4) if v <= int(said.stdout)
            and (FOLDER / f"engine-{v}{EXE}").exists()]


pytestmark = pytest.mark.skipif(not able(), reason="the engine is not built")


class Engine:
    def __init__(self, level, threads):
        self.p = subprocess.Popen([FOLDER / f"engine-{level}{EXE}", str(threads)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def ask(self, method, n, w, seeds, program=6, run=0, steps=0, edges=(), first=8,
            most=1 << 18):
        products = (w["a1"] * w["a2"], w["b1"] * w["b2"], w["c1"] * w["c2"])
        data = struct.pack("<10I3d", MAGIC, method, n, program, len(seeds), run, steps,
                           len(edges) and len(edges) - 1, first, most, *products)
        for s in seeds:
            words = [s >> 32 * k & 0xffffffff for k in range(4)]
            data += struct.pack("<5I", max(1, (s.bit_length() + 31) // 32), *words)
        for k, e in enumerate(edges):
            data += np.asarray(e).astype(np.uint8 if k == 2 else "<i2").tobytes()
        self.p.stdin.write(data)
        self.p.stdin.flush()
        out, self.told, why = [], 0, None
        while True:
            kind, length = struct.unpack("<2I", self.p.stdout.read(8))
            body = self.p.stdout.read(length)
            if kind == 1:
                done, T, attempts = struct.unpack("<3d", body)
                assert 0 <= done <= T and attempts >= 1
                self.told += 1
            elif kind == 2:
                out.append(np.frombuffer(body[8:], "<i2").reshape(n + 1, n + 1))
            elif kind == 3:
                why = body.decode()
            else:
                assert (kind, length) == (4, 0)
                if why:
                    raise ValueError(why)
                return out

    def close(self):
        self.p.stdin.close()
        assert self.p.wait(10) == 0


def weights(b, c):
    return dict(a1=1.0, a2=1.0, b1=1.0, b2=b, c1=c, c2=c)


@pytest.fixture(params=[(v, t) for v in able() for t in (1, 2, 5, 12)],
                ids=lambda p: f"level{p[0]}-threads{p[1]}")
def engine(request):
    e = Engine(*request.param)
    yield e
    e.close()


def test_the_samples_are_those_of_the_package(engine):
    big = 2 ** 100 + 12345
    for n, w in ((20, weights(1, 1)), (65, weights(1.3, 1.7)), (130, weights(1, 1.2)),
                 (200, weights(.8, 1.5))):
        got = engine.ask(CFTP, n, w, [3, big])
        for H, s in zip(got, (3, big)):
            assert (H == sixvertex.bits_sample(n, w, s)[0]).all(), (n, s)
    w = weights(1, 2 ** .5)
    for H, s in zip(engine.ask(SHUFFLE, 301, w, [0, big]), (0, big)):
        assert (H == sixvertex.shuffle_sample(301, w, s)[0]).all()
    for n, w, program in ((64, weights(1, 1), 6), (150, weights(1.5, 1), 6),
                          (300, weights(1.2, 2), 2), (300, weights(1.2, 2), 5),
                          (420, weights(1.2, 1.7), 6), (513, weights(1, 1), 6)):
        H, = engine.ask(GROWN, n, w, [7], program=program)
        assert (H == sixvertex.grown_sample(n, w, 7, program=program)[0]).all(), (n, program)


def test_runs_boundaries_and_domains(engine):
    w = weights(1.1, 1.6)
    got = engine.ask(CFTP, 60, w, [5], run=4, steps=1)
    assert (np.array(got) == sixvertex.exact_run(60, w, 4, 5, steps=1)).all()
    n = 40
    mask = domain_mask([0, 14, 27, n], [0, 14, 27, n], [[1, 1, 1], [1, 1, 1], [1, 1, 0]])
    from sixvertex.bits import _pair
    lo, hi, fixed = _pair(n, None, mask)
    H, = engine.ask(CFTP, n, w, [5], edges=(lo, hi, fixed))
    want = sixvertex.bits_sample(n, w, 5, mask=mask)[0]
    there = np.zeros((n + 1, n + 1), bool)
    for a in (0, 1):
        for b in (0, 1):
            there[a:n + a, b:n + b] |= mask
    assert (H[there] == want[there]).all()


def test_it_says_what_it_cannot_do_and_goes_on(engine):
    w = weights(1, 3.6)
    with pytest.raises(ValueError, match="did not coalesce within 1024 sweeps"):
        engine.ask(CFTP, 60, w, [1], most=16)
    with pytest.raises(ValueError, match="cannot do these weights"):
        engine.ask(GROWN, 60, weights(1, 5), [1])
    H, = engine.ask(CFTP, 30, weights(1, 1), [2])
    assert (H == sixvertex.bits_sample(30, weights(1, 1), 2)[0]).all()
    engine.ask(CFTP, 200, weights(1, 2), [1])
    assert engine.told > 1


def test_nonsense_ends_it():
    e = Engine(able()[-1], 1)
    e.p.stdin.write(b"x" * 100)
    e.p.stdin.close()
    assert e.p.wait(10) == 2
