"""Optional C accelerator for the CFTP sweep.

Why this exists rather than relying on numba. The compiled sweep was worth
16x at n=128 and 76x at n=40, but it lived behind `pip install vertsix[fast]`
and numba is a heavy, version-sensitive dependency. In practice it is usually
absent -- it was absent in the environment this module was written in -- so
most runs got the numpy path and the project's own
test_compiled_sweep_matches_numpy_exactly SKIPPED, leaving the fast path's
correctness contract unenforced exactly when it was being relied on.

A C file plus the compiler that is already on nearly every machine removes the
dependency. There is no build-system change and no wheel to publish: the
source ships with the package and is compiled on first use into a cache keyed
by its own hash, the compiler, and the platform. If anything at all goes wrong
-- no compiler, read-only filesystem, unknown platform -- `available()` is
False and cftp_exact falls back to numpy. Nothing here can make the package
fail to import.

The flags are part of the correctness contract, not a tuning choice.
-ffp-contract=off is mandatory: gcc's default is free to fuse the final
multiply of wu with the wu + wd addition into an FMA, rounding once where the
reference rounds twice, which breaks bit-identity on precisely the
configurations where the two branches are close. -ffast-math is never used
for the same reason. -march=native is safe only because the artifact is
cached per machine, and the cache key includes the platform.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import pathlib
import subprocess
import sys
import sysconfig
import tempfile

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
_SOURCE = _HERE / "_sweep.c"

# Mandatory first; the tuning flags follow and may be dropped on retry.
_REQUIRED_FLAGS = ["-O3", "-ffp-contract=off", "-fPIC", "-shared"]
_TUNING_FLAGS = ["-march=native", "-funroll-loops"]

_lib = None
_status = "not attempted"


def _cache_dir() -> pathlib.Path:
    env = os.environ.get("VERTSIX_CACHE_DIR")
    if env:
        return pathlib.Path(env)
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(
        os.path.expanduser("~"), ".cache")
    return pathlib.Path(base) / "vertsix"


def _artifact_name(flags) -> str:
    """Cache key: source text, compiler identity, flags, platform, Python ABI.

    Keying on the source TEXT rather than its mtime means editing _sweep.c
    rebuilds, and that two checkouts cannot share a stale object.
    """
    h = hashlib.sha256()
    h.update(_SOURCE.read_bytes())
    h.update(b"\0".join(f.encode() for f in flags))
    h.update(_compiler().encode())
    h.update(sysconfig.get_platform().encode())
    h.update(sys.version.encode())
    return f"sixvertex_sweep_{h.hexdigest()[:16]}{_suffix()}"


def _suffix() -> str:
    return ".dll" if sys.platform == "win32" else (
        ".dylib" if sys.platform == "darwin" else ".so")


def _compiler() -> str:
    return os.environ.get("CC") or "cc"


def _try_build(flags, dest: pathlib.Path) -> tuple[bool, str]:
    cmd = [_compiler(), *flags, str(_SOURCE), "-o", str(dest), "-lm"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    if proc.returncode != 0:
        return False, (proc.stderr or proc.stdout or "").strip()[:400]
    return True, ""


def _build_and_load():
    """Compile if needed and load. Returns (lib_or_None, status_string)."""
    if not _SOURCE.exists():
        return None, f"source missing: {_SOURCE}"

    for flags in (_REQUIRED_FLAGS + _TUNING_FLAGS, _REQUIRED_FLAGS):
        name = _artifact_name(flags)
        for directory in (_cache_dir(), pathlib.Path(tempfile.gettempdir())):
            dest = directory / name
            if not dest.exists():
                try:
                    directory.mkdir(parents=True, exist_ok=True)
                except OSError:
                    continue
                # Build to a unique temp name and rename, so two processes
                # racing cannot load a half-written object.
                tmp = dest.with_name(dest.name + f".{os.getpid()}.tmp")
                ok, err = _try_build(flags, tmp)
                if not ok:
                    tmp.unlink(missing_ok=True)
                    last_err = err
                    break          # flag set is bad; try the next one
                try:
                    os.replace(tmp, dest)
                except OSError:
                    tmp.unlink(missing_ok=True)
                    continue       # try the next directory
            try:
                lib = ctypes.CDLL(str(dest))
            except OSError as exc:
                last_err = str(exc)
                continue
            lib.sixvertex_sweep.restype = None
            lib.sixvertex_sweep.argtypes = [
                ctypes.POINTER(ctypes.c_double),   # Hf
                ctypes.POINTER(ctypes.c_double),   # tbl
                ctypes.POINTER(ctypes.c_double),   # rf
                ctypes.POINTER(ctypes.c_longlong),  # idx
                ctypes.POINTER(ctypes.c_longlong),  # starts
                ctypes.c_longlong,                 # nclasses
                ctypes.c_longlong,                 # size
            ]
            return lib, f"built with {' '.join(flags)}"
    return None, locals().get("last_err", "no usable compiler or cache dir")


def available() -> bool:
    global _lib, _status
    if _lib is None and _status == "not attempted":
        try:
            _lib, _status = _build_and_load()
        except Exception as exc:            # never break import or sampling
            _lib, _status = None, f"{type(exc).__name__}: {exc}"
        if _lib is None and _status == "not attempted":
            _status = "unavailable"
    return _lib is not None


def status() -> str:
    available()
    return _status


def pack_colour_indices(colour_idx):
    """Flatten the per-class index arrays once, for reuse across sweeps.

    cftp_sample performs thousands of sweeps on one geometry, so the
    concatenation is hoisted out rather than redone every sweep.
    """
    arrays = [np.ascontiguousarray(a, dtype=np.int64) for a in colour_idx]
    starts = np.zeros(len(arrays) + 1, dtype=np.int64)
    starts[1:] = np.cumsum([a.size for a in arrays])
    flat = (np.concatenate(arrays) if arrays
            else np.zeros(0, dtype=np.int64))
    return np.ascontiguousarray(flat), starts


class Sweeper:
    """A prepared sweep over one geometry.

    cftp_sample runs thousands of sweeps on a fixed lattice, where only the
    random field changes. The first version of this binding rebuilt every
    ctypes argument on each call, and that marshalling -- not the loop -- was
    the whole cost at small n: 11us per sweep at n=16 against numba's 2us,
    for a kernel doing 225 sites of work. Holding the pointers that do not
    change turns the per-call cost into one pointer conversion.

    Everything the C side touches is retained on the instance. ctypes does not
    keep the owning arrays alive through a raw pointer, so dropping them would
    leave the kernel writing into freed memory.
    """

    __slots__ = ("_H", "_tbl", "_flat", "_starts", "_size",
                 "_pH", "_ptbl", "_pflat", "_pstarts", "_nclasses")

    def __init__(self, H, tbl, colour_idx, size):
        if not available():
            raise RuntimeError(
                f"the compiled sweep is unavailable ({status()}); use "
                f"cftp_exact._sweep instead")

        flat, starts = pack_colour_indices(colour_idx)
        tbl = np.ascontiguousarray(tbl, dtype=np.float64)
        if not H.flags.c_contiguous:
            raise ValueError("H must be C-contiguous")

        # Held so the buffers outlive the pointers handed to C.
        self._H, self._tbl, self._flat, self._starts = H, tbl, flat, starts
        self._size = ctypes.c_longlong(size)
        self._nclasses = ctypes.c_longlong(len(starts) - 1)

        dbl = ctypes.POINTER(ctypes.c_double)
        ll = ctypes.POINTER(ctypes.c_longlong)
        self._pH = H.ctypes.data_as(dbl)
        self._ptbl = tbl.ctypes.data_as(dbl)
        self._pflat = flat.ctypes.data_as(ll)
        self._pstarts = starts.ctypes.data_as(ll)

    def sweep(self, rnd):
        """One sweep in place on the H this Sweeper was built around."""
        if not rnd.flags.c_contiguous:
            raise ValueError("rnd must be C-contiguous")
        _lib.sixvertex_sweep(
            self._pH, self._ptbl,
            rnd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self._pflat, self._pstarts, self._nclasses, self._size)
        return self._H


def sweep(H, tbl, rnd, packed, size):
    """One-shot sweep. Prefer Sweeper when sweeping the same lattice repeatedly.

    Kept because it mirrors cftp_exact._sweep's signature, which makes the
    bit-identity test read as a direct comparison of the two.
    """
    if not available():
        # Without this, a caller that skipped available() got
        # "'NoneType' object has no attribute 'sixvertex_sweep'" from inside
        # ctypes, which says nothing about why the accelerator is missing.
        raise RuntimeError(
            f"the compiled sweep is unavailable ({status()}); call "
            f"available() and use cftp_exact._sweep instead")
    flat, starts = packed
    dbl = ctypes.POINTER(ctypes.c_double)
    ll = ctypes.POINTER(ctypes.c_longlong)
    _lib.sixvertex_sweep(
        H.ctypes.data_as(dbl), tbl.ctypes.data_as(dbl),
        rnd.ctypes.data_as(dbl),
        flat.ctypes.data_as(ll), starts.ctypes.data_as(ll),
        ctypes.c_longlong(len(starts) - 1), ctypes.c_longlong(size))
    return H
