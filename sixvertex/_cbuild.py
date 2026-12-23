"""Shared build-and-cache machinery for the optional C accelerators.

Both _csweep.py and _csweep2.py compile a C file that ships with the package
into a cache keyed by its own hash. That bookkeeping used to live in
_csweep.py; it is here instead because the two loaders must not be able to
disagree about it.

The flags in particular are a correctness contract rather than a tuning
choice. -ffp-contract=off is mandatory: gcc's default is free to fuse the
final multiply of wu with the wu + wd addition into an FMA, rounding once
where the numpy reference rounds twice, which breaks bit-identity on exactly
the configurations where the two branches are close. -ffast-math is never
used, for the same reason. Two copies of that list could drift apart silently
and the suite has very little power to notice -- a 1-ulp change flips a site
with probability about 1e-16 -- so there is one copy.

-march=native is safe only because the artifact is cached per machine and the
cache key includes the platform.

If anything at all goes wrong -- no compiler, read-only filesystem, unknown
platform -- the caller's available() is False and cftp_exact falls back. These
functions never raise.
"""
from __future__ import annotations

import ctypes
import hashlib
import re
import os
import pathlib
import subprocess
import sys
import sysconfig
import tempfile

# Mandatory first; the tuning flags follow and may be dropped on retry.
REQUIRED_FLAGS = ["-O3", "-ffp-contract=off", "-fPIC", "-shared"]
TUNING_FLAGS = ["-march=native", "-funroll-loops"]


def cache_dir() -> pathlib.Path:
    env = os.environ.get("VERTSIX_CACHE_DIR")
    if env:
        return pathlib.Path(env)
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(
        os.path.expanduser("~"), ".cache")
    return pathlib.Path(base) / "vertsix"


def suffix() -> str:
    return ".dll" if sys.platform == "win32" else (
        ".dylib" if sys.platform == "darwin" else ".so")


def compiler() -> str:
    return os.environ.get("CC") or "cc"


def artifact_name(source: pathlib.Path, flags, prefix: str) -> str:
    """Cache key: source text, compiler identity, flags, platform, Python ABI.

    Keying on the source TEXT rather than its mtime means editing the C file
    rebuilds, and that two checkouts cannot share a stale object.
    """
    h = hashlib.sha256()
    h.update(source.read_bytes())
    for header in sorted(source.parent.glob("_*.h")):      # what it includes
        h.update(header.read_bytes())
    for name in re.findall(r'#include "(_\w+\.c)"', source.read_text()):
        h.update(source.with_name(name).read_bytes())
    h.update(b"\0".join(f.encode() for f in flags))
    h.update(compiler().encode())
    h.update(sysconfig.get_platform().encode())
    h.update(sys.version.encode())
    return f"{prefix}_{h.hexdigest()[:16]}{suffix()}"


def try_build(source: pathlib.Path, flags, dest: pathlib.Path):
    cmd = [compiler(), *flags, str(source), "-o", str(dest), "-lm"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    if proc.returncode != 0:
        return False, (proc.stderr or proc.stdout or "").strip()[:400]
    return True, ""


def build_and_load(source: pathlib.Path, prefix: str, flag_sets, configure):
    """Compile if needed and load. Returns (lib_or_None, status_string).

    flag_sets is tried in order, so a set that the local compiler rejects
    falls through to a plainer one. `configure` is handed the loaded library
    to set up argtypes and may raise, which is reported as a failure rather
    than propagated.
    """
    if not source.exists():
        return None, f"source missing: {source}"

    last_err = "no usable compiler or cache dir"
    for flags in flag_sets:
        name = artifact_name(source, flags, prefix)
        for directory in (cache_dir(), pathlib.Path(tempfile.gettempdir())):
            dest = directory / name
            if not dest.exists():
                try:
                    directory.mkdir(parents=True, exist_ok=True)
                except OSError:
                    continue
                # Build to a unique temp name and rename, so two processes
                # racing cannot load a half-written object.
                tmp = dest.with_name(dest.name + f".{os.getpid()}.tmp")
                ok, err = try_build(source, flags, tmp)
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
                configure(lib)
            except Exception as exc:
                last_err = str(exc)
                continue
            return lib, f"built with {' '.join(flags)}"
    return None, last_err
