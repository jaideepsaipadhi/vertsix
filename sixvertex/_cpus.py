"""How many threads are worth starting on this machine.

The number of cores is the wrong answer inside a container. A host that sells
a tenth of a CPU still shows every core of the machine underneath, and the
limit is enforced by freezing the whole process once its allowance for the
period is spent. A second thread then adds no speed at all; it spends the same
allowance on waiting at barriers. Measured at n = 128, a = b = c, under a
quota of 0.1 CPU: 14.7 s on one thread and 30.3 s on two, for the same sample.
vertsix.com, on such a host, took 31.2 s.
"""
from __future__ import annotations

import functools
import os
import pathlib


def _read(path):
    try:
        return pathlib.Path(path).read_text().strip()
    except (OSError, ValueError):
        return None


def _with_ancestors(base, rel):
    """base/rel and every directory above it, down to base itself."""
    parts = [p for p in rel.split("/") if p and p != ".."]
    for k in range(len(parts), -1, -1):
        yield pathlib.Path(base, *parts[:k])


def cpu_quota(root="/"):
    """CPUs the container may use, as a float, or None if unlimited/unknown.

    A limit anywhere above the process binds, so the smallest one wins. Inside
    a container the path in /proc/self/cgroup may be the host's and not exist
    here; the walk ends at the mount point, which is where it shows then.
    """
    root = pathlib.Path(root)
    limits = []
    for line in (_read(root / "proc/self/cgroup") or "0::/").splitlines():
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        _, controllers, rel = fields
        if controllers == "":                               # cgroup v2
            for d in _with_ancestors(root / "sys/fs/cgroup", rel):
                limits.append((_read(d / "cpu.max") or "").split())
        elif "cpu" in controllers.split(","):               # cgroup v1
            for name in dict.fromkeys((controllers, "cpu", "cpu,cpuacct")):
                for d in _with_ancestors(root / "sys/fs/cgroup" / name, rel):
                    limits.append([_read(d / "cpu.cfs_quota_us") or "",
                                   _read(d / "cpu.cfs_period_us") or ""])
    found = []
    for pair in limits:
        try:
            quota, period = (int(x) for x in pair)
        except ValueError:                  # "max", absent, or malformed
            continue
        if quota > 0 and period > 0:        # v1 writes -1 for no limit
            found.append(quota / period)
    return min(found) if found else None


@functools.lru_cache(maxsize=1)
def default_threads(most=2):
    """Threads for the sweep: `most`, or fewer where they would not help.

    VERTSIX_THREADS overrides, for a host whose limit cannot be read.
    """
    try:
        asked = int(os.environ["VERTSIX_THREADS"])
        if asked >= 1:
            return asked
    except (KeyError, ValueError):
        pass
    try:
        cores = len(os.sched_getaffinity(0))
    except AttributeError:                  # not on macOS or Windows
        cores = os.cpu_count() or 1
    quota = cpu_quota()
    if quota is not None:
        # 1.5 CPUs still repays a second thread; 1.0 does not (1.40 s against
        # 1.82 s, measured as above).
        cores = min(cores, int(quota + 0.5))
    return max(1, min(most, cores))
