"""Build the C parts for every system, from any one of them.

    python tools/native.py [target ...]            into build/native/<target>/
    python tools/native.py --engine [target ...]   the app's engine/engine.c, into
                                                   build/engine/<target>/

Uses zig as a C compiler (pip install ziglang), which carries what it needs for
all of them. The flags that decide the numbers are those of sixvertex/_cbuild.
A processor of the x86-64 kind gets each library three times, for what it can
do; which one to load is decided there. All give the same samples.
"""
import concurrent.futures
import importlib.util
import json
import os
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
# alone, not as part of the package: that would take numpy
_spec = importlib.util.spec_from_file_location("_cbuild", ROOT / "sixvertex/_cbuild.py")
_cbuild = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cbuild)

# target: (zig's name, wheel's name, ending, levels)
X86 = {1: "x86_64", 3: "x86_64_v3", 4: "x86_64_v4"}
ARM = {1: None}
TARGETS = {
    "win-x64": ("x86_64-windows-gnu", "win_amd64", ".dll", X86),
    "win-arm64": ("aarch64-windows-gnu", "win_arm64", ".dll", ARM),
    "mac-arm64": ("aarch64-macos.11.0", "macosx_11_0_arm64", ".dylib", ARM),
    "mac-x64": ("x86_64-macos.11.0", "macosx_11_0_x86_64", ".dylib", X86),
    "linux-x64": ("x86_64-linux-gnu.2.17", "manylinux_2_17_x86_64", ".so", X86),
    "linux-arm64": ("aarch64-linux-gnu.2.17", "manylinux_2_17_aarch64", ".so", ARM),
}


def compile_one(target, name, source, level):
    zig, _, ending, levels = TARGETS[target]
    out = ROOT / "build" / "native" / target / f"{name}-{level}{ending}"
    cpu = [f"-march={levels[level]}"] if levels[level] else []
    flags = [f for f in _cbuild.REQUIRED_FLAGS if f != "-fPIC" or ending != ".dll"]
    cmd = [sys.executable, "-m", "ziglang", "cc", "-target", zig, *flags, *cpu,
           "-funroll-loops", "-fno-sanitize=undefined", "-s", "-DNDEBUG",
           str(source), "-o", str(out)] + ([] if ending == ".dll" else ["-lm"])
    got = subprocess.run(cmd, capture_output=True, text=True)
    if got.returncode:
        raise SystemExit(f"{target} {name} {level}:\n{got.stderr}")


def build_engine(targets):
    def one(job):
        target, level = job
        zig, _, _, levels = TARGETS[target]
        exe = ".exe" if target.startswith("win") else ""
        out = ROOT / "build" / "engine" / target / f"engine-{level}{exe}"
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "ziglang", "cc", "-target", zig,
               "-O3", "-ffp-contract=off", "-funroll-loops", "-fno-sanitize=undefined",
               *([f"-march={levels[level]}"] if levels[level] else []), "-s",
               str(ROOT / "engine" / "engine.c"), "-o", str(out),
               *([] if exe else ["-lm", "-lpthread"])]
        got = subprocess.run(cmd, capture_output=True, text=True)
        if got.returncode:
            raise SystemExit(f"engine {target} {level}:\n{got.stderr}")
        for extra in out.parent.glob("*.pdb"):
            extra.unlink()
    with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
        list(pool.map(one, [(t, v) for t in targets for v in TARGETS[t][3]]))


def build(targets):
    jobs = []
    for target in targets:
        folder = ROOT / "build" / "native" / target
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        for name, source in _cbuild.SOURCES.items():
            for level in TARGETS[target][3]:
                jobs.append((target, name, ROOT / "sixvertex" / source, level))
        jobs.append((target, "cpu", ROOT / "sixvertex" / "_cpu.c", 1))
    with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
        list(pool.map(lambda j: compile_one(*j), jobs))
    for target in targets:
        folder = ROOT / "build" / "native" / target
        for extra in [*folder.glob("*.lib"), *folder.glob("*.pdb")]:
            extra.unlink()
        (folder / "manifest.json").write_text(json.dumps({
            "target": target, "ending": TARGETS[target][2],
            "levels": sorted(TARGETS[target][3], reverse=True),
            "sources": {name: _cbuild.source_hash(ROOT / "sixvertex" / source)
                        for name, source in _cbuild.SOURCES.items()}}, indent=1))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--engine"]:
        build_engine(sys.argv[2:] or list(TARGETS))
    else:
        build(sys.argv[1:] or list(TARGETS))
