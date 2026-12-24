import os
import pathlib
import runpy

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

# What the page is made of; not the figures of the README, nor the social card.
PAGE = ("index.html", "style.css", "draw.js", "arctic.js", "sixvertex.js",
        "surface.js", "tracy-widom.js", "exact-worker.js", "gpu-worker.js",
        "exact.wasm", "exact-mt.wasm", "favicon.ico", "logo.svg",
        "icons/favicon-16x16.png", "icons/favicon-32x32.png",
        "icons/apple-touch-icon.png", "icons/logo-512.png")


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        root = pathlib.Path(self.root)
        for name in PAGE:
            build_data["force_include"][str(root / "static" / name)] = f"vertsix/page/{name}"
        target = os.environ.get("VERTSIX_TARGET")
        if not target or version == "editable":
            return
        wheel = runpy.run_path(str(root / "tools" / "native.py"))["TARGETS"][target][1]
        folder = root / "build" / "native" / target
        for file in sorted(folder.iterdir()):
            build_data["force_include"][str(file)] = f"sixvertex/_native/{file.name}"
        build_data["pure_python"] = False
        build_data["tag"] = f"py3-none-{wheel}"
