"""Run where a wheel was installed, outside the repository: are the ready-made
libraries used, at every level the processor has, and the samples right?"""
import hashlib
import json
import platform
import sys
import urllib.request

import vertsix
from sixvertex import _cbuild, bits, grown
from vertsix import _serve

known = json.load(open(sys.argv[1]))
W = "&a1=1&a2=1&b1=1&b2=1.2&c1=1.6&c2=1.7&seed=11"
manifest, able = _cbuild._native()
print(platform.platform(), platform.machine(), sys.version.split()[0],
      "| for", manifest["target"], "| level", able)
for level in [v for v in manifest["levels"] if v <= able]:
    _cbuild._native = lambda: ({**manifest, "levels": [level]}, able)
    bits._lib = bits._status = grown._lib = grown._status = None
    for link, want in known.items():
        H = vertsix.from_link(link + W).heights
        text = "\n".join("\t".join(map(str, row)) for row in H.tolist())
        assert hashlib.sha256(text.encode()).hexdigest()[:16] == want, (level, link)
    assert vertsix.sample(100, delta=0, seed=1).method == "shuffle_sample"
    for status in (bits._status, grown._status):
        assert status == f"ready-made for {manifest['target']}, level {level}", status
    print("level", level, "right")

import threading                                                      # noqa: E402
server, address = _serve.start()
threading.Thread(target=server.serve_forever, daemon=True).start()
assert b"VERTSIX_HOME" in urllib.request.urlopen(address).read()
server.shutdown()
print("all right")
