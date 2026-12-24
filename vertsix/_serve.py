"""The page of vertsix.com on this computer, without the network."""
import http.server
import pathlib
import threading
import webbrowser

HOME = "https://www.vertsix.com/"
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8", ".wasm": "application/wasm",
         ".svg": "image/svg+xml", ".png": "image/png", ".ico": "image/x-icon"}


def folder():
    here = pathlib.Path(__file__).parent
    for path in (here / "page", here.parent / "static"):      # installed; a checkout
        if (path / "index.html").exists():
            return path
    raise FileNotFoundError("the page is not in this copy of the package")


class Handler(http.server.BaseHTTPRequestHandler):
    page = None

    def do_GET(self):
        name = self.path.split("?")[0].split("#")[0].lstrip("/") or "index.html"
        file = (self.page / name).resolve()
        if (self.page.resolve() not in file.parents or not file.is_file()
                or file.suffix not in TYPES):
            self.send_error(404)
            return
        data = file.read_bytes()
        if name == "index.html":
            data = data.replace(b"</head>", b'<script>window.VERTSIX_HOME = "'
                                + HOME.encode() + b'";</script>\n</head>', 1)
        self.send_response(200)
        self.send_header("Content-Type", TYPES[file.suffix])
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        # memory shared between threads, as server.py has it
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def start(port=0):
    """A server on this computer alone: (server, address)."""
    handler = type("Page", (Handler,), {"page": folder()})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    return server, f"http://127.0.0.1:{server.server_address[1]}/"


def run(port=0, link=None, browser=True):
    server, address = start(port)
    if link and "#" in link:
        address += link[link.index("#"):]
    print(f"vertsix is at {address}\nCtrl+C ends it.", flush=True)
    if browser:
        threading.Timer(.3, webbrowser.open, [address]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
