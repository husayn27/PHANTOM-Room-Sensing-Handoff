"""Serve the recorded public-data results from loopback without hardware."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def serve(port):
    folder = Path(__file__).resolve().parent / "public-baseline"
    files = {"/": ("results.html", "text/html; charset=utf-8"),
             "/metrics.json": ("metrics.json", "application/json")}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            key = self.path.partition("?")[0]
            if key not in files:
                return self.send_error(404)
            name, mime = files[key]
            try:
                data = (folder/name).read_bytes()
            except FileNotFoundError:
                return self.send_error(503, "Run public_csi/train.py first")
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"PHANTOM public results at http://127.0.0.1:{port}", flush=True)
        server.serve_forever()
