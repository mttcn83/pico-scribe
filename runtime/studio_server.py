"""Loopback-only Pico Scribe reading studio. No audio or transcripts are logged."""

from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import BoundedSemaphore
from time import perf_counter
from urllib.parse import urlsplit, unquote
import argparse
import ctypes
import json
import os
import re
import webbrowser

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "studio"
PORTABLE = ROOT / "portable"
TYPES = {
    ".html": "text/html",
    ".css": "text/css",
    ".js": "text/javascript",
    ".woff2": "font/woff2",
    ".svg": "image/svg+xml",
    ".txt": "text/plain",
    ".json": "application/json",
    ".ico": "image/x-icon",
    ".png": "image/png",
}


class _ProcessMemoryCounters(ctypes.Structure):
    """PROCESS_MEMORY_COUNTERS. Only the current working set is reported."""

    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def working_set_bytes():
    """Sample the whole server process, never substitute a model size or peak."""
    if os.name != "nt":
        return None
    try:
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        # -1 is the Windows pseudo-handle for this process.
        if ctypes.windll.kernel32.K32GetProcessMemoryInfo(
            ctypes.c_void_p(-1), ctypes.byref(counters), counters.cb
        ):
            return counters.WorkingSetSize
    except (AttributeError, OSError):
        pass
    return None


def load():
    from nano import Transcriber

    return Transcriber()


def infer(model, raw):
    import numpy as np

    start = perf_counter()
    x = np.frombuffer(raw, dtype="<f4")
    if not np.isfinite(x).all() or x.min() < -8 or x.max() > 8:
        raise ValueError("Invalid audio samples")
    return dict(
        text=model.transcribe_pcm(x),
        latency_ms=round((perf_counter() - start) * 1000, 1),
        working_set_bytes=working_set_bytes(),
    )


class Studio(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, obj, mime="application/json"):
        body = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(status)
        self.send_header(
            "Content-Type",
            mime + ("; charset=utf-8" if mime.startswith("text/") else ""),
        )
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header(
            "Permissions-Policy", "microphone=(self), camera=(), geolocation=()"
        )
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; connect-src 'self' blob:; style-src 'self' 'unsafe-inline'; font-src 'self'; worker-src 'self' blob:; img-src 'self' data:; media-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def allowed(self):
        addr = f"127.0.0.1:{self.server.server_port}"
        return (
            self.headers.get("Host") == addr
            and self.headers.get("Origin", "http://" + addr) == "http://" + addr
            and self.headers.get("Sec-Fetch-Site", "none") in ("none", "same-origin")
        )

    def weights(self):
        match = re.fullmatch(
            r"bytes=(\d{1,12})-(\d{1,12})", self.headers.get("Range", "")
        )
        if not match:
            return self.reply(416, {"error": "Specify a single bounded range."})
        lo, hi = map(int, match.groups())
        path = self.server.portable_dir / "Nano.bin"
        size = path.stat().st_size
        if not 0 <= lo <= hi < size or hi - lo >= 100 * 1024 * 1024:
            return self.reply(416, {"error": "Range outside model."})
        self.send_response(206)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Range", f"bytes {lo}-{hi}/{size}")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(hi - lo + 1))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.end_headers()
        try:
            with path.open("rb") as f:
                f.seek(lo)
                left = hi - lo + 1
                while left:
                    data = f.read(min(262144, left))
                    if not data:
                        break
                    self.wfile.write(data)
                    left -= len(data)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def do_GET(self):
        if not self.allowed():
            return self.reply(403, {"error": "Use the local studio URL."})
        p = unquote(urlsplit(self.path).path)
        if p == "/api/status":
            ready = self.server.model is not None and self.server.model.done()
            error = None
            portable = self.server.model is None or (
                ready and self.server.model.exception() is not None
            )
            if portable and not all(
                (self.server.portable_dir / n).is_file()
                for n in ("Nano.bin", "Nano.html")
            ):
                error = "Could not find the local model. Check the Pico Scribe folder."
                portable = False
            return self.reply(
                200,
                dict(
                    model="Pico Scribe",
                    portable=portable,
                    ready=ready and not portable and not error,
                    working_set_bytes=working_set_bytes() if ready and not portable and not error else None,
                    error=error,
                ),
            )
        try:
            if p == "/portable/Nano.bin":
                return self.weights()
            if p == "/portable/worker.js":
                html = (self.server.portable_dir / "Nano.html").read_bytes()
                body = html.partition(b'<script id="worker" type="text/plain">')[
                    2
                ].partition(b"</script>")[0]
                if not body:
                    raise ValueError("Missing offline worker")
                return self.reply(200, body, TYPES[".js"])
            if p == "/notices.txt":
                path = ROOT / "NOTICES.txt"
            else:
                path = (WEB / ("index.html" if p == "/" else p[1:])).resolve()
                if not path.is_relative_to(WEB) or path.suffix not in TYPES:
                    raise ValueError()
            content = path.read_bytes()
        except (OSError, ValueError):
            return self.reply(404, {"error": "File unavailable."})
        return self.reply(200, content, TYPES[path.suffix])

    def do_POST(self):
        if not self.allowed():
            return self.reply(403, {"error": "Use the local studio URL."})
        if self.path != "/api/transcribe":
            return self.reply(404, {"error": "Unknown endpoint."})
        if self.headers.get_content_type() != "application/octet-stream":
            return self.reply(415, {"error": "Expected binary PCM."})
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if (
            size < 4
            or size > 560000 * 4
            or size % 4
            or self.headers.get("Transfer-Encoding")
        ):
            return self.reply(
                400, {"error": "Expected up to 35 seconds of float32 PCM."}
            )
        if (
            self.server.model is None
            or not self.server.model.done()
            or self.server.model.exception()
        ):
            return self.reply(503, {"error": "The local engine is unavailable."})
        if not self.server.slots.acquire(blocking=False):
            return self.reply(429, {"error": "Still finishing the previous phrase."})
        try:
            self.connection.settimeout(5)
            raw = self.rfile.read(size)
            if len(raw) != size:
                raise ValueError()
            result = self.server.executor.submit(
                infer, self.server.model.result(), raw
            ).result()
        except (ValueError, TimeoutError):
            return self.reply(400, {"error": "Invalid PCM audio."})
        except Exception:
            return self.reply(500, {"error": "Recognition failed. Restart Pico Scribe."})
        finally:
            self.server.slots.release()
        self.reply(200, result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--port", type=int, default=17840)
    parser.add_argument("--lifetime", type=float, help="Bound a test server in seconds")
    parser.add_argument("--test-bundle", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    with (
        ThreadingHTTPServer(("127.0.0.1", args.port), Studio) as server,
        ThreadPoolExecutor(1) as worker,
    ):
        server.executor = worker
        server.slots = BoundedSemaphore(3)
        server.portable_dir = args.test_bundle or PORTABLE
        server.model = None
        if not args.test_bundle:
            server.model = worker.submit(load)
            server.model.add_done_callback(
                lambda f: print(
                    f"Using local WebAssembly. {f.exception()}"
                    if f.exception()
                    else "Model ready.",
                    flush=True,
                )
            )
        url = f"http://127.0.0.1:{server.server_port}/"
        print("Pico Scribe    ", url, "   Press Ctrl+C here to quit.", flush=True)
        if not args.no_open:
            webbrowser.open(url)
        try:
            if args.lifetime is None:
                server.serve_forever()
            else:
                end = perf_counter() + args.lifetime
                while perf_counter() < end:
                    server.timeout = max(0.01, end - perf_counter())
                    server.handle_request()
        except KeyboardInterrupt:
            pass
        finally:
            if server.model is not None and not server.model.exception():
                worker.submit(server.model.result().close).result()


if __name__ == "__main__":
    main()
