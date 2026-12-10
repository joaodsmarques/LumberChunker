"""Local HTTP adapter over the run store, plus the static browser UI.

Uses Python's standard library so the browser demo works in a fresh checkout.
This is a local workstation server, not a public hosting configuration.
"""

import base64
import binascii
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sys
from urllib.parse import parse_qs, urlsplit
import webbrowser

from .documents import load_bytes
from .providers import make_provider
from .results import export_result
from .runs import RunStore

MAX_REQUEST = 15 * 1024 * 1024
STATIC = Path(__file__).parent / "static"
STATIC_ROUTES = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
                 "/style.css": ("style.css", "text/css")}
# Loopback names only, with any port, so a remapped Docker port still works while
# DNS-rebinding requests (which carry the attacker's host name) are refused.
LOCAL_HOST = re.compile(r"(?:127\.0\.0\.1|localhost|\[::1\])(?::\d{1,5})?")
CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; "
       "frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
SAMPLE = """The station clock had stopped at six. Mira waited beside the platform, holding a letter.

She read the address again. Her brother had promised to arrive on the evening train.

At last a whistle sounded beyond the bend. She tucked the letter into her coat and stood.

Across town, the harbor was waking. Fishing boats rocked against the stone quay.

A sailor hauled a crate aboard and called to the market sellers on the pier.

By noon the tide had turned. The last boat slipped past the lighthouse toward open water.

That winter, Mira returned to the old station. The clock was working again.

She set a fresh letter on the bench and watched the snow settle on the empty tracks.
"""


def _import(payload):
    filename, encoded = payload.get("filename"), payload.get("data")
    if not isinstance(filename, str) or not isinstance(encoded, str):
        raise ValueError("Upload requires a filename and base64 data.")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("Upload must contain valid base64 data.") from None
    document = load_bytes(filename, data)
    return {"text": document.text, "document": document.to_dict(), "paragraphs": len(document.paragraphs)}


def create_server(host="127.0.0.1", port=5050, directory=".lumberchunker", *,
                  provider_factory=make_provider, bind_and_activate=True):
    if type(port) is not int or not 0 <= port <= 65535:
        raise ValueError("Port must be an integer between 0 and 65535.")
    store = RunStore(directory, provider_factory)

    class Handler(BaseHTTPRequestHandler):
        server_version = "LumberChunker"

        def setup(self):
            super().setup()
            self.connection.settimeout(10)

        def log_message(self, format, *args):
            pass  # Request bodies and credentials never enter access logs.

        def _trusted(self):
            authority = self.headers.get("Host", "")
            if not LOCAL_HOST.fullmatch(authority):
                return False
            origin = self.headers.get("Origin")
            if origin is not None and origin != f"http://{authority}":
                return False
            return self.headers.get("Sec-Fetch-Site") != "cross-site"

        def _send(self, value, status=200, content_type="application/json", filename=None):
            body = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", CSP)
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self._trusted():
                self._send({"error": "Local requests only."}, 403)
                return
            url = urlsplit(self.path)
            try:
                if url.path in STATIC_ROUTES:
                    filename, mime = STATIC_ROUTES[url.path]
                    self._send((STATIC / filename).read_bytes(), content_type=mime)
                elif url.path == "/health":
                    self._send({"status": "ok"})
                elif url.path == "/api/sample":
                    self._send({"text": SAMPLE})
                elif url.path == "/api/runs":
                    self._send(store.list())
                else:
                    match = re.fullmatch(r"/api/runs/([a-f0-9]{32})(/result|/export)?", url.path)
                    if not match:
                        raise KeyError()
                    run_id, action = match.groups()
                    if action == "/result":
                        self._send(store.result(run_id))
                    elif action == "/export":
                        format = parse_qs(url.query).get("format", ["json"])[0]
                        body, mime = export_result(store.result(run_id), format)
                        self._send(body, content_type=mime, filename=f"chunks-{run_id[:8]}.{format}")
                    else:
                        self._send(store.get(run_id))
            except KeyError:
                self._send({"error": "Not found."}, 404)
            except ValueError as exc:
                self._send({"error": str(exc)}, 400)
            except (OSError, TypeError):
                self._send({"error": "Could not read local run data."}, 500)

        def do_POST(self):
            if not self._trusted() or self.headers.get("X-LumberChunker") != "1":
                self._send({"error": "Local UI requests only."}, 403)
                return
            try:
                payload = self._read_json()
                if payload is None:
                    return
                path = urlsplit(self.path).path
                if path == "/api/import":
                    self._send(_import(payload))
                elif path == "/api/runs":
                    self._send(store.create(payload), 201)
                else:
                    match = re.fullmatch(r"/api/runs/([a-f0-9]{32})/(cancel|resume)", path)
                    if not match:
                        raise KeyError()
                    run_id, action = match.groups()
                    self._send(store.cancel(run_id) if action == "cancel" else store.resume(run_id, payload))
            except KeyError:
                self._send({"error": "Run not found."}, 404)
            except UnicodeError:
                self._send({"error": "File contains invalid text encoding."}, 400)
            except ValueError as exc:
                self._send({"error": str(exc)}, 400)
            except TypeError:
                self._send({"error": "Invalid input types or configuration fields."}, 400)
            except OSError:
                self._send({"error": "Could not save the run. Check local storage."}, 500)

        def _read_json(self):
            """Return the request object, or None after answering 413 for an oversized body."""
            if self.headers.get("Transfer-Encoding"):
                raise ValueError("Chunked uploads are not supported.")
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                raise ValueError("Send application/json.")
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                raise ValueError("Invalid content length.") from None
            if not 0 < length <= MAX_REQUEST:
                self.close_connection = True
                self._send({"error": "Upload exceeds the request limit or is empty."}, 413)
                return None
            try:
                payload = json.loads(self.rfile.read(length))
            except (json.JSONDecodeError, UnicodeError):
                raise ValueError("Request body must contain valid UTF-8 JSON.") from None
            if not isinstance(payload, dict):
                raise ValueError("Request must be a JSON object.")
            return payload

    server = ThreadingHTTPServer((host, port), Handler, bind_and_activate=bind_and_activate)
    if not bind_and_activate:
        server.server_port = port
    server.daemon_threads = True
    server.store = store
    return server


NETWORK_WARNING = """WARNING: listening on every network interface, with no login.
The Host check only stops browsers. Any program that can reach this port can read
saved documents and start runs that spend this server's API keys. Only use this
inside a container whose port is published to 127.0.0.1, as docker-compose.yml does."""


def serve(host, port, directory, open_browser=False):
    server = create_server(host, port, directory)
    if host not in {"127.0.0.1", "localhost", "::1"}:
        print(NETWORK_WARNING, file=sys.stderr, flush=True)
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"LumberChunker: {url}\nPress Ctrl+C to stop. Runs are saved in {Path(directory).resolve()}.", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.store.cancel_all()
        server.server_close()
