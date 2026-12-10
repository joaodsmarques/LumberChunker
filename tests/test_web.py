import base64
from contextlib import redirect_stderr, redirect_stdout
import http.client
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import offline  # noqa: F401
from lumberchunker.core import DemoProvider
from lumberchunker.documents import Document
from lumberchunker.providers import PROVIDER_NAMES, OpenAIProvider
from lumberchunker.runs import RunStore
from lumberchunker.storage import write_json
from lumberchunker.web import STATIC, create_server, serve


class WebTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.server = self.make_server()

    def make_server(self, **options):
        # Exercise the real HTTP parser, route handlers, background workers and
        # disk persistence without requiring sandbox permission to bind a port.
        return create_server(port=5050, directory=self.temp.name, bind_and_activate=False, **options)

    def tearDown(self):
        self.server.server_close()
        self.temp.cleanup()

    def request(self, method, path, value=None, headers=None, raw=None):
        supplied = {"Host": "127.0.0.1:5050", "Content-Type": "application/json", "X-LumberChunker": "1", **(headers or {})}
        body = raw if raw is not None else (json.dumps(value) if value is not None else None)
        body = (body or "").encode()
        supplied.setdefault("Content-Length", str(len(body)))
        wire = (f"{method} {path} HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in supplied.items()) + "\r\n").encode() + body

        class MemorySocket:
            def __init__(self, data):
                self.input = data
                self.output = bytearray()
            def makefile(self, *args, **kwargs):
                return BytesIO(self.input)
            def sendall(self, data):
                self.output.extend(data)
            def settimeout(self, timeout):
                pass

        connection = MemorySocket(wire)
        self.server.RequestHandlerClass(connection, ("127.0.0.1", 1), self.server)
        response = http.client.HTTPResponse(MemorySocket(bytes(connection.output)))
        response.begin()
        data = response.read()
        result = (response.status, dict(response.getheaders()), data)
        response.close()
        return result

    def wait_job(self, job_id):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            job = self.server.store.get(job_id)
            if job["status"] not in {"running", "cancelling"}:
                return job
            time.sleep(0.005)
        self.fail("Job failed to finish")

    def test_offline_run_results_exports_and_reload(self):
        text = "Alpha\n\nBeta\n\nGamma\n\nDelta"
        status, _, body = self.request("POST", "/api/runs", {"text": text, "title": "Test", "provider": "demo"})
        self.assertEqual(status, 201)
        job = self.wait_job(json.loads(body)["id"])
        self.assertEqual(job["status"], "completed")
        status, _, result = self.request("GET", f"/api/runs/{job['id']}/result")
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(result)["demo"])
        self.assertEqual(self.request("GET", f"/api/runs/{job['id']}/export?format=txt")[2].decode(), text)
        self.assertEqual(RunStore(self.temp.name).get(job["id"])["status"], "completed")

    def test_import_retains_json_chapters(self):
        records = [{"Chunk": "alpha", "Chapter": "A"}, {"Chunk": "beta", "Chapter": "B"}]
        encoded = base64.b64encode(json.dumps(records).encode()).decode()
        status, _, body = self.request("POST", "/api/import", {"filename": "book.json", "data": encoded})
        self.assertEqual(status, 200)
        self.assertEqual(Document.from_dict(json.loads(body)["document"]).records(), records)

    def test_uploaded_text_keeps_original_separators_through_run(self):
        source = "\r\n\r\nAlpha\r\n \r\nBeta\n\n  "
        status, _, imported = self.request("POST", "/api/import", {
            "filename": "book.txt", "data": base64.b64encode(source.encode()).decode()})
        self.assertEqual(status, 200)
        status, _, body = self.request("POST", "/api/runs", {"document": json.loads(imported)["document"]})
        self.assertEqual(status, 201)
        job = self.wait_job(json.loads(body)["id"])
        self.assertEqual(job["status"], "completed")
        self.assertEqual(self.request("GET", f"/api/runs/{job['id']}/export?format=txt")[2].decode(), source)

    def test_restart_marks_active_runs_interrupted(self):
        job_id = "a" * 32
        state = {"id": job_id, "title": "t", "provider": "demo", "model": "offline-midpoint-v1",
                 "config": {}, "status": "running", "created_at": "2026-01-01T00:00:00+00:00",
                 "processed": 0, "total": 2, "chunks": 0, "logs": [], "error": None}
        write_json(Path(self.temp.name) / job_id / "state.json", state)
        write_json(Path(self.temp.name) / ("b" * 32) / "state.json", {"id": "b" * 32, "status": "running"})
        store = RunStore(self.temp.name)
        self.assertEqual(store.get(job_id)["status"], "interrupted")
        self.assertEqual([run["id"] for run in store.list()], [job_id])  # incomplete state skipped

    def test_cancel_then_resume_keeps_completed_decisions(self):
        entered, release = threading.Event(), threading.Event()

        class Slow:
            name, model = "slow", "slow-v1"
            def complete(self, system, user, temperature):
                entered.set()
                release.wait(2)
                return DemoProvider().complete(system, user, temperature)

        self.server.server_close()
        self.server = self.make_server(provider_factory=lambda name, model, key: Slow())
        try:
            status, _, body = self.request("POST", "/api/runs", {"text": "a\n\nb\n\nc"})
            self.assertEqual(status, 201)
            job_id = json.loads(body)["id"]
            self.assertTrue(entered.wait(1))
            self.assertEqual(self.request("POST", "/api/runs", {"text": "another"})[0], 400)
            self.assertEqual(self.request("POST", f"/api/runs/{job_id}/cancel", {})[0], 200)
            release.set()
            self.assertEqual(self.wait_job(job_id)["status"], "cancelled")
            self.assertEqual(self.request("POST", f"/api/runs/{job_id}/resume", {})[0], 200)
            self.assertEqual(self.wait_job(job_id)["status"], "completed")
        finally:
            release.set()

    def test_keys_never_persist_in_job_files_or_responses(self):
        def transport(url, payload, headers, timeout):
            return {"choices": [{"finish_reason": "stop", "message": {"content": "Answer: ID 1"}}]}

        self.server.server_close()
        self.server = self.make_server(
            provider_factory=lambda name, model, key: OpenAIProvider(model, key, transport=transport))
        status, _, body = self.request("POST", "/api/runs", {
            "text": "a\n\nb", "provider": "openai", "model": "test", "api_key": "do-not-persist-this"})
        self.assertEqual(status, 201)
        job = self.wait_job(json.loads(body)["id"])
        self.assertEqual(job["status"], "completed")
        self.assertNotIn("do-not-persist-this", self.request("GET", "/api/runs")[2].decode())
        for file in Path(self.temp.name).rglob("*.json"):
            self.assertNotIn("do-not-persist-this", file.read_text())

    def test_host_origin_and_custom_header_guards(self):
        self.assertEqual(self.request("GET", "/api/runs", headers={"Host": "evil.invalid"})[0], 403)
        self.assertEqual(self.request("GET", "/api/runs", headers={"Origin": "https://evil.invalid"})[0], 403)
        self.assertEqual(self.request("POST", "/api/runs", {"text": "a"}, headers={"X-LumberChunker": ""})[0], 403)
        self.assertEqual(self.request("POST", "/api/runs", {"text": "a"}, headers={"Sec-Fetch-Site": "cross-site"})[0], 403)

    def test_loopback_host_on_any_port_is_trusted(self):
        # Docker may publish the container's port 5050 on a different host port.
        for host in ["127.0.0.1:8080", "localhost:8080", "localhost"]:
            with self.subTest(host=host):
                self.assertEqual(self.request("GET", "/api/runs", headers={"Host": host})[0], 200)
        for host in ["127.0.0.1.evil.invalid:5050", "evil.invalid:5050", ""]:
            with self.subTest(host=host):
                self.assertEqual(self.request("GET", "/api/runs", headers={"Host": host})[0], 403)

    def test_browser_offers_exactly_the_registered_providers(self):
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        select = re.search(r'<select id="provider">(.*?)</select>', html, re.S)[1]
        self.assertEqual(tuple(re.findall(r'<option value="([^"]+)"', select)), PROVIDER_NAMES)

    def test_invalid_bodies_fail_without_echoing_input(self):
        for body in ['[1]', '{"bad-secret"', 'null']:
            status, _, reply = self.request("POST", "/api/runs", raw=body)
            self.assertEqual(status, 400)
            self.assertNotIn("bad-secret", reply.decode())
        self.assertEqual(self.request("POST", "/api/import", {"filename": "a.txt", "data": "not-base64"})[0], 400)

    def test_request_limit_and_missing_job(self):
        self.assertEqual(self.request("POST", "/api/runs", {}, headers={"Content-Length": str(16 * 1024 * 1024)})[0], 413)
        self.assertEqual(self.request("GET", "/api/runs/" + "0" * 32)[0], 404)
        self.assertEqual(self.request("GET", "/../../README.md")[0], 404)

    def test_static_assets_and_security_headers(self):
        for path in ["/", "/app.js", "/style.css", "/health"]:
            status, headers, body = self.request("GET", path)
            self.assertEqual(status, 200)
            self.assertTrue(body)
            self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
            self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])


class RunStoreTests(unittest.TestCase):
    """The run lifecycle, exercised without HTTP."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def wait(self, store, run_id):
        deadline = time.monotonic() + 3
        while store.get(run_id)["status"] in {"running", "cancelling"}:
            if time.monotonic() > deadline:
                self.fail("Run failed to finish")
            time.sleep(0.005)
        return store.get(run_id)

    def test_provider_factory_receives_request_settings(self):
        calls = []

        def factory(name, model, key):
            calls.append((name, model, key))
            return DemoProvider()

        store = RunStore(self.temp.name, factory)
        run = store.create({"text": "a\n\nb", "provider": "demo", "model": "m", "api_key": "k"})
        self.assertEqual(self.wait(store, run["id"])["status"], "completed")
        self.assertEqual(calls, [("demo", "m", "k")])
        self.assertEqual(len(store.result(run["id"])["chunks"]), 2)

    def test_resume_requires_a_resumable_status_and_known_run(self):
        store = RunStore(self.temp.name)
        run = store.create({"text": "a\n\nb"})
        self.wait(store, run["id"])
        with self.assertRaises(ValueError):
            store.resume(run["id"], {})
        with self.assertRaises(KeyError):
            store.resume("0" * 32, {})

    def test_failed_provider_reports_a_safe_message(self):
        class Broken:
            name, model = "broken", "v1"
            def complete(self, system, user, temperature):
                raise RuntimeError("secret-detail")

        store = RunStore(self.temp.name, lambda name, model, key: Broken())
        run = self.wait(store, store.create({"text": "a\n\nb"})["id"])
        self.assertEqual(run["status"], "failed")
        self.assertNotIn("secret-detail", run["error"])


class ServeTests(unittest.TestCase):
    def test_warns_only_when_listening_beyond_loopback(self):
        with tempfile.TemporaryDirectory() as temp:
            class FakeServer:  # never binds a socket
                server_port, store = 5050, RunStore(temp)

                def serve_forever(self):
                    raise KeyboardInterrupt

                def server_close(self):
                    pass

            for host, warned in [("127.0.0.1", False), ("0.0.0.0", True)]:
                with self.subTest(host=host), patch("lumberchunker.web.create_server", return_value=FakeServer()), \
                        redirect_stdout(StringIO()), redirect_stderr(StringIO()) as stderr:
                    serve(host, 5050, temp)
                self.assertEqual("no login" in stderr.getvalue(), warned)


if __name__ == "__main__":
    unittest.main()
