"""Durable runs for the local UI: one active run, background work, cancel and resume.

Each run lives in ``<directory>/<run id>/`` as ``state.json`` (status and progress),
``document.json``, ``checkpoint.json`` and, once completed, ``result.json``. The
store is safe across request and worker threads of one process; never point two
processes at the same directory.
"""

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import threading
import uuid

from .core import Cancelled, Config, SegmentationError, is_demo, segment
from .documents import Document
from .providers import make_provider
from .storage import read_json, write_json

RUN_ID = re.compile(r"[a-f0-9]{32}")
RESUMABLE = frozenset({"failed", "cancelled", "interrupted"})
ACTIVE = frozenset({"running", "cancelling"})
MAX_LOG_EVENTS = 300
REQUIRED_FIELDS = frozenset({"id", "title", "provider", "model", "config", "status",
                             "created_at", "processed", "total", "chunks", "logs", "error"})


def _now():
    return datetime.now(timezone.utc).isoformat()


def _copy(value):
    return json.loads(json.dumps(value))


def document_from_request(payload):
    """Accept an imported document, explicit paragraph records, or pasted text."""
    if "document" in payload:
        return Document.from_dict(payload["document"])
    if "records" in payload:
        return Document.from_records(payload["records"])
    return Document.from_text(payload.get("text"))


class RunStore:
    """``provider_factory(name, model, api_key)`` builds the provider for each run."""

    def __init__(self, directory, provider_factory=make_provider):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._make_provider = provider_factory
        self._lock = threading.RLock()
        self._runs = {}
        self._controls = {}
        self._active = None
        for path in self.directory.glob("*/state.json"):
            try:
                run = read_json(path)
                if (not isinstance(run, dict) or not REQUIRED_FIELDS <= run.keys()
                        or not isinstance(run["id"], str) or not isinstance(run["status"], str)
                        or not RUN_ID.fullmatch(run["id"])
                        or path.parent.name != run["id"]):
                    continue
            except (OSError, ValueError):
                continue
            if run["status"] in ACTIVE:
                run["status"] = "interrupted"
                try:
                    self._save(run)
                except OSError:
                    pass  # Still listed as interrupted; the next save retries the write.
            self._runs[run["id"]] = run

    def _path(self, run_id, name):
        return self.directory / run_id / name

    def _save(self, run):
        run["updated_at"] = _now()
        write_json(self._path(run["id"], "state.json"), run)

    def _require(self, run_id):
        if run_id not in self._runs:
            raise KeyError("Run not found.")
        return self._runs[run_id]

    def list(self):
        """Summaries, newest first; never the document or result."""
        with self._lock:
            return [_copy(r) for r in sorted(self._runs.values(), key=lambda r: r["created_at"], reverse=True)]

    def get(self, run_id):
        with self._lock:
            return _copy(self._require(run_id))

    def result(self, run_id):
        run = self.get(run_id)
        if run["status"] != "completed":
            raise ValueError("Results are available when the run completes.")
        return read_json(self._path(run_id, "result.json"))

    def create(self, payload):
        with self._lock:
            self._check_available()
            document = document_from_request(payload)
            config = Config(**payload.get("config", {}))
            provider = self._make_provider(payload.get("provider", "demo"), payload.get("model", ""),
                                           payload.get("api_key"))
            title = payload.get("title", "Untitled document")
            if not isinstance(title, str):
                raise ValueError("Document title must be text.")
            run_id = uuid.uuid4().hex
            run = {"id": run_id, "title": title[:160], "provider": provider.name, "model": provider.model,
                   "config": asdict(config), "status": "running", "created_at": _now(),
                   "updated_at": _now(), "processed": 0, "total": len(document.paragraphs),
                   "chunks": 0, "logs": [], "error": None, "demo": is_demo(provider)}
            write_json(self._path(run_id, "document.json"), document.to_dict())
            self._save(run)
            self._runs[run_id] = run
            self._launch(run_id, document, provider, config, resume=False)
            return _copy(run)

    def resume(self, run_id, payload):
        """Continue from the checkpoint with the run's original document, settings and model."""
        with self._lock:
            self._check_available()
            run = self._require(run_id)
            if run["status"] not in RESUMABLE:
                raise ValueError("Only failed, cancelled, or interrupted runs can resume.")
            document = Document.from_dict(read_json(self._path(run_id, "document.json")))
            provider = self._make_provider(run["provider"], run["model"], payload.get("api_key"))
            config = Config(**run["config"])
            run.update(status="running", error=None)
            self._save(run)
            # The process may have stopped before the first checkpoint was written.
            resume = self._path(run_id, "checkpoint.json").exists()
            self._launch(run_id, document, provider, config, resume=resume)
            return _copy(run)

    def cancel(self, run_id):
        with self._lock:
            run = self._require(run_id)
            if run_id not in self._controls:
                raise ValueError("Run is not active.")
            self._controls[run_id].set()
            run["status"] = "cancelling"
            self._save(run)
            return _copy(run)

    def cancel_all(self):
        """Ask every active run to stop; used when the server shuts down."""
        with self._lock:
            for control in self._controls.values():
                control.set()

    def _check_available(self):
        if self._active is not None:
            raise ValueError("A run is already active. Cancel it or wait for it to finish.")

    def _launch(self, run_id, document, provider, config, resume):
        self._active = run_id
        control = threading.Event()
        self._controls[run_id] = control
        threading.Thread(target=self._work, args=(run_id, document, provider, config, resume, control),
                         daemon=True, name=f"lumberchunker-{run_id[:8]}").start()

    def _work(self, run_id, document, provider, config, resume, control):
        def progress(event):
            with self._lock:
                run = self._runs[run_id]
                run["processed"] = event["processed"]
                run["chunks"] = event.get("chunks", run["chunks"])
                run["logs"] = [*run["logs"], {"time": _now(), **event}][-MAX_LOG_EVENTS:]
                self._save(run)

        status, message = "completed", None
        try:
            result = segment(document, provider, config, checkpoint=self._path(run_id, "checkpoint.json"),
                             resume=resume, progress=progress, cancelled=control.is_set)
            write_json(self._path(run_id, "result.json"), result)
        except Cancelled as exc:
            status, message = "cancelled", str(exc)
        except (SegmentationError, ValueError) as exc:
            # Both carry messages written for users (e.g. a mismatched checkpoint).
            status, message = "failed", str(exc)
        except Exception:
            status, message = "failed", "Run could not finish. Check local files and available disk space."
        finally:
            with self._lock:
                run = self._runs[run_id]
                run.update(status=status, error=message)
                self._active = None
                self._controls.pop(run_id, None)
                self._save(run)
