# Maintainer guide

## Code ownership map

| File | Responsibility |
| --- | --- |
| `lumberchunker/documents.py` | Input validation, paragraph offsets, JSON, EPUB spine order, optional PDF |
| `lumberchunker/core.py` | Prompt, windows, boundary parsing and validation, finite retries, the `Provider` interface and its error mode, `DemoProvider`, and `Checkpoint` (fingerprint, replay verification, saves) |
| `lumberchunker/results.py` | Result schema (`SCHEMA_VERSION`), source slicing into chunks, JSON/TXT/CSV exports |
| `lumberchunker/providers.py` | Live REST providers, the default `post_json` transport, and the provider registry (`PROVIDER_NAMES`, `make_provider`) |
| `lumberchunker/runs.py` | `RunStore`: one active run, background worker, cancel/resume, per-run files |
| `lumberchunker/storage.py` | Atomic JSON writes shared by checkpoints and the run store |
| `lumberchunker/web.py` | Local HTTP adapter over `RunStore`: routes, request guards, static UI |
| `lumberchunker/cli.py` | Local validation, segmentation, output protection, UI startup |
| `lumberchunker/static/` | Browser form, run polling, safe chunk reader and search |
| `Code/`, `Example/` | Historical scripts, notebooks, benchmark examples |

Domain terms are defined in [GLOSSARY.md](../GLOSSARY.md).

To add a built-in provider, implement it in `providers.py`, add it to the registry,
and add its `<option>` to `static/index.html`. Keep the UI list and the registry
in step by hand; nothing checks them automatically. Replace dependencies at their
seams instead of patching module globals: `RunStore`/`create_server` take a
`provider_factory`, and live providers take a `transport`.

The CLI and web worker call the same `segment` implementation. Avoid creating a
second segmentation loop in notebook/UI code. Version the algorithm whenever
prompt/window/boundary semantics change. Adjust result schema versions when
changing persisted field meanings. Keep old benchmark outputs intact.

## Review findings addressed

| Original issue | Maintained behavior |
| --- | --- |
| Providers created at import, placeholder credentials edited in source | Lazy selected provider, environment or per-run key |
| Only a hard-coded online corpus accepted | Local documents and explicit JSON paragraph records |
| Selected boundary incremented unconditionally | Next window starts exactly at the chosen ID |
| Arbitrary/stale/first IDs accepted | One unambiguous answer inside the submitted window |
| Cursor moves on bad output/refusal | Retry same window or fail with saved checkpoint |
| Unbounded `while True` request retries | Classified failures, finite attempts, `Retry-After`-aware backoff, request timeout |
| Last five paragraphs bypass model logic | Process short tails and handle single paragraph explicitly |
| Threshold-crossing and final paragraph excluded from prompts | Include whole crossing/final paragraphs |
| Intermediate chapter metadata omitted | Ordered distinct chapter metadata for each chunk |
| Output always named Gemini, overwrites possible | Provider provenance, unique web run IDs, CLI refuses existing output |
| No shared package/UI | One public API, CLI and local UI |

## Runtime state

Each web run has `state.json`, `document.json`, `checkpoint.json` and, after
completion, `result.json` in its own random-ID folder. The first checkpoint may
be absent if the process stops before the worker starts; resume then restarts
from the beginning. On startup, in-progress runs are marked interrupted. Resume
keeps input/configuration/model fixed and requires credentials again when no
environment key exists. No run is resumed automatically on startup.

The server allows one active run. A reentrant lock protects state transitions
and file writes across request/worker threads. Do not start multiple servers
against the same data directory or use this as a multiple-worker service. The
activity log retains its last 300 events; the checkpoint/result boundary trace
retains all completed decisions. Source text and results persist locally, so
choose the data directory appropriately for the documents being processed.
To remove a run, stop the server and delete that run's directory. Docker's named
volume retains runs after `docker compose down`; `down -v` removes them.

Local request guards enforce loopback Host values, same-origin requests and a
custom mutation header; external origin requests are rejected. Static routes
are allowlisted, source text is rendered with `textContent`, and provider error
bodies/URLs are never logged. Redirects from credential-bearing provider requests
are rejected. No credentials are copied into persisted metadata. These are local
application boundaries, not an authentication system for Internet hosting.

## Verification

See [the current verification snapshot](VERIFICATION.md) for checks actually run
and remaining environment-dependent checks.

The offline test suites need no credentials, API credits or network access.
`tests/offline.py` makes any test fail that tries to connect beyond loopback.
GitHub Actions (`.github/workflows/tests.yml`) runs them on every push and pull
request for Python 3.10, 3.12 and 3.13. Locally:

```bash
python -m unittest discover -s tests
node --check lumberchunker/static/app.js
node --test tests/frontend.test.cjs
lumberchunker validate examples/station.txt
lumberchunker segment examples/station.txt --provider demo --output /tmp/station-check.json
# After installing developer extras (pip install -e '.[dev]'):
ruff check lumberchunker tests
python -m build
```

Use a fresh `--output` path each time, because `segment` will not overwrite a file.

Before a release, also run the actual browser workflow: load example → segment →
select/search chunks → download JSON/CSV/TXT → reload saved run. Check a narrow
viewport. Run a sufficiently long live run to exercise cancel/resume and restart
the server to verify interrupted-run recovery. Test both providers with a short
public-domain input, using a model available to the account; record model IDs,
dates and settings. Offline checks with fake transports do not establish live model availability,
provider quality, or benchmark reproduction.

## Remaining work

- Live provider smoke tests and comparison of boundary quality to manual examples.
- Full browser layout QA and Docker image build/run in an environment that allows
  local server processes and dependencies. Compose syntax can be checked locally.
- Build/install the wheel and verify packaged static assets on each release; a
  minimal source checkout does not require packaging/build dependencies to run.
- Optional PDF parser integration when `pypdf` is installed; OCR is out of scope.
- A maintained GutenQA retrieval/RAG benchmark runner if reproducing tables is a
  release requirement. Existing notebooks remain historical, dependency-heavy
  workflows and have not been revalidated against this package.
- Choose a repository license with the authors before public package distribution;
  the source checkout did not contain a license. No license was invented here.

The first offline implementation pass does not change existing research notebooks
or precomputed spreadsheets. Keep checks that call a live provider API separate
from offline checks of chunk reconstruction and boundary rules.
