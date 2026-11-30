# Verification snapshot — 2026-11-30

This records checks actually run after the provider/checkpoint/run-store refactor,
rather than CI results that have not run yet. No model API requests were made and
no keys were provisioned.

| Check | Result |
| --- | --- |
| Python 3.14 offline suite | 59 passed, 1 optional PDF integration skipped |
| Frontend Node interaction tests | 4 passed |
| JavaScript syntax (`node --check`) | Passed |
| CLI `--version`, validate + demo on `examples/station.txt` | Passed; 8 paragraphs → 4 demonstration chunks |
| Real HTTP socket | Passed: `serve` on a loopback port; health, demo run, CSV export, foreign Host refused |
| Wheel build (offline, `pip wheel --no-build-isolation`) | Passed; all modules, static assets and dynamic version included |
| `ruff check` | Not run locally (ruff not installed); CI runs it |
| Browser session / layout QA | Unverified |
| Docker image build/run | Unverified |
| Real PDF extraction | Unverified locally: optional `pypdf` not installed; CI installs it |
| Live Gemini/OpenAI model behavior | Unverified; intentionally deferred until credentials are available |
| Retrieval/RAG benchmark reproduction | Not performed; historical notebooks retained |

The HTTP suite runs actual request bytes through the server's parser/handlers with
an in-memory socket. It verifies worker completion, source exports, persisted
reload, interrupted-state recovery, cancel/resume, source metadata, request
guards and credential isolation. It does not establish that a browser renders the UI correctly.

The next integration session should follow the browser/provider checklist in
[MAINTENANCE.md](MAINTENANCE.md) and record its results here. Do not treat the
offline midpoint demo as an assessment of semantic quality.
