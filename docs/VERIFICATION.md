# Verification snapshot — 2026-11-30

This records checks actually run after the provider/checkpoint/run-store refactor.
No model API requests were made and no keys were provisioned. The repository has
no CI, so nothing here was re-run automatically.

The offline test suites listed first were run on that date and later removed from
the repository. Their results describe the code as it was then; they cannot be
re-run from this checkout.

| Check | Result |
| --- | --- |
| Python 3.14 offline suite (since removed) | 59 passed, 1 optional PDF integration skipped |
| Frontend Node interaction tests (since removed) | 4 passed |
| JavaScript syntax (`node --check`) | Passed |
| CLI `--version`, validate + demo on `examples/station.txt` | Passed; 8 paragraphs → 4 demonstration chunks |
| Real HTTP socket | Passed: `serve` on a loopback port; health, demo run, CSV export, foreign Host refused |
| Wheel build (offline, `pip wheel --no-build-isolation`) | Passed; all modules, static assets and dynamic version included |
| `ruff check` | Not run (ruff not installed) |
| Python 3.10–3.13 | Unverified |
| Browser session / layout QA | Unverified |
| Docker image build/run | Unverified |
| Real PDF extraction | Unverified: optional `pypdf` not installed |
| Live Gemini/OpenAI model behavior | Unverified; intentionally deferred until credentials are available |
| Retrieval/RAG benchmark reproduction | Not performed; historical notebooks retained |

The removed HTTP suite ran request bytes through the server's parser and handlers
with an in-memory socket. It covered worker completion, source exports, reloading
saved runs, interrupted-run recovery, cancel/resume, source metadata, request
guards and credential isolation. It did not show that a browser renders the UI correctly.

The next integration session should follow the browser/provider checklist in
[MAINTENANCE.md](MAINTENANCE.md) and record its results here. Do not treat the
offline midpoint demo as an assessment of semantic quality.
