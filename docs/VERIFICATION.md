# Verification snapshot — 2026-12-10

This records checks actually run. No model API requests were made and no keys
were used. The offline suites block any connection beyond loopback, so they need
no credentials or API credits. GitHub Actions (`.github/workflows/tests.yml`) re-runs
them on every push and pull request.

| Check | Result |
| --- | --- |
| Python 3.12 offline suite (`python -m unittest discover -s tests`), with `pypdf` 6.6 | 67 passed |
| Python 3.11 and 3.13 offline suite, without `pypdf` | 66 passed, 1 optional PDF test skipped |
| Frontend Node interaction tests (`node --test tests/frontend.test.cjs`) | 4 passed |
| JavaScript syntax (`node --check`) | Passed |
| CLI demo on `examples/station.txt` | Passed; 8 paragraphs → 4 demonstration chunks |
| Wheel build (`python -m build --no-isolation`) | Passed; all modules and static assets included |
| Static name/syntax check (`pyflakes`) | Clean, apart from the intentional `import offline  # noqa: F401` |
| `ruff check` | Not run locally (ruff not installed); runs in CI |
| Python 3.10 | Not run locally; runs in CI |
| Browser session / layout QA | Unverified |
| Docker image build/run | Unverified |
| Live Gemini/OpenAI model behavior | Unverified; needs credentials |
| Retrieval/RAG benchmark reproduction | Not performed; historical notebooks retained |

The HTTP suite runs request bytes through the server's parser and handlers with
an in-memory socket. It covers worker completion, source exports, reloading saved
runs, interrupted-run recovery, cancel/resume, source metadata, request guards and
credential isolation. It does not show that a browser renders the UI correctly.

The next integration session should follow the browser/provider checklist in
[MAINTENANCE.md](MAINTENANCE.md) and record its results here. Do not treat the
offline midpoint demo as an assessment of semantic quality.
