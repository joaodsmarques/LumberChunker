# Using the 2026 version

This is the full guide for the `lumberchunker` package, command line, and browser app.
For the original paper script, see [`Code/LumberChunker-Segmentation.py`](../Code/LumberChunker-Segmentation.py).

## Run the browser interface

Python **3.10+** is required. From the repository root:

```bash
./launch.sh                 # macOS / Linux
# Windows: launch.bat
```

Or start directly, with **no installation or API key required**:

```bash
python3 -m lumberchunker serve --open
```

Open [http://127.0.0.1:5050](http://127.0.0.1:5050). Click **Load example**, then
**Segment document** to try the offline demonstration. Demo boundaries are
deterministic midpoints, **not semantic model decisions or paper results**.

The interface supports document upload, model
configuration, progress/activity, saved runs, cancellation, checkpoint resume,
chunk browsing/search, and downloads. The maintained implementation uses the
Python standard library for the UI and core; no frontend build is needed.

Inputs: UTF-8 TXT/Markdown, JSON paragraphs, EPUB (reading order), and text-based
PDF. PDF requires `pip install -e '.[pdf]'`; scanned PDFs need OCR beforehand.
Files are limited to 10 MB. Review extracted EPUB/PDF text in the editor before
running: layout extraction can change paragraph boundaries.

To change port: `python3 -m lumberchunker serve --port 5051 --open`.
Use one server process per data directory. Runs persist in `.lumberchunker/`;
`--data-dir PATH` chooses another location. Keep this local workstation server
on loopback; it is not a public, authenticated hosting service.

## Live semantic segmentation

Choose **Gemini API** or **OpenAI API**, enter a model ID available to your account,
and supply a key in the interface. Alternatively, set `GEMINI_API_KEY` or
`OPENAI_API_KEY` in the server's environment. Keys entered in the interface are
used only in memory for that run and cleared after submission. They are never
written to run/checkpoint files or returned to the browser. Supply the key again
when resuming if the server environment does not provide it. Native launch does
not automatically load `.env` files.

Live runs send document windows to the selected provider and may incur charges.
Use **provider default temperature** for models that reject explicit temperature.
No provider is initialized until selected, and model IDs have no hard-coded
default tied to a retired release. Live provider smoke tests remain to be run
with credentials.

## Installable package and command line

Installation is optional when running from this checkout:

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -e .

lumberchunker validate examples/station.txt
lumberchunker segment examples/station.txt --output /tmp/station-demo.json
```

Without installation, replace `lumberchunker` with `python3 -m lumberchunker`.

```bash
# Requires a provider key in the environment; makes live API requests:
lumberchunker segment book.txt --provider gemini --model YOUR_MODEL_ID \
  --output chunks.json --checkpoint checkpoint.json

# Resume after failure/interruption with the same input, threshold, temperature and model
# (--attempts and --retry-delay may change):
lumberchunker segment book.txt --provider gemini --model YOUR_MODEL_ID \
  --output chunks.json --checkpoint checkpoint.json --resume
```

Use `--threshold 550` (default), `--attempts 3`, `--omit-temperature` when needed,
or `--format csv` / `--format txt`. JSON contains chunks, source character offsets,
paragraph ranges (zero-based, end exclusive), chapter metadata and a boundary
trace. TXT reconstructs the source; JSON/CSV expose the chunk boundaries. CSV
escapes formula-like cells for spreadsheet use. Existing outputs are not
overwritten. Failed commands exit nonzero and retain completed checkpoint work.

JSON input preserves explicit paragraph units and can contain strings or records:

```json
[
  {"Chunk": "First paragraph.", "Chapter": "Chapter I"},
  {"Chunk": "Second paragraph.", "Chapter": "Chapter I"}
]
```

For an existing GutenQA dataframe, filter to **one book** and export its `Chunk`
and `Chapter` columns as a JSON records list. The CLI does not download datasets
or initialize retrieval/embedding models automatically.

## Python API

```python
from lumberchunker import Config, DemoProvider, Document, export_result, load_document, segment

document = Document.from_text("First paragraph.\n\nSecond paragraph.")  # or load_document("book.epub")
result = segment(document, DemoProvider(), Config(threshold=550))
assert "".join(chunk["text"] for chunk in result["chunks"]) == document.text
csv_bytes, media_type = export_result(result, "csv")
```

For live use, replace `DemoProvider()` with `GeminiProvider(model="YOUR_MODEL_ID")`
or `OpenAIProvider(model="YOUR_MODEL_ID")`, imported from `lumberchunker`, and set
the corresponding environment variable or pass `api_key=`. Pass `checkpoint=PATH`
(and `resume=True` to continue) to save progress after every boundary.

### Custom providers

Any object with `name`, `model`, and `complete(system, user, temperature) -> str`
satisfies `lumberchunker.Provider`; no subclassing is needed. `complete` returns the
model's raw reply, which must contain exactly one `Answer: ID <number>` for a
paragraph inside the window; any other reply retries the same window. Pass
`retry_after=SECONDS` to `ProviderError` to wait at least that long before retrying.

```python
from lumberchunker import ProviderError

class MyProvider:
    name, model = "my-llm", "my-model-v1"   # recorded in results and checkpoints

    def complete(self, system, user, temperature):
        try:
            return call_my_llm(system, user, temperature)
        except TimeoutError:
            raise ProviderError("My LLM timed out.", retryable=True) from None
```

Raise `ProviderError` for expected failures, with `retryable=True` only for
transient ones. Its message is shown to users, so keep secrets out of it. Any other
exception fails the run once and is reported by type name only. The name `demo` is
reserved for the offline demo. The built-in live providers accept `transport=` (a
function with the signature of `lumberchunker.providers.post_json`) for proxies or
offline fakes. Custom providers work through the Python API; the CLI and browser UI
offer the built-in providers only. See [methodology](METHODOLOGY.md) for
edge-case behavior and why this implementation does not reproduce legacy outputs
byte for byte.

## Docker

```bash
docker compose up --build -d
# Open http://127.0.0.1:5050
docker compose down
```

Compose publishes only to loopback and saves runs in a named volume. Optional
keys are read from the environment/Compose's `.env`, or entered per run in the
UI. The minimal image supports TXT/Markdown, JSON and EPUB; add the optional
`pypdf` dependency to the image if PDF extraction is needed. Initial image builds
require network access; offline demo runs do not.

## Maintenance

See the [maintainer guide](MAINTENANCE.md) for the code map, release checklist and
remaining work, and the [verification snapshot](VERIFICATION.md) for what has been checked so far.
