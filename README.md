# LumberChunker 🪓
This is the official repository for the paper [LumberChunker: Long-Form Narrative Document Segmentation](
https://doi.org/10.48550/arXiv.2406.17526) by André V. Duarte, João D.S. Marques, Miguel Graça, Miguel Freire, Lei Li and Arlindo L. Oliveira<br>

**Quick links:**  
[Paper](https://doi.org/10.48550/arXiv.2406.17526) | [Blog Post](https://avduarte333.github.io/projects/lumberchunker/) | [GutenQA Dataset](https://huggingface.co/datasets/LumberChunker/GutenQA)

LumberChunker is a method leveraging an LLM to dynamically segment documents into semantically independent chunks. It iteratively prompts the LLM to identify the point within a group of sequential passages where the content begins to shift.

![GitHub Logo](LumberChunker_pipeline.png)


---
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

### Live semantic segmentation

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

### Installable package and command line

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

# Resume after failure/interruption with identical input/settings/model:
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

### Python API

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

#### Custom providers

Any object with `name`, `model`, and `complete(system, user, temperature) -> str`
satisfies `lumberchunker.Provider`; no subclassing is needed. `complete` returns the
model's raw reply, which must be `Answer: ID <number>` for a paragraph inside the
window; any other reply retries the same window.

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
offer the built-in providers only. See [methodology](docs/METHODOLOGY.md) for
edge-case behavior and why this implementation does not reproduce legacy outputs
byte for byte.

### Docker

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

## Maintenance and verification

This repository does not currently include an automated test suite or CI. Check
a change with the offline demo, which needs no credentials or network access:

```bash
lumberchunker validate examples/station.txt
lumberchunker segment examples/station.txt --provider demo --output /tmp/station-check.json
lumberchunker serve --open
```

`segment` refuses to overwrite an existing output file, so delete the old one or
choose a new path before running it again.

See the [maintainer guide](docs/MAINTENANCE.md) for the code map, review findings,
the release checklist, and remaining integration checks, and the
[verification snapshot](docs/VERIFICATION.md) for what has been checked so far.

The original `Code/` scripts/notebooks and `Example/` results are retained as
historical research artifacts. The supported user entry point is the
`lumberchunker` package, CLI, or browser interface.
---

### 📚 [GutenQA](https://huggingface.co/datasets/LumberChunker/GutenQA)
GutenQA consists of book passages manually extracted from Project Gutenberg and subsequently segmented using LumberChunker.<br>
It features: **100 Public Domain Narrative Books** and **30 Question-Answer Pairs** per Book.<br>

The dataset is organized into the following columns:
- `Book Name`: The title of the book from which the passage is extracted.
- `Book ID`: A unique integer identifier assigned to each book.
- `Chunk ID`: An integer identifier for each chunk of the book. Chunks are listed in the sequence they appear in the book.
- `Chapter`: The name(s) of the chapter(s) from which the chunk is derived. If LumberChunker merged paragraphs from multiple chapters, the names of all relevant chapters are included.
- `Question`: A question pertaining to the specific chunk of text. Note that not every chunk has an associated question, as only 30 questions are generated per book.
- `Answer`: The answer corresponding to the question related to that chunk.
- `Chunk Must Contain`: A specific substring from the chunk indicating where the answer can be found. This ensures that, despite the chunking methodology, the correct chunk includes this particular string.



---
### 📖 GutenQA Alternative Chunking Formats (Used for Baseline Methods)
We also release the same corpus present on GutenQA with different chunk granularities.
- [Paragraph](https://huggingface.co/datasets/LumberChunker/GutenQA_Paragraphs): Books are extracted manually from Project Gutenberg. This is the format of the extraction prior to segmentation with LumberChunker.
- [Recursive Chunks](https://huggingface.co/datasets/LumberChunker/GutenQA_Recursive): Documents are segmented based on a hierarchy of separators such as paragraph breaks, new lines, spaces, and individual characters, using Langchain's [RecursiveCharacterTextSplitter](https://api.python.langchain.com/en/latest/character/langchain_text_splitters.character.RecursiveCharacterTextSplitter.html) function.
- [Semantic Chunks](https://huggingface.co/datasets/LumberChunker/GutenQA_Semantic): Paragraph Chunks are embedded with OpenAI's text-ada-embedding-002. Text is segmented by identifying break points based on significant changes in adjacent chunks embedding distances.
- [Propositions](https://huggingface.co/datasets/LumberChunker/GutenQA_Propositions): Text is segmented as introduced in the paper [Dense X Retrieval](https://arxiv.org/abs/2312.06648). Generated questions are provided along with the correct Proposition Answer.


---
### 🤝 Compatibility
LumberChunker is compatible with any LLM with strong reasoning capabilities.<br>
- In our code, we provide implementation for Gemini and ChatGPT, but in fact models like LLaMA-3, Mixtral 8x7B or Command+R can also be used.<br>


---
## 💬 Citation

If you find this work useful, please consider citing our paper:

```bibtex
@inproceedings{duarte-etal-2024-lumberchunker,
    title = "{L}umber{C}hunker: Long-Form Narrative Document Segmentation",
    author = "Duarte, Andr{\'e} V.  and Marques, Jo{\~a}o DS  and Gra{\c{c}}a, Miguel  and Freire, Miguel  and Li, Lei  and Oliveira, Arlindo L.",
    editor = "Al-Onaizan, Yaser  and Bansal, Mohit  and Chen, Yun-Nung",
    booktitle = "Findings of the Association for Computational Linguistics: EMNLP 2024",
    month = nov,
    year = "2024",
    address = "Miami, Florida, USA",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2024.findings-emnlp.377/",
    doi = "10.18653/v1/2024.findings-emnlp.377",
    pages = "6473--6486"
}
```


