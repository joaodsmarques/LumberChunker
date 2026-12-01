"""The result schema and every export format derived from it.

A result is a plain JSON-compatible dict so it can be persisted, served to the
browser, and returned from the Python API unchanged. This module is the one place
that builds that shape; change ``SCHEMA_VERSION`` whenever a field's meaning does.
"""

import csv
from dataclasses import asdict
import io
import json

SCHEMA_VERSION = 1
FORMATS = ("json", "txt", "csv")


def estimate_tokens(text):
    """Original research approximation, not a model tokenizer."""
    return round(1.2 * len(text.split()))


def build_result(document, boundaries, config, provider, trace, *, algorithm, demo):
    chunks = []
    ends = boundaries + [len(document.paragraphs)]
    for index, (start, end) in enumerate(zip([0] + boundaries, ends)):
        # Separators between paragraphs belong to the preceding chunk, so the
        # concatenated chunk texts reproduce the document exactly.
        first = 0 if start == 0 else document.paragraphs[start].start
        last = len(document.text) if end == len(document.paragraphs) else document.paragraphs[end].start
        chapters = list(dict.fromkeys(p.chapter for p in document.paragraphs[start:end] if p.chapter))
        text = document.text[first:last]
        chunks.append({"id": index, "start_paragraph": start, "end_paragraph": end,
                       "start_char": first, "end_char": last, "chapters": chapters,
                       "text": text, "estimated_tokens": estimate_tokens(text)})
    return {"schema_version": SCHEMA_VERSION, "algorithm": algorithm,
            "provider": provider.name, "model": provider.model, "demo": demo,
            "config": asdict(config), "paragraph_count": len(document.paragraphs),
            "chunks": chunks, "trace": trace}


def _spreadsheet_safe(value):
    # Spreadsheet applications execute formula-like cells, even in CSV.
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")) else value


def export_result(result, format="json"):
    """Return ``(bytes, media_type)`` for one of ``FORMATS``."""
    if format == "json":
        return json.dumps(result, indent=2, ensure_ascii=False).encode("utf-8"), "application/json"
    if format == "txt":
        return "".join(chunk["text"] for chunk in result["chunks"]).encode("utf-8"), "text/plain"
    if format == "csv":
        output = io.StringIO(newline="")
        writer = csv.writer(output)
        writer.writerow(["Chunk ID", "Start Paragraph", "End Paragraph (exclusive)", "Chapter", "Chunk"])
        for chunk in result["chunks"]:
            writer.writerow([chunk["id"], chunk["start_paragraph"], chunk["end_paragraph"],
                             _spreadsheet_safe(" and ".join(chunk["chapters"])),
                             _spreadsheet_safe(chunk["text"])])
        return output.getvalue().encode("utf-8-sig"), "text/csv"
    raise ValueError(f"Export format must be one of: {', '.join(FORMATS)}.")
