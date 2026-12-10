"""Local inputs and exact source offsets; importing never downloads datasets."""

from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import posixpath
import re
import xml.etree.ElementTree as ET
from zipfile import BadZipFile, ZipFile

MAX_BYTES = 10 * 1024 * 1024


@dataclass(frozen=True)
class Paragraph:
    start: int
    end: int
    chapter: str = ""


@dataclass(frozen=True)
class Document:
    text: str
    paragraphs: tuple[Paragraph, ...]

    @classmethod
    def from_text(cls, text: str):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Supply a nonempty document.")
        if len(text.encode("utf-8")) > MAX_BYTES:
            raise ValueError("Document exceeds the 10 MB limit.")
        if "\x00" in text:
            raise ValueError("Document contains NUL bytes; supply a text document.")
        # Blank lines separate paragraphs. Keep every original character in text;
        # chunk offsets assign separators to the preceding chunk.
        paragraphs = []
        start = 0
        for match in re.finditer(r"\r?\n[ \t]*\r?\n(?:[ \t]*\r?\n)*", text):
            if text[start:match.start()].strip():
                paragraphs.append(Paragraph(start, match.start()))
            start = match.end()
        if text[start:].strip():
            paragraphs.append(Paragraph(start, len(text)))
        return cls(text, tuple(paragraphs))

    @classmethod
    def from_records(cls, records):
        if not isinstance(records, list) or not records:
            raise ValueError("JSON must be a nonempty list of paragraphs or {Chunk, Chapter} records.")
        parts, paragraphs, offset = [], [], 0
        for record in records:
            if isinstance(record, str):
                text, chapter = record, ""
            elif isinstance(record, dict):
                text, chapter = record.get("Chunk"), record.get("Chapter", "")
            else:
                raise ValueError("Each paragraph must be a string or a {Chunk, Chapter} record.")
            if not isinstance(text, str) or not text.strip() or not isinstance(chapter, str):
                raise ValueError("Each Chunk must be nonempty text and Chapter must be a string.")
            paragraphs.append(Paragraph(offset, offset + len(text), chapter))
            parts.append(text)
            offset += len(text) + 2
        combined = "\n\n".join(parts)
        cls.from_text(combined)  # shared size/binary validation
        return cls(combined, tuple(paragraphs))

    def validate(self):
        self.from_text(self.text)
        if not self.paragraphs:
            raise ValueError("Document has no paragraphs.")
        previous = 0
        for paragraph in self.paragraphs:
            if (not isinstance(paragraph, Paragraph)
                    or type(paragraph.start) is not int or type(paragraph.end) is not int
                    or not previous <= paragraph.start < paragraph.end <= len(self.text)
                    or self.text[previous:paragraph.start].strip()
                    or not self.text[paragraph.start:paragraph.end].strip()
                    or not isinstance(paragraph.chapter, str)):
                raise ValueError("Invalid paragraph offsets or chapter metadata.")
            previous = paragraph.end
        if self.text[previous:].strip():
            raise ValueError("Paragraphs do not cover the document.")

    def records(self):
        return [{"Chunk": self.text[p.start:p.end], "Chapter": p.chapter} for p in self.paragraphs]

    def to_dict(self):
        return {"text": self.text, "paragraphs": [asdict(p) for p in self.paragraphs]}

    @classmethod
    def from_dict(cls, value):
        try:
            document = cls(value["text"], tuple(Paragraph(**p) for p in value["paragraphs"]))
            document.validate()
            return document
        except (KeyError, TypeError) as exc:
            raise ValueError("Invalid saved document.") from exc


class _HTMLText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.hidden += 1
        if not self.hidden and tag in {"p", "div", "br", "h1", "h2", "h3", "li"}:
            self.parts.append("\n\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style"}:
            self.hidden = max(0, self.hidden - 1)
        if not self.hidden and tag in {"p", "div", "h1", "h2", "h3", "li"}:
            self.parts.append("\n\n")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def _epub(data):
    try:
        with ZipFile(BytesIO(data)) as archive:
            if sum(i.file_size for i in archive.infolist()) > 50 * 1024 * 1024:
                raise ValueError("EPUB expands beyond the 50 MB limit.")
            container = ET.fromstring(archive.read("META-INF/container.xml"))
            rootfile = container.find(".//{*}rootfile")
            package = rootfile.attrib["full-path"]
            root = ET.fromstring(archive.read(package))
            manifest = {item.attrib["id"]: item.attrib for item in root.findall(".//{*}manifest/{*}item")}
            sections = []
            for item in root.findall(".//{*}spine/{*}itemref"):
                if item.attrib.get("linear") == "no":
                    continue
                entry = manifest[item.attrib["idref"]]
                if entry.get("media-type") != "application/xhtml+xml":
                    continue
                from urllib.parse import unquote
                path = posixpath.normpath(str(PurePosixPath(package).parent / unquote(entry["href"].split("#")[0])))
                parser = _HTMLText()
                parser.feed(archive.read(path).decode("utf-8-sig"))
                sections.append("".join(parser.parts))
            return Document.from_text("\n\n".join(sections))
    except (BadZipFile, KeyError, ET.ParseError, UnicodeError, RuntimeError) as exc:
        raise ValueError("Cannot read EPUB; check its container, spine, and UTF-8 content.") from exc


def load_bytes(filename: str, data: bytes) -> Document:
    if len(data) > MAX_BYTES:
        raise ValueError("File exceeds the 10 MB limit.")
    extension = Path(filename).suffix.lower()
    if extension == ".epub":
        return _epub(data)
    if extension == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ValueError('PDF support requires: pip install "lumberchunker[pdf]"') from exc
        try:
            reader = PdfReader(BytesIO(data))
            if reader.is_encrypted:
                raise ValueError("Decrypt the PDF before uploading.")
            text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("Cannot extract text from this PDF.") from exc
        if not text.strip():
            raise ValueError("PDF has no extractable text. OCR it first or upload TXT.")
        return Document.from_text(text)
    if extension not in {".txt", ".md", ".json"}:
        raise ValueError("Use a TXT, Markdown, JSON, EPUB, or text-based PDF file.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeError as exc:
        raise ValueError("Save text files as UTF-8 before uploading.") from exc
    if extension == ".json":
        try:
            return Document.from_records(json.loads(text))
        except json.JSONDecodeError as exc:
            raise ValueError("File is not valid JSON.") from exc
    return Document.from_text(text)


def load_document(path) -> Document:
    with Path(path).open("rb") as source:
        return load_bytes(str(path), source.read(MAX_BYTES + 1))
