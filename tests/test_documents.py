from io import BytesIO
import importlib.util
import json
import unittest
from zipfile import ZipFile

import offline  # noqa: F401
from lumberchunker.documents import Document, Paragraph, load_bytes
from lumberchunker import DemoProvider, segment
from lumberchunker.results import export_result


class DocumentTests(unittest.TestCase):
    def test_blank_line_splitting_preserves_source(self):
        doc = Document.from_text(" \r\nAlpha\r\nline\r\n \r\nBeta\r\n\r\n")
        self.assertEqual(len(doc.paragraphs), 2)
        self.assertEqual(Document.from_dict(doc.to_dict()), doc)
        self.assertEqual("".join(c["text"] for c in segment(doc, DemoProvider())["chunks"]), doc.text)

    def test_json_records_preserve_internal_blank_lines_and_chapters(self):
        data = [{"Chunk": "one\n\nparagraph", "Chapter": "A"}, {"Chunk": "two", "Chapter": "B"}]
        doc = load_bytes("source.json", json.dumps(data).encode())
        self.assertEqual(len(doc.paragraphs), 2)
        self.assertEqual(doc.records(), data)

    def test_invalid_inputs(self):
        for filename, data in [("a.txt", b"  \n\n"), ("a.txt", b"a\x00b"), ("a.txt", b"\xff"),
                               ("a.exe", b"words"), ("a.json", b"{}"), ("a.json", b"[null]"),
                               ("a.json", b"[\"\"]"), ("a.json", b"not json"), ("a.epub", b"invalid")]:
            with self.subTest(filename=filename, data=data), self.assertRaises(ValueError):
                load_bytes(filename, data)

    def test_reject_overlapping_or_missing_offsets(self):
        for paragraphs in [(Paragraph(1, 3),), (Paragraph(0, 1),),
                           (Paragraph(0, 2), Paragraph(1, 3))]:
            with self.subTest(), self.assertRaises(ValueError):
                Document("abc", paragraphs).validate()

    def test_epub_follows_spine_instead_of_archive_order(self):
        stream = BytesIO()
        with ZipFile(stream, "w") as archive:
            archive.writestr("META-INF/container.xml", '<container><rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>')
            archive.writestr("OEBPS/content.opf", '<package><manifest><item id="b" href="b.xhtml" media-type="application/xhtml+xml"/><item id="a" href="a.xhtml" media-type="application/xhtml+xml"/></manifest><spine><itemref idref="a"/><itemref idref="b"/></spine></package>')
            archive.writestr("OEBPS/b.xhtml", '<p>Second &amp; last</p>')
            archive.writestr("OEBPS/a.xhtml", '<script>hidden</script><p>First <em>chapter</em></p>')
        doc = load_bytes("book.epub", stream.getvalue())
        self.assertEqual([r["Chunk"] for r in doc.records()], ["First chapter", "Second & last"])

    def test_exports_are_consistent(self):
        doc = Document.from_text("=DANGEROUS()\n\nSecond")
        result = segment(doc, DemoProvider())
        self.assertEqual(export_result(result, "txt")[0].decode(), doc.text)
        self.assertEqual(json.loads(export_result(result, "json")[0]), result)
        csv = export_result(result, "csv")[0].decode("utf-8-sig")
        self.assertIn("'=DANGEROUS()", csv)
        with self.assertRaises(ValueError):
            export_result(result, "html")

    def test_size_limit(self):
        with self.assertRaises(ValueError):
            load_bytes("large.txt", b"a" * (10 * 1024 * 1024 + 1))

    @unittest.skipUnless(importlib.util.find_spec("pypdf"), "Optional pypdf is not installed")
    def test_real_pdf_text_extraction(self):
        from pypdf import PdfWriter
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
        writer = PdfWriter()
        page = writer.add_blank_page(width=612, height=792)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"):
            DictionaryObject({NameObject("/F1"): writer._add_object(font)})})
        stream = DecodedStreamObject()
        stream.set_data(b"BT /F1 12 Tf 72 700 Td (A narrative paragraph.) Tj ET")
        page[NameObject("/Contents")] = writer._add_object(stream)
        output = BytesIO()
        writer.write(output)
        doc = load_bytes("book.pdf", output.getvalue())
        self.assertIn("A narrative paragraph.", doc.text)


if __name__ == "__main__":
    unittest.main()
