import unittest
import zlib

from pdfqa.pdf_extract import extract_pages, extract_text_from_content
from pdfqa.synthetic import make_pdf


def raw_pdf(objects):
    out = bytearray(b"%PDF-1.4\n")
    for i, body in enumerate(objects, start=1):
        out.extend(f"{i} 0 obj\n".encode())
        out.extend(body if isinstance(body, bytes) else body.encode())
        out.extend(b"\nendobj\n")
    out.extend(b"%%EOF\n")
    return bytes(out)


def stream_obj(content: bytes, compress=False):
    if compress:
        data = zlib.compress(content)
        return (b"<< /Length " + str(len(data)).encode()
                + b" /Filter /FlateDecode >>\nstream\n" + data + b"\nendstream")
    return (b"<< /Length " + str(len(content)).encode()
            + b" >>\nstream\n" + content + b"\nendstream")


class TestSyntheticRoundTrip(unittest.TestCase):
    def test_page_count_and_order(self):
        pdf = make_pdf(["First page text.", "Second page text.", "Third."])
        pages = extract_pages(pdf, doc="x.pdf")
        self.assertEqual([p.number for p in pages], [1, 2, 3])
        self.assertIn("First", pages[0].text)
        self.assertIn("Second", pages[1].text)

    def test_doc_name_carried(self):
        pages = extract_pages(make_pdf(["Hello."]), doc="report.pdf")
        self.assertEqual(pages[0].doc, "report.pdf")

    def test_uncompressed_stream(self):
        pdf = make_pdf(["Plain uncompressed text here."], compress=False)
        pages = extract_pages(pdf)
        self.assertIn("uncompressed", pages[0].text)

    def test_flate_stream(self):
        pdf = make_pdf(["Compressed flate text here."], compress=True)
        pages = extract_pages(pdf)
        self.assertIn("Compressed", pages[0].text)

    def test_parentheses_and_backslash_escaped(self):
        pdf = make_pdf([r"Cost (approx) is 50\50 split."])
        pages = extract_pages(pdf)
        self.assertIn("(approx)", pages[0].text)
        self.assertIn(r"50\50", pages[0].text)

    def test_empty_page_yields_empty_text(self):
        pages = extract_pages(make_pdf(["", "Has text."]))
        self.assertEqual(pages[0].text, "")
        self.assertIn("Has text", pages[1].text)

    def test_non_pdf_raises(self):
        with self.assertRaises(ValueError):
            extract_pages(b"this is not a pdf")


class TestContentOperators(unittest.TestCase):
    def test_tj_operator(self):
        self.assertEqual(
            extract_text_from_content(b"BT (Hello world) Tj ET"),
            "Hello world")

    def test_tj_array_joins_fragments(self):
        text = extract_text_from_content(b"BT [(Hel) 20 (lo) -30 ( world)] TJ ET")
        self.assertEqual(text, "Hello world")

    def test_tj_array_large_kern_becomes_space(self):
        text = extract_text_from_content(b"BT [(Hello) -300 (world)] TJ ET")
        self.assertEqual(text, "Hello world")

    def test_hex_string(self):
        # <48656c6c6f> = "Hello"
        text = extract_text_from_content(b"BT <48656C6C6F> Tj ET")
        self.assertEqual(text, "Hello")

    def test_hex_utf16be_with_bom(self):
        raw = "Hi".encode("utf-16-be")
        hexs = (b"\xfe\xff" + raw).hex().encode()
        text = extract_text_from_content(b"BT <" + hexs + b"> Tj ET")
        self.assertEqual(text, "Hi")

    def test_literal_escapes(self):
        text = extract_text_from_content(rb"BT (a\(b\)c\\d\ne) Tj ET")
        self.assertEqual(text, "a(b)c\\d\ne")

    def test_octal_escape(self):
        text = extract_text_from_content(rb"BT (\101\102) Tj ET")
        self.assertEqual(text, "AB")

    def test_nested_parentheses(self):
        text = extract_text_from_content(b"BT (outer (inner) end) Tj ET")
        self.assertEqual(text, "outer (inner) end")

    def test_td_and_tstar_line_breaks(self):
        text = extract_text_from_content(
            b"BT (line one) Tj T* (line two) Tj 0 -14 Td (line three) Tj ET")
        self.assertIn("line one\nline two", text)
        self.assertIn("line three", text)

    def test_quote_operator(self):
        text = extract_text_from_content(b"BT (first) Tj (second) ' ET")
        self.assertIn("first", text)
        self.assertIn("second", text)

    def test_no_text_operators(self):
        self.assertEqual(
            extract_text_from_content(b"q 1 0 0 1 0 0 cm /Im1 Do Q"), "")


class TestPageAssembly(unittest.TestCase):
    def test_contents_array(self):
        pdf = raw_pdf([
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /Contents [4 0 R 5 0 R] >>",
            stream_obj(b"BT (Part one.) Tj ET"),
            stream_obj(b"BT (Part two.) Tj ET"),
        ])
        pages = extract_pages(pdf)
        self.assertEqual(len(pages), 1)
        self.assertIn("Part one.", pages[0].text)
        self.assertIn("Part two.", pages[0].text)

    def test_pages_type_not_counted_as_page(self):
        pdf = make_pdf(["Only page."])
        self.assertEqual(len(extract_pages(pdf)), 1)

    def test_fallback_without_page_objects(self):
        pdf = raw_pdf([
            stream_obj(b"BT (Stream one text.) Tj ET"),
            stream_obj(b"BT (Stream two text.) Tj ET"),
        ])
        pages = extract_pages(pdf)
        self.assertEqual(len(pages), 2)
        self.assertIn("Stream two", pages[1].text)

    def test_scanned_page_no_text(self):
        # A page whose content only draws an image: no text layer.
        pdf = raw_pdf([
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /Contents 4 0 R >>",
            stream_obj(b"q 612 0 0 792 0 0 cm /Im1 Do Q"),
        ])
        pages = extract_pages(pdf)
        self.assertEqual(pages[0].text, "")

    def test_corrupt_flate_stream_does_not_crash(self):
        pdf = raw_pdf([
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /Contents 4 0 R >>",
            b"<< /Filter /FlateDecode >>\nstream\nnot-zlib-data\nendstream",
        ])
        pages = extract_pages(pdf)
        self.assertEqual(pages[0].text, "")


if __name__ == "__main__":
    unittest.main()
