import os
import tempfile
import unittest

from pdfqa.__main__ import main as cli_main
from pdfqa.baselines import NaiveSubstringQA, WholeDocBM25QA
from pdfqa.benchmark import evaluate, run_benchmark
from pdfqa.pdf_extract import extract_pages
from pdfqa.qa import PdfQA
from pdfqa.synthetic import build_dataset, document_pages, make_pdf


class TestDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs, cls.questions = build_dataset()
        cls.pages = []
        for name, data in cls.docs.items():
            cls.pages.extend(extract_pages(data, doc=name))

    def test_dataset_shape(self):
        self.assertEqual(len(self.docs), 8)
        self.assertEqual(len(self.pages), 32)
        answerable = [q for q in self.questions if q.expected]
        unanswerable = [q for q in self.questions if not q.expected]
        self.assertEqual(len(answerable), 16)
        self.assertEqual(len(unanswerable), 8)

    def test_gold_answer_on_gold_page(self):
        by_key = {(p.doc, p.number): p.text for p in self.pages}
        for q in self.questions:
            if q.expected:
                self.assertIn(q.expected.lower(),
                              by_key[(q.doc, q.page)].lower(), q.question)

    def test_extraction_recovers_source_text(self):
        source = document_pages()["harbor-guide.pdf"][1]
        extracted = [p for p in self.pages
                     if p.doc == "harbor-guide.pdf" and p.number == 2][0]
        self.assertIn("Larkspur Island departs at 06:40", extracted.text)
        self.assertIn("Larkspur", source)

    def test_make_pdf_header_and_eof(self):
        pdf = make_pdf(["Hello."])
        self.assertTrue(pdf.startswith(b"%PDF-"))
        self.assertIn(b"%%EOF", pdf)


class TestBenchmarkResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs, cls.questions = build_dataset()
        cls.pages = []
        for name, data in cls.docs.items():
            cls.pages.extend(extract_pages(data, doc=name))

    def test_pdfqa_perfect_on_synthetic(self):
        result = evaluate(PdfQA(self.pages), self.questions, repeats=2)
        self.assertEqual(result.answer_accuracy, 1.0)
        self.assertEqual(result.citation_accuracy, 1.0)
        self.assertEqual(result.abstention_rate, 1.0)

    def test_naive_baseline_fails_citations_and_abstention(self):
        result = evaluate(NaiveSubstringQA(self.pages), self.questions, repeats=2)
        self.assertLess(result.citation_accuracy, 0.5)
        self.assertEqual(result.abstention_rate, 0.0)

    def test_whole_doc_baseline_cannot_cite_page(self):
        result = evaluate(WholeDocBM25QA(self.pages), self.questions, repeats=2)
        # Finds the right sentence often, but page citation is always p.1
        # and no gold answer sits on page 1.
        self.assertGreater(result.answer_accuracy, 0.5)
        self.assertEqual(result.citation_accuracy, 0.0)

    def test_run_benchmark_returns_three_systems(self):
        results = run_benchmark()
        self.assertEqual(len(results), 3)
        for r in results:
            self.assertEqual(r.n_answerable, 16)
            self.assertEqual(r.n_unanswerable, 8)
            self.assertGreater(r.mean_latency_ms, 0)


class TestCLI(unittest.TestCase):
    def test_cli_ask(self):
        pdf = make_pdf(["Intro about ferries.",
                        "The ferry to Larkspur Island departs at 06:40 daily."])
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as fh:
            fh.write(pdf)
            path = fh.name
        try:
            rc = cli_main([path, "--ask",
                           "When does the ferry to Larkspur Island depart?"])
            self.assertEqual(rc, 0)
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
