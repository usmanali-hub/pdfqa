import unittest

from pdfqa.pdf_extract import Page
from pdfqa.qa import ABSTAIN_TEXT, PdfQA, best_sentence, split_sentences
from pdfqa.retrieval import BM25Index, Chunk, tokenize
from pdfqa.synthetic import make_pdf


def page(doc, number, text):
    return Page(doc=doc, number=number, text=text)


PAGES = [
    page("a.pdf", 1, "The harbor guide explains ferry schedules for visitors."),
    page("a.pdf", 2, "The harbor ferry to Larkspur Island departs at 06:40 "
                     "from Pier 9 every weekday."),
    page("b.pdf", 1, "Stoneware clay is wedged for ten minutes before throwing."),
]


class TestTokenize(unittest.TestCase):
    def test_lowercase_and_punctuation(self):
        self.assertEqual(tokenize("Hello, WORLD!"), ["hello", "world"])

    def test_stopwords_dropped(self):
        self.assertNotIn("the", tokenize("the ferry and the pier"))

    def test_numbers_kept(self):
        self.assertIn("06", tokenize("departs at 06:40"))

    def test_plural_stem(self):
        self.assertEqual(tokenize("costs weighs signals"),
                         ["cost", "weigh", "signal"])

    def test_double_s_not_stemmed(self):
        self.assertEqual(tokenize("glass"), ["glass"])


class TestBM25(unittest.TestCase):
    def setUp(self):
        self.index = BM25Index([
            Chunk("a.pdf", 1, "ferry schedules and ticket offices"),
            Chunk("a.pdf", 2, "ferry to Larkspur Island departs at dawn"),
            Chunk("b.pdf", 1, "clay wedging and kiln firing"),
        ])

    def test_relevant_chunk_ranks_first(self):
        results = self.index.search("Larkspur Island ferry")
        self.assertEqual(results[0].chunk.page, 2)

    def test_no_match_returns_empty(self):
        self.assertEqual(self.index.search("zebra quantum"), [])

    def test_empty_query_returns_empty(self):
        self.assertEqual(self.index.search("the and of"), [])

    def test_rare_term_higher_idf(self):
        self.assertGreater(self.index.idf("larkspur"), self.index.idf("ferry"))

    def test_top_k_respected(self):
        self.assertLessEqual(len(self.index.search("ferry", top_k=1)), 1)

    def test_coverage_fraction(self):
        # chunk 1 (index 1) has ferry, larkspur, island; not zebra
        self.assertAlmostEqual(
            self.index.query_coverage("ferry larkspur island zebra", 1), 0.75)

    def test_empty_index(self):
        index = BM25Index([])
        self.assertEqual(index.search("ferry"), [])
        self.assertEqual(len(index), 0)


class TestSentences(unittest.TestCase):
    def test_split_sentences(self):
        s = split_sentences("First sentence here. Second one follows! Third?")
        self.assertEqual(len(s), 3)

    def test_best_sentence_picks_overlap(self):
        text = ("Cats sleep all day. The ferry departs at 06:40 from Pier 9. "
                "Dogs bark at night.")
        self.assertIn("06:40", best_sentence("when does the ferry depart", text))

    def test_best_sentence_empty_text(self):
        self.assertEqual(best_sentence("anything", ""), "")


class TestPdfQA(unittest.TestCase):
    def setUp(self):
        self.qa = PdfQA(PAGES)

    def test_answer_with_citation(self):
        ans = self.qa.answer("When does the harbor ferry to Larkspur Island depart?")
        self.assertFalse(ans.abstained)
        self.assertIn("06:40", ans.text)
        self.assertEqual(ans.doc, "a.pdf")
        self.assertEqual(ans.page, 2)
        self.assertTrue(ans.render().endswith("[a.pdf p.2]"))

    def test_abstains_on_unknown_topic(self):
        ans = self.qa.answer("What is the zebra quantum telescope price?")
        self.assertTrue(ans.abstained)
        self.assertEqual(ans.render(), ABSTAIN_TEXT)

    def test_abstains_on_low_coverage(self):
        # Only "ferry" matches; the rest of the question is absent.
        ans = self.qa.answer(
            "What is the ferry captain's home telephone number and salary?")
        self.assertTrue(ans.abstained)

    def test_empty_corpus_abstains(self):
        self.assertTrue(PdfQA([]).answer("anything at all").abstained)

    def test_textless_pages_ignored(self):
        qa = PdfQA([page("scan.pdf", 1, "")])
        self.assertTrue(qa.answer("ferry schedule").abstained)

    def test_from_pdf_bytes(self):
        pdf = make_pdf(["Intro page about ferries.",
                        "The ferry to Larkspur Island departs at 06:40 daily."])
        qa = PdfQA.from_pdf_bytes({"guide.pdf": pdf})
        ans = qa.answer("When does the ferry to Larkspur Island depart?")
        self.assertFalse(ans.abstained)
        self.assertEqual(ans.page, 2)
        self.assertIn("[guide.pdf p.2]", ans.render())

    def test_thresholds_are_parameters(self):
        strict = PdfQA(PAGES, min_coverage=1.0)
        ans = strict.answer(
            "Exactly when does the harbor ferry to Larkspur Island depart?")
        self.assertTrue(ans.abstained)  # "exactly" is not on the page


if __name__ == "__main__":
    unittest.main()
