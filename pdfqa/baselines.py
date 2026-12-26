"""Baselines the page-level system is measured against.

1. Naive substring: scan pages in order, return the first sentence
   containing any query term as a substring. No ranking, no abstention
   while any term matches anywhere.
2. No-page (whole-document) BM25: rank whole documents instead of
   pages, extract the best sentence from the winning document, and
   cite page 1 because the method has no page information. This
   isolates what page-level chunking buys: citation accuracy.
"""
from __future__ import annotations

from .pdf_extract import Page
from .qa import Answer, best_sentence, split_sentences
from .retrieval import BM25Index, Chunk, tokenize


class NaiveSubstringQA:
    def __init__(self, pages: list[Page]):
        self.pages = list(pages)

    def answer(self, question: str) -> Answer:
        terms = tokenize(question)
        for page in self.pages:
            for sentence in split_sentences(page.text):
                lowered = sentence.lower()
                if any(term in lowered for term in terms):
                    return Answer(sentence, page.doc, page.number,
                                  score=1.0, abstained=False)
        return Answer("", None, None, 0.0, abstained=True)


class WholeDocBM25QA:
    """BM25 over whole documents; citation page is always 1."""

    def __init__(self, pages: list[Page]):
        docs: dict[str, list[str]] = {}
        for page in pages:
            docs.setdefault(page.doc, []).append(page.text)
        self.chunks = [
            Chunk(doc=name, page=1, text="\n".join(texts))
            for name, texts in docs.items() if any(t.strip() for t in texts)
        ]
        self.index = BM25Index(self.chunks)

    def answer(self, question: str) -> Answer:
        results = self.index.search(question, top_k=1)
        if not results:
            return Answer("", None, None, 0.0, abstained=True)
        top = results[0]
        sentence = best_sentence(question, top.chunk.text, self.index)
        return Answer(sentence, top.chunk.doc, 1, top.score, abstained=False)
