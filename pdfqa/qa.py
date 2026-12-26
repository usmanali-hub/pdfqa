"""Extractive question answering with page-level citations.

The answer is a sentence copied verbatim from the best-matching page,
followed by a [doc p.N] citation. When retrieval evidence is weak the
system abstains instead of guessing: a wrong citation is worse than
no answer for document QA.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .pdf_extract import Page
from .retrieval import BM25Index, Chunk, tokenize

_SENTENCE_RE = re.compile(r"[^.!?\n]+[.!?]?")

ABSTAIN_TEXT = "I don't have enough evidence in the documents to answer that."


@dataclass
class Answer:
    text: str
    doc: str | None
    page: int | None
    score: float
    abstained: bool

    def render(self) -> str:
        if self.abstained:
            return ABSTAIN_TEXT
        return f"{self.text} [{self.doc} p.{self.page}]"


def split_sentences(text: str) -> list[str]:
    sentences = []
    for raw in _SENTENCE_RE.findall(text.replace("\n", " ")):
        s = " ".join(raw.split()).strip()
        if len(s) >= 3:
            sentences.append(s)
    return sentences


def best_sentence(query: str, text: str, index: BM25Index | None = None) -> str:
    """Sentence with the highest idf-weighted query-term overlap."""
    terms = set(tokenize(query))
    sentences = split_sentences(text)
    if not sentences:
        return ""
    best, best_score = sentences[0], -1.0
    for sentence in sentences:
        sent_terms = set(tokenize(sentence))
        overlap = terms & sent_terms
        if index is not None:
            score = sum(index.idf(t) for t in overlap)
        else:
            score = float(len(overlap))
        # Prefer informative (longer) sentences on ties, mildly.
        score += min(len(sentence), 200) / 10000.0
        if score > best_score:
            best, best_score = sentence, score
    return best


class PdfQA:
    """Page-chunked BM25 + extractive sentence answer + abstention.

    Abstention rule: abstain when no page scores above ``min_score`` or
    when the best page covers less than ``min_coverage`` of the distinct
    query terms. Both thresholds are constructor parameters so the
    trade-off is explicit and testable.
    """

    def __init__(
        self,
        pages: list[Page],
        min_score: float = 2.0,
        min_coverage: float = 0.5,
    ):
        self.pages = list(pages)
        self.min_score = min_score
        self.min_coverage = min_coverage
        self.chunks = [
            Chunk(doc=p.doc, page=p.number, text=p.text)
            for p in self.pages if p.text.strip()
        ]
        self.index = BM25Index(self.chunks)

    @classmethod
    def from_pdf_bytes(cls, docs: dict[str, bytes], **kwargs) -> "PdfQA":
        from .pdf_extract import extract_pages
        pages: list[Page] = []
        for name, data in docs.items():
            pages.extend(extract_pages(data, doc=name))
        return cls(pages, **kwargs)

    def answer(self, question: str) -> Answer:
        results = self.index.search(question, top_k=5)
        if not results:
            return Answer("", None, None, 0.0, abstained=True)
        top = results[0]
        idx = self.chunks.index(top.chunk)
        coverage = self.index.query_coverage(question, idx)
        if top.score < self.min_score or coverage < self.min_coverage:
            return Answer("", None, None, top.score, abstained=True)
        sentence = best_sentence(question, top.chunk.text, self.index)
        if not sentence:
            return Answer("", None, None, top.score, abstained=True)
        return Answer(
            text=sentence,
            doc=top.chunk.doc,
            page=top.chunk.page,
            score=top.score,
            abstained=False,
        )
