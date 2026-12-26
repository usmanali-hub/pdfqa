"""Benchmark: page-level BM25 vs naive substring vs whole-document BM25.

Metrics on the labelled synthetic set (see synthetic.py):
- answer accuracy: expected substring present in the returned sentence
  (answerable questions only)
- citation page accuracy: cited doc and page equal the gold doc/page
  (answerable questions only)
- abstention rate on unanswerable questions (higher is better)
- mean latency per query in milliseconds (index built once, queries
  repeated to reduce timer noise)
"""
from __future__ import annotations

import statistics
import time
from dataclasses import dataclass

from .baselines import NaiveSubstringQA, WholeDocBM25QA
from .pdf_extract import extract_pages
from .qa import PdfQA
from .synthetic import build_dataset


@dataclass
class SystemResult:
    name: str
    answer_accuracy: float
    citation_accuracy: float
    abstention_rate: float
    mean_latency_ms: float
    n_answerable: int
    n_unanswerable: int


def evaluate(system, questions, repeats: int = 20) -> SystemResult:
    answerable = [q for q in questions if q.expected is not None]
    unanswerable = [q for q in questions if q.expected is None]

    correct = cited = 0
    for q in answerable:
        ans = system.answer(q.question)
        if not ans.abstained and q.expected.lower() in ans.text.lower():
            correct += 1
        if not ans.abstained and ans.doc == q.doc and ans.page == q.page:
            cited += 1
    abstained = sum(1 for q in unanswerable if system.answer(q.question).abstained)

    latencies = []
    for _ in range(repeats):
        for q in questions:
            start = time.perf_counter()
            system.answer(q.question)
            latencies.append((time.perf_counter() - start) * 1000.0)

    return SystemResult(
        name=type(system).__name__,
        answer_accuracy=correct / len(answerable) if answerable else 0.0,
        citation_accuracy=cited / len(answerable) if answerable else 0.0,
        abstention_rate=abstained / len(unanswerable) if unanswerable else 0.0,
        mean_latency_ms=statistics.fmean(latencies),
        n_answerable=len(answerable),
        n_unanswerable=len(unanswerable),
    )


def run_benchmark() -> list[SystemResult]:
    docs, questions = build_dataset()
    pages = []
    for name, data in docs.items():
        pages.extend(extract_pages(data, doc=name))
    systems = [
        ("pdfqa (page BM25 + abstain)", PdfQA(pages)),
        ("naive substring (first match)", NaiveSubstringQA(pages)),
        ("whole-doc BM25 (no page)", WholeDocBM25QA(pages)),
    ]
    results = []
    for label, system in systems:
        result = evaluate(system, questions)
        result.name = label
        results.append(result)
    return results


def main() -> None:
    docs, questions = build_dataset()
    n_pages = sum(len(extract_pages(d, doc=n)) for n, d in docs.items())
    print(f"Corpus: {len(docs)} synthetic PDFs, {n_pages} pages, "
          f"{len(questions)} questions "
          f"({sum(1 for q in questions if q.expected)} answerable, "
          f"{sum(1 for q in questions if not q.expected)} unanswerable)")
    print()
    header = (f"{'system':<34} {'answer':>8} {'citation':>9} "
              f"{'abstain':>8} {'ms/query':>9}")
    print(header)
    print("-" * len(header))
    for r in run_benchmark():
        print(f"{r.name:<34} {r.answer_accuracy:>7.1%} "
              f"{r.citation_accuracy:>8.1%} {r.abstention_rate:>7.1%} "
              f"{r.mean_latency_ms:>9.3f}")


if __name__ == "__main__":
    main()
