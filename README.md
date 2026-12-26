# pdfqa

Answer questions over text-layer PDFs with a verbatim sentence and a `[doc p.N]` page citation — or an explicit abstention when the evidence is weak. Python standard library only, including the PDF text extractor.

## How it works

1. **Extract** (`pdfqa/pdf_extract.py`) — a minimal PDF parser: indirect objects, FlateDecode content streams (via `zlib`), and the `Tj` / `TJ` / `'` / `"` text-showing operators with literal and hex strings, escapes, octal codes, and TJ kerning gaps. Pages are assembled from `/Type /Page` objects and their `/Contents` references (single or array), so extracted text keeps its true page number.
2. **Chunk by page** — one chunk per page. The chunk is the citation unit, so retrieval granularity and citation granularity match.
3. **Retrieve** (`pdfqa/retrieval.py`) — Okapi BM25 (k1=1.5, b=0.75) over page chunks, with stopword removal and a crude trailing-`s` stem so "weighs" matches "weigh".
4. **Answer extractively** (`pdfqa/qa.py`) — the sentence with the highest idf-weighted query-term overlap on the best page, copied verbatim, plus its `[doc p.N]` citation. No generation, so the answer cannot state anything the page does not.
5. **Abstain** — if the best page scores below `min_score` (default 2.0) or covers less than `min_coverage` (default 0.5) of the distinct query terms, the system says it does not have enough evidence instead of guessing.

## Results

Benchmark on labelled synthetic PDFs generated in code (`pdfqa/synthetic.py`): 8 documents, 32 pages, 24 questions (16 answerable with a known answer sentence on a known page, 8 unanswerable). Page 1 of every document is a keyword distractor, so first-match search fails by construction and ranking has to earn its keep. Baselines: **naive substring** (first sentence containing any query term, no ranking, no abstention) and **whole-doc BM25** (BM25 over whole documents instead of pages, best sentence extracted, citation always p.1 because the method has no page information).

| System | Answer accuracy (16 Q) | Citation page accuracy (16 Q) | Abstention on unanswerable (8 Q) | Latency (ms/query) |
|---|---|---|---|---|
| **pdfqa (page BM25 + abstain)** | **100.0%** (16/16) | **100.0%** (16/16) | **100.0%** (8/8) | ~0.10 |
| naive substring (first match) | 0.0% (0/16) | 0.0% (0/16) | 0.0% (0/8) | ~0.04 |
| whole-doc BM25 (no page) | 93.8% (15/16) | 0.0% (0/16) | 0.0% (0/8) | ~0.10 |

Reading the table honestly:

- The synthetic corpus is small and clean; 100% here means the pipeline (extraction → ranking → citation → abstention) is wired correctly, **not** that accuracy on real PDFs will be 100%. Real documents have messier text layers, longer pages, and questions that paraphrase instead of sharing vocabulary.
- Whole-doc BM25 finds the right sentence 15/16 times but can never cite the right page. That gap is the entire argument for page-level chunking when citations matter.
- Naive substring is the fastest (~0.04 ms/query) and useless on this set because every document's first page mentions the topic. It also never abstains, so it answers unanswerable questions with whatever matched first.
- Latency is mean per query over 20 repeats of the 24 questions, index built once, on one machine; treat the absolute numbers as order-of-magnitude only. At this corpus size everything is sub-millisecond and latency is not the deciding factor.

Reproduce: `python3 -m pdfqa.benchmark`

## Failure modes

- **Scanned PDFs / no text layer**: there is no OCR. Image-only pages extract as empty text and contribute no evidence, so questions over a scanned document abstain. This is deliberate — abstaining beats hallucinating — but it means pdfqa is useless on scans without an OCR front end.
- **Tables**: cell text is extracted in content-stream order with no row/column reconstruction. A value separated from its row label may be retrieved without the label, or the best "sentence" may be a fragment of a table row. Numbers in tables are the weakest case.
- **Multi-column layout**: text is read in stream order, not visual order; columns can interleave, which breaks sentence boundaries and can split an answer across fragments.
- **Encoded fonts**: PDFs whose fonts use custom encodings without a ToUnicode CMap can extract as gibberish code points. The extractor handles literal/hex strings and UTF-16BE hex, but does not parse ToUnicode CMaps.
- **Vocabulary mismatch**: BM25 is lexical. A question that paraphrases with synonyms sharing no terms with the answer page will rank poorly or abstain. There are no embeddings.
- **Answers spanning pages**: the answer is one sentence from one page. Facts split across a page break, or needing two pages combined, are out of scope.
- **Abstention thresholds**: `min_score` and `min_coverage` trade wrong answers against refused answerable questions. The defaults are tuned on the synthetic set; a corpus with longer pages or more paraphrased questions would need them re-tuned, and coverage is a blunt instrument (a question can cover well and still ask for an absent attribute).
- **Encrypted / object-stream PDFs**: encrypted files and PDFs using compressed object streams or xref streams are not parsed; extraction returns few or no pages.

## Design decisions

- **Standard library only, including the PDF parser.** The point is a dependency-free, auditable pipeline; the cost is the extractor subset above. A production version would swap in a real parser (pypdf/pdfplumber) behind the same `Page` interface.
- **Extractive, never generative.** The answer is a copied sentence, so every claim is checkable against the cited page. The cost: answers are only as well-phrased as the source.
- **Page as the chunk.** Finer chunks (paragraphs) would rank slightly better but complicate the citation; coarser chunks (documents) destroy citation accuracy, as the baseline shows.
- **Abstention as a first-class output.** For document QA a confident wrong citation is worse than no answer, so weak evidence produces an explicit refusal with the thresholds exposed as parameters.
- **Synthetic labelled benchmark.** Generating PDFs in code gives exact gold pages and unanswerable questions with no external dataset, at the cost of realism — which is why the results section says what the numbers do not prove.

## How to run

Requires Python 3.10+. No dependencies to install.

```bash
# Ask a question over one or more PDFs
python3 -m pdfqa report.pdf notes.pdf --ask "When does the ferry depart?"

# Dump extracted text with page markers
python3 -m pdfqa report.pdf

# Benchmark vs baselines
python3 -m pdfqa.benchmark

# Tests (54)
python3 -m unittest discover -s tests
```

As a library:

```python
from pdfqa import PdfQA

qa = PdfQA.from_pdf_bytes({"guide.pdf": open("guide.pdf", "rb").read()})
print(qa.answer("When does the ferry to Larkspur Island depart?").render())
# The ferry to Larkspur Island departs at 06:40 daily. [guide.pdf p.2]
```

## Layout

- `pdfqa/pdf_extract.py` — minimal text-layer PDF extractor
- `pdfqa/retrieval.py` — tokenizer + BM25 index
- `pdfqa/qa.py` — extractive answering, citations, abstention
- `pdfqa/baselines.py` — naive substring and whole-doc BM25 baselines
- `pdfqa/synthetic.py` — synthetic PDF writer + labelled dataset
- `pdfqa/benchmark.py` — benchmark harness and table
- `tests/` — 54 unit tests (extraction operators, BM25, QA, benchmark, CLI)

## License

MIT — see [LICENSE](LICENSE).
