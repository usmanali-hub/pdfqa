"""pdfqa: PDF question answering with page-level citations.

Standard library only. Extracts text from text-layer PDFs, ranks pages
with BM25, answers with a verbatim sentence plus a [doc p.N] citation,
and abstains when the evidence is weak.
"""
from .pdf_extract import Page, extract_pages, extract_pages_from_file
from .qa import Answer, PdfQA
from .retrieval import BM25Index, Chunk

__all__ = [
    "Answer",
    "BM25Index",
    "Chunk",
    "Page",
    "PdfQA",
    "extract_pages",
    "extract_pages_from_file",
]

__version__ = "0.1.0"
