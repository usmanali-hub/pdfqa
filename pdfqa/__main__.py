"""CLI: python3 -m pdfqa FILE.pdf [FILE2.pdf ...] --ask "question"

Without --ask, prints extracted pages. With --ask, prints the cited
answer or an abstention.
"""
from __future__ import annotations

import argparse
import sys

from .pdf_extract import extract_pages_from_file
from .qa import PdfQA


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pdfqa")
    parser.add_argument("files", nargs="+", help="text-layer PDF files")
    parser.add_argument("--ask", metavar="QUESTION",
                        help="question to answer with a page citation")
    args = parser.parse_args(argv)

    pages = []
    for path in args.files:
        pages.extend(extract_pages_from_file(path))

    if args.ask:
        print(PdfQA(pages).answer(args.ask).render())
    else:
        for page in pages:
            print(f"--- [{page.doc} p.{page.number}] ---")
            print(page.text or "(no extractable text)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
