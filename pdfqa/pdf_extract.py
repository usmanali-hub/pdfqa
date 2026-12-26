"""Minimal text-layer PDF extractor, standard library only.

Handles the subset of PDF needed for born-digital, text-layer documents:
indirect objects, FlateDecode content streams, and the Tj / TJ / ' / "
text-showing operators with literal and hexadecimal strings.

It is not a general PDF renderer: no OCR, no font ToUnicode CMaps, no
layout reconstruction beyond line-break operators. Scanned PDFs yield
empty pages, which callers must treat as "no evidence", not as content.
"""
from __future__ import annotations

import re
import zlib
from dataclasses import dataclass


@dataclass
class Page:
    doc: str
    number: int  # 1-based
    text: str


_OBJ_RE = re.compile(rb"(\d+)\s+(\d+)\s+obj\b(.*?)\bendobj\b", re.S)
_STREAM_RE = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.S)
_CONTENTS_RE = re.compile(rb"/Contents\s+(\d+)\s+\d+\s+R")
_CONTENTS_ARRAY_RE = re.compile(rb"/Contents\s*\[([^\]]*)\]")
_REF_RE = re.compile(rb"(\d+)\s+\d+\s+R")


def _decode_stream(body: bytes) -> bytes | None:
    m = _STREAM_RE.search(body)
    if not m:
        return None
    raw = m.group(1)
    if b"FlateDecode" in body:
        try:
            return zlib.decompress(raw)
        except zlib.error:
            try:
                return zlib.decompressobj(-zlib.MAX_WBITS).decompress(raw)
            except zlib.error:
                return None
    return raw


def _unescape_literal(data: bytes) -> str:
    out = bytearray()
    i = 0
    escapes = {ord("n"): 10, ord("r"): 13, ord("t"): 9,
               ord("b"): 8, ord("f"): 12,
               ord("("): 40, ord(")"): 41, ord("\\"): 92}
    while i < len(data):
        c = data[i]
        if c == 92 and i + 1 < len(data):  # backslash
            nxt = data[i + 1]
            if nxt in escapes:
                out.append(escapes[nxt])
                i += 2
            elif 48 <= nxt <= 55:  # up to 3 octal digits
                j = i + 1
                digits = bytearray()
                while j < len(data) and len(digits) < 3 and 48 <= data[j] <= 55:
                    digits.append(data[j])
                    j += 1
                out.append(int(digits.decode("ascii"), 8) & 0xFF)
                i = j
            elif nxt in (10, 13):  # line continuation
                i += 2
                if nxt == 13 and i < len(data) and data[i] == 10:
                    i += 1
            else:
                out.append(nxt)
                i += 2
        else:
            out.append(c)
            i += 1
    return out.decode("latin-1")


def _parse_literal(content: bytes, i: int) -> tuple[str, int]:
    """Parse a (...) literal starting at content[i] == '('."""
    depth = 1
    j = i + 1
    buf = bytearray()
    while j < len(content) and depth:
        c = content[j]
        if c == 92 and j + 1 < len(content):
            buf.extend(content[j:j + 2])
            j += 2
            continue
        if c == 40:
            depth += 1
        elif c == 41:
            depth -= 1
            if depth == 0:
                j += 1
                break
        buf.append(c)
        j += 1
    return _unescape_literal(bytes(buf)), j


def _parse_hex(content: bytes, i: int) -> tuple[str, int]:
    """Parse a <...> hex string starting at content[i] == '<'."""
    j = content.find(b">", i)
    if j == -1:
        return "", len(content)
    hexpart = re.sub(rb"\s+", b"", content[i + 1:j])
    if len(hexpart) % 2:
        hexpart += b"0"
    try:
        raw = bytes.fromhex(hexpart.decode("ascii"))
    except ValueError:
        return "", j + 1
    # UTF-16BE with BOM is common for hex strings in some producers.
    if raw.startswith(b"\xfe\xff"):
        return raw[2:].decode("utf-16-be", errors="replace"), j + 1
    return raw.decode("latin-1"), j + 1


def extract_text_from_content(content: bytes) -> str:
    """Extract shown text from one decoded content stream."""
    parts: list[str] = []
    i, n = 0, len(content)
    pending: list[str] = []  # strings seen since last operator
    while i < n:
        c = content[i]
        if c == 40:  # (
            text, i = _parse_literal(content, i)
            pending.append(text)
        elif c == 60 and i + 1 < n and content[i + 1] != 60:  # < hex, not <<
            text, i = _parse_hex(content, i)
            pending.append(text)
        elif c == 91:  # [ TJ array: collect strings, note large kern gaps
            i += 1
            arr: list[str] = []
            while i < n and content[i] != 93:  # ]
                if content[i] == 40:
                    text, i = _parse_literal(content, i)
                    arr.append(text)
                elif content[i] == 60 and i + 1 < n and content[i + 1] != 60:
                    text, i = _parse_hex(content, i)
                    arr.append(text)
                elif content[i] in b"-0123456789.":
                    m = re.match(rb"-?\d+(?:\.\d+)?", content[i:])
                    if m:
                        # TJ numbers are in thousandths of an em; a large
                        # negative adjustment is a word gap.
                        if float(m.group(0)) < -120 and arr and not arr[-1].endswith(" "):
                            arr.append(" ")
                        i += len(m.group(0))
                    else:
                        i += 1
                else:
                    i += 1
            i += 1  # skip ]
            pending.append("".join(arr))
        elif c in b" \t\r\n\x0c\x00":
            i += 1
        else:
            m = re.match(rb"[^\s\[\]()<>/%]+", content[i:])
            if not m:
                i += 1
                continue
            op = m.group(0).decode("latin-1")
            i += len(m.group(0))
            if op in ("Tj", "TJ", "'", '"'):
                if op in ("'", '"'):
                    parts.append("\n")
                if pending:
                    parts.append(pending[-1])
                pending = []
            elif op in ("Td", "TD", "T*"):
                parts.append("\n")
                pending = []
            elif op in ("ET",):
                parts.append("\n")
                pending = []
            else:
                # Numbers and other operands: keep pending strings only
                # for the operators handled above; drop stale operands
                # when a positioning/state operator consumes them.
                if op.isalpha() and op not in ("BT",):
                    pending = []
    text = "".join(parts)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages(data: bytes, doc: str = "document") -> list[Page]:
    """Return one Page per PDF page, in page-object order.

    Falls back to content-stream order when no /Type /Page objects are
    recognisable (some minimal producers omit them).
    """
    if not data.startswith(b"%PDF"):
        raise ValueError("not a PDF file (missing %PDF header)")
    objects: dict[int, bytes] = {}
    order: list[int] = []
    for m in _OBJ_RE.finditer(data):
        num = int(m.group(1))
        objects[num] = m.group(3)
        order.append(num)

    streams: dict[int, bytes] = {}
    for num, body in objects.items():
        decoded = _decode_stream(body)
        if decoded is not None:
            streams[num] = decoded

    page_bodies = []
    for num in order:
        body = objects[num]
        # /Type /Page but not /Type /Pages
        if re.search(rb"/Type\s*/Page(?![a-zA-Z])", body):
            page_bodies.append(body)

    pages: list[Page] = []
    if page_bodies:
        for idx, body in enumerate(page_bodies, start=1):
            refs: list[int] = []
            arr = _CONTENTS_ARRAY_RE.search(body)
            if arr:
                refs = [int(r) for r in _REF_RE.findall(arr.group(1))]
            else:
                single = _CONTENTS_RE.search(body)
                if single:
                    refs = [int(single.group(1))]
            text = "\n".join(
                extract_text_from_content(streams[r])
                for r in refs if r in streams
            ).strip()
            pages.append(Page(doc=doc, number=idx, text=text))
    else:
        for idx, num in enumerate(order, start=1):
            if num in streams:
                text = extract_text_from_content(streams[num])
                if text:
                    pages.append(Page(doc=doc, number=len(pages) + 1, text=text))
    return pages


def extract_pages_from_file(path: str, doc: str | None = None) -> list[Page]:
    import os
    with open(path, "rb") as fh:
        data = fh.read()
    return extract_pages(data, doc=doc or os.path.basename(path))
