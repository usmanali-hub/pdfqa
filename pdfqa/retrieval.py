"""BM25 retrieval over page-sized chunks. Standard library only."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    "a an the is are was were be been being what which who whom when where "
    "why how do does did can could should would of in on at to for from "
    "with by and or not no yes it its this that these those as into than "
    "then there their they them he she his her we our you your i me my".split()
)


def _stem(token: str) -> str:
    """Crude suffix strip so 'weighs' matches 'weigh', 'costs' -> 'cost'.

    Only a trailing plural/third-person 's' is removed; this is not a
    real stemmer and will conflate some unrelated words, which BM25
    tolerates better than missing the match entirely.
    """
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return [_stem(t) for t in tokens]


@dataclass
class Chunk:
    doc: str
    page: int  # 1-based; 0 means whole-document chunk (no page)
    text: str


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float


class BM25Index:
    """Okapi BM25 (k1=1.5, b=0.75) over a fixed list of chunks."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self._tf: list[Counter] = []
        self._len: list[int] = []
        df: Counter = Counter()
        for chunk in self.chunks:
            tokens = tokenize(chunk.text)
            counts = Counter(tokens)
            self._tf.append(counts)
            self._len.append(len(tokens))
            for term in counts:
                df[term] += 1
        self._df = df
        self._avg_len = (sum(self._len) / len(self._len)) if self._len else 0.0

    def __len__(self) -> int:
        return len(self.chunks)

    def idf(self, term: str) -> float:
        n = len(self.chunks)
        df = self._df.get(term, 0)
        # Robertson/Spärck Jones idf with +1 smoothing, always positive.
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def score(self, query_terms: list[str], idx: int) -> float:
        if not self.chunks or self._avg_len == 0:
            return 0.0
        tf = self._tf[idx]
        length = self._len[idx]
        norm = 1.0 - self.b + self.b * (length / self._avg_len)
        total = 0.0
        for term in set(query_terms):
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            total += self.idf(term) * (freq * (self.k1 + 1.0)) / (
                freq + self.k1 * norm
            )
        return total

    def search(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        terms = tokenize(query)
        if not terms or not self.chunks:
            return []
        scored = [
            ScoredChunk(chunk=self.chunks[i], score=self.score(terms, i))
            for i in range(len(self.chunks))
        ]
        scored = [s for s in scored if s.score > 0.0]
        scored.sort(key=lambda s: s.score, reverse=True)
        return scored[:top_k]

    def query_coverage(self, query: str, idx: int) -> float:
        """Fraction of distinct query terms present in chunk idx."""
        terms = set(tokenize(query))
        if not terms:
            return 0.0
        present = sum(1 for t in terms if self._tf[idx].get(t, 0) > 0)
        return present / len(terms)
