"""Small dependency-free BM25 (Okapi, Lucene-style IDF) for keyword search."""
from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    "a an and are as at be by can could did do does for from has have how in is it its of on "
    "or that the their this to was were what when where which who why will with would".split()
)


def _normalise(token: str) -> str:
    """Light plural stripping so 'encodings' matches 'encoding' (not a full stemmer)."""
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens without stopwords. 'multi-head' becomes 'multi', 'head'."""
    return [_normalise(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25Index:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self._k1 = k1
        self._b = b
        self._docs = [Counter(tokenize(text)) for text in texts]
        self._lengths = [sum(doc.values()) for doc in self._docs]
        n = len(texts)
        self._avg_length = sum(self._lengths) / n if n else 0.0
        doc_freq: Counter[str] = Counter()
        for doc in self._docs:
            doc_freq.update(doc.keys())
        self._idf = {
            term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in doc_freq.items()
        }

    def scores(self, query: str) -> list[float]:
        """BM25 score of every indexed text for the query (0.0 when no term matches)."""
        out = [0.0] * len(self._docs)
        for term in set(tokenize(query)):
            idf = self._idf.get(term)
            if idf is None:
                continue
            for i, doc in enumerate(self._docs):
                tf = doc.get(term, 0)
                if tf == 0:
                    continue
                norm = 1 - self._b + self._b * self._lengths[i] / self._avg_length
                out[i] += idf * tf * (self._k1 + 1) / (tf + self._k1 * norm)
        return out