"""Paragraph-level chunking and a dependency-free BM25 retriever.

BM25 is a strong, transparent baseline for small curated clinical corpora:
every retrieved passage can be explained by term overlap. The ``Retriever``
interface is small so a dense / hybrid retriever (e.g. embeddings in a vector
store) can be swapped in without touching the agent graph.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an and are as at be by can do does for from has have how i in is it its of on or "
    "my our should that the their this to was what when which who why will with you your".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@dataclass(frozen=True)
class Chunk:
    id: str          # e.g. "S3", the citation key shown to the model and the user
    source: str      # document title
    reference: str   # bibliographic reference for the document
    text: str


def load_corpus(corpus_dir: str | Path) -> list[Chunk]:
    """Load markdown docs. Each doc starts with ``# Title`` and a ``Reference:`` line;
    the remaining paragraphs become chunks."""
    chunks: list[Chunk] = []
    for path in sorted(Path(corpus_dir).glob("*.md")):
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        title = lines[0].lstrip("# ").strip()
        reference = ""
        body_start = 1
        for i, line in enumerate(lines[1:4], start=1):
            if line.lower().startswith("reference:"):
                reference = line.split(":", 1)[1].strip()
                body_start = i + 1
        body = "\n".join(lines[body_start:])
        for para in (p.strip() for p in body.split("\n\n")):
            if len(para) > 40:
                chunks.append(Chunk(f"S{len(chunks) + 1}", title, reference, " ".join(para.split())))
    return chunks


class BM25Retriever:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        if not chunks:
            raise ValueError("Corpus is empty")
        self.chunks = chunks
        self.k1, self.b = k1, b
        self._docs = [Counter(tokenize(f"{c.source} {c.text}")) for c in chunks]
        self._lens = [sum(d.values()) for d in self._docs]
        self._avg = sum(self._lens) / len(self._lens)
        df: Counter[str] = Counter()
        for d in self._docs:
            df.update(d.keys())
        n = len(chunks)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query: str) -> list[float]:
        q = tokenize(query)
        scores = []
        for doc, length in zip(self._docs, self._lens):
            s = 0.0
            for t in q:
                tf = doc.get(t, 0)
                if tf:
                    norm = tf + self.k1 * (1 - self.b + self.b * length / self._avg)
                    s += self._idf[t] * tf * (self.k1 + 1) / norm
            scores.append(s)
        return scores

    def search(self, query: str, k: int = 4, min_score: float = 1.0) -> list[tuple[Chunk, float]]:
        ranked = sorted(zip(self.chunks, self.score(query)), key=lambda x: x[1], reverse=True)
        return [(c, s) for c, s in ranked[:k] if s >= min_score]
