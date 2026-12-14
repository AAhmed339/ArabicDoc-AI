"""Hybrid index: dense (exact cosine on L2-normalised E5 vectors, numpy) + BM25 (sparse).

Fusion uses Reciprocal Rank Fusion (RRF, k=60), which needs no score calibration between
the two retrievers. An exact flat scan is used on purpose: a session holds at most a few
thousand chunks, where a matrix-vector product takes about a millisecond. The dense cosine of
the best hit is kept separately because the abstention rule in qa.py uses it as an
"is this in my documents at all?" signal.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chunking import Chunk
from .text import tokenize


class BM25:
    """Okapi BM25 with an inverted index (rebuilt lazily after deletions)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, normalize: bool = True) -> None:
        self.k1, self.b, self.normalize = k1, b, normalize
        self.docs: list[Counter] = []
        self.lengths: list[int] = []
        self._postings: dict[str, list[tuple[int, int]]] | None = None

    def _tok(self, text: str) -> list[str]:
        return tokenize(text, normalize=self.normalize)

    def add(self, texts: list[str]) -> None:
        for t in texts:
            tf = Counter(self._tok(t))
            self.docs.append(tf)
            self.lengths.append(sum(tf.values()))
        self._postings = None

    def remove(self, positions: set[int]) -> None:
        self.docs = [d for i, d in enumerate(self.docs) if i not in positions]
        self.lengths = [n for i, n in enumerate(self.lengths) if i not in positions]
        self._postings = None

    def _build(self) -> dict[str, list[tuple[int, int]]]:
        post: dict[str, list[tuple[int, int]]] = {}
        for i, tf in enumerate(self.docs):
            for term, f in tf.items():
                post.setdefault(term, []).append((i, f))
        self._postings = post
        return post

    def scores(self, query: str) -> np.ndarray:
        n = len(self.docs)
        out = np.zeros(n, dtype="float32")
        if n == 0:
            return out
        post = self._postings if self._postings is not None else self._build()
        avg = (sum(self.lengths) / n) or 1.0
        for term in set(self._tok(query)):
            plist = post.get(term)
            if not plist:
                continue
            df = len(plist)
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for i, f in plist:
                out[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.lengths[i] / avg))
        return out


@dataclass
class Hit:
    chunk: Chunk
    score: float  # fused (RRF) or single-retriever score, used for ranking
    dense: float  # cosine similarity of query and chunk
    rank: int


class HybridIndex:
    def __init__(self, embedder, normalize: bool = True) -> None:
        self.embedder = embedder
        self.dim = embedder.dim
        self.chunks: list[Chunk] = []
        self.vectors = np.zeros((0, self.dim), dtype="float32")
        self.bm25 = BM25(normalize=normalize)
        self.contextual = True  # embed "file | section" header with each chunk

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, chunks: list[Chunk], vectors: np.ndarray | None = None) -> None:
        if not chunks:
            return
        if vectors is None:
            vectors = self.embedder.embed_passages(
                [f"{c.context}\n{c.text}" if self.contextual else c.text for c in chunks])
        vectors = np.ascontiguousarray(vectors, dtype="float32")
        self.chunks.extend(chunks)
        self.vectors = np.vstack([self.vectors, vectors])
        self.bm25.add([c.text for c in chunks])

    def doc_ids(self) -> list[str]:
        return list(dict.fromkeys(c.doc_id for c in self.chunks))

    def delete_doc(self, doc_id: str) -> int:
        """Remove a document's chunks, vectors and BM25 postings completely."""
        pos = {i for i, c in enumerate(self.chunks) if c.doc_id == doc_id}
        if not pos:
            return 0
        keep = [i for i in range(len(self.chunks)) if i not in pos]
        self.chunks = [self.chunks[i] for i in keep]
        self.vectors = self.vectors[keep]
        self.bm25.remove(pos)
        return len(pos)

    def search(self, query: str, k: int = 5, mode: str = "hybrid", doc_ids: set[str] | None = None,
               query_vec: np.ndarray | None = None, rrf_k: int = 60, dense_weight: float = 0.5) -> list[Hit]:
        """mode: dense | bm25 | hybrid. In hybrid mode ``dense_weight`` (0-1) weights the dense side of
        the RRF sum; 0.5 is standard equal-weight RRF."""
        n = len(self.chunks)
        if n == 0:
            return []
        qv = query_vec if query_vec is not None else self.embedder.embed_queries([query])[0]
        dense = self.vectors @ qv  # exact cosine for every chunk (flat index; fine up to ~1e5 chunks)
        allowed = np.ones(n, dtype=bool)
        if doc_ids:
            allowed = np.array([c.doc_id in doc_ids for c in self.chunks])
        if mode == "dense":
            fused = np.where(allowed, dense, -np.inf)
        else:
            sparse = self.bm25.scores(query)
            if mode == "bm25":
                fused = np.where(allowed & (sparse > 0), sparse, -np.inf)
            else:
                d_rank = _ranks(np.where(allowed, dense, -np.inf))
                s_rank = _ranks(np.where(allowed & (sparse > 0), sparse, -np.inf))
                fused = 2 * dense_weight / (rrf_k + d_rank) + np.where(
                    np.isfinite(s_rank), 2 * (1 - dense_weight) / (rrf_k + s_rank), 0.0
                )
                fused = np.where(allowed, fused, -np.inf)
        order = [i for i in np.argsort(-fused)[:k] if np.isfinite(fused[i])]
        return [Hit(self.chunks[i], float(fused[i]), float(dense[i]), r + 1) for r, i in enumerate(order)]

    # ---- persistence (optional; the Streamlit app keeps everything in memory) ----
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "vectors.npy", self.vectors)
        with open(d / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
        (d / "meta.json").write_text(json.dumps({"embedder": self.embedder.name, "dim": self.dim}), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path, embedder) -> HybridIndex:
        d = Path(directory)
        idx = cls(embedder)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        if meta["embedder"] != embedder.name:
            raise ValueError(f"Store was built with {meta['embedder']}, not {embedder.name}")
        chunks = [Chunk.from_dict(json.loads(line)) for line in (d / "chunks.jsonl").read_text("utf-8").splitlines()]
        idx.add(chunks, np.load(d / "vectors.npy"))
        return idx


def _ranks(scores: np.ndarray) -> np.ndarray:
    """1-based rank of each score (descending); -inf entries get rank inf."""
    order = np.argsort(-scores)
    ranks = np.empty(len(scores), dtype="float64")
    ranks[order] = np.arange(1, len(scores) + 1)
    ranks[~np.isfinite(scores)] = np.inf
    return ranks
