"""Extractive summarisation: centrality (similarity to the document centroid) + MMR for diversity.

Sentences are returned in their original order with page numbers, so every summary line is
traceable to the source. No reference summaries exist for the user's documents, so the
quality of this step is not given a numeric score (see reports/evaluation.md).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ingest import Document
from .safety import scan_text
from .text import by_line, page_units


@dataclass
class SummaryLine:
    text: str
    page: int


def mmr(vectors: np.ndarray, target: np.ndarray, n: int, lam: float = 0.7) -> list[int]:
    rel = vectors @ target
    chosen: list[int] = []
    cand = list(range(len(vectors)))
    while cand and len(chosen) < n:
        if chosen:
            red = (vectors[cand] @ vectors[chosen].T).max(axis=1)
        else:
            red = np.zeros(len(cand))
        mmr_score = lam * rel[cand] - (1 - lam) * red
        best = cand[int(np.argmax(mmr_score))]
        chosen.append(best)
        cand.remove(best)
    return chosen


def summarize(doc: Document, embedder, n_sentences: int = 5, max_candidates: int = 400,
              ranked: bool = False) -> list[SummaryLine]:
    """``ranked=True``: most representative first (MMR order) instead of document order."""
    sents = [(s, p.number) for p in doc.pages for s in page_units(p.text, by_line(doc, p))
             if 30 <= len(s) <= 500 and " | " not in s and not scan_text(s).flagged]
    if not sents:
        return []
    if len(sents) > max_candidates:  # keep it fast on long documents: evenly spaced sample
        step = len(sents) / max_candidates
        sents = [sents[int(i * step)] for i in range(max_candidates)]
    V = embedder.embed_passages([s for s, _ in sents])
    centroid = V.mean(axis=0)
    centroid /= np.linalg.norm(centroid) or 1.0
    idx = mmr(V, centroid, min(n_sentences, len(sents)))
    if not ranked:
        idx = sorted(idx)
    return [SummaryLine(sents[i][0], sents[i][1]) for i in idx]
