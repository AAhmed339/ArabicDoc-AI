"""Keyword extraction: candidate 1-2 word phrases (stopwords removed) scored by
embedding similarity to the document (KeyBERT-style), de-duplicated by cosine,
plus a frequency prior so one-off words do not dominate."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

from .text import STOPWORDS, TOKEN_RE, normalize_arabic


def _candidates(text: str, max_cands: int = 300) -> list[tuple[str, int]]:
    toks = TOKEN_RE.findall(text)
    stop = STOPWORDS | {normalize_arabic(w) for w in STOPWORDS}

    def ok(t: str) -> bool:
        if len(t) <= 2 or any(ch.isdigit() for ch in t) or t.lower() in stop or normalize_arabic(t) in stop:
            return False
        # A conjunction/preposition clitic glued to a function word ("ولم", "فقد", "بذلك") is still a function word.
        return not (t[0] in "وفبل" and normalize_arabic(t[1:]) in stop)

    grams: Counter = Counter()
    for i, t in enumerate(toks):
        if ok(t):
            grams[t] += 1
            if i + 1 < len(toks) and ok(toks[i + 1]):
                grams[f"{t} {toks[i + 1]}"] += 1
    # Merge surface variants that normalise to the same form (keep the most frequent spelling).
    merged: dict[str, tuple[str, int]] = {}
    for g, c in grams.most_common():
        key = normalize_arabic(g.lower())
        if key in merged:
            merged[key] = (merged[key][0], merged[key][1] + c)
        else:
            merged[key] = (g, c)
    return sorted(merged.values(), key=lambda x: -x[1])[:max_cands]


def extract_keywords(text: str, embedder, top_n: int = 10) -> list[tuple[str, float]]:
    text = re.sub(r"\s+", " ", text)[:50000]
    cands = _candidates(text)
    if not cands:
        return []
    phrases = [p for p, _ in cands]
    freq = np.array([c for _, c in cands], dtype="float32")
    V = embedder.embed_passages(phrases)
    doc_v = embedder.embed_passages([text[:2000]])[0]
    rel = V @ doc_v
    prior = np.log1p(freq) / np.log1p(freq.max())
    score = 0.7 * rel + 0.3 * prior
    # Rank by score, then drop near-duplicate phrases (cosine > 0.9) greedily for diversity.
    order = np.argsort(-score)
    chosen: list[int] = []
    for i in order:
        if all(float(V[i] @ V[j]) < 0.9 for j in chosen):
            chosen.append(int(i))
        if len(chosen) == top_n:
            break
    return [(phrases[i], round(float(score[i]), 3)) for i in chosen]

