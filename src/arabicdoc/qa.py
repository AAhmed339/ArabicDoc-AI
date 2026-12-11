"""Question answering over the hybrid index: retrieve -> abstain or answer -> cite.

Default mode is extractive: the answer is made of sentences copied verbatim from the
documents, ranked by similarity to the question, each with [file, page] citations. This
cannot hallucinate facts that are not in the documents; it can still pick the wrong sentence,
which the evaluation measures. A generative mode (llm.py) is optional and guarded.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import numpy as np

from . import llm
from .config import REPORTS_DIR, Settings, get_settings
from .index import Hit, HybridIndex
from .text import detect_language, split_sentences

NOT_FOUND = {
    "ar": "لم أجد إجابة لهذا السؤال في المستندات المرفوعة.",
    "en": "I could not find an answer to this question in the uploaded documents.",
}


# Fallbacks if reports/calibration.json is missing; the file is written by scripts/evaluate.py.
DEFAULT_THRESHOLDS = {"intfloat/multilingual-e5-small": 0.80, "hashing-char-ngrams": 0.30}


def _calibrated(embedder_name: str, key: str) -> float | None:
    path = REPORTS_DIR / "calibration.json"
    if path.exists():
        cal = json.loads(path.read_text(encoding="utf-8")).get(embedder_name, {})
        if key in cal:
            return float(cal[key])
    return None


def threshold_for(embedder_name: str, settings: Settings) -> float:
    if settings.abstain_threshold is not None:
        return settings.abstain_threshold
    cal = _calibrated(embedder_name, "threshold")
    return cal if cal is not None else DEFAULT_THRESHOLDS.get(embedder_name, 0.5)


def dense_weight_for(embedder_name: str, settings: Settings) -> float:
    if settings.dense_weight is not None:
        return settings.dense_weight
    cal = _calibrated(embedder_name, "dense_weight")
    return cal if cal is not None else 0.5


@dataclass
class Citation:
    tag: str
    doc_id: str
    filename: str
    page: int
    quote: str
    score: float
    flagged: bool = False


@dataclass
class Answer:
    question: str
    text: str
    answered: bool
    mode: str  # extractive | llm | abstain
    confidence: float  # best dense cosine among retrieved chunks
    citations: list[Citation] = field(default_factory=list)
    evidence: list[Hit] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _lang(q: str) -> str:
    return "ar" if detect_language(q) in ("ar", "mixed") else "en"


def answer_question(index: HybridIndex, question: str, settings: Settings | None = None, k: int | None = None,
                    doc_ids: set[str] | None = None, max_sentences: int = 2, use_llm: bool = True) -> Answer:
    settings = settings or get_settings()
    question = question.strip()[:1000]
    lang = _lang(question)
    if not question or len(index) == 0:
        return Answer(question, NOT_FOUND[lang], False, "abstain", 0.0)
    qv = index.embedder.embed_queries([question])[0]
    hits = index.search(question, k=k or settings.top_k, mode="hybrid", doc_ids=doc_ids, query_vec=qv,
                        dense_weight=dense_weight_for(index.embedder.name, settings))
    if not hits:
        return Answer(question, NOT_FOUND[lang], False, "abstain", 0.0)
    # Confidence = best cosine among usable (non-flagged) passages.
    usable = [h for h in hits if not h.chunk.flagged]
    conf = max((h.dense for h in usable), default=0.0)
    warnings = []
    thr = threshold_for(index.embedder.name, settings)
    # Warn only about flagged passages that were relevant enough to have been used.
    flagged = [h for h in hits if h.chunk.flagged and h.dense >= thr]
    if flagged:
        warnings.append(
            f"{len(flagged)} retrieved passage(s) look like prompt-injection attempts and were excluded from answers."
        )
    if conf < thr or not usable:
        return Answer(question, NOT_FOUND[lang], False, "abstain", conf, evidence=hits, warnings=warnings)

    # Rank candidate sentences from the usable chunks.
    cands: list[tuple[str, Hit]] = [(s, h) for h in usable for s in split_sentences(h.chunk.text) if len(s) > 15]
    if not cands:
        cands = [(h.chunk.text, h) for h in usable]
    sv = index.embedder.embed_passages([s for s, _ in cands])
    chunk_weight = np.array([1.0 / (h.rank + 1) for _, h in cands])
    score = sv @ qv + 0.05 * chunk_weight
    order = np.argsort(-score)
    chosen = [order[0]]
    for i in order[1:]:
        if len(chosen) >= max_sentences or score[i] < score[order[0]] - 0.03:
            break
        if all(float(sv[i] @ sv[j]) < 0.92 for j in chosen):  # skip near-duplicate sentences
            chosen.append(i)

    tags: dict[str, str] = {}
    citations: list[Citation] = []
    parts = []
    for i in chosen:
        sent, h = cands[i]
        key = f"{h.chunk.doc_id}:{h.chunk.page}"
        if key not in tags:
            tags[key] = f"S{len(tags) + 1}"
            citations.append(Citation(tags[key], h.chunk.doc_id, h.chunk.filename, h.chunk.page, sent, float(score[i])))
        parts.append(f"{sent} [{tags[key]}]")
    extractive = Answer(question, " ".join(parts), True, "extractive", conf, citations, hits, warnings)

    if use_llm and settings.llm_base_url:
        sources = [(f"S{j + 1}", h.chunk.text) for j, h in enumerate(usable)]
        gen = llm.generate(question, sources, settings)
        if gen and "NOT_FOUND" not in gen:
            context = " ".join(t for _, t in sources)
            if llm.grounding_score(gen, context) >= 0.6 and re.search(r"\[S\d+\]", gen):
                cites = [Citation(f"S{j + 1}", h.chunk.doc_id, h.chunk.filename, h.chunk.page, h.chunk.text[:300],
                                  h.dense) for j, h in enumerate(usable) if f"[S{j + 1}]" in gen]
                return Answer(question, gen, True, "llm", conf, cites, hits, warnings)
            warnings.append("The generated answer failed the grounding check; showing the extractive answer instead.")
        elif gen:
            return Answer(question, NOT_FOUND[lang], False, "abstain", conf, evidence=hits, warnings=warnings)
    extractive.warnings = warnings
    return extractive
