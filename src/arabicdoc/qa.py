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
DEFAULT_THRESHOLDS = {"multilingual-e5-small-int8": 0.83, "intfloat/multilingual-e5-small": 0.83,
                      "hashing-char-ngrams": 0.30}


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


def abstain_model_for(embedder_name: str) -> dict | None:
    """Logistic model over (best cosine, best cross-encoder logit), fitted by scripts/evaluate.py."""
    path = REPORTS_DIR / "calibration.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8")).get(embedder_name, {}).get("abstain_model")
    return None


def answer_probability(model: dict, cosine: float, rerank_logit: float) -> float:
    z = model["bias"] + model["w_cosine"] * cosine + model["w_rerank"] * rerank_logit
    return float(1.0 / (1.0 + np.exp(-z)))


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
    retrieval_query: str = ""  # the query actually searched (differs after follow-up rewriting)
    reranked: bool = False


def use_rerank(index: HybridIndex, settings: Settings) -> bool:
    if settings.rerank in ("0", "off", "false"):
        return False
    if settings.rerank in ("1", "on", "true"):
        return True
    return index.embedder.name.startswith("multilingual-e5")


def retrieve(index: HybridIndex, query: str, settings: Settings, k: int, doc_ids: set[str] | None = None,
             qv: np.ndarray | None = None, rerank: bool | None = None,
             ce_query: str | None = None) -> tuple[list[Hit], bool]:
    """Hybrid retrieval, then (optionally) cross-encoder reranking of the top candidates.
    Hit.dense keeps the bi-encoder cosine (used for abstention); Hit.score becomes the rerank score."""
    qv = qv if qv is not None else index.embedder.embed_queries([query])[0]
    do_rr = use_rerank(index, settings) if rerank is None else rerank
    n = max(k, settings.rerank_candidates) if do_rr else k
    hits = index.search(query, k=n, mode="hybrid", doc_ids=doc_ids, query_vec=qv,
                        dense_weight=dense_weight_for(index.embedder.name, settings))
    if not do_rr or len(hits) < 2:
        return hits[:k], False
    from .rerank import get_reranker

    sc = get_reranker().scores(ce_query or query, [f"{h.chunk.context}\n{h.chunk.text}" for h in hits])
    order = np.argsort(-sc)[:k]
    return [Hit(hits[i].chunk, float(sc[i]), hits[i].dense, r + 1) for r, i in enumerate(order)], True


# Expected answer type from the question's wording, and a test for it in a candidate sentence.
# A small boost only: it breaks ties between a sentence that repeats the question's names and one
# that actually holds the amount, date or duration asked for.
_Q_TYPES = [
    ("duration", re.compile(r"(كم\s+(?:مدة|مدته|مدتها|يستمر|تستمر|سنة|شهر|يوم))|(\bhow\s+long\b)|(\bduration\b)|(\bterm\b)", re.I)),
    ("money", re.compile(r"(قيمة|مبلغ|تكلفة|سعر|كم\s+(?:يكلف|تكلف|بلغ))|(\bhow\s+much\b)|(\b(?:value|amount|cost|price|fee)\b)", re.I)),
    ("date", re.compile(r"(متى|في\s+أي\s+(?:عام|سنة|تاريخ|يوم))|(\bwhen\b)|(\bwhat\s+(?:year|date)\b)", re.I)),
    ("number", re.compile(r"(\bكم\b)|(\bhow\s+many\b)", re.I)),
]
_A_TYPES = {
    "duration": re.compile(r"\d+\)?\s*(?:شهر|شهراً|شهرا|أشهر|سنة|سنوات|عام|أعوام|يوم|يوماً|أيام|أسبوع|months?|years?|days?|weeks?)", re.I),
    "money": re.compile(r"\d[\d,.]*\s*(?:ريال|ر\.س|دولار|يورو|SAR|USD|EUR|riyals?|dollars?)|(?:SAR|USD|\$|€)\s*\d", re.I),
    "date": re.compile(r"\b(?:1[0-9]|20)\d{2}\b|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d+\s*ه\b|(?:يناير|فبراير|مارس|أبريل|مايو|يونيو|يوليو|أغسطس|سبتمبر|أكتوبر|نوفمبر|ديسمبر|محرم|صفر|ربيع|جمادى|رجب|شعبان|رمضان|شوال|ذو)|(?:January|February|March|April|May|June|July|August|September|October|November|December)", re.I),
    "number": re.compile(r"\d"),
}


def _drop_heading(sentence: str, section: str) -> str:
    """A PDF heading has no full stop, so it can lead the first sentence of its section."""
    if section and sentence.startswith(section) and len(sentence) > len(section) + 15:
        return sentence[len(section):].lstrip(" :-")
    return sentence


def answer_type(question: str) -> str | None:
    for name, rx in _Q_TYPES:
        if rx.search(question):
            return name
    return None


def has_type(sentence: str, kind: str | None) -> bool:
    return bool(kind) and bool(_A_TYPES[kind].search(sentence))


def _lang(q: str) -> str:
    return "ar" if detect_language(q) in ("ar", "mixed") else "en"


def answer_question(index: HybridIndex, question: str, settings: Settings | None = None, k: int | None = None,
                    doc_ids: set[str] | None = None, max_sentences: int = 2, use_llm: bool = True,
                    retrieval_query: str | None = None, rerank: bool | None = None) -> Answer:
    """``retrieval_query`` lets a caller search with a rewritten follow-up question (see agent.py)
    while sentence selection still uses the user's own words."""
    settings = settings or get_settings()
    question = question.strip()[:1000]
    lang = _lang(question)
    if not question or len(index) == 0:
        return Answer(question, NOT_FOUND[lang], False, "abstain", 0.0)
    rq = (retrieval_query or question).strip()[:1500]
    ceq = rq  # what the cross-encoder reads
    if rq != question and rq.endswith(question):
        ceq = question  # the cross-encoder judges "does this answer the new question"; scope comes from the agent
        # Follow-up rewritten as "<previous question> <follow-up>": blend the two query vectors so the
        # new question dominates and the previous one only supplies the missing subject.
        prev = rq[: -len(question)].strip()
        qa_, qb = index.embedder.embed_queries([question, prev])
        qv = 0.65 * qa_ + 0.35 * qb
        qv = qv / (np.linalg.norm(qv) or 1.0)
    else:
        qv = index.embedder.embed_queries([rq])[0]
    hits, reranked = retrieve(index, rq, settings, k or settings.top_k, doc_ids, qv, rerank, ce_query=ceq)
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
    if not usable:
        return Answer(question, NOT_FOUND[lang], False, "abstain", conf, evidence=hits, warnings=warnings)
    top = max(h.score for h in usable) if reranked else None
    model = abstain_model_for(index.embedder.name) if reranked and settings.abstain_threshold is None else None
    if model is not None and ceq == rq:
        # Both signals: is it on topic (cosine) and does a passage read as an answer (cross-encoder)?
        # A bare follow-up has no subject for the cross-encoder to judge, so it uses the cosine rule.
        if answer_probability(model, conf, top) < model["threshold"]:
            return Answer(question, NOT_FOUND[lang], False, "abstain", conf, evidence=hits, warnings=warnings,
                          retrieval_query=rq, reranked=True)
    elif conf < thr:
        return Answer(question, NOT_FOUND[lang], False, "abstain", conf, evidence=hits, warnings=warnings)
    if reranked:
        usable = [h for h in usable if h.score >= top - settings.rerank_keep_margin]

    # Rank candidate sentences from the usable chunks.
    cands: list[tuple[str, Hit]] = [(_drop_heading(s, h.chunk.section), h) for h in usable
                                    for line in h.chunk.text.split("\n") for s in split_sentences(line) if len(s) > 15]
    if not cands:
        cands = [(h.chunk.text, h) for h in usable]
    cands = cands[:60]
    sv = index.embedder.embed_passages([s for s, _ in cands])
    chunk_weight = np.array([1.0 / (h.rank + 1) for _, h in cands])
    selector = settings.answer_selector if settings.answer_selector in ("bi", "ce") else ("ce" if reranked else "bi")
    if selector == "ce":
        # The cross-encoder reads question and sentence together: better at "which sentence answers
        # this" than cosine, which over-rewards sentences that merely repeat the question's names.
        from .rerank import get_reranker

        score = get_reranker().scores(ceq, [f"{h.chunk.context}\n{s}" for s, h in cands]) + 0.2 * chunk_weight
        margin = 1.0
    else:
        score = sv @ qv + 0.05 * chunk_weight
        margin = 0.03
    atype = answer_type(question)
    if atype:
        score = score + (1.0 if selector == "ce" else 0.03) * np.array([has_type(c, atype) for c, _ in cands])
    order = np.argsort(-score)
    chosen = [order[0]]
    for i in order[1:]:
        if len(chosen) >= max_sentences or score[i] < score[order[0]] - margin:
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
    extractive = Answer(question, " ".join(parts), True, "extractive", conf, citations, hits, warnings, rq, reranked)

    if use_llm and settings.llm_base_url:
        sources = [(f"S{j + 1}", h.chunk.text) for j, h in enumerate(usable)]
        gen = llm.generate(question, sources, settings)
        if gen and "NOT_FOUND" not in gen:
            context = " ".join(t for _, t in sources)
            if llm.grounding_score(gen, context) >= 0.6 and re.search(r"\[S\d+\]", gen):
                cites = [Citation(f"S{j + 1}", h.chunk.doc_id, h.chunk.filename, h.chunk.page, h.chunk.text[:300],
                                  h.dense) for j, h in enumerate(usable) if f"[S{j + 1}]" in gen]
                return Answer(question, gen, True, "llm", conf, cites, hits, warnings, rq, reranked)
            warnings.append("The generated answer failed the grounding check; showing the extractive answer instead.")
        elif gen:
            return Answer(question, NOT_FOUND[lang], False, "abstain", conf, evidence=hits, warnings=warnings)
    extractive.warnings = warnings
    return extractive
