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
from .text import detect_language, normalize_arabic, split_sentences

NOT_FOUND = {
    "ar": "لم أجد إجابة لهذا السؤال في المستندات المرفوعة.",
    "en": "I could not find an answer to this question in the uploaded documents.",
}


# Fallbacks if reports/calibration.json is missing; the file is written by scripts/evaluate.py.
DEFAULT_THRESHOLDS = {"multilingual-e5-small-int8": 0.83, "intfloat/multilingual-e5-small": 0.83,
                      "hashing-char-ngrams": 0.30}


_CAL: dict = {"mtime": None, "data": {}}


def _calibration() -> dict:
    """reports/calibration.json, re-read only when the file changes."""
    path = REPORTS_DIR / "calibration.json"
    mtime = path.stat().st_mtime if path.exists() else None
    if mtime != _CAL["mtime"]:
        _CAL["mtime"], _CAL["data"] = mtime, (json.loads(path.read_text(encoding="utf-8")) if mtime else {})
    return _CAL["data"]


def _calibrated(embedder_name: str, key: str) -> float | None:
    cal = _calibration().get(embedder_name, {})
    return float(cal[key]) if key in cal else None


def threshold_for(embedder_name: str, settings: Settings) -> float:
    if settings.abstain_threshold is not None:
        return settings.abstain_threshold
    cal = _calibrated(embedder_name, "threshold")
    return cal if cal is not None else DEFAULT_THRESHOLDS.get(embedder_name, 0.5)


def abstain_model_for(embedder_name: str) -> dict | None:
    """Logistic model over (best cosine, best cross-encoder logit), fitted by scripts/evaluate.py."""
    return _calibration().get(embedder_name, {}).get("abstain_model")


def answer_probability(model: dict, cosine: float, rerank_logit: float, **extra: float) -> float:
    """Logistic model fitted by scripts/evaluate.py. v2: cosine + best passage logit. v2.1 adds the
    best answer-sentence logit and names absent from the documents (features absent from a model count 0)."""
    z = model["bias"] + model["w_cosine"] * cosine + model["w_rerank"] * rerank_logit
    for k, v in extra.items():
        z += model.get(f"w_{k}", 0.0) * v
    return float(1.0 / (1.0 + np.exp(-z)))


def sentence_model_for(embedder_name: str) -> dict | None:
    m = _calibration().get(embedder_name, {}).get("abstain_model_v21")
    return m if isinstance(m, dict) and "threshold" in m else None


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
    signals: dict = field(default_factory=dict)  # inputs of the abstention decision, for the trace and evaluation
    anchor: str = ""  # set by the service when the search was limited to documents naming an entity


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
    ("money", re.compile(r"(قيمة|مبلغ|تكلفة|سعر|كم\s+(?:يكلف|تكلف|بلغ)|(?:ال)?[إا]جمالي\s+(?:ال)?مستحق|(?:ما|كم)\s+(?:ال)?[إا]جمالي)"
                         r"|(\bhow\s+much\b)|(\b(?:value|amount|cost|price|fee)\b)|(\btotal\b(?!\s+(?:number|count|of\s+\w+s\b)))", re.I)),
    ("date", re.compile(r"(متى|في\s+أي\s+(?:عام|سنة|تاريخ|يوم))|(\bwhen\b)|(\bwhat\s+(?:year|date)\b)", re.I)),
    ("number", re.compile(r"(\bكم\b)|(\bhow\s+many\b)", re.I)),
]
_A_TYPES = {
    "duration": re.compile(r"\d+\)?\s*(?:شهر|شهراً|شهرا|أشهر|سنة|سنوات|عام|أعوام|يوم|يوماً|أيام|أسبوع|months?|years?|days?|weeks?)", re.I),
    "money": re.compile(r"\d[\d,.]*\s*(?:ريال|ر\.س|دولار|يورو|SAR|USD|EUR|riyals?|dollars?)|(?:SAR|USD|\$|€)\s*\d", re.I),
    "date": re.compile(r"\b(?:1[0-9]|20)\d{2}\b|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d+\s*ه\b|(?:يناير|فبراير|مارس|أبريل|مايو|يونيو|يوليو|أغسطس|سبتمبر|أكتوبر|نوفمبر|ديسمبر|محرم|صفر|ربيع|جمادى|رجب|شعبان|رمضان|شوال|ذو)|(?:January|February|March|April|May|June|July|August|September|October|November|December)", re.I),
    "number": re.compile(r"\d"),
}


def answer_type(question: str) -> str | None:
    for name, rx in _Q_TYPES:
        if rx.search(question):
            return name
    return None


def has_type(sentence: str, kind: str | None) -> bool:
    return bool(kind) and bool(_A_TYPES[kind].search(sentence))


FIELD_TOP = 3  # identifier values are taken only from the best-ranked passages


def _field_answer(question, lang, ftype, usable, hits, conf, warnings, rq, reranked, unknown, thr) -> Answer:
    """Answer an identifier question from validated values (VAT, IBAN, CR, ID, email, phone, reference).
    Up to two distinct values are quoted with the line they appear in, so that, for example, a supplier's
    and a customer's VAT number are both shown with their labels rather than one being guessed."""
    from .grounding import find_fields

    sig = {"field": ftype, "cosine": round(conf, 4), "unknown_name": float(bool(unknown))}
    found: list[tuple[str, str, Hit, str]] = []
    if not unknown:
        for h in usable[:FIELD_TOP]:
            for e in find_fields(h.chunk.text, ftype, h.chunk.page):
                if all(e.value != v for v, _, _, _ in found):
                    unit = next((u for line in h.chunk.text.split("\n") for u in split_sentences(line) if e.text in u),
                                e.context or e.text)
                    found.append((e.value, unit.strip(), h, e.text))
            if len(found) >= 2:
                break
    sig["values"] = len(found)
    if not found:
        return Answer(question, NOT_FOUND[lang], False, "abstain", conf, evidence=hits, warnings=warnings,
                      retrieval_query=rq, reranked=reranked, signals=sig)
    tags: dict[str, str] = {}
    citations, parts = [], []
    for value, unit, h, raw in found[:2]:
        key = f"{h.chunk.doc_id}:{h.chunk.page}"
        if key not in tags:
            tags[key] = f"S{len(tags) + 1}"
            citations.append(Citation(tags[key], h.chunk.doc_id, h.chunk.filename, h.chunk.page, unit, h.score))
        parts.append(f"{unit} [{tags[key]}]")
        if raw.replace(" ", "").upper() != value.upper():  # e.g. an OCR misreading fixed under a checksum
            parts.append(f"({'القيمة بعد تصحيح خطأ القراءة الضوئية والتحقق من صحتها' if lang == 'ar' else 'value after correcting an OCR misreading, checksum verified'}: {value})")
    return Answer(question, " ".join(parts), True, "field", conf, citations, hits, warnings, rq, reranked, signals=sig)


PAY_LABELS = {
    "basic_salary": ("الراتب الأساسي", "Basic salary"), "housing_allowance": ("بدل السكن", "Housing allowance"),
    "transport_allowance": ("بدل النقل", "Transportation allowance"), "other_allowance": ("بدل آخر", "Other allowance"),
    "total_salary": ("إجمالي الراتب", "Total salary"), "salary": ("الراتب", "Salary"),
}
FACET_LABELS = {"allowances": ("البدلات", "Allowances"), **PAY_LABELS}
_PAY_ORDER = list(PAY_LABELS)


def _pay_answer(question, lang, usable, hits, conf, warnings, rq, reranked) -> Answer | None:
    """A pay question is answered with every labelled amount it asks for, from one document: first the
    best-ranked passage that has any, then the other passages of the same document for the roles still
    missing. The answer opens with a line in the question's language (role: amount as written), then
    quotes the source sentences unchanged, and says which asked items the document does not state."""
    from .contracts import amounts_by_role, pay_facets

    facets = pay_facets(question)
    if not facets:
        return None
    roles = set().union(*(r for _, r in facets))
    found: list = []
    doc = None
    for h in usable:  # a labelled amount ("راتب أساسي ... 3,000") is specific evidence wherever it ranks
        if doc is not None and h.chunk.doc_id != doc:
            continue  # do not mix documents
        for line in h.chunk.text.split("\n"):
            for unit in split_sentences(line):
                for role, e in amounts_by_role(unit, h.chunk.page):
                    if role in roles and all((role, e.value) != (f[0], f[1].value) for f in found):
                        found.append((role, e, h, unit.strip()))
        if found and doc is None:
            doc = h.chunk.doc_id
    if not found:
        return None  # the normal answer path decides
    have = {f[0] for f in found}
    missing = [name for name, rs in facets if not rs & have]
    i = 0 if lang == "ar" else 1
    lead = []
    for role in sorted(have, key=_PAY_ORDER.index):
        vals = list(dict.fromkeys(_money_text(f[1].text, lang) for f in found if f[0] == role))
        lead.append(f"{PAY_LABELS[role][i]}: {' / '.join(vals)}")
    # One sentence that states every found amount is better evidence than one table row per amount.
    nums = {re.sub(r"[^\d]", "", f[1].text) for f in found}
    whole = None
    for h in usable:
        if h.chunk.doc_id != doc or whole:
            continue
        for line in _wrapped_units(h.chunk.text):
            for unit in split_sentences(line):
                got = {re.sub(r"[^\d]", "", n) for n in re.findall(r"\d[\d,٬.]*", unit)}
                if len(unit) > 60 and nums <= got:
                    whole = (None, None, h, unit.strip())
                    break
            if whole:
                break
    quoted = [whole] if whole else found
    tags: dict[str, str] = {}
    citations, parts, units = [], [], set()
    for _, _, h, unit in quoted:
        key = f"{h.chunk.doc_id}:{h.chunk.page}"
        if key not in tags:
            tags[key] = f"S{len(tags) + 1}"
            citations.append(Citation(tags[key], h.chunk.doc_id, h.chunk.filename, h.chunk.page, unit, h.score))
        if unit not in units:
            units.add(unit)
            parts.append(f"{unit} [{tags[key]}]")
    src = "، ".join(f"{c.filename}، صفحة {c.page}" for c in citations) if lang == "ar" else \
        ", ".join(f"{c.filename}, page {c.page}" for c in citations)
    parts.insert(0, ("المصدر: " if lang == "ar" else "Source: ") + src + (" — النص كما ورد:" if lang == "ar" else " — as written:"))
    head = ("؛ ".join(lead) if lang == "ar" else "; ".join(lead)) + "."
    if missing:
        names = ("، ".join(FACET_LABELS[m][0] for m in missing) if lang == "ar"
                 else ", ".join(FACET_LABELS[m][1] for m in missing))
        head += (f" لا يذكر المستند: {names}." if lang == "ar" else f" The document does not state: {names}.")
    sig = {"field": "pay:" + ",".join(sorted(have)), "cosine": round(conf, 4), "values": len(found),
           "asked": [n for n, _ in facets], "missing": missing, "complete": not missing}
    return Answer(question, head + "\n" + "\n".join(parts), True, "field", conf, citations, hits, warnings, rq,
                  reranked, signals=sig)


_MONEY_FACETS = {"contract_value", "amount_due", "rent", "deposit"}


def _wrapped_units(text: str) -> list[str]:
    """Lines joined back into the sentences a PDF wrapped ("... a basic salary of" / "7,500 SAR, ..."); a line that
    starts with a capital after a line that ended a phrase (a table row, a heading) starts a new unit."""
    out: list[str] = []
    for line in (x.strip() for x in text.split("\n")):
        if not line:
            continue
        if out and not re.search(r"[.!?؟:;]$", out[-1]) and not (line[0].isupper() and not out[-1].endswith(",")):
            out[-1] += " " + line
        else:
            out.append(line)
    return out


def _money_text(v: str, lang: str) -> str:
    """An amount as written, with the currency named in the answer's language (the number never changes)."""
    if lang == "en":
        return re.sub(r"\s*(?:ريال(?:اً|ا)?\s+سعودي(?:اً|ا)?|ريال(?:اً|ا)?|ر\.س)", " SAR", v).strip()
    v = re.sub(r"^(?:SAR|SR|﷼)\s*([\d,٬.]+)$", r"\1 SAR", v.strip())  # "SAR 150,000" -> "150,000 ريال سعودي"
    return re.sub(r"\bSAR\b|\bSR\b|﷼", "ريال سعودي", v).strip()


def _facet_answer(question, lang, index, doc_ids, usable, hits, conf, warnings, rq, reranked) -> Answer | None:
    """One line per asked contract fact (duration, dates, probation, leave, notice, hours, pay), each value
    taken from the sentence that states it, with its source; the facts not stated are named. Used when the
    question asks for two or more facts, or for one term fact (probation, leave, dates ...)."""
    from .contracts import PAY_CUES, amounts_by_role, pay_facets
    from .facets import (
        doc_units,
        find_facets,
        is_doc_kind,
        label,
        localize,
        mentions_subject,
        question_facets,
        subject_terms,
    )

    terms = question_facets(question)
    pays = pay_facets(question)
    if not terms or len(terms) + len(pays) < 1:
        return None
    if doc_ids:
        cands = list(dict.fromkeys(d for d in (doc_ids if isinstance(doc_ids, list | tuple) else sorted(doc_ids))))
        rank = {h.chunk.doc_id: i for i, h in reversed(list(enumerate(usable)))}
        cands.sort(key=lambda d: rank.get(d, 99))
    else:
        # No document named: the best-ranked document that the question's subject points to, and only that one.
        # Facts from another document would answer a question about this one ("the end date of the
        # maintenance agreement" from a supply contract).
        cands = list(dict.fromkeys(h.chunk.doc_id for h in usable))
    roles = set().union(*(r for _, r in pays)) if pays else set()
    best = None
    subject_doc = None  # the document the question names by its subject ("عقد إيجار المكتب")
    for d in cands:
        chunks = [c for c in index.chunks if c.doc_id == d and not c.flagged]
        if not chunks:
            continue
        if not mentions_subject(question, str(d) + " " + " ".join(c.text for c in chunks)):
            continue  # the question is about something this document does not mention
        if subject_doc is None and any(is_doc_kind(x) for x in subject_terms(question)):
            subject_doc = (d, chunks[0].filename)
        units = doc_units(chunks)
        found = find_facets(units, terms, lang)
        money: dict[str, tuple] = {}
        for sent, page in units:
            s_ar = bool(re.search(r"[\u0600-\u06ff]", sent))
            for role, e in amounts_by_role(sent, page):
                if role in roles and (role not in money or (money[role][3] != lang and (s_ar == (lang == "ar")))):
                    money[role] = (e.text, sent.strip(), page, "ar" if s_ar else "en")
        score = len(found) + len(money)
        if score:  # candidates are in rank order: the best-matching document that states any asked fact
            best = (score, d, chunks[0].filename, found, money)
            break
        if not doc_ids:
            break  # no document named: only the best-ranked document the subject points to
    if best is None:
        if subject_doc and not pays and not set(terms) & _MONEY_FACETS:
            # The document the question is about states none of the asked facts: say so, do not quote a
            # sentence that is only on the same topic.
            names = [label(c, lang) for c in terms]
            text = (f"لا يذكر المستند {subject_doc[1]}: " + "، ".join(names) + "." if lang == "ar"
                    else f"The document {subject_doc[1]} does not state: " + ", ".join(names) + ".")
            return Answer(question, text, False, "abstain", conf, evidence=hits, warnings=warnings, retrieval_query=rq,
                          reranked=reranked, signals={"facets": True, "asked": terms, "missing": terms,
                                                      "complete": False, "not_stated_in": subject_doc[1]})
        return None
    _, doc, fname, found, money = best
    i = 0 if lang == "ar" else 1
    # Answer order = the order the question names the facts.
    pos = {}
    for code in terms:
        from .facets import _FACETS
        rx = next(q for c, q, *_ in _FACETS if c == code)
        m = rx.search(question)
        pos[("t", code)] = m.start() if m else 999
    for name, _ in pays:
        cue = next((rx for r, rx in PAY_CUES if r == name), None)
        m = cue.search(question) if cue else re.search(r"بدلات|allowances|راتب|salary", question, re.I)
        pos[("p", name)] = m.start() if m else 999
    lines, missing, cites, tags = [], [], [], {}

    def tag(page: int, sent: str) -> str:
        if page not in tags:
            tags[page] = f"S{len(tags) + 1}"
            cites.append(Citation(tags[page], doc, fname, page, sent, conf))
        return tags[page]

    for kind, code in sorted(pos, key=pos.get):
        if kind == "t":
            fv = found.get(code)
            if not fv:
                missing.append(label(code, lang))
                continue
            val = _money_text(fv.value, lang) if code in _MONEY_FACETS else localize(fv.value, lang)
            lines.append((f"{label(code, lang)}: {val}.", tag(fv.page, fv.sentence)))
        else:
            rs = dict(pays)[code]
            have = [r for r in _PAY_ORDER if r in rs and r in money]
            if code == "salary" and "basic_salary" in have and "total_salary" in have and "salary" in have:
                have.remove("salary")
            if not have:
                missing.append(FACET_LABELS[code][i])
            for r in have:
                v, sent, page, _ = money[r]
                lines.append((f"{PAY_LABELS[r][i]}: {_money_text(v, lang)}.", tag(page, sent)))
    if not lines:
        return None
    pages = sorted(tags)
    one = len(pages) == 1
    text = "\n".join(t if one else f"{t} [{g}]" for t, g in lines)
    if missing:
        text += ("\nلا يذكر المستند: " + "، ".join(missing) + "." if lang == "ar"
                 else "\nNot stated in the document: " + ", ".join(missing) + ".")
    pg = ", ".join(map(str, pages))
    text += (f"\nالمصدر: {fname}، {'صفحة' if one else 'الصفحات'} {pg}" if lang == "ar"
             else f"\nSource: {fname}, {'page' if one else 'pages'} {pg}")
    if one:
        text += " [S1]"
    sig = {"field": "facets:" + ",".join(c for _, c in pos), "cosine": round(conf, 4), "values": len(lines),
           "asked": [c for _, c in pos], "missing": missing, "complete": not missing, "facets": True}
    return Answer(question, text, True, "field", conf, cites, hits, warnings, rq, reranked, signals=sig)


# A duration written in words: "two years", "سنة واحدة", "سنتين".
_WORD_DURATION = re.compile(
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|eighteen|twenty[- ]four|thirty[- ]six)\s+"
    r"(?:calendar\s+|gregorian\s+|hijri\s+)?(?:years?|months?|weeks?|days?)\b"
    r"|سنتين|سنتان|(?:سنة|عام|شهر)\s+واحد[ةه]?|(?:ثلاث|أربع|خمس|ست|سبع|ثماني|تسع|عشر)\s*(?:سنوات|أعوام|أشهر|شهور)", re.I)


def _term_answer(question, lang, usable, hits, conf, warnings, rq, reranked) -> Answer | None:
    """A contract-term question is answered from the sentence that states the term of the contract
    itself, with its duration value as written, from the best-ranked passage that has one. A probation
    period or a notice period in another sentence is not the contract term."""
    from .contracts import term_question, term_sentence
    from .extract import extract_entities

    if not term_question(question):
        return None
    for h in usable:
        for line in h.chunk.text.split("\n"):
            for unit in split_sentences(line):
                if term_sentence(unit) and (_WORD_DURATION.search(unit)
                                            or any(e.type == "DURATION" for e in extract_entities(unit, h.chunk.page))):
                    unit = unit.strip()
                    cit = Citation("S1", h.chunk.doc_id, h.chunk.filename, h.chunk.page, unit, h.score)
                    sig = {"field": "term", "cosine": round(conf, 4)}
                    return Answer(question, f"{unit} [S1]", True, "field", conf, [cit], hits, warnings, rq, reranked,
                                  signals=sig)
    return None  # the normal answer path decides


_DATE_CUES = {
    "end": re.compile(r"\b(?:end|ends|ending|ended|expir\w*|until|till|through|terminat\w* on)\b|ت?نته[يى]|ينته[يى]|انتهاء|نهاي[ةه]|حتى|لغاي[ةه]", re.I),
    "start": re.compile(r"\b(?:start\w*|commenc\w*|begin\w*|began|effective|from)\b|تبدأ|يبدأ|بداي[ةه]|بدء|اعتبار[اً]* من|يسري|تسري|من تاريخ", re.I),
}
_DATE_Q = {
    "end": re.compile(r"\b(?:end|expiry|expiration)\s+date\b|\bwhen\s+(?:does|will|did)\b.*\b(?:end|expire|terminate)\b"
                      r"|تاريخ\s+(?:ال)?(?:انتهاء|نهاي[ةه])|متى\s+(?:ت|ي)نته[يى]", re.I),
    "start": re.compile(r"\b(?:start|commencement|effective|beginning)\s+date\b|\bwhen\s+(?:does|will|did)\b.*\b(?:start|begin|commence)\b"
                        r"|تاريخ\s+(?:ال)?(?:بد[اء]ي[ةه]|بدء|سريان)|متى\s+(?:ت|ي)بدأ", re.I),
}


_CODE = re.compile(r"\b[A-Za-z]{1,6}-[A-Za-z0-9-]*\d[A-Za-z0-9-]*\b")


def date_role(question: str) -> str | None:
    """'end' / 'start' when the question asks for the end or the start date of something."""
    return next((r for r, rx in _DATE_Q.items() if rx.search(question)), None)


def _has_date(sentence: str) -> bool:
    from .extract import extract_entities

    return any(e.type == "DATE" for e in extract_entities(sentence))


def _lang(q: str) -> str:
    return "ar" if detect_language(q) in ("ar", "mixed") else "en"


def answer_question(index: HybridIndex, question: str, settings: Settings | None = None, k: int | None = None,
                    doc_ids: set[str] | None = None, max_sentences: int = 2, use_llm: bool = True,
                    retrieval_query: str | None = None, rerank: bool | None = None,
                    ce_query: str | None = None, scope_tokens: set[str] | None = None) -> Answer:
    """``retrieval_query`` lets a caller search with a rewritten follow-up question (see agent.py)
    while sentence selection still uses the user's own words. ``ce_query`` is what the cross-encoder
    reads when it differs from the question (e.g. the question without an anchor name, see service.py).
    ``scope_tokens``: tokens of the documents in scope, to notice names the documents never mention."""
    from .grounding import field_type, missing_numbers, unknown_names

    settings = settings or get_settings()
    question = question.strip()[:1000]
    lang = _lang(question)
    if not question or len(index) == 0:
        return Answer(question, NOT_FOUND[lang], False, "abstain", 0.0)
    rq = (retrieval_query or question).strip()[:1500]
    follow_up = rq != question and rq.endswith(question)
    ceq = ce_query or (question if follow_up else rq)  # what the cross-encoder reads
    if follow_up:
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

    def decline(**sig) -> Answer:
        return Answer(question, NOT_FOUND[lang], False, "abstain", conf, evidence=hits, warnings=warnings,
                      retrieval_query=rq, reranked=reranked, signals=sig)

    if not usable:
        return decline()
    unknown = unknown_names(question, scope_tokens) if scope_tokens is not None else []
    top = max(h.score for h in usable) if reranked else None

    # Identifier questions are answered from validated values only (see grounding.py).
    ftype = field_type(question)
    if ftype:
        return _field_answer(question, lang, ftype, usable, hits, conf, warnings, rq, reranked, unknown, thr)
    # Pay questions (basic salary, allowances, total salary, contract value): an amount whose own label
    # matches, so a monthly salary is never given as a contract value and vice versa.
    if not unknown and (fa := _facet_answer(question, lang, index, doc_ids, usable, hits, conf, warnings, rq,
                                             reranked)):
        return fa
    if not unknown and (pay := _pay_answer(question, lang, usable, hits, conf, warnings, rq, reranked)):
        return pay
    if not unknown and (term := _term_answer(question, lang, usable, hits, conf, warnings, rq, reranked)):
        return term
    # A year or amount the question depends on that no usable passage contains: the answer is not there.
    if not follow_up and (missing := missing_numbers(question, [h.chunk.text for h in usable])):
        return decline(cosine=conf, number_missing=", ".join(missing))

    sent_model = (sentence_model_for(index.embedder.name)
                  if reranked and settings.abstain_threshold is None and settings.answer_policy == "strict" else None)
    model = abstain_model_for(index.embedder.name) if reranked and settings.abstain_threshold is None else None
    if sent_model is None:
        if model is not None and not follow_up:
            # Both signals: is it on topic (cosine) and does a passage read as an answer (cross-encoder)?
            # A bare follow-up has no subject for the cross-encoder to judge, so it uses the cosine rule.
            if answer_probability(model, conf, top) < model["threshold"]:
                return decline(cosine=conf, passage=top)
        elif conf < thr:
            return decline(cosine=conf)
    elif follow_up and conf < thr:
        return decline(cosine=conf)
    if reranked:
        usable = [h for h in usable if h.score >= top - settings.rerank_keep_margin]

    # Rank candidate sentences from the usable chunks.
    # Headings are units of their own (text.reflow / line-based sources), so a sentence that starts with
    # the heading's words ("Gulfstone Bank confirms ...") keeps them: they are its subject.
    cands: list[tuple[str, Hit]] = [(s, h) for h in usable
                                    for line in h.chunk.text.split("\n") for s in split_sentences(line) if len(s) > 15]
    if not cands:
        cands = [(h.chunk.text, h) for h in usable]
    # A question about when something ends is not answered by a sentence that only says when it starts
    # (and the other way round): "The service starts on 1 June" does not give an end date.
    if (role := date_role(question)) and not follow_up:
        fitting = [c for c in cands if _DATE_CUES[role].search(c[0]) and _has_date(c[0])]
        if not fitting:
            return decline(cosine=conf, date_role_missing=role)
        cands = fitting
    cands = cands[:60]
    sv = index.embedder.embed_passages([s for s, _ in cands])
    chunk_weight = np.array([1.0 / (h.rank + 1) for _, h in cands])
    selector = settings.answer_selector if settings.answer_selector in ("bi", "ce") else ("ce" if reranked else "bi")
    if selector == "ce":
        # The cross-encoder reads question and sentence together: better at "which sentence answers
        # this" than cosine, which over-rewards sentences that merely repeat the question's names.
        from .rerank import get_reranker

        # The code the question names ("receipt R-5521") found the document; for choosing the sentence it
        # only pulls the cross-encoder to the header line that repeats it, so the sentence is judged without it.
        sq = re.sub(r"\s+", " ", _CODE.sub(" ", ceq)).strip() if _CODE.search(ceq) else ceq
        raw = get_reranker().scores(sq, [f"{h.chunk.context}\n{s}" for s, h in cands])
        score = raw + 0.2 * chunk_weight
        margin = 1.0
    else:
        raw = None
        score = sv @ qv + 0.05 * chunk_weight
        margin = 0.03
    # A line that repeats the code the question names ("Receipt No. R-5521") is the document's header,
    # not the answer to "what is the total of receipt R-5521?".
    codes = set(_CODE.findall(question))
    if codes:
        score = score - (1.0 if selector == "ce" else 0.03) * np.array([any(c in s for c in codes) for s, _ in cands])
    atype = answer_type(question)
    if atype:
        score = score + (1.0 if selector == "ce" else 0.03) * np.array([has_type(c, atype) for c, _ in cands])
    order = np.argsort(-score)
    best_sent, _ = cands[order[0]]

    signals = {"cosine": round(conf, 4), "passage": None if top is None else round(float(top), 3),
               "sentence": None if raw is None else round(float(raw[order[0]]), 3),
               "type_missing": float(bool(atype) and not has_type(best_sent, atype)), "unknown_name": float(bool(unknown))}
    # Strict mode: a question that names a party, product or place found nowhere in the documents in scope is not
    # answered from a sentence that is only on the same topic ("the penalty in the order from X" when X is absent).
    if unknown and settings.answer_policy == "strict" and not follow_up and \
            not any(normalize_arabic(u.lower()) in normalize_arabic(best_sent.lower()) for u in unknown):
        signals["unknown_name_decline"] = 1.0
        return decline(**signals)
    if sent_model is not None and not follow_up and raw is not None:
        p = answer_probability(sent_model, conf, top, sentence=float(raw[order[0]]),
                               type_missing=signals["type_missing"], unknown_name=signals["unknown_name"])
        signals["p_answer"] = round(p, 3)
        if p < sent_model["threshold"]:
            return decline(**signals)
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
    extractive = Answer(question, " ".join(parts), True, "extractive", conf, citations, hits, warnings, rq, reranked,
                        signals=signals)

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
