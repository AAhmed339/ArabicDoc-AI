"""Research assistant for papers and reports: section map, reference list, and a comparison matrix
across several documents (objective, data, method, results, limitations).

Section detection uses common heading names in Arabic and English. Matrix cells are the single
sentence in each paper that best matches the aspect (E5 similarity to an aspect description,
boosted by cue words), quoted with its page: the matrix is a reading aid that points to evidence,
not an automatic judgement of the papers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .ingest import Document
from .safety import scan_text
from .text import by_line, normalize_arabic, page_units

SECTION_NAMES = {
    "objective": ["objective", "objectives", "aim", "aims", "research objectives", "research question", "research questions",
                  "هدف البحث", "أهداف البحث", "هدف الدراسة", "أهداف الدراسة", "الأهداف", "الهدف", "أسئلة البحث", "مشكلة البحث"],
    "abstract": ["abstract", "summary", "الملخص", "ملخص", "المستخلص", "مستخلص"],
    "introduction": ["introduction", "background", "المقدمة", "مقدمة", "الخلفية"],
    "related_work": ["related work", "literature review", "الدراسات السابقة", "الأدبيات", "مراجعة الأدبيات"],
    "method": ["method", "methods", "methodology", "approach", "materials and methods", "المنهجية", "منهجية", "الطريقة",
               "منهج الدراسة"],
    "data": ["data", "dataset", "datasets", "experimental setup", "البيانات", "عينة الدراسة", "مجتمع الدراسة"],
    "results": ["results", "experiments", "evaluation", "findings", "النتائج", "نتائج الدراسة", "التجارب"],
    "discussion": ["discussion", "المناقشة", "مناقشة النتائج"],
    "limitations": ["limitations", "limitations and future work", "القيود", "حدود الدراسة", "محددات الدراسة"],
    "conclusion": ["conclusion", "conclusions", "future work", "الخاتمة", "الخلاصة", "الاستنتاجات", "التوصيات"],
    "references": ["references", "bibliography", "works cited", "المراجع", "قائمة المراجع", "المصادر"],
}
ASPECTS = {
    "objective": ("the goal, aim or research question of this study; هدف الدراسة وسؤال البحث",
                  ["aim", "goal", "objective", "we propose", "this paper", "this study", "هدف", "تهدف", "يهدف", "نقترح"]),
    "data": ("the dataset, sample or data used in the study; البيانات والعينة المستخدمة",
             ["dataset", "corpus", "sample", "participants", "collected", "البيانات", "عينة", "مجموعة بيانات"]),
    "method": ("the method, model or approach used; المنهجية والنموذج المستخدم",
               ["method", "model", "approach", "algorithm", "we use", "منهج", "نموذج", "خوارزمية", "طريقة"]),
    "results": ("the main quantitative result or finding; النتيجة الرئيسية",
                ["accuracy", "f1", "improve", "outperform", "results show", "achieve", "نتائج", "دقة", "تحسن", "أظهرت"]),
    "limitations": ("the limitations or weaknesses acknowledged by the authors; القيود وحدود الدراسة",
                    ["limitation", "limited", "future work", "however", "قيود", "محدودية", "مستقبلا", "إلا أن"]),
}
ASPECT_AR = {"objective": "الهدف", "data": "البيانات", "method": "المنهجية", "results": "النتائج", "limitations": "القيود"}
_REF_LINE = re.compile(r"^\s*(?:\[\d+\]|\d+\.)?\s*.{3,200}?\b(19|20)\d{2}[a-z]?\b")


@dataclass
class PaperMap:
    doc_id: str
    filename: str
    sections: list[tuple[str, str, int]] = field(default_factory=list)  # (kind, heading text, page)
    references: list[str] = field(default_factory=list)


def _section_kind(line: str) -> str | None:
    t = re.sub(r"^(?:[\d.]+|[IVX]+[.)])\s*[-.)]?\s*", "", line.strip()).rstrip(":：").strip()
    if not t or len(t) > 60:
        return None
    n = normalize_arabic(t.lower())
    for kind, names in SECTION_NAMES.items():
        if any(n == normalize_arabic(x) for x in names):
            return kind
    return None


def _numbered_list(refs: list[str]) -> bool:
    """The reference list so far numbers its entries ([1] / 1.): unnumbered lines are continuations."""
    return bool(refs) and all(re.match(r"^\s*(?:\[\d+\]|\d+\.)", r) for r in refs)


def paper_map(doc: Document) -> PaperMap:
    pm = PaperMap(doc.doc_id, doc.filename)
    in_refs = False
    for p in doc.pages:
        for line in p.text.split("\n"):
            kind = _section_kind(line)
            if kind:
                pm.sections.append((kind, line.strip(), p.number))
                in_refs = kind == "references"
                continue
            if not in_refs or not line.strip():
                continue
            numbered = re.match(r"^\s*(?:\[\d+\]|\d+\.)\s", line)
            # A numbered line always starts an entry, even when its year wrapped onto the next line.
            if (numbered or (_REF_LINE.match(line) and not _numbered_list(pm.references))) and len(pm.references) < 300:
                pm.references.append(line.strip())
            elif pm.references:
                pm.references[-1] += " " + line.strip()  # wrapped continuation of the previous entry
    return pm


# Sections where each aspect is normally written; used to narrow the search when a paper has them.
ASPECT_SECTIONS = {
    "objective": ("objective", "introduction", "abstract"),
    "data": ("data", "method"),
    "method": ("method",),
    "results": ("results", "abstract", "discussion"),
    "limitations": ("limitations", "discussion", "conclusion"),
}


def _sectioned_sentences(d: Document) -> list[tuple[str, int, str | None]]:
    """(sentence, page, section kind) with heading lines removed, so a heading never glues onto
    the first sentence of its section."""
    out: list[tuple[str, int, str | None]] = []
    kind: str | None = None
    for p in d.pages:
        heads = {h.strip() for h in p.headings}
        blocks: list[tuple[str | None, list[str]]] = [(kind, [])]
        for line in p.text.split("\n"):
            k = _section_kind(line)
            if k or line.strip() in heads:
                kind = k or kind
                blocks.append((kind, []))
            else:
                blocks[-1][1].append(line)
        for bk, lines in blocks:
            out.extend((u, p.number, bk) for u in page_units("\n".join(lines), by_line(d, p)))
    return out


# A sentence that cites other work ("[2]", "Karpukhin et al.", "(2020)") describes that work, not this paper.
_CITES = re.compile(r"\[\d+(?:\s*[,–-]\s*\d+)*\]|\bet\s+al\.|\(\s*(?:19|20)\d{2}[a-z]?\s*\)|\b(?:following|as in)\b", re.I)
PAPER_KINDS = {"abstract", "objective", "introduction", "method", "data", "results", "discussion", "limitations",
               "conclusion", "references"}


def is_research_paper(d: Document) -> bool:
    """At least three standard paper sections (abstract, method, results, references, ...)."""
    return len({k for k, _, _ in paper_map(d).sections} & PAPER_KINDS) >= 3


def comparison_matrix(docs: list[Document], embedder, aspects: list[str] | None = None) -> dict:
    """Return {aspect: {filename: (sentence, page, score) or None}}. None = the paper does not state it (no
    sentence in the aspect's sections, and none elsewhere with the aspect's cue words); a document that is not
    a research paper gets None everywhere rather than a forced scientific reading."""
    aspects = aspects or list(ASPECTS)
    qv = embedder.embed_queries([ASPECTS[a][0] for a in aspects])
    out: dict[str, dict[str, tuple[str, int, float]]] = {a: {} for a in aspects}
    for d in docs:
        if not is_research_paper(d):
            for a in aspects:
                out[a][d.filename] = None
            continue
        sents = [(s.replace("\n", " "), pg, k) for s, pg, k in _sectioned_sentences(d)
                 if 40 <= len(s) <= 500 and not scan_text(s).flagged and k != "references"][:600]
        if not sents:
            continue
        V = embedder.embed_passages([s for s, _, _ in sents])
        sim = V @ qv.T  # (sentences, aspects)
        kinds = np.array([k or "" for _, _, k in sents])
        cites = np.array([0.06 * bool(_CITES.search(s)) for s, _, _ in sents])
        for j, a in enumerate(aspects):
            cues = ASPECTS[a][1]
            has_cue = np.array([any(c in s.lower() or c in s for c in cues) for s, _, _ in sents])
            score = sim[:, j] + 0.03 * has_cue - cites
            # The aspect's own section first, then its fallbacks in order ("results" before "abstract").
            pref = next((np.asarray(kinds == k) for k in ASPECT_SECTIONS.get(a, ()) if (kinds == k).any()), None)
            if pref is not None:
                score = np.where(pref, score, -np.inf)
            else:
                score = np.where(has_cue, score, -np.inf)  # no section for it: only a sentence that names it
            if not np.isfinite(score).any():
                out[a][d.filename] = None
                continue
            i = int(np.argmax(score))
            out[a][d.filename] = (sents[i][0], sents[i][1], round(float(sim[i, j]), 3))
    return out
