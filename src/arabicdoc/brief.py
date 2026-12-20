"""Structured briefs: key points, decisions, recommendations, risks and action items, each a
sentence copied from the document with its page, so every line can be checked against the source.

Key points come from the embedding-based extractive summariser (summarize.py). The other
sections use bilingual cue phrases (rule-based, transparent, no model). They find sentences
that *state* a decision, risk or action; they do not judge importance, and a document that
phrases things without these cues will yield fewer items. Accuracy on an annotated set is
reported in reports/evaluation.md.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from .extract import extract_entities
from .ingest import Document
from .safety import scan_text
from .summarize import summarize
from .text import by_line, normalize_arabic, page_units

_N = normalize_arabic

CUES: dict[str, tuple[list[str], list[str]]] = {
    # kind: (Arabic cues, English cues). Arabic cues are matched on normalised text.
    "decision": (["قرر", "تقرر", "قررت", "اعتمد", "اعتماد", "تم اعتماد", "الموافقه على", "وافق", "وافقت", "تمت الموافقه",
                  "اقر", "اقرت", "تقرر", "صدر قرار", "يعتمد"],
                 ["decided", "approved", "resolved", "agreed to", "adopted", "the board approved", "it was decided",
                  "decision"]),
    "recommendation": (["نوصي", "يوصى", "توصي", "التوصيه", "التوصيات", "نقترح", "يقترح", "يفضل", "ينبغي", "من الافضل",
                        "ضروره"],
                       ["recommend", "recommendation", "we suggest", "should consider", "it is advisable", "propose",
                        "proposed"]),
    "risk": (["خطر", "مخاطر", "المخاطر", "تاخير", "تاخر", "غرامه", "غرامات", "عجز", "تهديد", "مشكله", "مشكلات", "قصور",
              "خلل", "انخفاض", "تجاوز الميزانيه", "مخالفه", "ثغره"],
             ["risk", "delay", "penalty", "shortfall", "threat", "breach", "deficit", "issues with", "an issue",
              "concern", "failure", "overrun", "vulnerability", "decline"]),
    "action": (["سيتم", "يتعين", "يجب على", "مطلوب", "المطلوب", "المسؤول", "الموعد النهائي", "في موعد اقصاه", "خلال",
                "يلتزم", "تلتزم", "على ان يتم", "تكليف", "كلف"],
               ["will ", "must ", "action item", "deadline", "is responsible", "due by", "by the end of", "assigned to",
                "next step", "to be completed"]),
}
KIND_LABEL = {
    "summary": ("أبرز النقاط", "Key points"), "decision": ("القرارات", "Decisions"),
    "recommendation": ("التوصيات", "Recommendations"), "risk": ("المخاطر", "Risks"),
    "action": ("الإجراءات المطلوبة", "Action items"),
}
_PARTY = re.compile(r"(?:ال|لل)طرف\s+(?:الأول|الاول|الثاني|الثالث)|\b(?:the\s+)?(?:first|second)\s+party\b|\bthe\s+(?:contractor|supplier|client|vendor|buyer|employer)\b", re.I)
LEVELS = {"quick": 3, "detailed": 8, "executive": 5}


@dataclass
class BriefItem:
    kind: str
    text: str
    page: int
    cue: str = ""
    owner: str = ""  # PERSON/ORG mentioned in an action sentence
    due: str = ""  # DATE/DURATION mentioned in an action sentence


@dataclass
class Brief:
    doc_id: str
    filename: str
    level: str
    items: list[BriefItem] = field(default_factory=list)
    facts: dict = field(default_factory=dict)

    def section(self, kind: str) -> list[BriefItem]:
        return [i for i in self.items if i.kind == kind]

    def to_dict(self) -> dict:
        return {"doc_id": self.doc_id, "filename": self.filename, "level": self.level,
                "items": [asdict(i) for i in self.items], "facts": self.facts}

    def to_markdown(self, lang: str = "en") -> str:
        j = 0 if lang == "ar" else 1
        out = [f"# {self.filename}"]
        for kind in KIND_LABEL:
            sec = self.section(kind)
            if not sec:
                continue
            out.append(f"\n## {KIND_LABEL[kind][j]}")
            for it in sec:
                extra = " ".join(x for x in (it.owner and f"({it.owner})", it.due and f"[{it.due}]") if x)
                out.append(f"- {it.text} {extra} — p.{it.page}".replace("  ", " "))
        return "\n".join(out)


def _match(sent: str, kind: str) -> str:
    ar, en = CUES[kind]
    n = _N(sent)
    for c in ar:
        if re.search(rf"(?<![ء-ي]){re.escape(_N(c))}", n):
            return c
    low = sent.lower()
    for c in en:
        if re.search(rf"\b{re.escape(c.strip())}\b", low):
            return c.strip()
    return ""


_AR_CH = re.compile(r"[\u0600-\u06ff]")
_DIGITS = re.compile(r"\d[\d,٬.]*")


def _script(t: str) -> str:
    ar = len(_AR_CH.findall(t))
    lat = len(re.findall(r"[A-Za-z]", t))
    return "ar" if ar > lat else "en"


def translation_twins(units: list[tuple[str, int]]) -> set[int]:
    """Indexes of sentences that repeat the sentence next to them in the other language (a bilingual
    contract or policy writes each clause twice). A pair needs the same page and the same numbers; with no
    numbers, the document must alternate languages sentence by sentence. The second of a pair is returned."""
    nums = [sorted(re.sub(r"[,٬]", "", n).rstrip(".") for n in _DIGITS.findall(t)) for t, _ in units]
    sc = [_script(t) for t, _ in units]
    switches = sum(sc[i] != sc[i + 1] for i in range(len(units) - 1))
    alternating = len(units) > 3 and switches >= 0.6 * (len(units) - 1)
    out, i = set(), 0
    while i < len(units) - 1:
        if sc[i] != sc[i + 1] and units[i][1] == units[i + 1][1] and (nums[i] == nums[i + 1] and (nums[i] or alternating)):
            out.add(i + 1)
            i += 2
        else:
            i += 1
    return out


def _sentences(doc: Document, lang: str | None = None) -> list[tuple[str, int]]:
    units = [(s, p.number) for p in doc.pages for s in page_units(p.text, by_line(doc, p))]
    twins = translation_twins(units)
    drop = set()
    for j in twins:  # keep the sentence in the reader's language when there is one, else the first
        keep_second = lang is not None and _script(units[j][0]) == lang and _script(units[j - 1][0]) != lang
        drop.add(j - 1 if keep_second else j)
    return [(s, pg) for k, (s, pg) in enumerate(units)
            if k not in drop and 25 <= len(s) <= 600 and " | " not in s and not scan_text(s).flagged]


def build_brief(doc: Document, embedder, level: str = "detailed", lang: str | None = None) -> Brief:
    n = LEVELS.get(level, 8)
    brief = Brief(doc.doc_id, doc.filename, level)
    candidates = summarize(doc, embedder, n_sentences=2 * n, ranked=True)  # extra lines for de-duplication
    # Recommendation cues are checked first: "يفضل اعتماد ..." recommends, it does not decide.
    kinds = ["recommendation", "decision", "risk", "action"]
    per_kind = {"quick": 2, "detailed": 6, "executive": 4}.get(level, 6)
    counts = dict.fromkeys(kinds, 0)
    seen: set[str] = set()
    kept = _sentences(doc, lang)
    keep_keys = {" ".join(normalize_arabic(t).split()) for t, _ in kept}
    for sent, page in kept:
        for kind in kinds:  # a sentence goes to the first matching kind only
            if counts[kind] >= per_kind:
                continue
            cue = _match(sent, kind)
            if not cue or sent in seen:
                continue
            item = BriefItem(kind, sent, page, cue)
            if kind == "action":
                ents = extract_entities(sent, page)
                party = _PARTY.search(sent)
                item.owner = party.group(0) if party else next((e.text for e in ents if e.type in ("PERSON", "ORG")), "")
                item.due = next((e.value for e in ents if e.type in ("DATE", "DURATION")), "")
            brief.items.append(item)
            counts[kind] += 1
            seen.add(sent)
            break
    # A sentence appears once: in its specific section (decision, risk, ...) rather than also as a key point.
    def _k(t: str) -> str:
        return " ".join(normalize_arabic(t).split())

    taken = {_k(i.text) for i in brief.items}
    summary, used = [], set()
    for line in candidates:
        k = _k(line.text)
        if k not in taken and k not in used and (k in keep_keys or len(line.text) < 25 or len(line.text) > 600):
            summary.append(BriefItem("summary", line.text, line.page))
            used.add(k)
    order = {(p.number, u): k for k, (p, u) in enumerate((p, u) for p in doc.pages for u in page_units(p.text, by_line(doc, p)))}
    summary = sorted(summary[:n], key=lambda i: order.get((i.page, i.text), 10**9))  # document order
    brief.items = summary + brief.items
    if level == "quick":
        brief.items = [i for i in brief.items if i.kind in ("summary", "decision", "action")]
    brief.facts = {"pages": len(doc.pages), "chars": doc.n_chars, "language": doc.language,
                   **{f"n_{k}": len(brief.section(k)) for k in kinds}}
    return brief


def multi_brief(docs: list[Document], embedder, level: str = "quick") -> dict:
    """Per-document briefs plus the entities that appear in more than one document."""
    from .extract import extract_document

    briefs = [build_brief(d, embedder, level) for d in docs]
    seen: dict[tuple[str, str], set[str]] = {}
    for d in docs:
        for e in extract_document(d):
            if e.type in ("ORG", "PERSON", "LOCATION", "MONEY", "DATE", "REFERENCE"):
                seen.setdefault((e.type, e.value), set()).add(d.filename)
    shared = sorted(((t, v, sorted(f)) for (t, v), f in seen.items() if len(f) > 1), key=lambda x: (-len(x[2]), x[0]))
    return {"briefs": briefs, "shared_entities": shared}
