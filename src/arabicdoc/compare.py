"""Document comparison: what was added, removed or changed between two versions.

Method:
1. Each document is split into units (clauses when the text has numbered clauses, else sentences),
   each with its page.
2. difflib aligns the two sequences on normalised text (order-preserving, like a code diff).
3. Inside a replaced block, units are paired by character similarity (rapidfuzz). A pair at or above
   ``MODIFIED_MIN`` similarity is a modification; the rest are additions or removals.
4. For every modification, numbers, amounts, percentages, dates and durations are extracted from both
   sides and compared, so "30 days -> 45 days" or "SAR 2.4M -> SAR 2.5M" are listed explicitly.
5. A side-by-side HTML view marks inserted words in green and deleted words in red.
Each change keeps the page numbers of both sides.
"""

from __future__ import annotations

import difflib
import html
import re
from dataclasses import asdict, dataclass, field

from .contracts import CLAUSE_RX, split_clauses
from .extract import ascii_digits, extract_entities
from .text import normalize_arabic, split_sentences

RELATED_MIN = 0.35  # below this the two documents are probably not versions of one text
MODIFIED_MIN = 55.0  # rapidfuzz ratio (0-100) above which two units are "the same unit, edited"
_NUM_RX = re.compile(r"\d+(?:[.,]\d+)*")


@dataclass
class Unit:
    text: str
    page: int
    label: str = ""

    @property
    def key(self) -> str:
        # Formatting-only differences (spacing, punctuation, diacritics, Arabic/Latin digits, case) are not changes.
        t = normalize_arabic(ascii_digits(self.text.lower())).replace("،", ",").replace("؛", ";")
        t = re.sub(r"(?<=\d),(?=\d{3})", "", t)  # 2,400,000 == 2400000
        return re.sub(r"\s+", " ", re.sub(r"[^\w\s%.]|(?<!\d)\.|\.(?!\d)", " ", t)).strip()


@dataclass
class Change:
    kind: str  # added | removed | modified
    old: str
    new: str
    old_page: int | None
    new_page: int | None
    label: str = ""
    similarity: float = 0.0
    value_changes: list[dict] = field(default_factory=list)  # [{"type","old","new"}]


@dataclass
class Comparison:
    a_name: str
    b_name: str
    unchanged: int
    changes: list[Change]
    n_a: int = 0  # units in each document
    n_b: int = 0

    @property
    def relatedness(self) -> float:
        """Unchanged units plus half the modified ones, over the longer document (0 = unrelated, 1 = same text).
        Two versions of one contract score about 0.75 here; unrelated documents of the same kind about 0.25."""
        n = max(self.n_a, self.n_b)
        return (self.unchanged + 0.5 * sum(c.kind == "modified" for c in self.changes)) / n if n else 0.0

    def summary(self, lang: str = "en") -> list[str]:
        """Plain-language change summary, value changes first (each with old and new values)."""
        c = self.counts
        ar = lang == "ar"
        out = [f"مضاف {c['added']} · محذوف {c['removed']} · معدّل {c['modified']} · دون تغيير {c['unchanged']}"
               if ar else f"{c['added']} added · {c['removed']} removed · {c['modified']} modified · "
               f"{c['unchanged']} unchanged"]
        names = {"MONEY": ("مبلغ", "amount"), "DATE": ("تاريخ", "date"), "PERCENT": ("نسبة", "percentage"),
                 "DURATION": ("مدة", "duration"), "NUMBER": ("رقم", "number")}
        for ch in self.changes:
            for v in ch.value_changes:
                n = names.get(v["type"], (v["type"], v["type"]))[0 if ar else 1]
                where = f" ({ch.label})" if ch.label else ""
                out.append(f"{n}{where}: {v['old']} ← {v['new']}" if ar else f"{n}{where}: {v['old']} → {v['new']}")
        return out

    @property
    def counts(self) -> dict:
        out = {"added": 0, "removed": 0, "modified": 0}
        for c in self.changes:
            out[c.kind] += 1
        out["unchanged"] = self.unchanged
        out["value_changes"] = sum(len(c.value_changes) for c in self.changes)
        return out

    def to_dict(self) -> dict:
        return {"a": self.a_name, "b": self.b_name, "counts": self.counts, "relatedness": round(self.relatedness, 3),
                "changes": [asdict(c) for c in self.changes]}


def units(doc) -> list[Unit]:
    """Clauses for clause-structured documents, otherwise sentences."""
    has_clauses = sum(bool(CLAUSE_RX.match(line)) for p in doc.pages for line in p.text.split("\n")) >= 3
    out: list[Unit] = []
    if has_clauses:
        for c in split_clauses(doc):
            # Long clauses are split into sentences so one edited word does not mark a whole clause.
            for line in c.text.split("\n"):  # heading lines stay separate units
                out += [Unit(s, c.page, c.heading) for s in split_sentences(line) if s.strip()]
    else:
        for p in doc.pages:
            out += [Unit(s, p.number) for line in p.text.split("\n") for s in split_sentences(line) if s.strip()]
    return out


def _values(text: str) -> dict[str, list[str]]:
    vals: dict[str, list[str]] = {}
    for e in extract_entities(text):
        if e.type in ("MONEY", "DATE", "PERCENT", "DURATION"):
            vals.setdefault(e.type, []).append(e.value)
    used = " ".join(e.text for e in extract_entities(text) if e.type in ("MONEY", "DATE", "PERCENT", "DURATION"))
    others = [n for n in _NUM_RX.findall(ascii_digits(text)) if n not in ascii_digits(used)]
    if others:
        vals["NUMBER"] = others
    return vals


def value_changes(old: str, new: str) -> list[dict]:
    a, b = _values(old), _values(new)
    out = []
    for typ in sorted(set(a) | set(b)):
        va, vb = a.get(typ, []), b.get(typ, [])
        if sorted(va) != sorted(vb):
            removed = [v for v in va if v not in vb]
            added = [v for v in vb if v not in va]
            if removed or added:
                out.append({"type": typ, "old": ", ".join(removed) or "-", "new": ", ".join(added) or "-"})
    return out


def _similarity(a: str, b: str) -> float:
    try:
        from rapidfuzz import fuzz

        return float(fuzz.ratio(a, b))
    except ImportError:  # pragma: no cover - rapidfuzz is a declared dependency
        return 100.0 * difflib.SequenceMatcher(None, a, b).ratio()


def compare_documents(doc_a, doc_b) -> Comparison:
    ua, ub = units(doc_a), units(doc_b)
    sm = difflib.SequenceMatcher(None, [u.key for u in ua], [u.key for u in ub], autojunk=False)
    changes: list[Change] = []
    unchanged = 0
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            unchanged += i2 - i1
            continue
        olds, news = ua[i1:i2], ub[j1:j2]
        used_new: set[int] = set()
        for o in olds:
            best, best_j = 0.0, None
            for j, n in enumerate(news):
                if j in used_new:
                    continue
                s = _similarity(o.key, n.key)
                if s > best:
                    best, best_j = s, j
            if best_j is not None and best >= MODIFIED_MIN:
                n = news[best_j]
                used_new.add(best_j)
                changes.append(Change("modified", o.text, n.text, o.page, n.page, n.label or o.label, round(best, 1),
                                      value_changes(o.text, n.text)))
            else:
                changes.append(Change("removed", o.text, "", o.page, None, o.label))
        for j, n in enumerate(news):
            if j not in used_new:
                changes.append(Change("added", "", n.text, None, n.page, n.label))
    return Comparison(doc_a.filename, doc_b.filename, unchanged, changes, len(ua), len(ub))


# ------------------------------------------------------------------ rendering
def word_diff_html(old: str, new: str) -> tuple[str, str]:
    """Return (old_html, new_html) with deleted words in <del> and inserted words in <ins>."""
    a, b = old.split(), new.split()
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    oa, ob = [], []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        wa, wb = html.escape(" ".join(a[i1:i2])), html.escape(" ".join(b[j1:j2]))
        if op == "equal":
            oa.append(wa)
            ob.append(wb)
        else:
            if wa:
                oa.append(f"<del>{wa}</del>")
            if wb:
                ob.append(f"<ins>{wb}</ins>")
    return " ".join(oa), " ".join(ob)


def side_by_side_html(cmp: Comparison, lang: str = "en", limit: int = 400) -> str:
    lab = {"ar": {"added": "مضاف", "removed": "محذوف", "modified": "معدل", "page": "ص"},
           "en": {"added": "Added", "removed": "Removed", "modified": "Modified", "page": "p."}}[lang]
    rows = []
    for c in cmp.changes[:limit]:
        if c.kind == "modified":
            o, n = word_diff_html(c.old, c.new)
        else:
            o = f"<del>{html.escape(c.old)}</del>" if c.old else ""
            n = f"<ins>{html.escape(c.new)}</ins>" if c.new else ""
        pa = f"{lab['page']} {c.old_page}" if c.old_page else ""
        pb = f"{lab['page']} {c.new_page}" if c.new_page else ""
        vals = "".join(f"<div class='vchg'>{html.escape(v['type'])}: <del>{html.escape(v['old'])}</del> → "
                       f"<ins>{html.escape(v['new'])}</ins></div>" for v in c.value_changes)
        rows.append(f"<tr class='{c.kind}'><td class='k'>{lab[c.kind]}</td>"
                    f"<td dir='auto'><span class='pg'>{pa}</span> {o}</td>"
                    f"<td dir='auto'><span class='pg'>{pb}</span> {n}{vals}</td></tr>")
    return ("<table class='cmp'><thead><tr><th></th><th>" + html.escape(cmp.a_name) + "</th><th>"
            + html.escape(cmp.b_name) + "</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>")


def value_delta(old: str, new: str) -> str:
    """Signed difference of two normalised values with the same unit ("7,500.00 SAR" -> "8,000.00 SAR"
    gives "+500 SAR"; "24 days" -> "30 days" gives "+6 days"); "" when the units differ or are not numeric."""
    rx = re.compile(r"^\s*([-+]?[\d,]*\.?\d+)\s*(.*?)\s*$")
    a, b = rx.match(str(old)), rx.match(str(new))
    if not a or not b or a.group(2).lower() != b.group(2).lower() or re.match(r"[-/\d.:]", a.group(2)):
        return ""
    d = float(b.group(1).replace(",", "")) - float(a.group(1).replace(",", ""))
    txt = f"{d:+,.2f}".rstrip("0").rstrip(".")
    pct = f" ({d / float(a.group(1).replace(',', '')):+.1%})" if float(a.group(1).replace(",", "")) else ""
    return f"{txt} {a.group(2)}".strip() + pct
