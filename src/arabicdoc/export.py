"""Exports: one Report object -> PDF, Word, Excel, CSV, JSON, Markdown. Arabic is laid out right-to-left.

* PDF: PyMuPDF ``insert_htmlbox`` (HarfBuzz shaping; MuPDF's built-in Noto Naskh Arabic is used
  for Arabic glyphs), so no extra font or reshaping library is needed.
* Word: python-docx with the paragraph ``bidi`` and run ``rtl`` properties set for Arabic.
* Excel: openpyxl, one sheet per table, sheet direction right-to-left for Arabic.

A Report is plain data (title, metadata, sections of paragraphs, bullet lists and tables), so every
feature (brief, extraction, contract review, comparison, data answer) exports the same way.
"""

from __future__ import annotations

import csv
import html
import io
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime

import pandas as pd

FOOTER = {"ar": "أُعدّ بواسطة ArabicDoc AI — مخرجات آلية؛ يُرجى التحقق من المصدر قبل الاعتماد عليها.",
          "en": "Produced with ArabicDoc AI — automated output; check against the source before relying on it."}


@dataclass
class Section:
    heading: str
    paragraphs: list[str] = field(default_factory=list)
    bullets: list[str] = field(default_factory=list)
    table: list[list] | None = None  # first row = header


@dataclass
class Report:
    title: str
    lang: str = "ar"
    meta: dict = field(default_factory=dict)
    sections: list[Section] = field(default_factory=list)

    def add(self, heading: str, paragraphs=None, bullets=None, table=None) -> Report:
        self.sections.append(Section(heading, list(paragraphs or []), list(bullets or []), table))
        return self

    @property
    def rtl(self) -> bool:
        return self.lang == "ar"

    def stamp(self) -> str:
        return datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")

    def fingerprint(self) -> str:
        """Changes whenever the content changes (used to drop a stale prepared download)."""
        import hashlib

        blob = repr((self.title, self.lang, sorted(map(str, self.meta.items())),
                     [(s.heading, s.paragraphs, s.bullets, s.table) for s in self.sections]))
        return hashlib.sha1(blob.encode("utf-8"), usedforsecurity=False).hexdigest()[:12]

    def filename(self, ext: str) -> str:
        """e.g. arabicdoc_مراجعة-عقد-contract_v1_2026-12-16.pdf (Arabic letters kept, unsafe characters removed)."""
        import re

        slug = re.sub(r"[^\w\-]+", "-", self.title.replace(".", "_"), flags=re.UNICODE).strip("-_")[:70] or "report"
        return f"arabicdoc_{slug}_{datetime.now(UTC):%Y-%m-%d}.{ext}"


def frame_table(df: pd.DataFrame, max_rows: int = 500) -> list[list]:
    df = df.head(max_rows)
    body = [["" if pd.isna(v) else str(v) for v in row] for row in df.itertuples(False)]
    return [[str(c) for c in df.columns]] + body


# ---------------------------------------------------------------- JSON / Markdown / CSV
def to_json(rep: Report) -> bytes:
    return json.dumps({"generated": rep.stamp(), **asdict(rep)}, ensure_ascii=False, indent=2).encode("utf-8")


def to_markdown(rep: Report) -> str:
    out = [f"# {rep.title}", ""]
    out += [f"- **{k}**: {v}" for k, v in rep.meta.items()]
    for s in rep.sections:
        out += ["", f"## {s.heading}", ""]
        out += [p + "\n" for p in s.paragraphs]
        out += [f"- {b}" for b in s.bullets]
        if s.table:
            out += ["", "| " + " | ".join(map(str, s.table[0])) + " |", "|" + "---|" * len(s.table[0])]
            out += ["| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |" for r in s.table[1:]]
    out += ["", f"_{FOOTER[rep.lang]}_"]
    return "\n".join(out)


_NUMBER = re.compile(r"^[-+]?\d[\d,]*(?:\.\d+)?%?$")


def safe_cell(v):
    """Neutralise spreadsheet formula injection: a text cell that starts with = + - @ (or a tab/CR before
    one) is written with a leading apostrophe, so Excel/LibreOffice show it as text. Plain numbers stay numbers."""
    if isinstance(v, str):
        t = v.lstrip(" \t\r\n")
        if (t[:1] in ("=", "+", "-", "@") or v[:1] in ("\t", "\r")) and not _NUMBER.match(t):
            return "'" + v
    return v


def to_csv(rows: list[list]) -> bytes:
    buf = io.StringIO()
    csv.writer(buf).writerows([[safe_cell(v) for v in r] for r in rows])
    return ("﻿" + buf.getvalue()).encode("utf-8")  # BOM so Excel opens Arabic correctly


# ---------------------------------------------------------------- Excel
def to_xlsx(rep: Report) -> bytes:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    wb = Workbook()
    ws = wb.active
    ws.title = "Summary" if not rep.rtl else "الملخص"
    ws.sheet_view.rightToLeft = rep.rtl
    ws.append([safe_cell(rep.title)])
    ws["A1"].font = Font(bold=True, size=14)
    for k, v in rep.meta.items():
        ws.append([safe_cell(str(k)), safe_cell(str(v))])
    for s in rep.sections:
        ws.append([])
        ws.append([safe_cell(s.heading)])
        ws.cell(ws.max_row, 1).font = Font(bold=True)
        for p in s.paragraphs + s.bullets:
            ws.append([safe_cell(p)])
    ws.column_dimensions["A"].width = 90
    for c in ws["A"]:
        c.alignment = Alignment(wrap_text=True, horizontal="right" if rep.rtl else "left", vertical="top")
    used: set[str] = set()
    for i, s in enumerate(t for t in rep.sections if t.table):
        name = "".join(ch for ch in s.heading if ch not in r"[]:*?/\\")[:28] or f"Table{i + 1}"
        while name in used:
            name = f"{name[:25]}_{i}"
        used.add(name)
        t = wb.create_sheet(name)
        t.sheet_view.rightToLeft = rep.rtl
        for r in s.table:
            t.append([_cell(v) for v in r])
        for c in t[1]:
            c.font = Font(bold=True, color="FFFFFF")
            c.fill = PatternFill("solid", fgColor="0E7C66")
        for col in t.columns:
            longest = max(len(str(c.value or "")) for c in col)
            t.column_dimensions[col[0].column_letter].width = min(60, max(10, longest + 2))
        t.freeze_panes = "A2"
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _cell(v):
    if isinstance(v, str):
        if safe_cell(v) is not v:  # neutralise spreadsheet formula injection
            return "'" + v
        try:
            return float(v) if v.replace(".", "", 1).isdigit() else v
        except ValueError:
            return v
    return v


# ---------------------------------------------------------------- Word
def to_docx(rep: Report) -> bytes:
    from docx import Document
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt, RGBColor

    d = Document()
    st = d.styles["Normal"]
    st.font.name = "Arial"
    st.font.size = Pt(11)

    def rtl(par):
        if rep.rtl:
            ppr = par._p.get_or_add_pPr()
            b = OxmlElement("w:bidi")
            b.set(qn("w:val"), "1")
            ppr.append(b)
            par.alignment = 2  # right
            for r in par.runs:
                rpr = r._r.get_or_add_rPr()
                e = OxmlElement("w:rtl")
                e.set(qn("w:val"), "1")
                rpr.append(e)
        return par

    h = d.add_heading(rep.title, level=0)
    rtl(h)
    for k, v in rep.meta.items():
        rtl(d.add_paragraph(f"{k}: {v}"))
    for s in rep.sections:
        rtl(d.add_heading(s.heading, level=1))
        for p in s.paragraphs:
            rtl(d.add_paragraph(p))
        for b in s.bullets:
            rtl(d.add_paragraph(b, style="List Bullet"))
        if s.table:
            t = d.add_table(rows=0, cols=len(s.table[0]))
            t.style = "Light Grid Accent 1"
            if rep.rtl:
                tpr = t._tbl.tblPr
                b = OxmlElement("w:bidiVisual")
                b.set(qn("w:val"), "1")
                tpr.append(b)
            for r in s.table[:300]:
                cells = t.add_row().cells
                for c, v in zip(cells, r):
                    c.text = str(v)
                    rtl(c.paragraphs[0])
    f = d.add_paragraph(FOOTER[rep.lang])
    f.runs[0].font.size = Pt(8)
    f.runs[0].font.color.rgb = RGBColor(0x6B, 0x7A, 0x8F)
    rtl(f)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


# ---------------------------------------------------------------- PDF
_CSS = """
body { font-family: sans-serif; font-size: 10.5pt; color: #1E2A38; line-height: 1.5; }
h1 { font-size: 17pt; color: #0E7C66; margin: 0 0 4pt 0; }
h2 { font-size: 13pt; color: #1E2A38; margin: 12pt 0 4pt 0; border-bottom: 1px solid #C9822B; }
.meta { color: #6B7A8F; font-size: 9pt; }
table { border-collapse: collapse; width: 100%; font-size: 9pt; }
th { background-color: #0E7C66; color: #FFFFFF; padding: 3pt; }
td { border: 1px solid #D9D3C4; padding: 3pt; }
.foot { color: #6B7A8F; font-size: 8pt; margin-top: 14pt; }
"""


def _arabic(text: str) -> bool:
    from .text import detect_language

    lang = detect_language(text)
    return lang == "ar" or (lang == "unknown" and any("\u0600" <= c <= "\u06ff" for c in text))


def _dir_attr(text: str, rtl: bool) -> str:
    from .text import detect_language

    lang = detect_language(text)
    if not rtl and lang == "ar":
        return " dir='rtl'"
    if rtl and lang == "en":
        return " dir='ltr'"
    return ""


def to_html(rep: Report) -> str:
    e = html.escape
    parts = [f"<h1>{e(rep.title)}</h1>"]
    if rep.meta:
        parts.append("<p class='meta'>" + " · ".join(f"{e(str(k))}: {e(str(v))}" for k, v in rep.meta.items()) + "</p>")
    for s in rep.sections:
        parts.append(f"<h2>{e(s.heading)}</h2>")
        # A paragraph in the other script than the report (an Arabic quote in an English report) gets its
        # own direction, so it is right-aligned and its punctuation sits on the right side.
        parts += [f"<p{_dir_attr(p, rep.rtl)}>{e(p)}</p>" for p in s.paragraphs]
        # MuPDF lays out <ul> markers left-to-right, so bullets are written as paragraphs.
        parts += [f"<p style='margin:2pt 12pt'{_dir_attr(b, rep.rtl)}>• {e(b)}</p>" for b in s.bullets]
        if s.table:
            rows = s.table[:200]
            # MuPDF tables are always laid out left-to-right: mirror the columns of an Arabic report, and of
            # an Arabic table (Arabic column names) in an English report, so the first column is on the right.
            if rep.rtl or _arabic(" ".join(map(str, rows[0]))):
                rows = [list(reversed(r)) for r in rows]
            parts.append("<table><tr>" + "".join(f"<th>{e(str(c))}</th>" for c in rows[0]) + "</tr>"
                         + "".join("<tr>" + "".join(f"<td>{e(str(c))}</td>" for c in r) + "</tr>" for r in rows[1:])
                         + "</table>")
    parts.append(f"<p class='foot'>{e(FOOTER[rep.lang])}</p><p class='foot'><span dir='ltr'>{rep.stamp()}</span></p>")
    direction = "rtl" if rep.rtl else "ltr"
    # Note: MuPDF aligns dir='rtl' blocks to the right by itself; adding text-align:right flips them back.
    return f"<div dir='{direction}'>{''.join(parts)}</div>"


def to_pdf(rep: Report) -> bytes:
    import pymupdf as fitz

    doc = fitz.open()
    body = to_html(rep)
    story = fitz.Story(html=body, user_css=_CSS)
    buf = io.BytesIO()
    writer = fitz.DocumentWriter(buf)
    rect = fitz.paper_rect("a4")
    where = rect + (40, 40, -40, -50)
    more = True
    while more:
        dev = writer.begin_page(rect)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()
    doc.close()
    return buf.getvalue()


EXPORTERS = {
    "pdf": (to_pdf, "application/pdf"),
    "docx": (to_docx, "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    "xlsx": (to_xlsx, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
    "json": (to_json, "application/json"),
    "md": (lambda r: to_markdown(r).encode("utf-8"), "text/markdown"),
}


def export(rep: Report, fmt: str) -> tuple[bytes, str]:
    fn, mime = EXPORTERS[fmt]
    return fn(rep), mime
