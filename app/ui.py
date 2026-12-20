"""Shared UI helpers for the Streamlit app: language, theme-aware CSS, small HTML components."""

from __future__ import annotations

import html
import re

import streamlit as st

INK, EMERALD, SAFFRON, PARCH, SAND, RED = "#1E2A38", "#0E7C66", "#C9822B", "#F7F4EC", "#EDE7D9", "#B44B3A"
SAFFRON_BADGE = "#9C5F18"  # a deeper saffron: white text on it is 5.2:1 (on SAFFRON it is 3.1:1)
SEV_COLOR = {"high": RED, "medium": SAFFRON, "info": "#4C7BB5"}


def lang() -> str:
    return st.session_state.get("lang", "ar")


def L(ar: str, en: str) -> str:  # noqa: N802 - short on purpose, used everywhere
    return ar if lang() == "ar" else en


def is_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


def esc(x) -> str:
    return html.escape(str(x))


_LTR_RUN = re.compile(r"[A-Za-z0-9$€][A-Za-z0-9 ,.%/:@$€+\-]*[A-Za-z0-9%$€]|[A-Za-z0-9]")


def bidi_esc(x) -> str:
    """Escape for HTML; in a right-to-left line, Latin/number runs ("7,500 SAR", "INV-2026-0117") are isolated
    as left-to-right, so the browser does not show "SAR 7,500" or move the dashes of an ID."""
    s = str(x)
    ar = sum("\u0600" <= c <= "\u06ff" for c in s)
    lat = sum(c.isascii() and c.isalpha() for c in s)
    if ar <= lat:
        return html.escape(s)
    out, last = [], 0
    for m in _LTR_RUN.finditer(s):
        if m.group(0).isdigit() or re.fullmatch(r"S\d+", m.group(0)):  # a lone number / citation tag is fine
            continue
        out += [html.escape(s[last:m.start()]), f"<bdi dir='ltr'>{html.escape(m.group(0).strip())}</bdi>"]
        if m.group(0).endswith(" "):
            out.append(" ")
        last = m.end()
    out.append(html.escape(s[last:]))
    return "".join(out)


def css() -> None:
    rtl = lang() == "ar"
    dark = is_dark()
    v = {
        "card": "#17222d" if dark else "#FFFFFF",
        "border": "#2b3a48" if dark else "#E3DCCB",
        "muted": "#B3BEC9" if dark else "#4F5965",  # >= 4.5:1 on the card colour (WCAG AA)
        "emt": "#4FD1B0" if dark else EMERALD,  # petrol green for text and numbers, readable on dark cards
        "soft": "#1f2c38" if dark else SAND,
        "text": "#E8E4DA" if dark else INK,
        "hero1": "#0f1922" if dark else INK,
        "mark": "#4a3b16" if dark else "#FCEFC9",
        "ok": "#123c33" if dark else "#D7EEE8",
        "warn": "#4a2620" if dark else "#F6DFD9",
        # text shades of the accent colours, each >= 4.5:1 on its own background (WCAG AA)
        "sft": SAFFRON if dark else "#8F5A16",  # citation markers
        "redt": "#F2A091" if dark else "#9E3B2C",  # warning pill text on --warn
        "okt": "#4FD1B0" if dark else "#0B6654",  # ok pill text on --ok
    }
    d, a, b = ("rtl", "right", "left") if rtl else ("ltr", "left", "right")
    st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&family=Inter:wght@400;500;600;700&display=swap');
:root {{ --card:{v['card']}; --border:{v['border']}; --muted:{v['muted']}; --soft:{v['soft']}; --text:{v['text']};
  --em:{EMERALD}; --emt:{v['emt']}; --sf:{SAFFRON}; --red:{RED}; --mark:{v['mark']}; --ok:{v['ok']}; --warn:{v['warn']}; --sft:{v['sft']}; }}
/* Latin text in Inter, Arabic in IBM Plex Sans Arabic (Inter has no Arabic glyphs, so the browser falls back per character). */
html, body, .stMarkdown, button, input, textarea, select, [data-testid="stSidebar"], [data-testid="stMetricValue"]
  {{ font-family: 'Inter', 'IBM Plex Sans Arabic', 'Tajawal', 'Segoe UI', Tahoma, sans-serif; }}
.stMarkdown p, .stMarkdown li {{ line-height: 1.8; }}
[dir="auto"], .viewer, .answer, .cite, .card div {{ unicode-bidi: plaintext; }}
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button
  {{ border-radius: 10px; min-height: 2.6rem; font-weight: 500; }}
[data-testid="stMainBlockContainer"], [data-testid="stSidebarContent"], [data-testid="stChatInput"] textarea
  {{ direction: {d}; text-align: {a}; }}
[data-testid="stMainBlockContainer"] {{ padding-top: 3.8rem; max-width: 1280px; overflow-x: hidden; }}
.js-plotly-plot, [data-testid="stDataFrame"], [data-testid="stDataEditor"], [data-testid="stSlider"], pre, code {{ direction: ltr; text-align: left; }}
[data-testid="stSidebar"] div[role="radiogroup"][aria-label="nav"] {{ gap: 2px; display: flex; flex-direction: column; width: 100%; }}
[data-testid="stSidebar"] div[aria-label="nav"] > div {{ width: 100%; }}
[data-testid="stSidebar"] div[aria-label="nav"] label[data-testid="stRadioOption"] {{ padding: 7px 12px; border-radius: 10px; width: 100%; margin: 0; cursor: pointer; }}
[data-testid="stSidebar"] div[aria-label="nav"] label[data-testid="stRadioOption"]:hover {{ background: var(--soft); }}
[data-testid="stSidebar"] div[aria-label="nav"] label[data-testid="stRadioOption"] > div > div:first-child {{ display: none; }}
[data-testid="stSidebar"] div[aria-label="nav"] label[data-selected="true"] {{ background: var(--em) !important; }}
[data-testid="stSidebar"] div[aria-label="nav"] label[data-selected="true"] p,
[data-testid="stSidebar"] div[aria-label="nav"] label[data-selected="true"] span {{ color: #fff !important; font-weight: 600; }}
[data-testid="stSidebar"] div[aria-label="nav"] label:has(input:focus-visible) {{ outline: 2px solid var(--sf); }}
.hero {{ background: linear-gradient(120deg, {v['hero1']} 0%, #24384a 62%, {EMERALD} 140%); color: {PARCH};
  border-radius: 18px; padding: 26px 28px; margin-bottom: 16px; border-bottom: 4px solid {SAFFRON}; }}
.hero h1 {{ font-family: 'Inter','IBM Plex Sans Arabic',sans-serif; font-weight: 700; color: {PARCH}; font-size: clamp(1.5rem, 4vw, 2.1rem); margin: 0 0 6px; padding: 0; }}
.hero p {{ margin: 0; opacity: .93; font-size: 1.02rem; line-height: 1.8; }}
.hero .mark {{ color: {SAFFRON}; }}
.ph {{ display:flex; align-items:center; gap:10px; margin: 0 0 6px; }}
.ph h2 {{ margin:0; padding:0; font-size: clamp(1.25rem, 3vw, 1.6rem); }}
.ph .sub {{ color: var(--muted); font-size:.92rem; margin: 0 0 10px; }}
.card {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 14px 16px; margin: 6px 0; color: var(--text); }}
.card h4 {{ margin: 0 0 4px; font-size: 1rem; }}
.card p {{ margin: 0; color: var(--muted); font-size: .88rem; line-height: 1.7; }}
.card.accent {{ border-{a}: 4px solid var(--em); min-height: 132px; }}
.grid {{ display:grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 10px; }}
.pill {{ display:inline-block; background: var(--soft); border-radius:999px; padding:1px 9px; margin:2px; font-size:.75rem; color: var(--text); }}
.pill.warn {{ background: var(--warn); color: {v['redt']}; }}
.pill.ok {{ background: var(--ok); color: {v['okt']}; }}
.pill.sev-high {{ background: {RED}; color:#fff; }} .pill.sev-medium {{ background:{SAFFRON_BADGE}; color:#fff; }} .pill.sev-info {{ background:#3F6CA6; color:#fff; }}
.cite {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 8px 12px; margin: 6px 0; color: var(--text); }}
.cite .tag {{ background: {SAFFRON_BADGE}; color:#fff; border-radius:6px; padding:0 7px; font-weight:700; margin-inline-end:6px; }}
.cite .src {{ color: var(--muted); font-size:.8rem; }}
.answer {{ font-size: 1.05rem; line-height: 1.95; }}
.answer sup {{ color: var(--sft); font-weight: 700; }}
.kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 12px; text-align: center; }}
.kpi .v {{ font-size: clamp(1.15rem, 2.6vw, 1.6rem); font-weight: 700; color: var(--emt); font-variant-numeric: tabular-nums;
  overflow-wrap: anywhere; line-height: 1.3; }}
.kpi .l {{ font-size: .82rem; color: var(--muted); margin-top: 2px; }}
.viewer {{ background: var(--card); border:1px solid var(--border); border-radius: 12px; padding: 12px 14px; max-height: 70vh; overflow-y: auto;
  line-height: 1.9; white-space: pre-wrap; color: var(--text); }}
mark {{ background: var(--mark); color: inherit; padding: 0 2px; border-radius: 3px; }}
table.cmp {{ width:100%; border-collapse: collapse; font-size:.88rem; table-layout: fixed; }}
table.cmp td, table.cmp th {{ border:1px solid var(--border); padding:6px 8px; vertical-align: top; word-wrap: break-word; }}
table.cmp del {{ background: var(--warn); text-decoration: line-through; }} table.cmp ins {{ background: var(--ok); text-decoration: none; }}
.scroll-x {{ overflow-x: auto; max-width: 100%; }}
.trace {{ font-size:.82rem; color: var(--muted); border-{a}: 3px solid var(--sf); padding-{a}: 10px; margin: 4px 0; }}
.footer {{ color: var(--muted); font-size: .8rem; margin-top: 34px; text-align: center; }}
.disclaimer {{ background: var(--warn); border-radius: 10px; padding: 8px 12px; font-size:.85rem; }}
@media (max-width: 1024px) {{ .grid {{ grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); }} }}
@media (max-width: 640px) {{
  .hero {{ padding: 18px; }} [data-testid="stMainBlockContainer"] {{ padding-left: .7rem; padding-right: .7rem; }}
  .grid {{ grid-template-columns: 1fr; }}
  [data-testid="stHorizontalBlock"]:has(.kpi) {{ flex-wrap: wrap !important; gap: .5rem !important; }}
  [data-testid="stHorizontalBlock"]:has(.kpi) > [data-testid="stColumn"] {{
    min-width: calc(50% - .5rem) !important; flex: 1 1 calc(50% - .5rem) !important; }}
  .kpi .v {{ font-size: 1.05rem; }}
}}
</style>""", unsafe_allow_html=True)
    _ = b


def fmt_num(val) -> str:
    """127200.0 -> '127,200'; 1837.5 -> '1,837.50'; other values unchanged."""
    try:
        import numpy as np

        if isinstance(val, np.integer):
            val = int(val)
        elif isinstance(val, np.floating):
            val = float(val)
    except ImportError:  # pragma: no cover
        pass
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, float):
        return f"{val:,.0f}" if val.is_integer() else f"{val:,.2f}"
    if isinstance(val, int):
        return f"{val:,}"
    return str(val)


def md_table(df, max_rows: int = 50) -> str:
    """A DataFrame as a Markdown table with formatted numbers (no tabulate dependency)."""
    cols = [str(c) for c in df.columns]

    def cell(v) -> str:
        return fmt_num(v).replace("|", "\\|").replace("\n", " ")

    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.head(max_rows).itertuples(index=False)]
    if len(df) > max_rows:
        rows.append(f"\n… {len(df) - max_rows} more rows")
    return "\n".join(rows)


def page_header(icon: str, title: str, sub: str = "") -> None:
    st.markdown(f"<div class='ph'><h2>{icon} {esc(title)}</h2></div>" + (f"<div class='ph sub'>{esc(sub)}</div>" if sub else ""),
                unsafe_allow_html=True)


def kpi(col, value, label: str, html: bool = False) -> None:
    """A metric card. html=True: value is already safe HTML (e.g. dates kept on one line)."""
    v = value if html else esc(value)
    col.markdown(f"<div class='kpi'><div class='v' dir='auto'>{v}</div><div class='l'>{esc(label)}</div></div>",
                 unsafe_allow_html=True)


def date_label(iso: str | None, lang: str) -> str:
    """'2027-01-01' -> '1 يناير 2027' / '1 January 2027'; other text unchanged."""
    import datetime as _dt

    from arabicdoc.facets import _MONTHS_AR, _MONTHS_EN

    if not iso:
        return "—"
    try:
        d = _dt.date.fromisoformat(iso[:10])
    except ValueError:
        return iso
    return f"{d.day} {(_MONTHS_AR if lang == 'ar' else _MONTHS_EN)[d.month - 1]} {d.year}"


def nowrap(text: str) -> str:
    return f"<span style='white-space:nowrap'>{esc(text)}</span>"


_UNITS_AR = {"day": ("يوم", "يوماً"), "week": ("أسبوع", "أسابيع"), "month": ("شهر", "شهراً"),
             "year": ("سنة", "سنوات")}


def duration_label(text: str | None) -> str:
    """'12 months' -> '12 شهراً' in the Arabic UI; unchanged in English."""
    import re

    if not text:
        return "—"
    m = re.fullmatch(r"(\d+)\s+(day|week|month|year)s?", text.strip())
    if not m or lang() != "ar":
        return text
    n, (one, many) = int(m.group(1)), _UNITS_AR[m.group(2)]
    return f"{n} {one if n == 1 else many}"


def pill(text: str, cls: str = "") -> str:
    return f"<span class='pill {cls}'>{esc(text)}</span>"


def cite_html(tag: str, src: str, quote: str) -> str:
    t = f"<span class='tag'>{esc(tag)}</span>" if tag else ""
    return f"<div class='cite'>{t}<span class='src'>{esc(src)}</span><div dir='auto'>{esc(quote)}</div></div>"


def highlight(text: str, quote: str) -> str:
    """Escape ``text`` and wrap the first occurrence of ``quote`` in <mark>."""
    t = esc(text)
    q = esc(quote.strip())[:400]
    if q and q in t:
        return t.replace(q, f"<mark id='hit'>{q}</mark>", 1)
    # fall back to marking the longest matching sentence fragment
    for frag in sorted(re.split(r"[.،؛!?\n]", quote), key=len, reverse=True)[:3]:
        f = esc(frag.strip())
        if len(f) > 20 and f in t:
            return t.replace(f, f"<mark id='hit'>{f}</mark>", 1)
    return t
