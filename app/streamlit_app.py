"""ArabicDoc-AI Streamlit app: upload documents, chat with citations, inspect documents, see evaluation."""

from __future__ import annotations

import dataclasses
import html
import json
import re
import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from i18n import PRIVACY, t, tr  # noqa: E402

from arabicdoc.classify import LABELS_AR  # noqa: E402
from arabicdoc.config import REPORTS_DIR, SAMPLES_DIR, get_settings  # noqa: E402
from arabicdoc.embeddings import get_embedder  # noqa: E402
from arabicdoc.ingest import IngestError  # noqa: E402
from arabicdoc.service import DocumentLibrary  # noqa: E402

st.set_page_config(page_title="ArabicDoc-AI", page_icon="📜", layout="wide")

INK, EMERALD, SAFFRON, PARCH, SAND, RED = "#1E2A38", "#0E7C66", "#C9822B", "#F7F4EC", "#EDE7D9", "#B44B3A"


def css(rtl: bool) -> None:
    direction = "rtl" if rtl else "ltr"
    align = "right" if rtl else "left"
    st.markdown(
        f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;600;700&family=Amiri:wght@700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea {{ font-family: 'IBM Plex Sans Arabic', sans-serif; }}
[data-testid="stMainBlockContainer"], [data-testid="stSidebarContent"] {{ direction: {direction}; text-align: {align}; }}
[data-testid="stMainBlockContainer"] {{ padding-top: 1.2rem; max-width: 1200px; }}
.js-plotly-plot, [data-testid="stDataFrame"], [data-testid="stSlider"] {{ direction: ltr; }}
.hero {{ background: linear-gradient(120deg, {INK} 0%, #24384a 60%, {EMERALD} 140%); color: {PARCH};
  border-radius: 18px; padding: 22px 26px; margin-bottom: 14px; border-bottom: 4px solid {SAFFRON}; }}
.hero h1 {{ font-family: 'Amiri', 'IBM Plex Sans Arabic', serif; color: {PARCH}; font-size: 2.0rem; margin: 0 0 6px 0; padding: 0; }}
.hero p {{ margin: 0; opacity: .92; font-size: 1.02rem; }}
.hero .mark {{ color: {SAFFRON}; }}
div[role="radiogroup"] {{ gap: 6px; flex-wrap: wrap; }}
div[role="radiogroup"] > label {{ background: {SAND}; border-radius: 999px; padding: 4px 14px; border: 1px solid #d9d0bd; }}
div[role="radiogroup"] > label:has(input:checked) {{ background: {EMERALD}; color: white; border-color: {EMERALD}; }}
div[role="radiogroup"] > label:has(input:checked) p {{ color: white; }}
.doccard {{ background: white; border: 1px solid #e3dccb; border-{'right' if rtl else 'left'}: 4px solid {EMERALD};
  border-radius: 10px; padding: 8px 10px; margin: 6px 0; font-size: .86rem; }}
.doccard b {{ color: {INK}; word-break: break-all; }}
.pill {{ display: inline-block; background: {SAND}; border-radius: 999px; padding: 1px 8px; margin: 2px 2px; font-size: .75rem; }}
.pill.warn {{ background: #f6dfd9; color: {RED}; }}
.pill.ok {{ background: #d7eee8; color: {EMERALD}; }}
.cite {{ background: white; border: 1px solid #e3dccb; border-radius: 10px; padding: 8px 12px; margin: 6px 0; }}
.cite .tag {{ background: {SAFFRON}; color: white; border-radius: 6px; padding: 0 7px; font-weight: 700; margin-inline-end: 6px; }}
.cite .src {{ color: #5b6571; font-size: .82rem; }}
.answer {{ font-size: 1.06rem; line-height: 1.9; }}
.answer sup {{ color: {SAFFRON}; font-weight: 700; }}
.kpi {{ background: white; border: 1px solid #e3dccb; border-radius: 14px; padding: 14px; text-align: center; }}
.kpi .v {{ font-size: 1.8rem; font-weight: 700; color: {EMERALD}; }}
.kpi .l {{ font-size: .85rem; color: #5b6571; }}
.kw {{ display: inline-block; background: white; border: 1px solid {SAFFRON}; color: {INK}; border-radius: 999px; padding: 3px 12px; margin: 3px; }}
.footer {{ color: #7a8390; font-size: .8rem; margin-top: 30px; text-align: center; }}
</style>""",
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading embedding model...")
def shared_embedder(kind: str, name: str):
    # Only the model is shared between sessions; documents and indexes are per session.
    return get_embedder(kind, name)


def library() -> DocumentLibrary:
    if "lib" not in st.session_state:
        s = dataclasses.replace(get_settings(), store_dir="")  # the app never persists user documents
        st.session_state.lib = DocumentLibrary(s, shared_embedder(s.embedder, s.embed_model))
        st.session_state.chat = []
    return st.session_state.lib


def ingest(files: list[tuple[str, bytes]], redact: bool, lang: str) -> None:
    lib = library()
    with st.spinner(t("processing", lang)):
        for name, data in files:
            try:
                rep = lib.add_file(name, data, redact=redact)
                if rep.duplicate:
                    st.toast(f"{name}: {t('duplicate', lang)}")
            except IngestError as exc:
                st.error(f"{name}: {exc}")


def sidebar(lang: str) -> None:
    lib = library()
    with st.sidebar:
        st.markdown(f"### {t('library', lang)}")
        redact = st.toggle(t("redact", lang), value=False, help=t("redact_help", lang))
        with st.form("upload", clear_on_submit=True):
            files = st.file_uploader(t("upload", lang), type=["pdf", "docx", "txt"], accept_multiple_files=True)
            sent = st.form_submit_button(t("index_btn", lang), use_container_width=True, type="primary")
        if sent and files:
            ingest([(f.name, f.getvalue()) for f in files], redact, lang)
        if st.button(t("samples", lang), use_container_width=True):
            ingest([(p.name, p.read_bytes()) for p in sorted(SAMPLES_DIR.glob("*")) if p.suffix in {".pdf", ".docx", ".txt"}],
                   redact, lang)
        reps = lib.list_docs()
        if not reps:
            st.caption(t("empty_lib", lang))
        for r in reps:
            pills = [f"<span class='pill'>{r.file_type.upper()}</span>", f"<span class='pill'>{r.language}</span>",
                     f"<span class='pill'>{r.pages} {t('pages', lang)}</span>",
                     f"<span class='pill'>{r.chunks} {t('chunks', lang)}</span>"]
            if r.ocr_pages:
                pills.append(f"<span class='pill ok'>{t('ocr', lang)} {r.ocr_pages}</span>")
            if r.flagged_chunks:
                pills.append(f"<span class='pill warn'>⚠ {r.flagged_chunks} {t('flagged', lang)}</span>")
            if r.redactions:
                pills.append(f"<span class='pill ok'>PII {sum(r.redactions.values())}</span>")
            c1, c2 = st.columns([5, 1])
            c1.markdown(f"<div class='doccard'><b>{html.escape(r.filename)}</b><br>{''.join(pills)}</div>",
                        unsafe_allow_html=True)
            if c2.button("✕", key=f"del-{r.doc_id}", help="Delete"):
                lib.delete(r.doc_id)
                st.rerun()
        if reps and st.button(t("clear", lang), use_container_width=True):
            lib.clear()
            st.session_state.chat = []
            st.rerun()


def render_answer(ans: dict, lang: str) -> None:
    text = html.escape(ans["text"])
    text = re.sub(r"\[(S\d+)\]", r"<sup>[\1]</sup>", text)
    st.markdown(f"<div class='answer' dir='auto'>{text}</div>", unsafe_allow_html=True)
    mode_key = {"extractive": "mode_extractive", "llm": "mode_llm", "abstain": "mode_abstain"}[ans["mode"]]
    st.caption(f"{t(mode_key, lang)} · {t('confidence', lang)}: {ans['confidence']:.2f}")
    for w in ans["warnings"]:
        st.warning(f"{t('flag_note', lang)}: {tr(w, lang)}", icon="⚠️")
    for c in ans["citations"]:
        st.markdown(
            f"<div class='cite'><span class='tag'>{c['tag']}</span><span class='src'>{html.escape(c['filename'])} · "
            f"{t('page', lang)} {c['page']}</span><div dir='auto'>{html.escape(c['quote'])}</div></div>",
            unsafe_allow_html=True)
    if ans["evidence"]:
        with st.expander(t("evidence", lang)):
            for e in ans["evidence"]:
                flag = " ⚠" if e["flagged"] else ""
                st.markdown(f"**{html.escape(e['filename'])} · {t('page', lang)} {e['page']}** · cos {e['dense']:.2f}{flag}")
                st.markdown(f"<div dir='auto' style='font-size:.88rem'>{html.escape(e['text'][:600])}</div>",
                            unsafe_allow_html=True)


def chat_page(lang: str) -> None:
    lib = library()
    reps = lib.list_docs()
    names = {r.doc_id: r.filename for r in reps}
    scope = st.multiselect(t("scope", lang), list(names), format_func=names.get, placeholder=t("all_docs", lang))
    for msg in st.session_state.chat:
        with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "📜"):
            if msg["role"] == "user":
                st.markdown(f"<div dir='auto'>{html.escape(msg['content'])}</div>", unsafe_allow_html=True)
            else:
                render_answer(msg["content"], lang)
    q = st.chat_input(t("ask", lang))
    if q:
        if not reps:
            st.info(t("need_docs", lang))
            return
        a = lib.ask(q, scope or None)
        payload = {
            "text": a.text, "mode": a.mode, "confidence": a.confidence, "warnings": a.warnings,
            "citations": [{"tag": c.tag, "filename": c.filename, "page": c.page, "quote": c.quote} for c in a.citations],
            "evidence": [{"filename": h.chunk.filename, "page": h.chunk.page, "text": h.chunk.text, "dense": h.dense,
                          "flagged": h.chunk.flagged} for h in a.evidence],
        }
        st.session_state.chat += [{"role": "user", "content": q}, {"role": "assistant", "content": payload}]
        st.rerun()


def insights_page(lang: str) -> None:
    lib = library()
    reps = lib.list_docs()
    if not reps:
        st.info(t("need_docs", lang))
        return
    names = {r.doc_id: r.filename for r in reps}
    doc_id = st.selectbox(t("choose_doc", lang), list(names), format_func=names.get)
    rep = lib.reports[doc_id]
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown(f"#### {t('summary', lang)}")
        n = st.slider(t("n_sent", lang), 2, 10, 4)
        for line in lib.summarize(doc_id, n):
            st.markdown(f"<div class='cite'><span class='src'>{t('page', lang)} {line.page}</span>"
                        f"<div dir='auto'>{html.escape(line.text)}</div></div>", unsafe_allow_html=True)
    with c2:
        st.markdown(f"#### {t('keywords', lang)}")
        kws = lib.keywords(doc_id, 12)
        st.markdown("".join(f"<span class='kw' dir='auto'>{html.escape(k)}</span>" for k, _ in kws),
                    unsafe_allow_html=True)
        st.markdown(f"#### {t('classification', lang)}")
        cls = lib.classify(doc_id)
        labels = list(cls["scores"])
        shown = [LABELS_AR.get(x, x) if lang == "ar" else x for x in labels]
        fig = go.Figure(go.Bar(x=list(cls["scores"].values()), y=shown, orientation="h",
                               marker_color=[EMERALD] + [SAND] * (len(labels) - 1)))
        fig.update_layout(height=260, margin=dict(l=70, r=10, t=10, b=30), yaxis=dict(autorange="reversed",
                          automargin=True), xaxis=dict(range=[0, 1]), paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.caption(f"{tr(cls['method'], lang)} · {t('class_note', lang)}")
        st.markdown(f"#### {t('doc_info', lang)}")
        st.markdown(f"{t('language_detected', lang)}: **{rep.language}** · {rep.pages} {t('pages', lang)} · "
                    f"{rep.chars:,} {t('chars', lang)} · id `{rep.doc_id}`")
        for w in rep.warnings:
            st.caption(f"⚠ {tr(w, lang)}")


def kpi(col, value: str, label: str) -> None:
    col.markdown(f"<div class='kpi'><div class='v'>{value}</div><div class='l'>{label}</div></div>",
                 unsafe_allow_html=True)


def eval_page(lang: str) -> None:
    path = REPORTS_DIR / "metrics.json"
    if not path.exists():
        st.info(t("no_metrics", lang))
        return
    m = json.loads(path.read_text(encoding="utf-8"))
    st.caption(t("eval_intro", lang))
    r, ab, c = m["retrieval"], m["abstention"], m["classification"]
    cols = st.columns(4)
    kpi(cols[0], f"{r['arcd']['hybrid']['mrr@10']:.2f}", t("k_mrr_ar", lang))
    kpi(cols[1], f"{r['squad']['hybrid']['mrr@10']:.2f}", t("k_mrr_en", lang))
    kpi(cols[2], f"{ab['ar']['abstain_rate_on_unanswerable']:.0%}", t("k_abstain", lang))
    kpi(cols[3], f"{c['e5_lr']['macro_f1']:.2f}", t("k_cls", lang))
    a, b = st.columns(2)
    with a:
        st.markdown(f"#### {t('retrieval_chart', lang)}")
        modes = ["bm25", "dense", "hybrid_equal", "hybrid"]
        names = ["BM25", "Dense (E5)", "Hybrid (equal)", "Hybrid (tuned)"]
        fig = go.Figure()
        for ds, color in (("arcd", EMERALD), ("squad", SAFFRON)):
            fig.add_bar(name=ds.upper(), x=names, y=[r[ds][mo]["mrr@10"] for mo in modes], marker_color=color,
                        text=[f"{r[ds][mo]['mrr@10']:.3f}" for mo in modes], textposition="outside")
        fig.update_layout(barmode="group", height=330, yaxis=dict(range=[0, 1], title="MRR@10"),
                          margin=dict(l=56, r=10, t=10, b=40), legend=dict(orientation="h", y=1.1),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with b:
        st.markdown(f"#### {t('cls_chart', lang)}")
        keys = ["majority", "zero_shot", "tfidf_lr", "e5_lr"]
        names = ["Majority", "Zero-shot", "TF-IDF + LR", "E5 + LR"]
        vals = [c[k]["macro_f1"] for k in keys]
        fig = go.Figure(go.Bar(x=names, y=vals, marker_color=[SAND, SAFFRON, "#8aa39b", EMERALD],
                               text=[f"{v:.3f}" for v in vals], textposition="outside"))
        fig.update_layout(height=330, yaxis=dict(range=[0, 1], title="Macro-F1"), margin=dict(l=56, r=10, t=10, b=40),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with st.expander(t("full_report", lang)):
        st.markdown((REPORTS_DIR / "evaluation.md").read_text(encoding="utf-8"))


def main() -> None:
    lang = st.sidebar.radio("🌐", ["ar", "en"], format_func=lambda x: "العربية" if x == "ar" else "English",
                            horizontal=True, key="lang")
    css(lang == "ar")
    library()
    st.markdown(f"<div class='hero'><h1><span class='mark'>◆</span> {t('title', lang)}</h1>"
                f"<p>{t('tagline', lang)}</p></div>", unsafe_allow_html=True)
    sidebar(lang)
    pages = ["chat", "insights", "eval", "privacy"]
    page = st.radio("nav", pages, format_func=lambda p: t(f"nav_{p}", lang), horizontal=True, key="nav",
                    label_visibility="collapsed")
    if page == "chat":
        chat_page(lang)
    elif page == "insights":
        insights_page(lang)
    elif page == "eval":
        eval_page(lang)
    else:
        st.markdown(PRIVACY[lang])
    st.markdown(f"<div class='footer'>{t('footer', lang)}</div>", unsafe_allow_html=True)


main()
