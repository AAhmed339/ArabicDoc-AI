"""ArabicDoc AI: Arabic/English document intelligence in the browser (Streamlit).

Every page calls the library in src/arabicdoc; nothing here computes results on its own. Documents
live only in this browser session's memory. Models are shared between sessions (read-only).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _process_start() -> float | None:
    """Start time of this process (Linux /proc), or None where it cannot be read."""
    try:
        ticks = int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19])
        boot = next(float(x.split()[1]) for x in Path("/proc/stat").read_text().splitlines() if x.startswith("btime"))
        return boot + ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError, StopIteration):
        return None


def _drop_stale_modules() -> None:
    """A redeploy replaces the code under a running process that still holds the old
    `ui`, `i18n` and `arabicdoc` modules, so the new script's imports fail. When the
    source files changed since this process loaded them, drop the cached modules and
    resources so they load again from disk. On the first run there is no record yet:
    then only files written after the process started count as changed."""
    files = sorted((ROOT / "src" / "arabicdoc").rglob("*.py")) + [
        ROOT / "app" / "ui.py", ROOT / "app" / "i18n.py"]
    stamp = tuple((str(f), f.stat().st_mtime_ns) for f in files if f.exists())
    prev = getattr(sys, "_arabicdoc_code_stamp", None)
    if prev == stamp:
        return
    if prev is None:
        start = _process_start()
        stale = start is not None and any(m / 1e9 > start + 1 for _, m in stamp)
    else:
        stale = True
    if stale and any(n in sys.modules for n in ("ui", "i18n", "arabicdoc")):
        for name in list(sys.modules):
            if name in ("ui", "i18n", "arabicdoc") or name.startswith("arabicdoc."):
                del sys.modules[name]
        st.cache_resource.clear()
        st.cache_data.clear()
    sys._arabicdoc_code_stamp = stamp


_drop_stale_modules()

from i18n import PRIVACY, tr  # noqa: E402
from ui import (  # noqa: E402
    EMERALD,
    SAFFRON,
    SEV_COLOR,
    L,
    bidi_esc,
    cite_html,
    css,
    date_label,
    duration_label,
    esc,
    fmt_num,
    highlight,
    kpi,
    lang,
    md_table,
    nowrap,
    page_header,
    pill,
)

from arabicdoc import agent  # noqa: E402
from arabicdoc.config import REPORTS_DIR, SAMPLES_DIR, get_settings  # noqa: E402
from arabicdoc.embeddings import get_embedder  # noqa: E402
from arabicdoc.export import Report, export, frame_table  # noqa: E402
from arabicdoc.extract import TYPE_AR, TYPES, Entity  # noqa: E402
from arabicdoc.ingest import SUPPORTED, IngestError  # noqa: E402
from arabicdoc.qa import FACET_LABELS  # noqa: E402
from arabicdoc.service import DocumentLibrary  # noqa: E402

st.set_page_config(page_title="ArabicDoc AI", page_icon="📜", layout="wide", initial_sidebar_state="auto")

MAX_DOCS = 15
UPLOAD_TYPES = sorted(e.lstrip(".") for e in SUPPORTED)
PAGES = [
    ("home", ":material/home:", "الرئيسية", "Home"),
    ("library", ":material/folder_open:", "المستندات", "Documents"),
    ("chat", ":material/forum:", "المحادثة مع المستندات", "Chat with documents"),
    ("brief", ":material/summarize:", "الملخصات والرؤى", "Summaries & insights"),
    ("extract", ":material/data_object:", "استخراج البيانات", "Data extraction"),
    ("contract", ":material/gavel:", "تحليل العقود", "Contract review"),
    ("compare", ":material/compare:", "مقارنة المستندات", "Compare documents"),
    ("data", ":material/table_chart:", "تحليل الجداول", "Table analysis"),
    ("translate", ":material/translate:", "الترجمة", "Translation"),
    ("graph", ":material/hub:", "خريطة المعرفة", "Knowledge map"),
    ("research", ":material/school:", "مساعد البحث", "Research assistant"),
    ("reports", ":material/download:", "التقارير والتصدير", "Reports & export"),
    ("privacy", ":material/shield:", "الخصوصية والأمان", "Privacy & security"),
    ("eval", ":material/monitoring:", "التقييم والأداء", "Evaluation"),
]
PAGE_KEYS = [p[0] for p in PAGES]


# ------------------------------------------------------------------ state
@st.cache_resource(show_spinner=False)
def shared_embedder(kind: str, name: str):
    # Models are shared read-only between sessions; documents and indexes are per session.
    return get_embedder(kind, name)


def lib() -> DocumentLibrary:
    if "lib" not in st.session_state:
        s = dataclasses.replace(get_settings(), store_dir="")  # the app never writes user documents to disk
        with st.spinner(L("جارٍ تحميل نموذج التضمين...", "Loading the embedding model...")):
            st.session_state.lib = DocumentLibrary(s, shared_embedder(s.embedder, s.embed_model))
        st.session_state.chat = []
        st.session_state.raw = {}
    return st.session_state.lib


KEEP_KEYS = {"lang", "nav", "lib"}  # interface choices; everything else derived from documents is dropped


def clear_session() -> None:
    """Remove every document, index entry, chat turn and cached result of this session."""
    lib().clear()
    for k in [k for k in st.session_state if k not in KEEP_KEYS]:
        del st.session_state[k]
    st.session_state.chat, st.session_state.raw = [], {}
    st.query_params.pop("samples", None)


def docs_options(filter_fn=None) -> dict[str, str]:
    reps = lib().list_docs()
    return {r.doc_id: r.filename for r in reps if filter_fn is None or filter_fn(r)}


CONTRACT_HINT = ("عقد", "اتفاقية", "الطرف الأول", "agreement", "contract", "party")


def ranked(names: dict[str, str], hints: tuple[str, ...]) -> list[str]:
    """Document ids, those whose name or opening text contains a hint first (sensible defaults)."""
    def score(did: str) -> int:
        d = lib().docs[did]
        head = (d.filename + " " + d.text[:1500]).lower()
        return -sum(h.lower() in head for h in hints)
    return sorted(names, key=score)


def go(page: str) -> None:
    """Switch page on the next run (the nav widget cannot be changed after it is drawn in this run)."""
    st.session_state.goto = page


def ingest(files: list[tuple[str, bytes]], redact: bool) -> None:
    """Queue files, then process the queue. If the user clicks elsewhere mid-way, Streamlit stops this
    run; the queue survives in session state and the next run (any page) finishes it."""
    st.session_state.setdefault("queue", []).extend((n, d, redact) for n, d in files)
    process_queue()


def process_queue() -> None:
    queue = st.session_state.get("queue") or []
    if not queue:
        return
    lb = lib()
    with st.status(L("جارٍ قراءة الملفات وفهرستها...", "Reading and indexing files..."), expanded=True) as status:
        while queue:
            name, data, redact = queue[0]
            if len(lb.docs) >= MAX_DOCS:
                st.warning(L(f"الحد الأقصى {MAX_DOCS} مستندات في الجلسة.", f"Session limit: {MAX_DOCS} documents."))
                queue.clear()
                break
            t0 = time.perf_counter()
            try:
                rep = lb.add_file(name, data, redact=redact)
            except IngestError as exc:
                st.error(f"{name}: {tr(str(exc), lang())}")
                queue.pop(0)
                continue
            queue.pop(0)  # only after the file is in the library
            if rep.duplicate:
                st.write(f"↺ {name}: {L('موجود مسبقاً', 'already in the library')}")
                continue
            if name.lower().endswith((".pdf", ".png", ".jpg", ".jpeg")):
                st.session_state.raw[rep.doc_id] = data  # kept in session memory for the page viewer
            st.write(f"✓ {name} · {rep.pages} {L('صفحة', 'pages')} · {time.perf_counter() - t0:.1f}s")
        status.update(label=L("اكتملت المعالجة", "Done"), state="complete", expanded=False)


def load_samples(names: list[str] | None = None) -> None:
    paths = [p for p in sorted(SAMPLES_DIR.glob("*")) if p.suffix.lower() in SUPPORTED and (not names or p.name in names)]
    ingest([(p.name, p.read_bytes()) for p in paths], redact=False)
    st.query_params["samples"] = "1"  # sample files only: reloaded after a browser refresh


def session_notice(refresh_only: bool = False) -> None:
    if st.session_state.pop("refreshed", False):
        st.info(L("أُعيد تحميل الصفحة فبدأت جلسة جديدة: أُعيد تحميل المستندات التجريبية تلقائياً، أما الملفات التي رفعتها فلا تُحفظ على الخادم ويجب رفعها مجدداً.",
                  "The page was reloaded, which starts a new session: the sample documents were reloaded automatically; files you uploaded are not stored on the server and must be uploaded again."))
    if refresh_only:
        return
    st.caption(L("تنبيه: تحديث الصفحة أو إغلاقها ينهي الجلسة ويحذف الملفات المرفوعة من الذاكرة. استخدم القائمة الجانبية للتنقل.",
                 "Note: reloading or closing the page ends the session and removes uploaded files from memory. Use the sidebar to navigate."))


# ------------------------------------------------------------------ sidebar
def sidebar() -> str:
    with st.sidebar:
        st.markdown("### 📜 ArabicDoc AI")
        st.radio("lang", ["ar", "en"], format_func=lambda x: "العربية" if x == "ar" else "English", horizontal=True,
                 key="lang", label_visibility="collapsed")
        qp = st.query_params.get("page")
        if "nav" not in st.session_state:
            st.session_state.nav = qp if qp in PAGE_KEYS else "home"
        labels = {k: f"{icon} {ar if lang() == 'ar' else en}" for k, icon, ar, en in PAGES}
        page = st.radio("nav", PAGE_KEYS, format_func=labels.get, key="nav", label_visibility="collapsed")
        if st.query_params.get("page") != page:
            st.query_params["page"] = page
        # Filled at the end of the run (doc_count), so files processed further down this run are counted.
        sidebar.count = st.empty()
        doc_count()
        st.caption(L("المظهر الفاتح/الداكن: القائمة ⋮ ← Settings", "Light/dark theme: ⋮ menu → Settings"))
    return page


def doc_count() -> None:
    n = len(lib().docs)
    sidebar.count.caption(L(f"المستندات في هذه الجلسة: {n}", f"Documents in this session: {n}"))


# ------------------------------------------------------------------ pages
def page_home() -> None:
    st.markdown(f"""<div class='hero'><h1><span class='mark'>◆</span> ArabicDoc AI</h1>
<p>{L('منصة لتحليل المستندات العربية والإنجليزية: اسأل ملفاتك واحصل على إجابات موثقة بالصفحة، واستخرج البيانات، وراجع العقود، وقارن الإصدارات، وحلل الجداول، وصدّر تقارير جاهزة. كل المعالجة على الخادم دون خدمات مدفوعة ودون إرسال ملفاتك لأي جهة.',
      'Arabic/English document intelligence: ask your files and get page-cited answers, extract data, review contracts, compare versions, analyse tables and export ready reports. Everything runs on CPU, with no paid services and no third-party data sharing.')}</p></div>""",
                unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 1, 2])
    if c1.button(L("جرّب بالمستندات التجريبية", "Try the sample documents"), type="primary", width="stretch"):
        load_samples()
        go("library")
        st.rerun()
    if c2.button(L("ارفع مستنداتك", "Upload your documents"), width="stretch"):
        go("library")
        st.rerun()
    c3.caption(L("المستندات التجريبية اصطناعية أو من ويكيبيديا، ولا تحتوي بيانات حقيقية لأي جهة.",
                 "Sample documents are synthetic or from Wikipedia and contain no real organisation's data."))
    m = metrics()
    if m:
        cols = st.columns(4)
        r = m.get("retrieval", {})
        try:
            kpi(cols[0], f"{r['arcd']['rerank']['mrr@10']:.2f}", L("ترتيب الاسترجاع العربي MRR@10 (ليس دقة إجابة)", "Arabic retrieval ranking MRR@10 (not answer accuracy)"))
            kpi(cols[1], f"{r['squad']['rerank']['mrr@10']:.2f}", L("ترتيب الاسترجاع الإنجليزي MRR@10 (ليس دقة إجابة)", "English retrieval ranking MRR@10 (not answer accuracy)"))
            ab = m["abstention"]["ar"]
            ab = ab.get("v2", ab)  # v2 = cosine + cross-encoder model, the one the app uses
            kpi(cols[2], f"{ab['abstain_rate_on_unanswerable']:.0%}",
                L("امتناع عند غياب الإجابة (عربي)", "Abstains when no answer (AR)"))
            kpi(cols[3], f"{m['entities']['overall']['f1']:.2f}", L("استخراج الكيانات F1", "Entity extraction F1"))
        except (KeyError, TypeError):
            pass
    st.markdown(f"#### {L('ماذا يمكنك أن تفعل؟', 'What you can do')}")
    feats = [
        ("chat", "💬", L("محادثة موثقة", "Grounded chat"), L("إجابات مقتبسة من النص مع الملف والصفحة، وأسئلة متابعة، وتنبيه عند تعارض المصادر، وامتناع عند غياب الدليل.", "Answers quoted from the text with file and page, follow-ups, conflict alerts, and abstention when evidence is missing.")),
        ("extract", "🧾", L("استخراج ومراجعة", "Extract & review"), L("تواريخ هجرية وميلادية، مبالغ، آيبان، رقم ضريبي، سجل تجاري، جهات وأشخاص؛ مع جدول قابل للتعديل قبل التصدير.", "Hijri/Gregorian dates, amounts, IBANs, VAT and CR numbers, organisations and people, in an editable table before export.")),
        ("contract", "⚖️", L("مراجعة العقود", "Contract review"), L("الأطراف والمدة والقيمة أو الراتب والبدلات والالتزامات والمواعيد، مع تنبيهات بالبنود عالية المخاطر والبنود الناقصة والتناقضات.", "Parties, term, value or salary and allowances, obligations and deadlines, with alerts for risky, missing and contradictory clauses.")),
        ("compare", "🔀", L("مقارنة الإصدارات", "Version comparison"), L("البنود المضافة والمحذوفة والمعدلة، وتغير المبالغ والمدد والتواريخ جنباً إلى جنب.", "Added, removed and modified clauses, with changed amounts, durations and dates side by side.")),
        ("data", "📊", L("تحليل الجداول", "Table analysis"), L("أسئلة بالعربية أو الإنجليزية على Excel وCSV، تُحسب بـ pandas وتُتحقق بـ DuckDB مع عرض الكود.", "Arabic or English questions on Excel/CSV, computed with pandas and cross-checked with DuckDB, code shown.")),
        ("brief", "🧭", L("ملخصات تنفيذية", "Executive briefs"), L("أبرز النقاط والقرارات والتوصيات والمخاطر والإجراءات، كل سطر بصفحته.", "Key points, decisions, recommendations, risks and action items, each with its page.")),
        ("translate", "🌐", L("ترجمة محلية", "Local translation"), L("عربي ↔ إنجليزي بنموذج MarianMT يعمل على الخادم، والنص الأصلي بجانب الترجمة.", "Arabic ↔ English with an on-server MarianMT model, original next to the translation.")),
        ("reports", "📄", L("تقارير جاهزة", "Ready reports"), L("تصدير PDF وWord وExcel وJSON بالعربية من اليمين لليسار.", "Export PDF, Word, Excel and JSON, Arabic laid out right-to-left.")),
        ("graph", "🕸️", L("خريطة المعرفة", "Knowledge map"), L("الجهات والأشخاص والمبالغ المشتركة بين المستندات، مع نوع كل رابط ومصدره.", "Organisations, people and amounts shared across documents, with each link's type and source.")),
        ("research", "🎓", L("مساعد البحث", "Research assistant"), L("أقسام الورقة ومراجعها ومصفوفة مقارنة بين الأوراق باقتباسات وصفحات.", "Paper sections, references and a comparison matrix of quotes with pages.")),
        ("privacy", "🔒", L("الخصوصية", "Privacy"), L("إخفاء البيانات الشخصية، وحذف كل بيانات الجلسة بضغطة، وشرح أين تتم المعالجة.", "Personal-data masking, one-click deletion of session data, and where processing happens.")),
        ("eval", "📈", L("التقييم", "Evaluation"), L("نتائج حقيقية بأحجام العينات، وتقرير قابل للتنزيل.", "Real results with sample sizes and a downloadable report.")),
    ]
    st.caption(L("ابدأ في ثلاث خطوات: ١) حمّل المستندات التجريبية أو ارفع ملفاتك ٢) اسأل في المحادثة ٣) افتح الأقسام المتخصصة وصدّر النتائج.",
                 "Start in three steps: 1) load the samples or upload your files 2) ask in Chat 3) open the specialised sections and export."))
    cols = st.columns(2)
    for i, (key, icon, title, desc) in enumerate(feats):
        with cols[i % 2]:
            st.markdown(f"<div class='card accent'><h4>{icon} {esc(title)}</h4><p>{esc(desc)}</p></div>", unsafe_allow_html=True)
            if st.button(L("افتح", "Open") + f" · {title}", key=f"open-{key}", width="stretch"):
                go(key)
                st.rerun()
    st.markdown(f"#### {L('كيف يعمل؟', 'How it works')}")
    st.markdown(L(
        "1. **القراءة**: PDF وWord وPowerPoint وExcel وCSV والصور، مع OCR للصفحات الممسوحة وتصحيح الدوران.\n"
        "2. **الفهرسة**: مقاطع لا تتجاوز الصفحة، بعناوين الأقسام، مع فحص حقن التعليمات.\n"
        "3. **البحث**: هجين (E5 متعدد اللغات + BM25) ثم إعادة ترتيب بنموذج cross-encoder.\n"
        "4. **الإجابة**: جمل مقتبسة حرفياً مع المصدر، وتحقق من الاقتباس، وامتناع عند ضعف الدليل.",
        "1. **Read**: PDF, Word, PowerPoint, Excel, CSV and images, with OCR and rotation fixing for scans.\n"
        "2. **Index**: page-bounded chunks with section headings, scanned for prompt injection.\n"
        "3. **Search**: hybrid (multilingual E5 + BM25), then a cross-encoder reranker.\n"
        "4. **Answer**: sentences quoted verbatim with their source, citation check, and abstention on weak evidence."))


def page_library() -> None:
    page_header("📁", L("المستندات", "Documents"),
                L("ارفع حتى 12 ملفاً (20 ميغابايت لكل ملف). تبقى الملفات في ذاكرة هذه الجلسة فقط.",
                  "Upload up to 12 files (20 MB each). Files stay in this session's memory only."))
    with st.form("upload", clear_on_submit=True):
        files = st.file_uploader(L("PDF، Word، PowerPoint، Excel، CSV، TXT، صور", "PDF, Word, PowerPoint, Excel, CSV, TXT, images"),
                                 type=UPLOAD_TYPES, accept_multiple_files=True)
        redact = st.toggle(L("إخفاء البيانات الشخصية قبل الفهرسة", "Mask personal data before indexing"),
                           help=L("البريد والجوال والهوية الوطنية (بعد التحقق من رقم الفحص) والآيبان وأرقام البطاقات.",
                                  "Emails, mobile numbers, national IDs (checksum-validated), IBANs and card numbers."))
        sent = st.form_submit_button(L("معالجة الملفات", "Process files"), type="primary")
    session_notice()
    if sent and files:
        ingest([(f.name, f.getvalue()) for f in files], redact)
    c1, c2 = st.columns(2)
    if c1.button(L("تحميل المستندات التجريبية", "Load sample documents"), width="stretch"):
        load_samples()
    reps = lib().list_docs()
    if reps and c2.button(L("حذف كل المستندات", "Remove all documents"), width="stretch"):
        clear_session()
        st.rerun()
    if not reps:
        st.info(L("لا توجد مستندات بعد.", "No documents yet."))
        return
    cols = st.columns(4)
    kpi(cols[0], len(reps), L("مستندات", "documents"))
    kpi(cols[1], sum(r.pages for r in reps), L("صفحات", "pages"))
    kpi(cols[2], sum(r.ocr_pages for r in reps), L("صفحات OCR", "OCR pages"))
    kpi(cols[3], sum(r.tables for r in reps), L("جداول", "tables"))
    for r in reps:
        pills = [pill(r.file_type.upper()), pill(r.language), pill(f"{r.pages} {L('صفحة', 'pages')}"),
                 pill(f"{r.chunks} {L('مقطع', 'chunks')}"), pill(f"{r.size_bytes / 1024:,.0f} KB")]
        if r.tables:
            pills.append(pill(f"{r.tables} {L('جدول', 'tables')}", "ok"))
        if r.ocr_pages:
            conf = f" · {r.ocr_conf:.0f}%" if r.ocr_conf is not None else ""
            pills.append(pill(f"OCR {r.ocr_pages}{conf}", "ok" if (r.ocr_conf or 100) >= 60 else "warn"))
        if r.flagged_chunks:
            pills.append(pill(f"⚠ {r.flagged_chunks} {L('مقطع مشبوه', 'flagged')}", "warn"))
        if r.redactions:
            pills.append(pill(f"PII {sum(r.redactions.values())}", "ok"))
        with st.container(border=True):
            a, b = st.columns([6, 1])
            a.markdown(f"<div dir='{'rtl' if lang() == 'ar' else 'ltr'}'><b dir='auto'>{esc(r.filename)}</b><br>{''.join(pills)}</div>", unsafe_allow_html=True)
            if b.button("🗑", key=f"del-{r.doc_id}", help=L("حذف", "Delete")):
                lib().delete(r.doc_id)
                st.session_state.raw.pop(r.doc_id, None)
                st.rerun()
            for w in r.warnings:
                st.caption(f"⚠ {tr(w, lang())}")
            with st.expander(L("معاينة", "Preview")):
                viewer(r.doc_id, key=f"pv-{r.doc_id}")


def render_page_png(data_hash: str, _data: bytes, page: int, quote: str, dpi: int = 110) -> bytes | None:
    """Rendered page image, cached in this session only (never shared between users, cleared with the session)."""
    cache = st.session_state.setdefault("_png_cache", {})
    key = (data_hash, page, quote, dpi)
    if key not in cache:
        if len(cache) >= 32:
            cache.pop(next(iter(cache)))
        cache[key] = _render_page_png(_data, page, quote, dpi)
    return cache[key]


def _render_page_png(_data: bytes, page: int, quote: str, dpi: int = 110) -> bytes | None:
    import fitz

    try:
        d = fitz.open(stream=_data)
    except Exception:
        return None
    if page < 1 or page > d.page_count:
        return None
    p = d[page - 1]
    if quote:
        for frag in [quote[:120]] + [s for s in re.split(r"[.،؛\n]", quote) if len(s.strip()) > 15][:3]:
            rects = p.search_for(frag.strip()[:80])
            if rects:
                for r in rects:
                    p.add_highlight_annot(r)
                break
    return p.get_pixmap(dpi=dpi).tobytes("png")


def viewer(doc_id: str, page: int | None = None, quote: str = "", key: str = "viewer") -> None:
    d = lib().docs.get(doc_id)
    if d is None:
        return
    n = len(d.pages)
    page = st.number_input(L("الصفحة", "Page"), 1, max(1, n), value=min(max(1, page or 1), max(1, n)), key=f"{key}-p") if n > 1 else 1
    raw = st.session_state.get("raw", {}).get(doc_id)
    if raw is not None and d.file_type == "pdf":
        png = render_page_png(hashlib.sha1(raw, usedforsecurity=False).hexdigest(), raw, int(page), quote)
        if png:
            st.image(png, width="stretch")
            if d.pages[int(page) - 1].ocr:
                st.caption(L("صفحة مقروءة بالتعرف الضوئي؛ قد لا يُظلَّل الاقتباس على الصورة.",
                             "OCR page: the quote may not be highlighted on the image."))
            return
    if raw is not None and d.file_type in ("png", "jpg", "jpeg", "image"):
        st.image(raw, width="stretch")
    pg = d.pages[int(page) - 1] if n else None
    if pg is not None:
        st.markdown(f"<div class='viewer' dir='auto'>{highlight(pg.text, quote)}</div>", unsafe_allow_html=True)


def render_answer(res: dict) -> None:
    a = res["answer"]
    # One block per line, each with its own direction: an Arabic summary line above an English quote.
    lines = [re.sub(r"\[(S\d+)\]", r"<sup>[\1]</sup>", bidi_esc(x)) for x in a["text"].split("\n") if x.strip()]
    st.markdown("<div class='answer'>" + "".join(f"<div dir='auto'>{x}</div>" for x in lines) + "</div>",
                unsafe_allow_html=True)
    for qt in res.get("translations", []):
        if qt.get("translation"):
            warn = "" if qt.get("numbers_ok", True) else " ⚠ " + L("تحقق من الأرقام في النص الأصلي", "check the numbers in the original")
            st.markdown(f"<div class='trace' dir='auto'><b>{L('ترجمة آلية للاقتباس', 'Machine translation of the quote')}"
                        f"</b>{esc(warn)}<br>{bidi_esc(qt['translation'])}</div>", unsafe_allow_html=True)
    if chk_missing := res.get("checks", {}).get("missing"):
        st.caption(L("إجابة غير مكتملة: المستند لا يذكر ", "Incomplete: the document does not state ")
                   + "، ".join(FACET_LABELS.get(m, (m, m))[0 if lang() == "ar" else 1] for m in chk_missing))
    mode = {"extractive": L("إجابة مقتبسة حرفياً من المستند", "Quoted verbatim from the documents"),
            "llm": L("إجابة مولدة ومتحقق منها", "Generated and grounding-checked"),
            "field": L("قيمة متحقق من صيغتها مقتبسة من المستند", "Format-validated value quoted from the documents"),
            "abstain": L("امتنع النظام: لا يوجد دليل كافٍ في المستندات", "Not answered: not enough evidence in the documents")}.get(a["mode"], a["mode"])
    st.caption(f"{mode} · {L('درجة التطابق', 'match score')} {a['confidence']:.2f}"
               + (f" · {L('أعيد الترتيب', 'reranked')}" if a.get("reranked") else ""))
    for w in a["warnings"]:
        st.warning(tr(w, lang()), icon="⚠️")
    for c in res.get("conflicts", []):
        st.warning(L(f"تعارض محتمل: {c['cited_source']} يذكر {', '.join(c['cited_values'])} بينما {c['other_source']} يذكر {', '.join(c['other_values'])}.",
                     f"Possible conflict: {c['cited_source']} says {', '.join(c['cited_values'])} while {c['other_source']} says {', '.join(c['other_values'])}."),
                   icon="⚖️")
    for i, c in enumerate(a["citations"]):
        st.markdown(cite_html(c["tag"], f"{c['filename']} · {L('صفحة', 'page')} {c['page']}", c["quote"]), unsafe_allow_html=True)
        if st.button(L("اعرض في المستند", "Show in document"), key=f"show-{res['id']}-{i}"):
            st.session_state.focus = (c["doc_id"], c["page"], c["quote"])
            st.session_state["viewer-doc"] = c["doc_id"]  # widget state would otherwise keep the old document
    chk = res.get("checks", {})
    with st.expander(L("كيف وصلت للإجابة؟", "How was this answered?")):
        if chk.get("citations"):
            st.markdown(f"✅ {chk['supported']}/{chk['citations']} " + L("اقتباسات موجودة حرفياً في الصفحة المذكورة",
                                                                           "citations found verbatim on the cited page"))
        for s in res["trace"]:
            st.markdown(f"<div class='trace'><b>{esc(s['name'])}</b> · {s['ms']:.0f} ms<br>{esc(s['detail'])}</div>",
                        unsafe_allow_html=True)
        for e in a["evidence"]:
            flag = " ⚠" if e["flagged"] else ""
            st.markdown(f"**{esc(e['filename'])} · {L('صفحة', 'page')} {e['page']}** · cos {e['dense']:.2f}{flag}")
            st.markdown(f"<div dir='auto' style='font-size:.86rem'>{esc(e['text'][:500])}</div>", unsafe_allow_html=True)


def _answer_payload(res, rid: int) -> dict:
    a = res.answer
    return {"id": rid, "intent": res.intent, "checks": res.checks, "conflicts": res.conflicts,
            "translations": res.translations,
            "trace": [dataclasses.asdict(s) for s in res.trace],
            "answer": {"text": a.text, "mode": a.mode, "confidence": a.confidence, "warnings": a.warnings,
                       "reranked": a.reranked,
                       "citations": [{"tag": c.tag, "doc_id": c.doc_id, "filename": c.filename, "page": c.page,
                                      "quote": c.quote} for c in a.citations],
                       "evidence": [{"filename": h.chunk.filename, "page": h.chunk.page, "text": h.chunk.text,
                                     "dense": h.dense, "flagged": h.chunk.flagged} for h in a.evidence]}}


def page_chat() -> None:
    page_header("💬", L("المحادثة مع المستندات", "Chat with documents"),
                L("اسأل بالعربية أو الإنجليزية. الإجابة جمل من مستنداتك مع المصدر، ويمكنك متابعة السؤال.",
                  "Ask in Arabic or English. Answers are sentences from your documents with their source; follow-ups work."))
    names = docs_options()
    if not names:
        st.info(L("أضف مستنداً أولاً.", "Add a document first."))
        if st.button(L("تحميل المستندات التجريبية", "Load sample documents"), type="primary"):
            load_samples()
            st.rerun()
        return
    scope = st.multiselect(L("ابحث في", "Search in"), list(names), format_func=names.get,
                           placeholder=L("كل المستندات", "All documents"))
    strict = st.toggle(L("إجابات صارمة: امتنع إذا لم تكن الجملة المقتبسة تجيب فعلاً",
                         "Strict answers: decline unless the quoted sentence really answers"),
                       value=lib().settings.answer_policy == "strict", key="strict-answers",
                       help=L("الوضع الصارم يقلل الإجابات الخاطئة ويمتنع أكثر؛ الوضع المتوازن يجيب أكثر. "
                              "النتائج المقاسة لكل وضع في صفحة التقييم.",
                              "Strict gives fewer wrong answers and declines more; balanced answers more often. "
                              "Measured results for both are on the Evaluation page."))
    policy = "strict" if strict else "balanced"
    if lib().settings.answer_policy != policy:
        lib().settings = dataclasses.replace(lib().settings, answer_policy=policy)
    left, right = st.columns([3, 2], gap="medium")
    with left:
        for i, msg in enumerate(st.session_state.chat):
            with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "📜"):
                if msg["role"] == "user":
                    st.markdown(f"<div dir='auto'>{esc(msg['content'])}</div>", unsafe_allow_html=True)
                elif msg.get("kind") == "qa":
                    render_answer(msg["content"])
                else:
                    st.markdown(msg["content"])
                    if msg.get("goto"):
                        if st.button(L("افتح الصفحة المختصة", "Open the dedicated page"), key=f"goto-{i}"):
                            go(msg["goto"])
                            st.rerun()
        target = (scope or list(names))[0]
        if not st.session_state.chat:
            st.caption(L("أسئلة مقترحة من المستند:", "Suggested from the document:"))
            for j, sq in enumerate(agent.suggest_questions(lib(), target, lang())):
                if st.button(sq, key=f"sq-{j}"):
                    st.session_state.pending_q = sq
                    st.rerun()
        if st.session_state.chat and st.button(L("محادثة جديدة", "New conversation")):
            st.session_state.chat = []
            st.session_state.pop("focus", None)
            st.rerun()
    q = st.chat_input(L("اكتب سؤالك عن المستندات...", "Ask a question about your documents...")) or st.session_state.pop("pending_q", None)
    if q:
        history = [m["content"] for m in st.session_state.chat if m["role"] == "user"]
        with st.spinner(L("جارٍ البحث في المستندات...", "Searching the documents...")):
            res = agent.run(lib(), q, doc_ids=scope or None, history=history, lang=lang(),
                            prev_docs=st.session_state.get("last_docs"))
        if res.intent == "qa" and getattr(res.answer, "citations", None):
            st.session_state.last_docs = list(dict.fromkeys(c.doc_id for c in res.answer.citations))
        st.session_state.chat.append({"role": "user", "content": q})
        if res.intent == "qa":
            payload = _answer_payload(res, len(st.session_state.chat))
            st.session_state.chat.append({"role": "assistant", "kind": "qa", "content": payload})
            if payload["answer"]["citations"]:
                c = payload["answer"]["citations"][0]
                st.session_state.focus = (c["doc_id"], c["page"], c["quote"])
                st.session_state["viewer-doc"] = c["doc_id"]  # widget state would otherwise keep the old document
        else:
            st.session_state.chat.append({"role": "assistant", "kind": "route", "goto": {
                "summarize": "brief", "contract": "contract", "extract": "extract", "compare": "compare",
                "translate": "translate", "data": "data"}.get(res.intent), "content": routed_text(res)})
        st.rerun()
    with right:
        st.markdown(f"**{L('عارض المستند', 'Document viewer')}**")
        focus = st.session_state.get("focus")
        doc_id = focus[0] if focus and focus[0] in names else target
        sel = st.selectbox(L("المستند", "Document"), list(names), index=list(names).index(doc_id), format_func=names.get,
                           key="viewer-doc", label_visibility="collapsed")
        f_page = focus[1] if focus and focus[0] == sel else 1
        f_quote = focus[2] if focus and focus[0] == sel else ""
        viewer(sel, f_page, f_quote, key=f"chatview-{sel}-{f_page}")
    if st.session_state.chat:
        md = "\n\n".join((f"**{L('سؤال', 'Q')}:** {m['content']}" if m["role"] == "user" else
                          (m["content"]["answer"]["text"] + "\n" + "\n".join(
                              f"- [{c['tag']}] {c['filename']} p.{c['page']}: {c['quote']}" for c in m["content"]["answer"]["citations"])
                           if m.get("kind") == "qa" else str(m["content"]))) for m in st.session_state.chat)
        st.download_button(L("تنزيل المحادثة (Markdown)", "Download conversation (Markdown)"), md.encode("utf-8"),
                           "arabicdoc-chat.md", "text/markdown")


def routed_text(res) -> str:
    a = res.answer
    if res.intent == "data":
        if a.error:
            return L("لم أتمكن من فهم السؤال كعملية على الجدول.", "I could not read this as a table operation.")
        if isinstance(a.value, pd.DataFrame):
            val = md_table(a.display(lang()))
        else:
            val = f"**{fmt_num(a.value)}**"
        src = next((t.detail.split(":", 1)[0] for t in res.trace if t.name == "table engine"), "")
        ok = "✅ " + L("تطابقت نتيجة pandas وDuckDB (تأكيد للحساب لا للخطة)", "pandas and DuckDB agree (confirms the arithmetic, not the plan)") \
            if a.verified else "⚠️ " + L("لم يتم التحقق", "not verified")
        warn = "".join(f"\n\n⚠️ {L('تنبيه على الخطة', 'Plan warning')}: {i}" for i in a.issues)
        return (f"{L('المصدر', 'Source')}: {src}\n\n{L('الخطة', 'Plan')}: {a.plan.describe(lang())}\n\n{val}\n\n{ok}{warn}"
                f"\n\n```sql\n{a.sql}\n```")
    if res.intent == "summarize":
        return "\n\n".join(b.to_markdown(lang()) for b in a)
    if res.intent == "translate":
        return "\n\n".join(f"> {s}\n\n{t}" for s, t in a[:20])
    if res.intent == "contract":
        return L(f"العقد: {len(a.flags)} تنبيه، {len(a.findings)} التزام/حق/مهلة. التفاصيل في صفحة تحليل العقود.",
                 f"Contract: {len(a.flags)} flags, {len(a.findings)} obligations/rights/deadlines. Details on the contract page.")
    if res.intent == "extract":
        lines = []
        for fname, ents in a.items():
            lines.append(f"**{fname}**: " + ", ".join(f"{TYPE_AR.get(e.type, e.type) if lang() == 'ar' else e.type}: {e.value}" for e in ents[:15]))
        return "\n\n".join(lines)
    if res.intent == "compare":
        c = a.counts
        return L(f"مضاف {c['added']} · محذوف {c['removed']} · معدل {c['modified']} · تغير قيم {c['value_changes']}",
                 f"added {c['added']} · removed {c['removed']} · modified {c['modified']} · value changes {c['value_changes']}")
    return ""


def page_brief() -> None:
    page_header("🧭", L("الملخصات والرؤى", "Summaries & insights"),
                L("كل سطر جملة من المستند مع صفحتها. النقاط الرئيسية بالتضمين الدلالي، والقرارات والمخاطر والإجراءات بعبارات دالة.",
                  "Every line is a sentence from the document with its page. Key points use embeddings; decisions, risks and actions use cue phrases."))
    names = docs_options(lambda r: r.chars > 0)
    if not names:
        st.info(L("أضف مستنداً أولاً.", "Add a document first."))
        return
    c1, c2 = st.columns([3, 2])
    doc_ids = c1.multiselect(L("المستندات", "Documents"), list(names), default=list(names)[:1], format_func=names.get)
    level = c2.segmented_control(L("المستوى", "Level"), ["quick", "detailed", "executive"], default="detailed",
                                 format_func={"quick": L("سريع", "Quick"), "detailed": L("مفصل", "Detailed"),
                                              "executive": L("تنفيذي", "Executive")}.get, key=f"lvl-{lang()}") or "detailed"
    if not doc_ids:
        return
    labels = {"summary": L("أبرز النقاط", "Key points"), "decision": L("القرارات", "Decisions"),
              "recommendation": L("التوصيات", "Recommendations"), "risk": L("المخاطر", "Risks"),
              "action": L("الإجراءات المطلوبة", "Action items")}
    briefs = []
    for did in doc_ids:
        with st.spinner(L("جارٍ التلخيص...", "Summarising...")):
            b = lib().brief(did, level, lang())
        briefs.append(b)
        st.markdown(f"### {esc(b.filename)}")
        cols = st.columns(5)
        for col, k in zip(cols, labels):
            kpi(col, len(b.section(k)), labels[k])
        for k, lab in labels.items():
            items = b.section(k)
            if not items:
                continue
            st.markdown(f"#### {lab}")
            for it in items:
                extra = " · ".join(x for x in (it.owner and f"{L('المسؤول', 'owner')}: {it.owner}",
                                                it.due and f"{L('الموعد', 'due')}: {it.due}") if x)
                st.markdown(cite_html("", f"{L('صفحة', 'page')} {it.page}" + (f" · {extra}" if extra else ""), it.text),
                            unsafe_allow_html=True)
    if len(doc_ids) > 1:
        from arabicdoc.brief import multi_brief

        shared = multi_brief([lib().docs[d] for d in doc_ids], lib().embedder, "quick")["shared_entities"]
        st.markdown(f"#### {L('كيانات مشتركة بين المستندات', 'Entities shared across documents')}")
        if shared:
            st.dataframe(pd.DataFrame(shared, columns=[L("النوع", "type"), L("القيمة", "value"), L("المستندات", "documents")]),
                         width="stretch", hide_index=True)
        else:
            st.caption(L("لا توجد كيانات مشتركة.", "No shared entities."))
    rep = Report(L("ملخص المستندات", "Document brief"), lang())
    for b in briefs:
        for k, lab in labels.items():
            if b.section(k):
                rep.add(f"{b.filename} — {lab}", bullets=[f"{i.text} (p.{i.page})" for i in b.section(k)])
    export_buttons(rep, "brief")


def export_buttons(rep: Report, key: str, fmts=("pdf", "docx", "xlsx", "json", "md")) -> None:
    st.markdown(f"**{L('تصدير', 'Export')}**")
    cols = st.columns(len(fmts))
    fp = rep.fingerprint()
    for col, f in zip(cols, fmts):
        k = f"exp-{key}-{f}"
        if k in st.session_state and st.session_state[k][2] != fp:  # content changed since it was prepared
            del st.session_state[k]
        if col.button(f.upper(), key=f"mk-{key}-{f}", width="stretch"):
            with st.spinner("..."):
                try:
                    st.session_state[k] = (*export(rep, f), fp)
                except Exception as exc:  # report, never a broken download
                    col.error(L(f"تعذّر إنشاء {f.upper()}: {exc}", f"Could not create {f.upper()}: {exc}"))
        if k in st.session_state:
            data, mime, _ = st.session_state[k]
            col.download_button("⬇ " + f.upper(), data, rep.filename(f), mime, key=f"dl-{key}-{f}", width="stretch")


def page_extract() -> None:
    page_header("🧾", L("استخراج البيانات", "Data extraction"),
                L("قواعد شفافة بالعربية والإنجليزية مع تحقق (آيبان mod-97، الهوية Luhn، الرقم الضريبي). راجع الجدول وعدّله قبل التصدير.",
                  "Transparent Arabic/English rules with validation (IBAN mod-97, national ID Luhn, VAT format). Review and edit the table before exporting."))
    names = docs_options()
    if not names:
        st.info(L("أضف مستنداً أولاً.", "Add a document first."))
        return
    did = st.selectbox(L("المستند", "Document"), list(names), format_func=names.get)
    ents = lib().entities(did)
    types = st.multiselect(L("الأنواع", "Types"), TYPES, default=sorted({e.type for e in ents}),
                           format_func={t: f"{TYPE_AR.get(t, t)} ({t})" if lang() == "ar" else t for t in TYPES}.get,
                           key=f"types-{did}-{lang()}")
    from arabicdoc.extract import merge_key, verification

    vlab = {"checksum": L("✓ رقم تحقق", "✓ checksum"), "format": L("صيغة صحيحة", "valid format"),
            "cue": L("كلمة دالة", "context cue"), "heuristic": L("تقديري — راجعه", "heuristic — review")}
    merge = st.toggle(L("دمج القيم المكررة", "Merge duplicate values"), value=True,
                      help=L("تُدمج القيمة المكررة فقط إذا كان لها الدور نفسه في سياقها (مثل: الراتب الأساسي بالعربية والإنجليزية) أو كانت في الصفحة نفسها؛ تساوي القيمة وحده لا يكفي.",
                             "A repeated value merges only when its context gives it the same role (e.g. the basic salary in Arabic and English) or it is on the same page; an equal value alone is not enough."))
    rows, seen = [], {}
    for e in ents:
        if e.type not in types:
            continue
        key = merge_key(e)
        if merge and key in seen:
            r = seen[key]
            r["count"] += 1
            if str(e.page) not in r["pages"].split(", "):
                r["pages"] += f", {e.page}"
            continue
        r = {"type": e.type, "value": e.value, "text": e.text, "page": e.page, "pages": str(e.page), "count": 1,
             "check": vlab[verification(e.rule)], "rule": e.rule, "context": e.context}
        rows.append(r)
        seen[key] = r
    df = pd.DataFrame(rows)
    if df.empty:
        st.info(L("لا توجد كيانات من الأنواع المختارة.", "No entities of the selected types."))
        df = pd.DataFrame(columns=["type", "value", "text", "page", "pages", "count", "check", "rule", "context"])
    st.caption(L("عمود «التحقق» يبيّن كيف فُحصت القيمة: رقم تحقق (آيبان، هوية) هو الأقوى، والأسماء والجهات تقديرية ويجب مراجعتها. لا تُعرض نسب ثقة رقمية غير معايرة.",
                 "The “check” column shows how a value was verified: a checksum (IBAN, ID) is strongest; names and organisations are heuristic and need review. No uncalibrated confidence percentages are shown."))
    counts = df["type"].value_counts()
    cols = st.columns(min(6, max(1, len(counts))))
    for col, (t, n) in zip(cols, counts.head(6).items()):
        kpi(col, n, TYPE_AR.get(t, t) if lang() == "ar" else t)
    st.caption(L("يمكنك تعديل القيم أو حذف الصفوف أو إضافة صف، ثم اضغط حفظ المراجعة.",
                 "Edit values, delete rows or add a row, then press Save review."))
    edited = st.data_editor(df, num_rows="dynamic", width="stretch", hide_index=True, key=f"ed-{did}",
                            column_config={"type": st.column_config.SelectboxColumn(options=TYPES, required=True),
                                           "page": st.column_config.NumberColumn(min_value=1, step=1),
                                           "rule": st.column_config.TextColumn(disabled=True),
                                           "check": st.column_config.TextColumn(L("التحقق", "check"), disabled=True),
                                           "pages": st.column_config.TextColumn(L("الصفحات", "pages"), disabled=True),
                                           "count": st.column_config.NumberColumn(L("التكرار", "count"), disabled=True),
                                           "context": st.column_config.TextColumn(width="large")})
    if st.button(L("حفظ المراجعة", "Save review"), type="primary"):
        kept_other = [e for e in ents if e.type not in types]
        new = [Entity(str(r["type"]), str(r["text"] or r["value"]), str(r["value"]), int(r["page"] or 1), 0, 0,
                      str(r["rule"] or "manual"), str(r["context"] or "")) for _, r in edited.dropna(subset=["value"]).iterrows()]
        lib().set_entities(did, kept_other + new)
        st.success(L(f"تم حفظ {len(new)} كياناً بعد المراجعة.", f"Saved {len(new)} reviewed entities."))
    rep = Report(L("البيانات المستخرجة", "Extracted data") + f" — {names[did]}", lang(), {"file": names[did]})
    rep.add(L("الكيانات", "Entities"), table=frame_table(edited[["type", "value", "pages", "check", "context"]]))
    export_buttons(rep, f"ext-{did}", ("xlsx", "pdf", "docx", "json"))
    from arabicdoc.export import to_csv

    st.download_button("CSV", to_csv(frame_table(edited)), "arabicdoc-entities.csv", "text/csv")


def page_contract() -> None:
    page_header("⚖️", L("تحليل العقود", "Contract review"), "")
    from arabicdoc.contracts import DISCLAIMER

    st.markdown(f"<div class='disclaimer'>{esc(DISCLAIMER[lang()])}</div>", unsafe_allow_html=True)
    names = docs_options()
    if not names:
        st.info(L("أضف عقداً أولاً، أو حمّل العقد التجريبي من صفحة المستندات.", "Add a contract first, or load the sample contract."))
        return
    did = st.selectbox(L("العقد", "Contract"), ranked(names, CONTRACT_HINT), format_func=names.get)
    with st.spinner("..."):
        r = lib().contract(did)
    pay = {c["role"]: c for c in reversed(r.compensation)}  # first stated amount of each role

    def amount_as_written(c: dict) -> str:
        """The amount as the contract writes it, in the UI language when the contract states it in both."""
        from arabicdoc.qa import _money_text

        texts = c.get("texts") or [c["text"]]
        same = [t for t in texts if bool(re.search(r"[\u0600-\u06ff]", t)) == (lang() == "ar")]
        return same[0] if same else _money_text(texts[0], lang())
    cols = st.columns(4)
    if r.total_value or "basic_salary" not in pay:
        kpi(cols[0], r.total_value or "—", L("قيمة العقد", "Contract value"))
    else:  # an employment contract: the monthly salary is not a contract value
        kpi(cols[0], amount_as_written(pay["basic_salary"]), L("الراتب الأساسي الشهري", "Basic monthly salary"))
    kpi(cols[1], duration_label(r.duration), L("المدة", "Term"))
    end = r.end or "—"
    arrow = " ← " if lang() == "ar" else " → "
    kpi(cols[2], nowrap(date_label(r.start, lang())) + arrow + nowrap(date_label(r.end, lang())),
        L("البداية والنهاية", "Start → end") + (L(" (النهاية محسوبة)", " (end computed)") if r.end_computed else ""), html=True)
    kpi(cols[3], sum(f.severity == "high" and f.category == "risk" for f in r.flags), L("تنبيهات عالية الخطورة", "High-severity flags"))
    if r.end_computed:
        st.caption(L("تاريخ الانتهاء غير مكتوب في العقد؛ حُسب من تاريخ البداية + المدة (ناقص يوم). راجعه.",
                     "The end date is not written in the contract; it was computed as start + term (minus one day). Check it."))
    pos = {1: L("الطرف الأول", "First party"), 2: L("الطرف الثاني", "Second party"), 3: L("الطرف الثالث", "Third party")}
    if r.party_roles:
        for p in r.party_roles:
            role = f" ({esc(p['role'])})" if p["role"] else ""
            st.markdown(f"**{pos.get(p['position'], '')}{role}:** <span dir='auto'>{esc(p['name'])}</span>", unsafe_allow_html=True)
        if len(r.party_roles) < 2:
            st.warning(L("لم يُعثر إلا على طرف واحد بصيغة واضحة؛ راجع ديباجة العقد.", "Only one party was found in a clear form; check the preamble."))
    else:
        st.markdown(f"**{L('الأطراف', 'Parties')}:** " + (" · ".join(esc(p) for p in r.parties) or "—"), unsafe_allow_html=True)
    t1, t5, t2, t3, t4 = st.tabs([L("التنبيهات", "Flags"), L("الأجر والشروط", "Pay & terms"), L("الالتزامات والحقوق", "Obligations & rights"),
                                  L("البنود", "Clauses"), L("التناقضات", "Contradictions")])
    with t5:
        role_l = {"basic_salary": L("راتب أساسي", "basic salary"), "housing_allowance": L("بدل سكن", "housing allowance"),
                  "transport_allowance": L("بدل نقل", "transport allowance"), "other_allowance": L("بدل آخر", "other allowance"),
                  "total_salary": L("إجمالي الأجر", "total salary"), "salary": L("أجر", "salary"),
                  "contract_value": L("قيمة العقد", "contract value"), "penalty": L("غرامة", "penalty"),
                  "payment": L("دفعة", "payment"), "other": L("مبلغ آخر", "other amount")}
        if r.compensation:
            st.dataframe(pd.DataFrame([{L("النوع", "type"): role_l.get(c["role"], c["role"]), L("المبلغ", "amount"): amount_as_written(c),
                                        L("صفحة", "page"): c["page"]} for c in r.compensation]), width="stretch", hide_index=True)
        term_l = {"probation": L("فترة التجربة", "Probation"), "annual_leave": L("الإجازة السنوية", "Annual leave"),
                  "working_hours": L("ساعات العمل", "Working hours"), "notice": L("الإشعار", "Notice"), "renewal": L("التجديد", "Renewal"),
                  "termination": L("الإنهاء", "Termination"), "non_compete": L("عدم المنافسة", "Non-compete"),
                  "confidentiality": L("السرية", "Confidentiality")}
        from arabicdoc.facets import localize

        for t in r.terms:
            val = f": {nowrap(localize(t['value'], lang()))}" if t.get("value") else ""
            st.markdown(f"<div class='card'><b>{esc(term_l.get(t['term'], t['term']))}</b>{val} · {L('صفحة', 'page')} {t['page']}"
                        f"<div dir='auto'>{esc(t['text'])}</div></div>", unsafe_allow_html=True)
        missing = [term_l[k] for k in ("probation", "annual_leave", "working_hours", "notice")
                   if r.kind == "employment" and k not in {t["term"] for t in r.terms}]
        if missing:
            st.info(L("لا يذكر العقد: ", "The contract does not state: ") + "، ".join(missing))
    with t1:
        if not r.flags:
            st.info(L("لم تُرصد بنود من قائمة التنبيهات المحددة. هذا لا يعني أن العقد خالٍ من المخاطر؛ القائمة محدودة وتعتمد على صياغة النص.",
                      "No clauses from the fixed flag list were found. This does not mean the contract has no risks; the list is limited and depends on wording."))
        order = {"high": 0, "medium": 1, "info": 2}
        gaps = [f for f in r.flags if f.category == "missing"]
        if gaps:  # a usual clause that is not there is not a risky clause: listed apart
            st.markdown(f"**{L('بنود معتادة غير موجودة في العقد', 'Usual clauses not found in the contract')}:** "
                        + "، ".join(esc((f.title_ar if lang() == "ar" else f.title_en).split(": ", 1)[-1]) for f in gaps))
        for f in sorted((f for f in r.flags if f.category == "risk"), key=lambda x: order.get(x.severity, 3)):
            sev = {"high": L("عالية", "high"), "medium": L("متوسطة", "medium"), "info": L("معلومة", "info")}[f.severity]
            title = f.title_ar if lang() == "ar" else f.title_en
            src = (f"{L('صفحة', 'page')} {f.page}" if f.page else L("غير موجود في العقد", "not found in the contract")) + (f" · {f.clause}" if f.clause else "")
            st.markdown(f"<div class='card' style='border-inline-start:4px solid {SEV_COLOR[f.severity]}'>{pill(sev, 'sev-' + f.severity)} "
                        f"<b>{esc(title)}</b><p>{esc(src)}</p><div dir='auto'>{esc(f.evidence)}</div></div>", unsafe_allow_html=True)
    with t2:
        kinds = {"obligation": L("التزامات", "Obligations"), "right": L("حقوق", "Rights"), "prohibition": L("محظورات", "Prohibitions"),
                 "payment": L("مدفوعات", "Payments"), "deadline": L("مواعيد ومهل", "Deadlines")}
        df = pd.DataFrame([{L("النوع", "kind"): kinds.get(f.kind, f.kind), L("الطرف", "party"): f.party, L("النص", "text"): f.text,
                            L("القيم", "values"): ", ".join(f.values), L("البند", "clause"): f.clause, L("صفحة", "page"): f.page}
                           for f in r.findings])
        st.dataframe(df, width="stretch", hide_index=True)
    with t3:
        for c in r.clauses:
            with st.expander(f"{c.number}. {c.heading[:80]}"):
                st.markdown(f"<div dir='auto'>{esc(c.text)}</div>", unsafe_allow_html=True)
    with t4:
        if not r.contradictions:
            st.info(L("لم تُرصد تناقضات في القيم أو المدد أو الأجر (فُحصت القيم المذكورة صراحة فقط).",
                      "No contradictions in values, terms or pay were found (only explicitly stated values are checked)."))
        for c in r.contradictions:
            pages = "، ".join(map(str, c.get("pages") or [])) or "—"
            st.warning(f"{c['note_ar'] if lang() == 'ar' else c['note_en']}: {' ≠ '.join(map(str, c['values']))} · {L('صفحات', 'pages')} {pages}")
    rep = Report(L("مراجعة عقد", "Contract review") + f" — {names[did]}", lang(),
                 {L("القيمة", "value"): r.total_value or "—", L("المدة", "term"): duration_label(r.duration),
                  L("البداية والنهاية", "start → end"): (f"{r.start or '—'} → {end}" + (L(" (محسوب)", " (computed)") if r.end_computed else "")) if r.start or r.end else "—",
                  **({L("الراتب الأساسي", "basic salary"): pay["basic_salary"]["value"]} if "basic_salary" in pay else {}),
                  L("الأطراف", "parties"): "، ".join(r.parties) if lang() == "ar" else ", ".join(r.parties)})
    rep.add(L("تنبيه", "Disclaimer"), [DISCLAIMER[lang()]])
    rep.add(L("التنبيهات", "Flags"), table=[[L("الخطورة", "severity"), L("التنبيه", "flag"), L("الدليل", "evidence"), L("صفحة", "page")]]
            + [[f.severity, f.title_ar if lang() == "ar" else f.title_en, f.evidence, f.page or "—"] for f in r.flags])
    if r.compensation:
        rep.add(L("الأجر والمبالغ", "Pay and amounts"), table=[[L("النوع", "type"), L("المبلغ", "amount"), L("صفحة", "page")]]
                + [[role_l.get(c["role"], c["role"]), c["value"], c["page"]] for c in r.compensation])
    if r.terms:
        rep.add(L("الشروط", "Terms"), table=[[L("الشرط", "term"), L("النص", "text"), L("صفحة", "page")]]
                + [[term_l.get(t["term"], t["term"]), t["text"], t["page"]] for t in r.terms])
    rep.add(L("الالتزامات والحقوق", "Obligations & rights"), table=[["kind", "party", "text", "page"]]
            + [[f.kind, f.party, f.text, f.page] for f in r.findings])
    if r.contradictions:
        rep.add(L("التناقضات", "Contradictions"), bullets=[f"{c['note_ar'] if lang() == 'ar' else c['note_en']}: {' ≠ '.join(map(str, c['values']))}"
                                                           for c in r.contradictions])
    export_buttons(rep, f"con-{did}")


def page_compare() -> None:
    page_header("🔀", L("مقارنة المستندات", "Compare documents"),
                L("محاذاة البنود والجمل، ثم تصنيفها: مضاف، محذوف، معدل، مع تغيّر المبالغ والمدد والتواريخ.",
                  "Clauses/sentences are aligned, then labelled added, removed or modified, with changed amounts, durations and dates."))
    names = docs_options(lambda r: r.chars > 0)
    if len(names) < 2:
        st.info(L("تحتاج مستندين على الأقل (مثلاً الإصدار الأول والثاني من عقد).", "You need at least two documents (e.g. two versions of a contract)."))
        return
    keys = ranked(names, CONTRACT_HINT)
    c1, c2 = st.columns(2)
    a = c1.selectbox(L("الإصدار الأقدم", "Older version"), keys, index=0, format_func=names.get)
    b = c2.selectbox(L("الإصدار الأحدث", "Newer version"), keys, index=1, format_func=names.get)
    if a == b:
        st.warning(L("اختر مستندين مختلفين.", "Choose two different documents."))
        return
    cmp = lib().compare(a, b)
    from arabicdoc.compare import RELATED_MIN, value_delta

    c = cmp.counts
    if not cmp.changes:
        st.success(L("النصان متطابقان (بعد تجاهل فروق التنسيق والمسافات وعلامات الترقيم).",
                     "The two texts are identical (ignoring formatting, spacing and punctuation)."))
    elif cmp.relatedness < RELATED_MIN:
        st.warning(L(f"يبدو أن المستندين غير مرتبطين (التشابه {cmp.relatedness:.0%})؛ المقارنة مفيدة بين إصدارين من المستند نفسه.",
                     f"The two documents look unrelated (similarity {cmp.relatedness:.0%}); comparison is meant for two versions of one document."))
    cols = st.columns(5)
    for col, (k, lab) in zip(cols, [("added", L("مضاف", "added")), ("removed", L("محذوف", "removed")),
                                    ("modified", L("معدل", "modified")), ("value_changes", L("تغيّر قيم", "value changes")),
                                    ("unchanged", L("دون تغيير", "unchanged"))]):
        kpi(col, c[k], lab)
    summ = cmp.summary(lang())
    st.markdown(f"#### {L('ملخص التغييرات', 'Change summary')}")
    st.markdown("\n".join(f"- {esc(x)}" for x in summ))
    vc = [(ch, v) for ch in cmp.changes for v in ch.value_changes]
    if vc:
        st.markdown(f"#### {L('القيم التي تغيّرت', 'Values that changed')}")
        st.dataframe(pd.DataFrame([{L("النوع", "type"): v["type"], L("قبل", "before"): v["old"], L("بعد", "after"): v["new"],
                                    L("الفرق", "difference"): value_delta(v["old"], v["new"]) or "—",
                                    L("السياق", "context"): ch.new[:120]} for ch, v in vc]), width="stretch", hide_index=True)
    if c["modified"]:
        st.caption(L("«معدل» يعد الجمل أو البنود التي تغيّر نصها؛ «تغيّر قيم» يعد المبالغ والمدد والتواريخ التي تغيّرت داخلها. "
                     "قد يغيّر سطر واحد أكثر من قيمة، وقد يتغيّر سطر دون أن تتغير أي قيمة.",
                     "“Modified” counts sentences or clauses whose text changed; “value changes” counts the amounts, durations and "
                     "dates that changed inside them. One line can change several values, and a line can change with no value change."))
    from arabicdoc.compare import side_by_side_html

    st.markdown(f"#### {L('التغييرات جنباً إلى جنب', 'Changes side by side')}")
    st.markdown(f"<div class='scroll-x' dir='auto'>{side_by_side_html(cmp, lang())}</div>", unsafe_allow_html=True)
    rep = Report(L("مقارنة", "Comparison") + f": {names[a]} ↔ {names[b]}", lang(), {**c, "similarity": f"{cmp.relatedness:.0%}"})
    rep.add(L("ملخص التغييرات", "Change summary"), summ)
    rep.add(L("التغييرات", "Changes"), table=[["kind", "old", "new", "values"]] + [
        [ch.kind, ch.old, ch.new, "; ".join(f"{v['type']}: {v['old']} → {v['new']}"
                                            + (f" ({d})" if (d := value_delta(v["old"], v["new"])) else "") for v in ch.value_changes)]
        for ch in cmp.changes])
    export_buttons(rep, f"cmp-{a}-{b}")


def page_data() -> None:
    from arabicdoc import tabular

    page_header("📊", L("تحليل الجداول", "Table analysis"),
                L("أسئلة على الجداول تُحوّل إلى عملية محددة، تُحسب بـ pandas وتُتحقق بـ DuckDB في بيئة معزولة. لا تخمين من نموذج لغوي.",
                  "Questions become an explicit operation, computed with pandas and cross-checked with DuckDB in a sandbox. No language-model guessing."))
    names = docs_options(lambda r: r.tables > 0)
    if not names:
        st.info(L("ارفع ملف Excel أو CSV، أو مستنداً يحتوي جداول.", "Upload an Excel/CSV file or a document with tables."))
        return
    c1, c2 = st.columns(2)
    order = sorted(names, key=lambda k: names[k].rsplit(".", 1)[-1].lower() not in ("xlsx", "xls", "csv"))
    did = c1.selectbox(L("الملف", "File"), order, format_func=names.get)
    frames = lib().frames(did)
    tname = c2.selectbox(L("الجدول/الورقة", "Table/sheet"), list(frames))
    df = tabular.coerce_types(frames[tname])
    prof = tabular.profile(df)
    cols = st.columns(4)
    kpi(cols[0], f"{prof['rows']:,}", L("صفوف", "rows"))
    kpi(cols[1], prof["columns"], L("أعمدة", "columns"))
    kpi(cols[2], f"{prof['completeness_pct']}%", L("اكتمال", "complete"))
    kpi(cols[3], prof["quality_score"], L("مؤشر الجودة /100", "quality index /100"))
    outl = sum(c.get("outliers_iqr", 0) for c in prof["column_profiles"])
    st.caption(L(f"مؤشر الجودة = 70% اكتمال الخلايا + 30% عدم تكرار الصفوف. الصفوف المكررة: {prof['duplicate_rows']:,}، القيم الشاذة (IQR): {outl:,}. "
                 "اكتمال 100% لا يعني أن البيانات صحيحة: المؤشر لا يفحص الأخطاء المنطقية أو الإملائية أو صحة القيم.",
                 f"Quality index = 70% cell completeness + 30% non-duplicate rows. Duplicate rows: {prof['duplicate_rows']:,}; outliers (IQR): {outl:,}. "
                 "100% completeness does not mean the data are correct: the index does not check logical errors, spelling or whether values are true."))
    with st.expander(L("البيانات وملف الأعمدة", "Data and column profile")):
        st.dataframe(df.head(200), width="stretch")
        st.dataframe(pd.DataFrame(prof["column_profiles"]).astype(str).replace({"None": "", "nan": ""}),
                     width="stretch", hide_index=True)
    sugg = tabular.suggested_questions(df, lang())
    if sugg:
        st.caption(L("أسئلة مقترحة:", "Suggested questions:"))
        sc = st.columns(min(4, len(sugg)))
        for col, s in zip(sc, sugg[:4]):
            if col.button(s, key=f"dq-{s}", width="stretch"):
                st.session_state.data_q = s
    q = st.text_input(L("سؤالك عن الجدول", "Your question about the table"), key="data_q",
                      placeholder=L("مثال: إجمالي التكلفة حسب المنطقة", "e.g. total cost by region"))
    if not q:
        return
    ans, used = tabular.answer(q, df), tname
    if (ans.error or ans.issues) and len(frames) > 1:  # same sheet choice + plan validation as the chat
        key, best = tabular.answer_best(q, frames)
        if key != tname and not best.error and len(best.issues) < len(ans.issues) + (1 if ans.error else 0):
            ans, used = best, key
            st.info(L(f"أُجيب السؤال من الورقة «{key}» لأنها تحتوي الأعمدة والقيم المذكورة (وهو ما تفعله المحادثة أيضاً).",
                      f"Answered from sheet “{key}”, which holds the columns and values named (the chat does the same)."))
    if ans.error:
        msg = {"measure": L("حدد العمود الرقمي المطلوب (مثل: إجمالي التكلفة).", "Name the numeric column (e.g. total cost)."),
               "no_date": L("لا يوجد عمود تاريخ لحساب الاتجاه.", "No date column to compute a trend.")}.get(ans.error, ans.error)
        st.warning(msg)
        return
    st.markdown(f"**{L('الخطة', 'Plan')}:** {esc(ans.plan.describe(lang()))}")
    shown = ans.display(lang())
    if isinstance(ans.value, pd.DataFrame):
        st.dataframe(shown, width="stretch", hide_index=True)
        if ans.chart and len(ans.value.columns) >= 2:
            import plotly.express as px

            body = shown.iloc[:len(ans.value)]  # without the grand-total row
            x, y = body.columns[0], body.columns[1]
            fig = (px.line if ans.chart == "line" else px.bar)(body, x=x, y=y, color_discrete_sequence=[EMERALD])
            fig.update_layout(height=340, margin={"l": 10, "r": 10, "t": 10, "b": 10}, paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(0,0,0,0)", separators=".,", yaxis_tickformat=",",
                              font={"family": "Inter, IBM Plex Sans Arabic, sans-serif"})
            fig.update_traces(hovertemplate="%{x}: %{y:,}<extra></extra>")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    else:
        val = ans.value
        kpi(st, fmt_num(val), L("النتيجة", "result"))
    for issue in ans.issues:
        st.warning(L("تنبيه على الخطة: ", "Plan warning: ") + issue)
    if ans.verified:
        st.success(L("تحقق: نتيجة pandas مطابقة لنتيجة DuckDB (هذا يؤكد الحساب، لا صحة الخطة؛ راجع الخطة أعلاه).",
                     "Verified: pandas matches DuckDB (this confirms the arithmetic, not the plan; check the plan above)."), icon="✅")
    else:
        st.warning(L("لم تتطابق نتيجتا pandas وDuckDB؛ راجع الخطة.", "pandas and DuckDB disagree; check the plan."))
    with st.expander(L("الكود المنفذ", "Executed code")):
        st.code(ans.sql, language="sql")
        st.code(ans.pandas_code, language="python")
    rep = Report(L("تحليل جدول", "Table analysis") + f" — {names[did]}", lang(), {"question": q, "sheet": used, "plan": ans.plan.describe(lang()),
                                                                                    "verified": ans.verified})
    rep.add(L("النتيجة", "Result"), table=frame_table(shown) if isinstance(ans.value, pd.DataFrame)
            else [[L("النتيجة", "Result")], [ans.value]])
    rep.add("SQL", [ans.sql])
    export_buttons(rep, "data", ("xlsx", "pdf", "json"))


def page_translate() -> None:
    page_header("🌐", L("الترجمة", "Translation"),
                L("نموذج MarianMT (Helsinki-NLP) بصيغة ONNX يعمل على الخادم. الترجمة جملة بجملة مع النص الأصلي؛ راجع المصطلحات القانونية والفنية.",
                  "MarianMT (Helsinki-NLP) as ONNX, on the server. Sentence by sentence with the original; review legal and technical terms."))
    names = docs_options(lambda r: r.chars > 0)
    src = st.radio(L("المصدر", "Source"), ["text", "doc"], horizontal=True,
                   format_func={"text": L("نص", "Text"), "doc": L("مستند", "Document")}.get, key=f"trsrc-{lang()}")
    if src == "doc":
        if not names:
            st.info(L("أضف مستنداً أولاً.", "Add a document first."))
            return
        did = st.selectbox(L("المستند", "Document"), list(names), format_func=names.get)
        d = lib().docs[did]
        pages = st.slider(L("الصفحات", "Pages"), 1, max(2, len(d.pages)), (1, min(2, len(d.pages)))) if len(d.pages) > 1 else (1, 1)
        text = "\n".join(p.text for p in d.pages[pages[0] - 1:pages[1]])[:8000]
    else:
        text = st.text_area(L("النص", "Text"), height=160, max_chars=8000,
                            value=L("تلتزم الشركة بتسليم المشروع خلال ثلاثين يوماً من تاريخ توقيع العقد.", ""))
    from arabicdoc.text import detect_language

    src_lang = detect_language(text) if text.strip() else "unknown"
    src_label = {"ar": L("العربية", "Arabic"), "en": L("الإنجليزية", "English"), "mixed": L("مختلط", "mixed")}.get(src_lang, "—")
    target = st.radio(L("إلى", "Into"), ["auto", "en", "ar"], horizontal=True, key=f"trtgt-{lang()}",
                      format_func={"auto": "تلقائي · Auto", "en": "English", "ar": "العربية"}.get)
    if target == "auto":
        target = "ar" if src_lang == "en" else "en"
    st.caption(L(f"لغة النص المكتشفة: {src_label} ← الترجمة إلى: {'العربية' if target == 'ar' else 'الإنجليزية'}",
                 f"Detected text language: {src_label} → translating into: {'Arabic' if target == 'ar' else 'English'}"))
    same = src_lang == target
    if same:
        st.warning(L("لغة النص هي اللغة الهدف نفسها؛ لا حاجة للترجمة. اختر اللغة الأخرى.",
                     "The text is already in the target language; there is nothing to translate. Choose the other language."))
    if st.button(L("ترجم", "Translate"), type="primary", disabled=same) and text.strip():
        t0 = time.perf_counter()
        with st.spinner(L("تحميل النموذج والترجمة (أول مرة أبطأ)...", "Loading the model and translating (first run is slower)...")):
            pairs = lib().translate(text, target)
        st.session_state.tr = pairs
        untranslated = sum(1 for a, b in pairs if a.strip() == b.strip())
        st.caption(f"{len(pairs)} {L('جملة', 'sentences')} · {time.perf_counter() - t0:.1f}s"
                   + (f" · {untranslated} {L('بقيت كما هي (أرقام أو أسماء أو بلغة الهدف)', 'left unchanged (numbers, names or already in the target language)')}"
                      if untranslated else ""))
    pairs = st.session_state.get("tr")
    if pairs:
        from arabicdoc.translate import number_mismatches

        bad = set(number_mismatches(pairs))
        if bad:
            st.warning(L(f"{len(bad)} جملة تغيّر فيها رقم أو فُقد في الترجمة؛ عُلّمت بـ ⚠️ للمراجعة.",
                         f"{len(bad)} sentence(s) lost or changed a number in translation; marked ⚠️ for review."))
        rows = "".join(f"<tr><td dir='auto'>{esc(s)}</td><td dir='auto'>{'⚠️ ' if i in bad else ''}{esc(t)}</td></tr>"
                       for i, (s, t) in enumerate(pairs))
        st.markdown(f"<div class='scroll-x'><table class='cmp'><tr><th>{L('الأصل', 'Original')}</th><th>{L('الترجمة', 'Translation')}</th></tr>{rows}</table></div>",
                    unsafe_allow_html=True)
        rep = Report(L("ترجمة", "Translation"), target)
        rep.add(L("الترجمة", "Translation"), table=[["source", "translation"]] + [list(p) for p in pairs])
        export_buttons(rep, "tr", ("docx", "pdf", "xlsx", "json"))


def page_graph() -> None:
    from arabicdoc.graph import figure, neighbours, shared_entities

    page_header("🕸️", L("خريطة المعرفة", "Knowledge map"),
                L("المستندات والكيانات التي تذكرها (جهات، أشخاص، أماكن، مبالغ، مراجع)، مرتبطة إذا ظهرت في الصفحة نفسها.",
                  "Documents and the entities they mention (organisations, people, places, amounts, references), linked when they share a page."))
    names = docs_options(lambda r: r.chars > 0)
    if not names:
        st.info(L("أضف مستنداً أولاً.", "Add a document first."))
        return
    ids = st.multiselect(L("المستندات", "Documents"), list(names), default=list(names)[:3], format_func=names.get)
    if not ids:
        return
    from arabicdoc.graph import GRAPH_TYPES, edge_table

    types = st.multiselect(L("أنواع الكيانات", "Entity types"), list(GRAPH_TYPES), default=list(GRAPH_TYPES),
                           format_func=lambda t: f"{TYPE_AR.get(t, t)}" if lang() == "ar" else t, key=f"gtypes-{lang()}")
    if not types:
        return
    g = lib().graph(ids, tuple(types))
    st.caption(L("الروابط نوعان فقط: «المستند يذكر الكيان»، و«كيانان يظهران في الصفحة نفسها». لا تعني الثانية علاقة فعلية بينهما ولا يُستنتج نوع علاقة آخر. الأسماء المتشابهة إملائياً تُدمج في عقدة واحدة.",
                 "Links are of two kinds only: “document mentions entity” and “two entities appear on the same page”. The second is not a proven relation, and no other relation type is inferred. Spelling variants of a name are merged into one node."))
    st.caption(L("للوضوح تظهر أسماء المستندات والكيانات المشتركة بين مستندين أو أكثر فقط؛ مرّر المؤشر أو المس العقدة لرؤية البقية.",
                 "For clarity only documents and entities shared by two or more documents are labelled; hover or tap for the rest."))
    c = st.columns(3)
    kpi(c[0], len(ids), L("مستندات", "documents"))
    kpi(c[1], g.number_of_nodes() - len(ids), L("كيانات", "entities"))
    kpi(c[2], g.number_of_edges(), L("روابط", "links"))
    st.plotly_chart(figure(g), width="stretch", config={"displayModeBar": False})
    sh = shared_entities(g)
    st.markdown(f"#### {L('كيانات مشتركة بين أكثر من مستند', 'Entities in more than one document')}")
    if sh:
        st.dataframe(pd.DataFrame(sh, columns=[L("النوع", "type"), L("الكيان", "entity"), L("المستندات", "documents")]),
                     width="stretch", hide_index=True)
    else:
        st.caption(L("لا يوجد.", "None."))
    nodes = {n: f"{g.nodes[n]['label']} ({g.nodes[n]['kind']})" for n in g if g.nodes[n]["kind"] != "DOC"}
    if nodes:
        pick = st.selectbox(L("استكشف كياناً", "Explore an entity"), sorted(nodes, key=lambda n: -g.degree(n)), format_func=nodes.get)
        st.dataframe(pd.DataFrame(neighbours(g, pick), columns=[L("النوع", "type"), L("مرتبط بـ", "linked to"), L("مرات", "times")]),
                     width="stretch", hide_index=True)
    with st.expander(L("كل الروابط مع نوعها ومصدرها", "All links with their type and source")):
        et = edge_table(g, lang())
        st.dataframe(pd.DataFrame(et).rename(columns={"from": L("من", "from"), "relation": L("نوع الرابط", "relation"), "to": L("إلى", "to"),
                                                      "count": L("مرات", "count"), "source": L("المصدر", "source")}),
                     width="stretch", hide_index=True)


def page_research() -> None:
    from arabicdoc.research import ASPECT_AR, comparison_matrix, is_research_paper, paper_map

    page_header("🎓", L("مساعد البحث", "Research assistant"),
                L("خريطة أقسام الورقة وقائمة المراجع، ومصفوفة مقارنة بين الأوراق: لكل جانب الجملة الأقرب مع صفحتها.",
                  "Section map and reference list per paper, and a comparison matrix: for each aspect, the closest sentence with its page."))
    names = docs_options(lambda r: r.chars > 0)
    if not names:
        st.info(L("أضف ورقة بحثية أو تقريراً.", "Add a paper or report."))
        return
    papers = [d for d in names if len({k for k, _, _ in paper_map(lib().docs[d]).sections}) >= 3]
    ids = st.multiselect(L("الأوراق", "Papers"), list(names), default=(papers or list(names))[:2], format_func=names.get)
    for did in ids:
        pm = paper_map(lib().docs[did])
        with st.expander(f"{names[did]} · {len(pm.sections)} {L('قسم', 'sections')} · {len(pm.references)} {L('مرجع', 'references')}"):
            if pm.sections:
                st.dataframe(pd.DataFrame(pm.sections, columns=["section", "heading", "page"]), width="stretch", hide_index=True)
            else:
                st.caption(L("لم تُعرف أقسام بحثية قياسية في هذا المستند.", "No standard paper sections were recognised."))
            for ref in pm.references[:30]:
                st.markdown(f"- <span dir='auto'>{esc(ref)}</span>", unsafe_allow_html=True)
            if len(pm.references) > 30:
                st.caption(L(f"و{len(pm.references) - 30} مرجعاً آخر (كلها في ملف التصدير).", f"and {len(pm.references) - 30} more (all in the export)."))
    if len(ids) >= 1 and st.button(L("أنشئ مصفوفة المقارنة", "Build the comparison matrix"), type="primary"):
        with st.spinner("..."):
            st.session_state.matrix = (ids, comparison_matrix([lib().docs[d] for d in ids], lib().embedder))
    mx = st.session_state.get("matrix")
    if mx and mx[0] == ids:
        m = mx[1]
        rows = []
        missing = L("غير مذكور", "Not stated")
        for aspect, per in m.items():
            row = {L("الجانب", "aspect"): ASPECT_AR[aspect] if lang() == "ar" else aspect}
            for fname, cell in per.items():
                row[fname] = f"{cell[0]} ({L('ص', 'p.')}{cell[1]})" if cell else missing
            rows.append(row)
        row = {L("الجانب", "aspect"): L("المراجع", "references")}
        for did in ids:
            n = len(paper_map(lib().docs[did]).references)
            row[names[did]] = f"{n} {L('مرجع', 'references')}" if n else missing
        rows.append(row)
        others = [names[d] for d in ids if not is_research_paper(lib().docs[d])]
        if others:
            st.info(L("ليست ورقة بحثية (لا أقسام بحثية قياسية)، فلم تُصنّف علمياً: ", "Not a research paper (no standard paper sections), so it is not given a scientific reading: ")
                    + "، ".join(others))
        tbl = pd.DataFrame(rows).astype(str).replace({"None": "-", "nan": "-"})
        if lang() == "ar":
            tbl = tbl.rename(columns={"metric": "المقياس", "v1": "الإصدار 1", "v2": "الإصدار 2", "test set": "مجموعة الاختبار"})
        st.dataframe(tbl, width="stretch", hide_index=True)
        st.caption(L("كل خلية اقتباس للتحقق، وليست حكماً آلياً على الورقة. «غير مذكور» تعني أنه لا يوجد قسم أو جملة تذكر هذا الجانب في الورقة.",
                     "Each cell is a quote to check, not an automatic judgement. 'Not stated' means no section or sentence of the paper names this aspect."))
        with st.expander(L("عرض النص الكامل لكل خلية", "Full text of every cell")):
            for aspect, per in m.items():
                st.markdown(f"**{esc(ASPECT_AR[aspect] if lang() == 'ar' else aspect)}**")
                for fname, cell in per.items():
                    if not cell:
                        continue
                    sent, page = cell[0], cell[1]
                    st.markdown(f"<div class='cite'><span class='src'>{esc(fname)} · {L('صفحة', 'page')} {page}</span>"
                                f"<div dir='auto'>{esc(sent)}</div></div>", unsafe_allow_html=True)
        rep = Report(L("مصفوفة مقارنة الأوراق", "Paper comparison matrix"), lang())
        rep.add(L("المصفوفة", "Matrix"), table=frame_table(pd.DataFrame(rows)))
        export_buttons(rep, "matrix", ("xlsx", "docx", "pdf"))


def page_reports() -> None:
    page_header("📄", L("التقارير والتصدير", "Reports & export"),
                L("تقرير شامل لمستند: الملخص، والكيانات، ومراجعة العقد (إن وُجد)، بصيغ PDF وWord وExcel وJSON.",
                  "One report per document: brief, entities and contract review (if any), as PDF, Word, Excel or JSON."))
    names = docs_options(lambda r: r.chars > 0)
    if not names:
        st.info(L("أضف مستنداً أولاً.", "Add a document first."))
        return
    did = st.selectbox(L("المستند", "Document"), list(names), format_func=names.get)
    parts = st.multiselect(L("الأقسام", "Sections"), ["brief", "entities", "contract", "redacted"], default=["brief", "entities"],
                           format_func={"brief": L("الملخص والرؤى", "Brief & insights"), "entities": L("الكيانات", "Entities"),
                                                  "contract": L("مراجعة العقد", "Contract review"),
                                                  "redacted": L("النص بعد إخفاء البيانات الشخصية", "Text with personal data masked")}.get,
                           key=f"parts-{lang()}")
    rp = lib().reports[did]
    rep = Report(L("تقرير مستند", "Document report") + f" — {names[did]}", lang(),
                 {L("الملف", "file"): names[did], L("الصفحات", "pages"): rp.pages, L("اللغة", "language"): rp.language})
    if "brief" in parts:
        b = lib().brief(did, "executive", lang())
        for k, lab in [("summary", L("أبرز النقاط", "Key points")), ("decision", L("القرارات", "Decisions")),
                       ("risk", L("المخاطر", "Risks")), ("action", L("الإجراءات", "Actions"))]:
            if b.section(k):
                rep.add(lab, bullets=[f"{i.text} (p.{i.page})" for i in b.section(k)])
    if "entities" in parts:
        ents = lib().entities(did)
        rep.add(L("الكيانات", "Entities"), table=[["type", "value", "page"]] + [[e.type, e.value, e.page] for e in ents[:300]])
    if "contract" in parts:
        from arabicdoc.contracts import DISCLAIMER

        r = lib().contract(did)
        rep.add(L("مراجعة العقد", "Contract review"), [DISCLAIMER[lang()]],
                bullets=[f"[{f.severity}] {f.title_ar if lang() == 'ar' else f.title_en}: {f.evidence[:160]}" for f in r.flags])
    if "redacted" in parts:
        txt, counts = lib().redacted_text(did)
        rep.add(L("النص بعد الإخفاء", "Masked text"), [txt[:20000]] + [f"{k}: {v}" for k, v in counts.items()])
    st.markdown(f"<div class='card'><h4>{esc(rep.title)}</h4><p>{len(rep.sections)} {L('أقسام', 'sections')}</p></div>",
                unsafe_allow_html=True)
    with st.expander(L("معاينة (Markdown)", "Preview (Markdown)")):
        from arabicdoc.export import to_markdown

        st.markdown(to_markdown(rep))
    export_buttons(rep, f"rep-{did}")


def page_privacy() -> None:
    page_header("🛡️", L("الخصوصية والأمان", "Privacy & security"), "")
    st.markdown(PRIVACY[lang()])
    st.markdown(f"#### {L('أداة إخفاء البيانات الشخصية', 'Personal-data masking tool')}")
    from arabicdoc.safety import OPTIONAL_PII, PII_TYPES, redact_pii

    types = st.multiselect(L("الأنواع", "Types"), list(PII_TYPES) + list(OPTIONAL_PII), default=list(PII_TYPES))
    names = docs_options(lambda r: r.chars > 0)
    sample = "راسلني على ali@example.com أو 0551234567، الهوية 1000000008، الآيبان SA0380000000608010167519."
    src = st.selectbox(L("النص", "Text"), ["sample"] + list(names), format_func={"sample": L("مثال", "Example"), **names}.get, key=f"pvsrc-{lang()}")
    text = sample if src == "sample" else lib().docs[src].text[:20000]
    red, counts = redact_pii(text, tuple(types))
    st.markdown(f"<div class='viewer' dir='auto' style='max-height:240px'>{esc(red[:5000])}</div>", unsafe_allow_html=True)
    st.caption(" · ".join(f"{k}: {v}" for k, v in counts.items()) or L("لا شيء للإخفاء", "nothing to mask"))
    st.download_button(L("تنزيل النص بعد الإخفاء", "Download masked text"), red.encode("utf-8"), "masked.txt", "text/plain")
    st.markdown(f"#### {L('بياناتك في هذه الجلسة', 'Your data in this session')}")
    st.markdown(L(f"- مستندات في الذاكرة: **{len(lib().docs)}**\n- رسائل المحادثة: **{len(st.session_state.chat)}**",
                  f"- Documents in memory: **{len(lib().docs)}**\n- Chat messages: **{len(st.session_state.chat)}**"))
    if st.button(L("احذف كل بيانات الجلسة الآن", "Delete all session data now"), type="primary"):
        clear_session()
        st.success(L("تم الحذف: المستندات والفهرس والمحادثة والنتائج المؤقتة وصور الصفحات.",
                     "Deleted: documents, index, chat, cached results and page images."))


@st.cache_data(show_spinner=False)
def metrics() -> dict:
    p = REPORTS_DIR / "metrics.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def page_eval() -> None:
    page_header("📈", L("التقييم والأداء", "Evaluation"),
                L("نتائج حقيقية من scripts/evaluate.py على بيانات عامة ومجموعات اختبار موثقة؛ تُقارن الإصدار الأول بالحالي.",
                  "Real results from scripts/evaluate.py on public data and documented test sets, comparing v1 with the current version."))
    m = metrics()
    if not m:
        st.info(L("لم يتم تشغيل التقييم بعد.", "The evaluation has not been run yet."))
        return
    rows = m.get("summary_table", [])
    if rows:
        tbl = pd.DataFrame(rows).astype(str).replace({"None": "-", "nan": "-"})
        if lang() == "ar":
            tbl = tbl.rename(columns={"metric": "المقياس", "v1": "الإصدار 1", "v2": "الإصدار 2", "test set": "مجموعة الاختبار"})
        st.dataframe(tbl, width="stretch", hide_index=True)
    r = m.get("retrieval", {})
    if r:
        import plotly.graph_objects as go_

        modes = [k for k in ("bm25", "dense", "hybrid") if k in r.get("arcd", {})]
        fig = go_.Figure()
        for ds, color in (("arcd", EMERALD), ("squad", SAFFRON)):
            if ds in r:
                fig.add_bar(name=ds.upper(), x=modes, y=[r[ds][mo]["mrr@10"] for mo in modes], marker_color=color,
                            text=[f"{r[ds][mo]['mrr@10']:.3f}" for mo in modes], textposition="outside")
        fig.update_layout(barmode="group", height=320, yaxis={"range": [0, 1], "title": "MRR@10"}, margin={"l": 50, "r": 10, "t": 10, "b": 30},
                          legend={"orientation": "h", "y": 1.12}, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        for ds in ("arcd", "squad"):
            x = r.get(ds, {})
            if "rerank" in x:
                st.caption(L(f"{ds.upper()}: إعادة الترتيب بالـ cross-encoder على أول {x['rerank_n']} سؤال رفعت MRR@10 من "
                             f"{x['hybrid_subset']['mrr@10']:.3f} إلى {x['rerank']['mrr@10']:.3f}.",
                             f"{ds.upper()}: cross-encoder reranking on the first {x['rerank_n']} questions moved MRR@10 from "
                             f"{x['hybrid_subset']['mrr@10']:.3f} to {x['rerank']['mrr@10']:.3f}."))
    st.markdown(f"#### {L('المقاييس لكل مهمة مع حجم العينة', 'Per-task metrics with sample sizes')}")
    run = m.get("meta", {}).get("date", "?")
    st.caption(L(f"تاريخ تشغيل التقييم: {run}. التعديلات اللاحقة لهذا التاريخ لا تنعكس في هذه الأرقام حتى يُعاد التشغيل.",
                 f"Evaluation run: {run}. Changes made after this date are not reflected in these numbers until it is re-run."))
    st.dataframe(pd.DataFrame(task_metrics(m, lang())), width="stretch", hide_index=True)
    rc = REPORTS_DIR / "release_check.json"
    if rc.exists():
        chk = json.loads(rc.read_text("utf-8"))
        st.markdown(f"#### {L('فحص الإصدار', 'Release check')} · {chk['date']} · {L('الكود', 'code')} {chk['code_version']}")
        st.caption(L("اختبارات مركّزة شُغّلت على هذا الإصدار. «مستقل» = أسئلة كُتبت قبل أن يراها النظام ولم يُعدَّل الكود بناءً عليها؛ "
                     "«تطوير» = استُخدمت أثناء الإصلاح فلا تقيس التعميم.",
                     "Targeted checks run on this release. “Independent” = questions written before the system saw them and not used "
                     "to change the code; “development” = used while fixing, so they do not measure generalisation."))
        st.dataframe(pd.DataFrame([{L("الفحص", "check"): r["name"], L("النتيجة", "result"): r["result"], "n": r["n"],
                                    L("النوع", "type"): r["type"], L("البيانات", "data"): r["data"]} for r in chk["rows"]]),
                     width="stretch", hide_index=True)
        if chk.get("not_rerun"):
            st.warning(L("لم يُعد تشغيله على هذا الإصدار: ", "Not re-run on this release: ") + chk["not_rerun"])
    st.caption(L("جودة الاسترجاع (MRR@10، وجود المقطع الصحيح ضمن السياق) تقيس هل وُجد المقطع الصحيح؛ صحة الإجابة تقيس هل الجملة المعروضة تحتوي الإجابة. "
                 "قد يكون الاسترجاع صحيحاً والإجابة خاطئة. الدقة/الاستدعاء/F1 لقرار الإجابة تُحسب من نتائج التقييم المحفوظة: الإيجابي = سؤال له إجابة في المستندات. "
                 "لا تُعرض مقاييس EM/F1 على مستوى الكلمات لأسئلة المستندات لأن الإجابة جملة كاملة من المستند وليست مقطعاً قصيراً.",
                 "Retrieval quality (MRR@10, gold passage in context) measures whether the right passage was found; answer correctness measures whether the shown "
                 "sentence contains the answer. Retrieval can be right while the answer is wrong. Precision/recall/F1 of the answer decision are computed from the "
                 "stored evaluation results: positive = a question answerable from the documents. Token-level EM/F1 is not reported for document questions because "
                 "the answer is a whole sentence from the document, not a short span."))
    path = REPORTS_DIR / "evaluation.md"
    if path.exists():
        report_md = path.read_text(encoding="utf-8")
        c1, c2 = st.columns(2)
        c1.download_button(L("⬇ تقرير التقييم (Markdown)", "⬇ Evaluation report (Markdown)"), report_md.encode("utf-8"),
                           "arabicdoc_evaluation-report.md", "text/markdown", width="stretch")
        c2.download_button(L("⬇ النتائج الخام (JSON)", "⬇ Raw results (JSON)"), json.dumps(m, ensure_ascii=False, indent=1).encode("utf-8"),
                           "arabicdoc_evaluation-metrics.json", "application/json", width="stretch")
        with st.expander(L("التقرير الكامل", "Full report")):
            st.markdown(report_md)


def task_metrics(m: dict, lg: str = "en") -> list[dict]:
    """Rows (task, metric, value, n, data) read from metrics.json; nothing is estimated here."""
    ar = lg == "ar"
    rows = []

    def add(task, metric, value, n, data):
        if value is not None:
            rows.append({L("المهمة", "task"): task, L("المقياس", "metric"): metric,
                         L("القيمة", "value"): (f"{value:.1f}" if value > 1.5 else f"{value:.3f}") if isinstance(value, float) else str(value),
                         L("العينة", "n"): n, L("البيانات", "data"): data})

    ab = m.get("abstention_v21", {})
    for lang_key, name in (("ar", "ARCD"), ("en", "SQuAD")):
        x = ab.get(lang_key, {}).get("v21_sentence")
        n = ab.get(lang_key, {}).get("n_test", {})
        if x and n:
            tp = x["answers_answerable"] * n["answerable"]
            fp = (1 - x["declines_hard"]) * n["hard"]
            p = tp / (tp + fp) if tp + fp else 0.0
            r = x["answers_answerable"]
            task = ("قرار الإجابة (الوضع الصارم)" if ar else "Answer decision (strict)") + f" · {name}"
            data = f"{n['answerable']} answerable + {n['hard']} hard unanswerable"
            add(task, "Precision", p, n["answerable"] + n["hard"], data)
            add(task, "Recall", r, n["answerable"], data)
            add(task, "F1", 2 * p * r / (p + r) if p + r else 0.0, n["answerable"] + n["hard"], data)
            add(task, L("إجابة صحيحة", "correct answer"), x["correct_and_answered"], n["answerable"], data)
    for ds in ("arcd", "squad"):
        x = m.get("answers", {}).get("v2", {}).get(ds)
        if x:
            add(L("الإجابة", "Answers") + f" · {ds.upper()}", L("الإجابة تحتوي الصحيح", "answer contains gold"), x["answer_contains_gold"], x["n"], ds.upper())
            add(L("الاسترجاع", "Retrieval") + f" · {ds.upper()}", L("المقطع الصحيح ضمن السياق", "gold passage in context"),
                x["gold_in_retrieved_context"], x["n"], ds.upper())
        rr = m.get("retrieval", {}).get(ds, {})
        if "rerank" in rr:
            add(L("الاسترجاع", "Retrieval") + f" · {ds.upper()}", "MRR@10 (rerank)", rr["rerank"]["mrr@10"], rr.get("rerank_n"), ds.upper())
    e = m.get("entities", {})
    if e:
        for k in ("precision", "recall", "f1"):
            add(L("الاستخراج", "Extraction"), k.capitalize() if k != "f1" else "F1", e["overall"][k], e["n_texts"], e.get("set", ""))
    t = m.get("tables", {})
    if t:
        add(L("الجداول", "Tables"), "Exact match", t["exact_match"], t["n"], t.get("set", ""))
    c = m.get("comparison", {})
    if c:
        for k, v in c.get("recall", {}).items():
            add(L("المقارنة", "Comparison"), f"Recall ({k})", v, c["n_variants"], c.get("set", ""))
    tr = m.get("translation", {})
    for pair in ("ar-en", "en-ar"):
        if pair in tr:
            add(L("الترجمة", "Translation") + f" · {pair}", "chrF", tr[pair]["chrf"], 200, tr.get("dataset", ""))
    for f, o in m.get("ocr", {}).items():
        add("OCR", f"CER · {f}", o["cer"], f"{o['pages']} p.", f)
    for key, name in (("business_qa", L("أسئلة أعمال", "Business QA")), ("heldout_qa", L("أسئلة محجوزة", "Held-out QA")),
                      ("router", L("توجيه الأسئلة", "Router"))):
        x = m.get(key)
        if x:
            add(name, "Accuracy", x["accuracy"], x["n"], x.get("set", ""))
    return rows


VIEWS = {"home": page_home, "library": page_library, "chat": page_chat, "brief": page_brief, "extract": page_extract,
         "contract": page_contract, "compare": page_compare, "data": page_data, "translate": page_translate,
         "graph": page_graph, "research": page_research, "reports": page_reports, "privacy": page_privacy, "eval": page_eval}


def main() -> None:
    if "lang" not in st.session_state:
        st.session_state.lang = "en" if st.query_params.get("lang") == "en" else "ar"
    if "goto" in st.session_state:
        st.session_state.nav = st.session_state.pop("goto")
    fresh = "lib" not in st.session_state  # before the sidebar, which creates the session library
    page = sidebar()
    css()
    lib()
    if fresh and st.query_params.get("samples") == "1":  # a browser refresh starts a new session
        load_samples()
        st.session_state.refreshed = True
    process_queue()  # finish files left over from an interrupted run
    if page != "library":
        session_notice(refresh_only=True)
    VIEWS[page]()
    doc_count()  # after uploads/deletions made by the page itself
    st.markdown(f"<div class='footer'>{L('ArabicDoc AI · مشروع شخصي لأحمد مسفر الجابري · مخرجات آلية يجب التحقق منها',
                                         'ArabicDoc AI · personal project by Ahmed Mesfer Aljabri · automated output, verify before use')}</div>",
                unsafe_allow_html=True)


main()
