"""A small, inspectable agent pipeline: route -> rewrite -> act with one tool -> verify -> answer.

Every step is a plain Python function with a recorded trace (step, what it did, time taken), so
the UI can show exactly how an answer was produced. There is no hidden language-model planner:
routing uses keyword rules and the document types in scope, and each tool is deterministic
(retrieval + extractive QA, pandas/DuckDB, rule-based extraction, Marian MT). Router accuracy
on a labelled question set is reported in reports/evaluation.md.
"""

from __future__ import annotations

import dataclasses
import re
import time
from dataclasses import dataclass, field

from .extract import extract_entities
from .text import detect_language, normalize_arabic, split_sentences, tokenize

INTENT_CUES = {
    # Order matters: the first intent whose cues match wins.
    "translate": (["ترجم", "ترجمه", "ترجمة", "بالانجليزي", "بالانجليزيه", "بالعربي"], ["translate", "translation", "in arabic", "in english"]),
    "compare": (["قارن", "مقارنه", "الفرق بين", "الفروق", "ما الذي تغير", "ماذا تغير", "التغييرات"],
                ["compare", "comparison", "difference between", "differences", "what changed", "changes between"]),
    "summarize": (["لخص", "تلخيص", "ملخص", "اختصر", "ابرز النقاط", "النقاط الرئيسيه"],
                  ["summarize", "summarise", "summary", "key points", "tl;dr", "overview"]),
    "contract": (["مخاطر العقد", "بنود العقد", "التزامات", "الطرف الاول", "الطرف الثاني", "الشروط الجزائيه", "حلل العقد"],
                 ["contract risks", "obligations", "analyse the contract", "analyze the contract", "clauses", "red flags"]),
    "extract": (["استخرج", "اذكر جميع", "كل التواريخ", "جميع التواريخ", "جميع المبالغ", "كل المبالغ", "الكيانات"],
                ["extract", "list all", "all dates", "all amounts", "entities", "every date"]),
    "data": (["مجموع", "اجمالي", "متوسط", "معدل", "عدد", "اعلى", "اقل", "اكبر", "اصغر", "لكل", "حسب", "نسبه"],
             ["total", "sum", "average", "mean", "count", "how many", "highest", "lowest", "maximum", "minimum", " per ",
              " by ", "top "]),
}
FOLLOW_UP_AR = ("وماذا عن", "ماذا عن", "وكم", "وما", "وهل", "ومن", "ومتى", "واين", "وكيف", "هل هو", "هل هي", "وماذا")
FOLLOW_UP_EN = ("what about", "and ", "how about", "what of", "also ", "and what", "is it", "does it", "what is its",
                "who is it", "when is it")
PRONOUNS_EN = re.compile(r"\b(it|its|they|their|them|this|that|these|those|he|she|his|her)\b", re.I)
PRONOUNS_AR = re.compile(r"(?<![ء-ي])(هو|هي|هم|ذلك|تلك|هذا|هذه|عنه|عنها|منه|منها)(?![ء-ي])")


@dataclass
class Step:
    name: str
    detail: str
    ms: float


@dataclass
class AgentResult:
    intent: str
    question: str
    answer: object  # qa.Answer | tabular.DataAnswer | Brief | ...
    trace: list[Step] = field(default_factory=list)
    checks: dict = field(default_factory=dict)
    conflicts: list[dict] = field(default_factory=list)
    # Quotes in another language than the question, with a machine translation (see translate_quotes).
    translations: list[dict] = field(default_factory=list)


class _Timer:
    def __init__(self, trace: list[Step], name: str) -> None:
        self.trace, self.name, self.detail = trace, name, ""

    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.trace.append(Step(self.name, self.detail, round((time.perf_counter() - self.t) * 1000, 1)))


def _has(q: str, kind: str) -> bool:
    ar, en = INTENT_CUES[kind]
    n, low = normalize_arabic(q), f" {q.lower()} "
    return any(normalize_arabic(c) in n for c in ar) or any(c in low for c in en)


def route(question: str, tabular_in_scope: bool, n_docs_in_scope: int) -> str:
    """Pick one tool. Data questions go to the table engine only when a table/spreadsheet is in scope;
    comparison needs two documents."""
    for kind in ("translate", "compare", "summarize", "contract", "extract"):
        if _has(question, kind):
            if kind == "compare" and n_docs_in_scope < 2:
                continue
            return kind
    if tabular_in_scope and _has(question, "data"):
        return "data"
    return "qa"


def is_follow_up(question: str) -> bool:
    q = question.strip()
    n = normalize_arabic(q)
    if any(n.startswith(normalize_arabic(p)) for p in FOLLOW_UP_AR) or q.lower().startswith(FOLLOW_UP_EN):
        return True
    words = q.split()
    # "ما هي / من هو / what is" use هي/هو as a copula, not as a reference back to the last answer.
    body = re.sub(r"^(?:ما|من|ماذا)\s+(?:هو|هي|هم)\s+", "", q)
    return len(words) <= 4 and bool(PRONOUNS_EN.search(body) or PRONOUNS_AR.search(body))


def rewrite(question: str, history: list[str]) -> str:
    """Make a follow-up searchable on its own by prepending the previous question (no LLM).
    'وماذا عن مدة العقد؟' after 'ما قيمة عقد شركة الأفق؟' searches both."""
    if history and is_follow_up(question):
        return f"{history[-1]} {question}"  # qa.py blends the two vectors, weighting the follow-up
    return question


_VALUE_TYPES = ("MONEY", "DATE", "PERCENT", "DURATION")


def _content_words(text: str) -> set[str]:
    return {w for w in tokenize(re.sub(r"\d[\d,.]*", " ", text)) if len(w) > 2}


def _same_subject(a: str, b: str, min_overlap: float = 0.6) -> bool:
    """Two sentences talk about the same thing if most content words of the shorter one appear in
    the other ("قيمة العقد الإجمالية ..." vs "قيمة العقد الإجمالية ... شاملة الضريبة")."""
    wa, wb = _content_words(a), _content_words(b)
    if not wa or not wb:
        return False
    return len(wa & wb) / min(len(wa), len(wb)) >= min_overlap


def find_conflicts(answer, embedder, min_sim: float = 0.8) -> list[dict]:
    """Flag evidence passages from *other* sources that discuss the same thing but state a different
    value (amount, date, percentage, duration) than the sentence used in the answer."""
    if not getattr(answer, "answered", False) or not answer.citations:
        return []
    out: list[dict] = []
    by_tag = {c.tag: c for c in answer.citations}
    # Every quoted sentence of the answer (several can share one page tag), with its citation. A structured
    # answer (one line per asked fact) keeps its source sentences in the citations, not in the text.
    pairs = ([(c.quote, c.tag) for c in answer.citations] if answer.signals.get("facets")
             else re.findall(r"([^\n]+?)\s*\[(S\d+)\]", answer.text))
    for quote, tag in pairs:
        if tag in by_tag:
            out += _conflicts_for(dataclasses.replace(by_tag[tag], quote=quote.strip()), answer, embedder, min_sim)
    uniq = {(c["other"], c["cited"]): c for c in out}
    return sorted(uniq.values(), key=lambda x: -x["similarity"])[:3]


_DUR = re.compile(r"(\d+)\)?\s*(?:(days?|يوم[اًا]?|أيام)|(weeks?|أسابيع|أسبوع[اًا]?)|(months?|شهر[اًا]?|أشهر|شهور)|(years?|سن[ةه]|سنوات|عام[اًا]?|أعوام))", re.I)


def _values(text: str, types=_VALUE_TYPES) -> set[tuple[str, str]]:
    """Typed values of a sentence: extracted entities, plus plain "<n> days/months/years" durations
    ("entitled to 30 days of annual leave"), which the entity extractor only tags after a cue such as
    "for a period of"."""
    vals = {(e.type, e.value) for e in extract_entities(text) if e.type in types}
    if "DURATION" in types and not any(t == "DURATION" for t, _ in vals):
        from .extract import ascii_digits

        for m in _DUR.finditer(ascii_digits(text)):
            unit = ("day", "week", "month", "year")[next(i for i in range(4) if m.group(i + 2))]
            n = int(m.group(1))
            vals.add(("DURATION", f"{n} {unit}{'s' if n != 1 else ''}"))  # the extractor's format
    return vals


def _conflicts_for(cited, answer, embedder, min_sim: float) -> list[dict]:
    c_vals = _values(cited.quote)
    if not c_vals:
        return []
    c_types = {t for t, _ in c_vals}
    from .contracts import amounts_by_role

    def roles(text: str) -> set[str]:
        return {r for r, _ in amounts_by_role(text)} - {"other"}

    c_roles = roles(cited.quote)
    others = []
    seen: set[str] = set()
    for h in answer.evidence:
        if h.chunk.flagged:
            continue
        for s in split_sentences(h.chunk.text):
            if s.strip() == cited.quote.strip() or s.strip() in seen:
                continue
            seen.add(s.strip())
            vals = {v for v in _values(s, tuple(c_types)) if v[0] in c_types}
            # Compare per kind of value: two versions that share a start date but state different
            # durations still conflict ("(12) شهراً تبدأ من 1 يناير" vs "(18) شهراً تبدأ من 1 يناير").
            differ = set()
            for t in {t for t, _ in vals}:
                mine, theirs = {v for t2, v in c_vals if t2 == t}, {v for t2, v in vals if t2 == t}
                if theirs.isdisjoint(mine):
                    differ |= {(t, v) for v in theirs}
            if differ and _same_subject(cited.quote, s):
                vals = differ
                # Different kinds of amount (basic salary vs housing allowance) are not a conflict.
                o_roles = roles(s)
                if c_roles and o_roles and not c_roles & o_roles:
                    continue
                others.append((s, h, vals))
    if not others:
        return []
    V = embedder.embed_passages([cited.quote] + [s for s, _, _ in others])
    sims = V[1:] @ V[0]
    out = []
    for (s, h, vals), sim in zip(others, sims):
        if sim >= min_sim:
            out.append({"cited": cited.quote, "cited_source": f"{cited.filename} p.{cited.page}",
                        "cited_values": sorted(v for _, v in c_vals), "other": s,
                        "other_source": f"{h.chunk.filename} p.{h.chunk.page}",
                        "other_values": sorted(v for _, v in vals), "similarity": round(float(sim), 3)})
    return out


def verify_citations(answer, index) -> dict:
    """Check that every quoted citation text really occurs in the cited document page."""
    if not getattr(answer, "citations", None):
        return {"citations": 0, "supported": 0}
    pages = {}
    for c in index.chunks:
        pages.setdefault((c.doc_id, c.page), []).append(c.text)
    ok = 0
    for cit in answer.citations:
        text = " ".join(pages.get((cit.doc_id, cit.page), []))
        q = cit.quote[:200].strip()
        ok += bool(q) and (q in text or (answer.mode == "llm" and cit.quote[:80] in text))
    return {"citations": len(answer.citations), "supported": ok}


def run(lib, question: str, doc_ids: list[str] | None = None, history: list[str] | None = None,
        lang: str | None = None, use_llm: bool = True, prev_docs: list[str] | None = None) -> AgentResult:
    """Execute one turn. ``lib`` is a service.DocumentLibrary. ``prev_docs``: documents cited by the
    previous answer; a follow-up question is searched in those first."""
    trace: list[Step] = []
    lang = lang or ("ar" if detect_language(question) in ("ar", "mixed") else "en")
    scope = doc_ids or [r.doc_id for r in lib.list_docs()]
    with _Timer(trace, "scope") as t:
        # A document the question names ("... in contract_2026.pdf") is the scope for every tool, before
        # routing: a table elsewhere must not answer a question about a named contract.
        named = lib.named_docs(question, [d for d in scope if d in lib.docs])
        if named:
            scope = doc_ids = named
            t.detail = "named in the question: " + ", ".join(lib.docs[d].filename for d in named)
        else:
            t.detail = f"{len(scope)} document(s)"
    docs = [lib.docs[d] for d in scope if d in lib.docs]
    with _Timer(trace, "route") as t:
        tab = [d for d in docs if d.frames or d.tables]
        note = ""
        if tab:  # data questions must mention a column or a cell value of some table in scope
            from .tabular import named_columns, relevance

            # One shared cell value ("أجهزة" in "أمر شراء الأجهزة") is weak evidence when text documents are
            # also in scope: then a column name or two cell values are needed.
            text_docs = [d for d in docs if not (d.frames or d.tables)]
            need = 3 if text_docs else 1  # column name = 3, each named cell value = 2
            tab = [d for d in tab if max((relevance(question, f, n) for n, f in lib.frames(d.doc_id).items()), default=0) >= need]
            # A pay question ("الراتب والبدلات") that a text document answers with labelled amounts goes to
            # document QA unless it names a table column: a category "بدلات" in an expense sheet is not
            # someone's allowance.
            prose = [d for d in docs if d.file_type not in _SHEETS]  # contracts, letters (tables inside count)
            if tab and prose and (asked := _pay_roles(question)):
                named_col = any(named_columns(question, f) for d in tab for f in lib.frames(d.doc_id).values())
                holders = [d for d in prose if asked & lib.pay_roles(d.doc_id)]
                if holders and not named_col:
                    note = f"; pay question answered by labelled amounts in {holders[0].filename}, not by a table"
                    tab = []
        intent = route(question, bool(tab), len(docs))
        t.detail = f"intent={intent}; documents in scope={len(docs)}; with tables={len(tab)}{note}"
    res = AgentResult(intent, question, None, trace)

    if intent == "data":
        from . import tabular

        with _Timer(trace, "table engine") as t:
            cands = {(d.doc_id, name): df for d in tab for name, df in lib.frames(d.doc_id).items()}
            key, res.answer = tabular.answer_best(question, cands)  # same function as the Tables page
            d = lib.docs[key[0]]
            t.detail = f"{d.filename} / {key[1]}: {res.answer.plan.describe(lang) if res.answer.plan else 'no plan'}"
        with _Timer(trace, "verify") as t:
            res.checks = {"pandas_duckdb_agree": bool(res.answer.verified), "plan_valid": not res.answer.issues}
            t.detail = "pandas and DuckDB results " + ("match" if res.answer.verified else "differ / not run")
            if res.answer.issues:
                t.detail += "; plan warnings: " + "; ".join(res.answer.issues)
        if res.answer.error:  # not a data question after all: fall back to document QA
            intent = res.intent = "qa"
        else:
            return res

    if intent in ("summarize", "contract", "extract", "compare", "translate") and docs:
        with _Timer(trace, intent) as t:
            if intent == "summarize":
                res.answer = [lib.brief(d.doc_id, "detailed") for d in docs[:3]]
                t.detail = f"extractive brief of {min(3, len(docs))} document(s)"
            elif intent == "contract":
                res.answer = lib.contract(docs[0].doc_id)
                t.detail = f"{docs[0].filename}: {len(res.answer.flags)} flag(s), {len(res.answer.findings)} finding(s)"
            elif intent == "extract":
                res.answer = {d.filename: lib.entities(d.doc_id) for d in docs[:5]}
                t.detail = f"{sum(len(v) for v in res.answer.values())} entities"
            elif intent == "compare":
                res.answer = lib.compare(docs[0].doc_id, docs[1].doc_id)
                t.detail = f"{docs[0].filename} vs {docs[1].filename}: {res.answer.counts}"
            else:
                target = "en" if lang == "ar" else "ar"
                m = re.search(r"[\"“«](.+?)[\"”»]", question)
                text = m.group(1) if m else docs[0].text[:3000]
                res.answer = lib.translate(text, target)
                t.detail = f"{len(res.answer)} sentence(s) -> {target}"
        return res

    with _Timer(trace, "rewrite") as t:
        rq = rewrite(question, history or [])
        t.detail = "follow-up: searched with previous question" if rq != question else "standalone question"
        qscope = scope
        if rq != question and prev_docs:
            narrowed = [d for d in prev_docs if d in set(scope)]
            if narrowed:
                qscope = narrowed
                t.detail += f"; scoped to {len(narrowed)} document(s) cited in the previous answer"
    with _Timer(trace, "retrieve + answer") as t:
        ans = lib.ask(question, doc_ids=qscope or None, use_llm=use_llm, retrieval_query=rq)
        if qscope is not scope and not ans.answered:  # the follow-up is about something else after all
            ans = lib.ask(question, doc_ids=scope or None, use_llm=use_llm, retrieval_query=rq)
        if not ans.answered and (asked := _pay_roles(question)):
            # Cross-language retrieval can miss the one document that states the asked pay amounts (an Arabic
            # question about an English contract): ask that document directly.
            holders = [d for d in scope if d in lib.docs and asked & lib.pay_roles(d)]
            if len(holders) == 1:
                retry = lib.ask(question, doc_ids=holders, use_llm=use_llm, retrieval_query=rq)
                if retry.answered:
                    ans = retry
                    ans.anchor = ans.anchor or f"pay amounts → {lib.docs[holders[0]].filename}"
        res.answer = ans
        t.detail = (f"{len(ans.evidence)} passages ({'hybrid + cross-encoder rerank' if ans.reranked else 'hybrid'}); "
                    f"confidence={ans.confidence:.2f}; mode={ans.mode}")
        if getattr(ans, "anchor", ""):
            t.detail += f"; limited to documents that name {ans.anchor}"
        sig = getattr(ans, "signals", None) or {}
        if sig.get("field"):
            t.detail += f"; identifier question ({sig['field']}): validated values only"
        if sig.get("number_missing"):
            t.detail += f"; the question's number(s) {sig['number_missing']} appear in no retrieved passage"
        if sig.get("unknown_name"):
            t.detail += "; the question names something not found in the documents"
    with _Timer(trace, "verify") as t:
        res.checks = verify_citations(ans, lib.index)
        res.conflicts = find_conflicts(ans, lib.embedder)
        from .ingest import ocr_number_doubts

        doubts = sorted({n for c in ans.citations if c.doc_id in lib.docs and 0 < c.page <= len(lib.docs[c.doc_id].pages)
                         for n in ocr_number_doubts(lib.docs[c.doc_id].pages[c.page - 1], c.quote)})
        if doubts:
            res.checks["ocr_number_doubts"] = doubts
            ans.warnings.append(("أرقام قرأها التعرف الضوئي ولا يؤكدها النص الأصلي للصفحة: " if lang == "ar" else
                                 "Numbers read by OCR that the page's own text layer does not confirm: ")
                                + ", ".join(doubts))
        sig = getattr(ans, "signals", None) or {}
        if "complete" in sig:
            res.checks["complete"] = sig["complete"]
            res.checks["missing"] = sig["missing"]
        t.detail = (f"{res.checks.get('supported', 0)}/{res.checks.get('citations', 0)} citations found in source; "
                    f"{len(res.conflicts)} conflicting passage(s)")
        if sig.get("missing"):
            t.detail += "; not stated in the document: " + ", ".join(sig["missing"])
    if ans.answered and getattr(lib.settings, "translate_quotes", False):
        with _Timer(trace, "translate quotes") as t:
            res.translations = translate_quotes(ans, lang, lib)
            t.detail = f"{len(res.translations)} quote(s) in another language translated to {lang}"
        if not res.translations:
            trace.pop()
    return res


_SHEETS = ("csv", "xlsx", "xls", "tsv")


def _pay_roles(question: str) -> set[str]:
    from .contracts import pay_question

    return pay_question(question) or set()


def translate_quotes(ans, lang: str, lib) -> list[dict]:
    """Machine-translate the quoted sentences that are not in the question's language, so an Arabic
    question about an English document gets an Arabic reading next to the verbatim English quote.
    Numbers are compared between quote and translation; a mismatch is flagged, never hidden."""
    from .translate import number_mismatches

    quotes = list(dict.fromkeys(q.strip() for q, _ in re.findall(r"([^\n]+?)\s*\[(S\d+)\]", ans.text)))
    todo = [q for q in quotes if detect_language(q) not in (lang, "mixed")][:4]
    if not todo:
        return []
    try:
        pairs = [(q, lib.translate(q, lang)) for q in todo]
    except Exception as e:  # noqa: BLE001 - a missing model must not break the answer itself
        return [{"quote": q, "translation": "", "error": type(e).__name__} for q in todo]
    out = []
    for q, sent_pairs in pairs:
        tr = " ".join(t for _, t in sent_pairs)
        out.append({"quote": q, "translation": tr, "numbers_ok": not number_mismatches(sent_pairs)})
    return out


def suggest_questions(lib, doc_id: str, lang: str = "en", n: int = 4) -> list[str]:
    """Starter questions from the document's own headings and entities (no generation)."""
    d = lib.docs.get(doc_id)
    if d is None:
        return []
    out: list[str] = []
    heads = [h for p in d.pages for h in p.headings][:6]
    for h in heads[:2]:
        out.append(f"ماذا يذكر المستند عن «{h}»؟" if lang == "ar" else f"What does the document say about \"{h}\"?")
    types = {e.type for e in lib.entities(doc_id)}
    if "MONEY" in types:
        out.append("ما المبالغ المالية المذكورة؟" if lang == "ar" else "What amounts are mentioned?")
    if "DATE" in types:
        out.append("ما المواعيد والتواريخ المهمة؟" if lang == "ar" else "What are the key dates?")
    out.append("لخص المستند" if lang == "ar" else "Summarize the document")
    if d.frames:
        from .tabular import suggested_questions

        out = suggested_questions(next(iter(d.frames.values())), lang)[:3] + out
    return list(dict.fromkeys(out))[:n]

