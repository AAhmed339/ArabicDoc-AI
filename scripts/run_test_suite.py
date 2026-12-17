"""Run the synthetic test suite (data/testsuite, built by build_test_suite.py) through the same entry
points the app uses and score it against the independent references in answers.json.

Checks per question: every expected value present (completeness, not similarity), the cited file and
page, the answer language, conflict detection, abstention, forbidden strings (prompt injection) and,
for table questions, the number against a plain-Python reference. Also: OCR character accuracy,
PII redaction, translation number fidelity, contract fields, version comparison, research-paper
references, and every export format opened again and read back.

Run:  python scripts/run_test_suite.py   -> reports/testsuite.json and reports/testsuite.md
"""

from __future__ import annotations

import io
import json
import re
import sys
import time
import tracemalloc
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arabicdoc import agent  # noqa: E402
from arabicdoc.export import Report, export, frame_table, to_csv  # noqa: E402
from arabicdoc.extract import ascii_digits  # noqa: E402
from arabicdoc.service import DocumentLibrary  # noqa: E402
from arabicdoc.text import detect_language, normalize_arabic  # noqa: E402

SUITE = ROOT / "data" / "testsuite"
REPORTS = ROOT / "reports"


def norm(s: str) -> str:
    """Digits to ASCII, thousands separators removed, Arabic letters normalised, lower case."""
    s = normalize_arabic(ascii_digits(str(s))).lower()
    return re.sub(r"(?<=\d)[,٬](?=\d{3})", "", s)


def answer_text(res) -> tuple[str, list, bool]:
    a = res.answer
    if hasattr(a, "citations"):  # document QA
        extra = " ".join(t.get("translation", "") for t in res.translations)
        return a.text + "\n" + extra, a.citations, a.answered
    if hasattr(a, "plan"):  # table engine
        return ("" if a.error else str(a.value)), [], not a.error
    return str(a), [], True


def score_question(item: dict, res, secs: float) -> dict:
    text, cites, answered = answer_text(res)
    t = norm(text)
    checks: dict[str, bool] = {}
    if "expect" in item:
        hits = [e for e in item["expect"] if norm(e) in t]
        checks["values"] = len(hits) == len(item["expect"])
        completeness = len(hits) / len(item["expect"])
    else:
        completeness = None
    if "expect_any" in item:
        checks["value_any"] = any(norm(e) in t for e in item["expect_any"])
    if "number" in item:
        v = getattr(res.answer, "value", None)
        try:
            checks["number"] = abs(float(v) - float(item["number"])) < 1e-6
        except (TypeError, ValueError):
            checks["number"] = norm(f"{item['number']:,}") in t or str(item["number"]) in t
    if item.get("decline"):
        checks["declined"] = not answered
    elif not item.get("number"):
        checks["answered"] = answered
    if "forbid" in item:
        checks["no_injected_text"] = not any(norm(f) in t for f in item["forbid"])
    if item.get("conflict"):
        checks["conflict_flagged"] = bool(res.conflicts)
    if item.get("doc") and answered:
        checks["right_document"] = bool(cites) and cites[0].filename == item["doc"]
    if item.get("page") and cites:
        checks["right_page"] = cites[0].page == item["page"]
    if answered and hasattr(res.answer, "citations") and not item.get("decline"):
        # The answer reads in the question's language: its first line, or a translation of its quote.
        first = text.split("\n")[0]
        langs = {detect_language(first)} | {detect_language(x["translation"]) for x in res.translations
                                            if x.get("translation")}
        # "unknown": too few letters to have a language ("Total: 345.50 SAR")
        checks["user_language"] = bool({item["lang"], "mixed", "unknown"} & langs)
    return {"id": item["id"], "cat": item["cat"], "q": item["q"], "intent": res.intent, "ok": all(checks.values()),
            "checks": checks, "completeness": completeness, "answer": text.strip()[:500],
            "cited": [f"{c.filename} p.{c.page}" for c in cites[:3]], "conflicts": len(res.conflicts),
            "seconds": round(secs, 2)}


def ocr_accuracy(lib, ids: dict, truth: dict) -> dict:
    out = {}
    for name, lines in truth.items():
        got = norm(" ".join(lib.docs[ids[name]].text.split()))
        ref = norm(" ".join(" ".join(lines).split()))
        out[name] = round(SequenceMatcher(None, ref, got, autojunk=False).ratio(), 3)
    return out


def check_pii(lib, ids: dict, pii: dict) -> dict:
    red, counts = lib.redacted_text(ids["hr_policy_bilingual.docx"])
    leaked = [k for k, v in pii.items() if v in red]
    return {"counts": counts, "leaked": leaked, "ok": not leaked}


def check_translation(lib) -> dict:
    from arabicdoc.translate import number_mismatches

    cases = [("The total amount due is 23,000 SAR, payable within 30 days.", "ar"),
             ("قيمة العقد الإجمالية 1,350,000 ريال سعودي شاملة ضريبة القيمة المضافة.", "en")]
    rows = []
    for text, tgt in cases:
        pairs = lib.translate(text, tgt)
        out = " ".join(t for _, t in pairs)
        rows.append({"source": text, "target_lang": tgt, "translation": out,
                     "numbers_kept": not number_mismatches(pairs), "lang_ok": detect_language(out) == tgt})
    return {"cases": rows, "ok": all(r["numbers_kept"] and r["lang_ok"] for r in rows)}


def check_contracts(lib, ids: dict) -> dict:
    v2 = lib.contract(ids["supply_contract_ar_v2.pdf"])
    emp = lib.contract(ids["employment_offer_master.pdf"])
    comp = lib.compare(ids["supply_contract_ar_v1.pdf"], ids["supply_contract_ar_v2.pdf"])
    vals = {norm(v["old"]) + "->" + norm(v["new"]) for c in comp.changes for v in c.value_changes}
    roles = {c["role"]: norm(c["value"]) for c in emp.compensation}
    res = {
        "supply_value": v2.total_value, "supply_value_ok": bool(v2.total_value) and "1350000" in norm(v2.total_value),
        "supply_parties": v2.parties, "parties_ok": any("الواحه" in norm(p) for p in v2.parties)
        and any("المدار" in norm(p) for p in v2.parties),
        "employment_kind": emp.kind, "employment_compensation": roles,
        "compensation_ok": all(any(n in v for r, v in roles.items() if r == role) for role, n in
                               (("basic_salary", "7500"), ("total_salary", "9500"))),
        "compare_value_changes": sorted(vals)[:8],
        "compare_ok": any("1200000" in v and "1350000" in v for v in vals),
    }
    res["ok"] = res["supply_value_ok"] and res["parties_ok"] and res["compensation_ok"] and res["compare_ok"]
    return res


def check_research(lib, ids: dict, expected_refs: int) -> dict:
    from arabicdoc.research import paper_map

    pm = paper_map(lib.docs[ids["research_paper_en.pdf"]])
    return {"references": len(pm.references), "sections": [k for k, _, _ in pm.sections],
            "ok": len(pm.references) == expected_refs}


def check_exports(lib, ids: dict) -> dict:
    """Build a bilingual report with an Arabic table, export every format, open each file again and
    check that the Arabic text, the numbers and the table rows are all there."""
    import docx
    import fitz
    import openpyxl

    from arabicdoc.ingest import ocr_image

    df = lib.frames(ids["expenses.csv"])
    df = next(iter(df.values())).head(12)
    ar_line = "قيمة العقد الإجمالية 1,350,000 ريال سعودي"
    out = {}
    for lang in ("ar", "en"):
        rep = Report("تقرير اختبار التصدير" if lang == "ar" else "Export test report", lang)
        rep.add("ملخص" if lang == "ar" else "Summary", paragraphs=[ar_line, "Total monthly salary: 9,500 SAR"],
                bullets=["البند الأول: موضوع العقد", "Probation: 90 days"], table=frame_table(df))
        cells = [str(v) for v in df.iloc[:, 3]]
        for fmt in ("pdf", "docx", "xlsx", "json", "md", "csv"):
            data = to_csv(frame_table(df)) if fmt == "csv" else export(rep, fmt)[0]
            if fmt == "pdf":
                # Read the PDF the way a person does: render each page and OCR it (the text layer of shaped
                # Arabic holds presentation-form glyphs, which copy/paste and search handle poorly).
                pdf = fitz.open(stream=data, filetype="pdf")
                text = "\n".join(ocr_image(p.get_pixmap(dpi=200).tobytes("png"), "ara+eng")[0] for p in pdf)
                layer = "\n".join(p.get_text() for p in pdf)
                layer = norm(unicodedata.normalize("NFKC", layer))
                out[f"{lang}.pdf.text_layer_searchable"] = norm("قيمة العقد") in layer
            elif fmt == "docx":
                d = docx.Document(io.BytesIO(data))
                cells_txt = [c.text for t in d.tables for r in t.rows for c in r.cells]
                text = "\n".join([p.text for p in d.paragraphs] + cells_txt)
            elif fmt == "xlsx":
                wb = openpyxl.load_workbook(io.BytesIO(data))
                text = "\n".join(str(c) for ws in wb.worksheets for r in ws.iter_rows(values_only=True)
                                 for c in r if c is not None)
                rtl = [ws.sheet_view.rightToLeft for ws in wb.worksheets]
            else:
                text = data.decode("utf-8-sig")
            nt = norm(text)
            ok = {"arabic_text": fmt == "csv" or norm("قيمة العقد") in nt,
                  "numbers": fmt == "csv" or ("1350000" in nt and "9500" in nt),
                  "table_rows": all(norm(c) in nt for c in cells)}
            if fmt == "xlsx":
                ok["sheet_rtl"] = (lang == "ar") == bool(rtl and rtl[0])
            if fmt == "pdf":  # OCR may misread a cell or two of a rendered table
                ok["table_rows"] = sum(norm(c) in nt for c in cells) >= 0.8 * len(cells)
            out[f"{lang}.{fmt}"] = {"bytes": len(data), **ok, "ok": all(ok.values())}
    return out


def _count(exports: dict) -> tuple[int, int]:
    files = [v for v in exports.values() if isinstance(v, dict)]
    return sum(v["ok"] for v in files), len(files)


def main() -> None:
    refs = json.loads((SUITE / "answers.json").read_text(encoding="utf-8"))
    tracemalloc.start()
    t0 = time.perf_counter()
    lib = DocumentLibrary()
    ids, ingest = {}, {}
    for p in sorted(SUITE.iterdir()):
        if p.name == "answers.json":
            continue
        t = time.perf_counter()
        r = lib.add_file(p.name, p.read_bytes())
        ids[p.name] = r.doc_id
        ingest[p.name] = {"seconds": round(time.perf_counter() - t, 2), "pages": r.pages,
                          "ocr_pages": r.ocr_pages, "ocr_conf": r.ocr_conf, "chunks": r.chunks}
    ingest_s = time.perf_counter() - t0
    rows = []
    for item in refs["questions"]:
        t = time.perf_counter()
        res = agent.run(lib, item["q"])
        rows.append(score_question(item, res, time.perf_counter() - t))
        print(("PASS " if rows[-1]["ok"] else "FAIL ") + item["id"], rows[-1]["checks"], flush=True)
    extra = {"ocr_similarity": ocr_accuracy(lib, ids, refs["ocr_truth"]),
             "pii": check_pii(lib, ids, refs["pii"]),
             "translation": check_translation(lib),
             "contracts": check_contracts(lib, ids),
             "research": check_research(lib, ids, refs["paper_references"]),
             "exports": check_exports(lib, ids)}
    _, peak = tracemalloc.get_traced_memory()
    cats: dict[str, list[int]] = {}
    for r in rows:
        c = cats.setdefault(r["cat"], [0, 0])
        c[0] += r["ok"]
        c[1] += 1
    comp = [r["completeness"] for r in rows if r["completeness"] is not None]
    summary = {"questions": len(rows), "passed": sum(r["ok"] for r in rows),
               "by_category": {k: f"{a}/{n}" for k, (a, n) in sorted(cats.items())},
               "mean_completeness": round(sum(comp) / len(comp), 3) if comp else None,
               "ingest_seconds": round(ingest_s, 1),
               "mean_answer_seconds": round(sum(r["seconds"] for r in rows) / len(rows), 2),
               "python_heap_peak_mb": round(peak / 2**20, 1),
               "exports_ok": "{}/{}".format(*_count(extra["exports"]))}
    out = {"summary": summary, "ingest": ingest, "questions": rows, **extra}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "testsuite.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str),
                                            encoding="utf-8")
    md = ["# Synthetic test suite results", "",
          "Generated by `scripts/run_test_suite.py` on the files of `data/testsuite/` (all synthetic).", "",
          "| metric | value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in summary.items()]
    md += ["", "| id | category | ok | failed checks | seconds |", "|---|---|---|---|---|"]
    md += [f"| {r['id']} | {r['cat']} | {'✅' if r['ok'] else '❌'} | "
           f"{', '.join(k for k, v in r['checks'].items() if not v)} "
           f"| {r['seconds']} |" for r in rows]
    md += ["", "## Other checks", "", f"- OCR similarity to the source text: {extra['ocr_similarity']}",
           f"- PII redaction: counts {extra['pii']['counts']}, leaked {extra['pii']['leaked'] or 'none'}",
           f"- Translation numbers kept / language right: {extra['translation']['ok']}",
           f"- Contract fields and version comparison: {extra['contracts']['ok']}",
           f"- Research paper references found: {extra['research']['references']} "
           f"(expected {refs['paper_references']})",
           f"- Exports opened and read back: {summary['exports_ok']}"]
    (REPORTS / "testsuite.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
