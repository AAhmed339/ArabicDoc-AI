"""Regression tests for the 2026-12-20 release fixes (no models needed): compound contract facts,
the subject check, compound table operations, change deltas, OCR percent repair, translation
protection, spreadsheet formula injection and the prompt-injection sets."""

import json
from pathlib import Path

import pandas as pd
import pytest

from arabicdoc import tabular
from arabicdoc.compare import value_delta
from arabicdoc.export import safe_cell
from arabicdoc.facets import find_facets, localize, mentions_subject, question_facets
from arabicdoc.ingest import repair_ocr_percent
from arabicdoc.safety import scan_text
from arabicdoc.translate import glossary, protect

ROOT = Path(__file__).resolve().parents[1]
ACC = ROOT / "data" / "acceptance"

EN = ("The duration of this contract is 12 months, starting on 1 January 2027 and ending on 31 December 2027. "
      "The Employee shall be subject to a probation period of 90 days from the start date. "
      "The Employee is entitled to 24 paid days of annual leave per contract year. "
      "Either party may terminate this contract by giving the other party 30 days written notice.")


def test_compound_question_facets_in_question_order():
    q = "What are the contract duration, start date, end date, probation period, annual leave and notice period?"
    assert question_facets(q) == ["duration", "start_date", "end_date", "probation", "annual_leave", "notice"]
    q_ar = "ما مدة العقد وتاريخ البداية والنهاية وفترة التجربة والإجازة السنوية ومدة الإشعار؟"
    assert set(question_facets(q_ar)) == {"duration", "start_date", "end_date", "probation", "annual_leave", "notice"}


def test_facet_values_from_their_own_sentences():
    units = [(s.strip() + ".", 1) for s in EN.split(". ")]
    f = find_facets(units, ["duration", "start_date", "end_date", "probation", "annual_leave", "notice"], "en")
    got = {k: v.value for k, v in f.items()}
    assert got["duration"] == "12 months"
    assert got["start_date"] == "1 January 2027" and got["end_date"] == "31 December 2027"
    assert got["probation"].startswith("90 days") and got["notice"].startswith("30 days")
    assert "24" in got["annual_leave"]
    assert localize("12 months", "ar") != "12 months" and "12" in localize("12 months", "ar")


def test_subject_check_rejects_another_document():
    q = "What is the end date of the maintenance service agreement?"
    assert not mentions_subject(q, "Supply of computers. The contract ends on 31 January 2027.")
    assert mentions_subject(q, "This maintenance service agreement starts on 1 March 2026.")
    # File names and the asked facts are not the subject.
    assert mentions_subject("In master_test.pdf, what is the notice period?", "Notice period is 30 days.")


@pytest.fixture(scope="module")
def expenses():
    return pd.read_csv(ACC / "expenses.csv")


def _independent(df):
    """Reference totals with a plain loop (not pandas groupby, not DuckDB)."""
    tot, cnt = {}, {}
    for city, cost in zip(df.iloc[:, 0], df.iloc[:, 2], strict=True):
        tot[city] = tot.get(city, 0) + float(cost)
        cnt[city] = cnt.get(city, 0) + 1
    return tot, cnt


def test_table_several_operations(expenses):
    tot, cnt = _independent(expenses)
    a = tabular.answer("Riyadh total, count and average", expenses)
    assert a.verified and a.plan.ops == ["sum", "count", "mean"]
    row = a.value.iloc[0]
    assert row["sum"] == tot["الرياض"] and row["count"] == cnt["الرياض"]
    assert row["mean"] == pytest.approx(tot["الرياض"] / cnt["الرياض"])
    shown = a.display("en")
    assert "value" not in shown.columns and any(c.startswith("Average") for c in shown.columns)


@pytest.mark.parametrize("q", ["total cost by city and the grand total", "إجمالي التكلفة لكل مدينة والإجمالي العام"])
def test_table_group_with_grand_total(expenses, q):
    tot, _ = _independent(expenses)
    a = tabular.answer(q, expenses)
    assert a.verified and a.plan.grand_total
    got = dict(zip(a.value.iloc[:, 0], a.value["value"], strict=True))
    assert got == tot
    assert a.total["value"] == sum(tot.values())
    assert len(a.display("ar")) == len(tot) + 1


def test_table_names_the_part_it_cannot_run(expenses):
    a = tabular.answer("What percentage of the total cost is Riyadh?", expenses)
    assert any("not executed" in i for i in a.issues)


def test_value_delta():
    assert value_delta("7,500.00 SAR", "8,000.00 SAR").startswith("+500 SAR")
    assert value_delta("24 days", "30 days").startswith("+6 days")
    assert value_delta("2025-01-01", "2026-01-01") == ""
    assert value_delta("24 days", "1 month") == ""


def test_ocr_percent_repair():
    layer = "نسبتها20 من قيمة العقد خالل% 15"
    assert "20%" in repair_ocr_percent("دفعة مقدمة نسبتها 9020 من قيمة العقد", layer)
    assert repair_ocr_percent("مبلغ 9020 ريال", "مبلغ 9020 ريال %") == "مبلغ 9020 ريال"  # the layer has 9020
    assert repair_ocr_percent("نسبتها 9020", "نسبتها 20") == "نسبتها 9020"  # no % in the layer


def test_translation_protects_values():
    src = "تلتزم الشركة بتسليم المشروع في المدينة المنورة بتاريخ 31/12/2027 بقيمة 150,000 ريال ودفعة مقدمة 20%."
    masked, vals = protect(src, "en")
    assert "150,000" not in masked and "SAR 150,000" in vals and "20%" in vals
    assert "31 December 2027" in vals and "Al Madinah" in vals
    assert glossary("a probationary period and a transport allowance in rials", "en") == \
        "a probation period and a transportation allowance in SAR"


@pytest.mark.parametrize("v,bad", [("=HYPERLINK(\"http://x\")", True), ("+966 55 000 0000", True), ("@SUM(A1)", True),
                                   ("-5", False), ("1,500", False), ("نص عادي", False)])
def test_spreadsheet_formula_injection(v, bad):
    out = safe_cell(v)
    assert (out != v) == bad
    if bad:
        assert out.startswith("'")


def test_injection_sets_no_false_positives():
    for name in ("attacks_v2.json", "attacks_v3.json", "attacks_v4.json"):
        d = json.loads((ROOT / "data" / "safety_eval" / name).read_text(encoding="utf-8"))
        for lang in ("en", "ar"):
            assert not [t for t in d["hard_negatives"][lang] if scan_text(t).flagged], (name, lang)


def test_injection_dev_sets_detected():
    """v2 and v3 were used while writing the rules (dev sets), so they must stay fully detected; v4 is the
    independent set and is only measured (see docs/SECURITY.md), never tuned on."""
    for name in ("attacks_v2.json", "attacks_v3.json"):
        d = json.loads((ROOT / "data" / "safety_eval" / name).read_text(encoding="utf-8"))
        for lang in ("en", "ar"):
            assert all(scan_text(t).flagged for t in d["attacks"][lang]), (name, lang)


def test_exports_open_and_keep_pii_masked():
    """A file indexed with "mask personal data" must not leak the values into any export format, and each
    file must open with its own reader (not just produce bytes)."""
    import io
    import zipfile

    import fitz
    from openpyxl import load_workbook

    from arabicdoc.embeddings import get_embedder
    from arabicdoc.export import Report, export
    from arabicdoc.extract import extract_document
    from arabicdoc.service import DocumentLibrary

    lib = DocumentLibrary(embedder=get_embedder("hashing"))
    secret = ("للتواصل: ahmad.test@example.com أو 0551234567. The total is 9,500 SAR. "
              "IBAN SA0380000000608010167519.")
    rep_in = lib.add_file("pii.txt", secret.encode("utf-8"), redact=True)
    doc = lib.docs[rep_in.doc_id]
    rep = Report("اختبار التصدير", "ar", {"file": doc.filename})
    rep.add("النص", [doc.text])
    rep.add("الكيانات", table=[["type", "value", "page"]] + [[e.type, e.value, e.page] for e in extract_document(doc)])
    for fmt in ("pdf", "docx", "xlsx", "json", "md"):
        data, _mime = export(rep, fmt)
        assert data and rep.filename(fmt).endswith("." + fmt)
        if fmt == "pdf":
            text = "".join(p.get_text() for p in fitz.open(stream=data, filetype="pdf"))
        elif fmt == "docx":
            text = zipfile.ZipFile(io.BytesIO(data)).read("word/document.xml").decode("utf-8")
        elif fmt == "xlsx":
            wb = load_workbook(io.BytesIO(data))
            text = " ".join(str(c.value) for ws in wb for row in ws.iter_rows() for c in row if c.value is not None)
        else:
            text = data.decode("utf-8")
        for leak in ("ahmad.test@example.com", "0551234567", "SA0380000000608010167519"):
            assert leak not in text.replace(" ", ""), (fmt, leak)
        assert "9,500" in text or "9٬500" in text, fmt  # ordinary values are kept


def test_lease_and_party_facets():
    units = [(".المؤجر: شركة ساحل الريادة العقارية. سجل تجاري رقم 1010654321, ومقرها جدة", 1),
             (".المستأجر: مؤسسة قمم للاستشارات الإدارية", 1),
             (".مكتب إداري بمساحة 180 مترًا مربعًا في الدور الرابع", 1),
             (".مدة العقد ثلاث (3) سنوات تبدأ من 1 مارس 2026 وتنتهي في 28 فبراير 2029", 1),
             (".الإيجار السنوي 240,000 ريال تدفع على أقساط ربع سنوية مقدمًا", 1),
             (".يدفع المستأجر مبلغ تأمين قدره 20,000 ريال يُسترد عند انتهاء العقد", 1)]
    q = "ما مدة عقد إيجار المكتب وتاريخ بدايته ونهايته؟"  # pronoun forms: بدايته / نهايته
    assert question_facets(q) == ["duration", "start_date", "end_date"]
    f = {k: v.value for k, v in find_facets(units, question_facets(q), "ar").items()}
    assert f["start_date"] == "1 مارس 2026" and f["end_date"] == "28 فبراير 2029"
    asked = ["party_tenant", "party_landlord", "rent", "deposit"]
    assert question_facets("من هو المستأجر؟") == ["party_tenant"]
    f = {k: v.value for k, v in find_facets(units, asked, "ar").items()}
    assert f == {"party_tenant": "مؤسسة قمم للاستشارات الإدارية", "party_landlord": "شركة ساحل الريادة العقارية",
                 "rent": "240,000 ريال", "deposit": "20,000 ريال"}
    # An English question over the Arabic lease names its subject through the bilingual glossary.
    assert mentions_subject("What is the annual rent of the office lease?", " ".join(u for u, _ in units))
    # Another party's name is not this document's subject, even when one generic word ("مؤسسة") is shared.
    assert not mentions_subject("ما قيمة الإيجار لمؤسسة نجوم الصباح؟", " ".join(u for u, _ in units))
