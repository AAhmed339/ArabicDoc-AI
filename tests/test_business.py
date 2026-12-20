
"""Contracts, comparison, briefs, tables and the agent on the synthetic business samples."""

import re
from pathlib import Path

import pandas as pd
import pytest

from arabicdoc import agent, tabular
from arabicdoc.compare import compare_documents
from arabicdoc.contracts import analyse_contract
from arabicdoc.ingest import load_path

S = Path(__file__).resolve().parents[1] / "data" / "samples"


@pytest.fixture(scope="module")
def v1():
    return load_path(S / "contract_v1.docx")


@pytest.fixture(scope="module")
def v2():
    return load_path(S / "contract_v2.docx")


def test_contract_review(v1):
    r = analyse_contract(v1)
    assert r.total_value == "2,400,000.00 SAR"
    assert (r.start, r.end, r.duration) == ("2025-01-01", "2025-12-31", "12 months")
    assert any("رواسي" in p for p in r.parties) and any("هيئة" in p for p in r.parties)
    codes = {f.code for f in r.flags}
    assert {"auto_renewal", "unilateral_termination", "penalty", "uncapped_penalty", "no_confidentiality"} <= codes
    assert r.contradictions and r.contradictions[0]["item"] == "total_value"
    assert any(f.kind == "obligation" for f in r.findings)


def test_english_contract_review():
    r = analyse_contract(load_path(S / "service_agreement_en.docx"))
    assert r.total_value == "180,000.00 USD"
    assert {"Northwind Demo Holdings Ltd", "Bluepeak Analytics LLC"} <= set(r.parties)
    assert {"unlimited_liability", "unilateral_termination", "auto_renewal"} <= {f.code for f in r.flags}


def test_compare_versions(v1, v2):
    c = compare_documents(v1, v2)
    vals = {(v["type"], v["old"], v["new"]) for ch in c.changes for v in ch.value_changes}
    assert ("MONEY", "2,400,000.00 SAR", "2,650,000.00 SAR") in vals
    assert ("DURATION", "12 months", "18 months") in vals
    assert ("DURATION", "30 days", "45 days") in vals
    assert any(ch.kind == "added" and "السرية" in ch.new for ch in c.changes)
    assert c.counts["unchanged"] > 0


def test_brief_sections():
    from arabicdoc.brief import build_brief
    from arabicdoc.embeddings import HashingEmbedder

    b = build_brief(load_path(S / "meeting_minutes.pptx"), HashingEmbedder(), "detailed")
    assert any("قررت" in i.text for i in b.section("decision"))
    assert any("نوصي" in i.text for i in b.section("recommendation"))
    assert any("خطر" in i.text for i in b.section("risk"))
    acts = b.section("action")
    assert any(i.owner == "إدارة تقنية المعلومات" and i.due == "2025-03-30" for i in acts)
    assert all(i.page >= 1 for i in b.items)


def test_table_answers_match_pandas():
    frames = load_path(S / "project_budget.xlsx").frames
    exp = frames["المصروفات"]
    a = tabular.answer("إجمالي التكلفة حسب المنطقة", exp)
    assert a.verified and a.plan.group == "المنطقة" and a.plan.measure == "التكلفة"
    truth = exp.groupby("المنطقة")["التكلفة"].sum()
    got = a.value.set_index("المنطقة")["value"]
    assert (got.sort_index() == truth.sort_index()).all()
    b = tabular.answer("total التكلفة in جدة", exp)
    assert b.verified and b.value == exp.loc[exp["المنطقة"] == "جدة", "التكلفة"].sum()
    assert tabular.best_frame("متوسط نسبة الإنجاز", frames) == "المشاريع"


@pytest.mark.parametrize("q", ["ما إجمالي تكلفة المصروفات في منطقة الرياض فقط؟", "إجمالي التكلفة في الرياض",
                               "What is the total cost in Riyadh?", "total cost in Riyadh only"])
def test_filtered_total_picks_right_sheet_and_filter(q):
    """Regression: "المصروف" (projects sheet) must not match "المصروفات"; the region filter must be applied.
    Expected values are computed from the file here, never hard-coded in the engine."""
    frames = load_path(S / "project_budget.xlsx").frames
    exp = frames["المصروفات"]
    key, a = tabular.answer_best(q, frames)
    assert key == "المصروفات" and a.plan.measure == "التكلفة" and ("المنطقة", "الرياض") in a.plan.filters
    assert a.verified and not a.issues and a.value == exp.loc[exp["المنطقة"] == "الرياض", "التكلفة"].sum()


def test_sample_budget_facts_and_multi_filter():
    frames = load_path(S / "project_budget.xlsx").frames
    exp = frames["المصروفات"]
    assert exp.shape == (96, 6)
    _, a = tabular.answer_best("إجمالي التكلفة", frames)
    assert a.value == exp["التكلفة"].sum()
    _, c = tabular.answer_best("كم عدد السجلات في منطقة أبها", frames)
    assert c.value == (exp["المنطقة"] == "أبها").sum()
    _, m = tabular.answer_best("إجمالي التكلفة في جدة لقسم الصيانة", frames)
    assert set(m.plan.filters) == {("المنطقة", "جدة"), ("القسم", "صيانة")}
    assert m.value == exp.loc[(exp["المنطقة"] == "جدة") & (exp["القسم"] == "صيانة"), "التكلفة"].sum()


def test_plan_validation_flags_ignored_value():
    df = pd.DataFrame({"city": ["Riyadh", "Jeddah"], "cost": [1, 2]})
    plan = tabular.Plan("sum", "cost")  # a plan that forgot the filter
    assert any("Riyadh" in i for i in tabular.validate(plan, "total cost in Riyadh", df))


def test_chat_and_tables_agree(lib):
    """The chat and the Tables page call the same tabular.answer_best, with a text document also in scope."""
    lib.add_file("project_budget.xlsx", (S / "project_budget.xlsx").read_bytes())
    lib.add_file("contract_v1.docx", (S / "contract_v1.docx").read_bytes())
    frames = load_path(S / "project_budget.xlsx").frames
    for q in ("ما إجمالي تكلفة المصروفات في منطقة الرياض فقط؟", "What is the total cost in Riyadh?"):
        res = agent.run(lib, q, use_llm=False)
        assert res.intent == "data", res.trace
        assert res.answer.value == tabular.answer_best(q, frames)[1].value
        assert res.checks["plan_valid"]


def test_assumed_measure_is_reported():
    df = pd.DataFrame({"city": ["a", "b"], "cost": [1, 2]})
    p = tabular.parse_question("average", df)
    assert p.measure == "cost" and p.assumed_measure and "assumed" in p.describe("en")


@pytest.mark.parametrize("sql", [
    "SELECT * FROM read_csv('/etc/passwd')",
    "COPY t TO '/tmp/x.csv'",
    "SELECT 1; DROP TABLE t",
    "INSTALL httpfs",
])
def test_sql_sandbox_blocks_escapes(sql):
    import duckdb

    with pytest.raises((ValueError, duckdb.Error)):
        tabular.run_sql(sql, pd.DataFrame({"a": [1]}))


def test_router_and_follow_ups():
    assert agent.route("قارن بين العقدين", False, 2) == "compare"
    assert agent.route("قارن بين العقدين", False, 1) == "qa"  # comparison needs two documents
    assert agent.route("لخص المستند", False, 1) == "summarize"
    assert agent.route("total cost by region", True, 1) == "data"
    assert agent.route("total cost by region", False, 1) == "qa"
    assert agent.route("ما قيمة العقد؟", False, 3) == "qa"
    assert agent.is_follow_up("وماذا عن مدته؟") and agent.is_follow_up("what about its duration?")
    assert not agent.is_follow_up("ما قيمة العقد المبرم مع شركة رواسي للحلول التقنية؟")
    assert agent.rewrite("وما مدته؟", ["ما قيمة العقد؟"]) == "ما قيمة العقد؟ وما مدته؟"


def test_agent_conflict_and_trace(lib):
    lib.add_file("a.txt", "قيمة العقد الإجمالية 2,400,000 ريال سعودي.\nيلتزم المورد بالتسليم.".encode())
    lib.add_file("b.txt", "قيمة العقد الإجمالية 2,650,000 ريال سعودي.\nيلتزم المورد بالتدريب.".encode())
    res = agent.run(lib, "ما قيمة العقد الإجمالية؟")
    assert res.intent == "qa" and res.answer.answered
    assert [s.name for s in res.trace] == ["scope", "route", "rewrite", "retrieve + answer", "verify"]
    assert res.checks["supported"] == res.checks["citations"] >= 1
    assert res.conflicts, "different totals in two documents should be reported"


def test_same_subject_overlap():
    assert agent._same_subject("قيمة العقد الإجمالية 2,500,000 ريال.", "قيمة العقد الإجمالية 2,650,000 ريال شاملة الضريبة.")
    assert not agent._same_subject("قيمة العقد الإجمالية 2,500,000 ريال.", "يدفع الطرف الأول دفعة مقدمة 600,000 ريال.")


def test_employment_contract_pay_parties_and_end_date():
    """The monthly salary is not the contract value; both parties; end date computed and marked as such."""
    r = analyse_contract(load_path(S / "employment_contract_ar.docx"))
    assert r.kind == "employment" and r.total_value is None
    roles = {c["role"]: c["value"] for c in r.compensation}
    assert roles["basic_salary"].startswith("3,000") and roles["housing_allowance"].startswith("750")
    assert roles["transport_allowance"].startswith("300") and roles["total_salary"].startswith("4,050")
    assert [p["position"] for p in r.party_roles] == [1, 2]
    assert "نسيم الشرق" in r.party_roles[0]["name"] and "فهد" in r.party_roles[1]["name"]
    assert (r.start, r.end, r.end_computed) == ("2025-03-01", "2026-02-28", True)
    assert {"probation", "annual_leave", "working_hours"} <= {t["term"] for t in r.terms}
    assert any(f.severity == "high" for f in r.flags)  # termination without notice


def test_pay_checks_and_computed_end():
    from arabicdoc.contracts import _pay_checks, computed_end, pay_question

    assert computed_end("2025-01-31", "1 month") == "2025-02-27"
    assert computed_end("2025-03-01", "90 days") == "2025-05-29"
    assert pay_question("كم الراتب الأساسي؟") == {"basic_salary"} and pay_question("ما قيمة العقد؟") is None
    bad = [{"role": "basic_salary", "value": "3,000.00 SAR", "page": 1}, {"role": "housing_allowance", "value": "750.00 SAR", "page": 1},
           {"role": "total_salary", "value": "4,500.00 SAR", "page": 1}]
    assert [c["item"] for c in _pay_checks(bad)] == ["total_salary"]


# English questions over the Arabic contract need the multilingual embedder (checked with it, not in CI's hashing setup).
@pytest.mark.parametrize("q,needle", [("كم الراتب الأساسي في عقد العمل؟", "3,000"),
                                      ("كم بدل السكن؟", "750"), ("كم إجمالي الراتب الشهري؟", "4,050")])
def test_chat_answers_pay_questions(lib, q, needle):
    for f in ("employment_contract_ar.docx", "contract_v1.docx", "project_budget.xlsx"):
        lib.add_file(f, (S / f).read_bytes())
    res = agent.run(lib, q, use_llm=False)
    assert res.answer.answered and needle in res.answer.text
    assert res.answer.citations[0].filename == "employment_contract_ar.docx"


def test_compare_ignores_formatting_and_flags_unrelated(v1):
    from arabicdoc.compare import RELATED_MIN, Unit

    assert Unit("قيمة العقد 2,400,000 ريال.", 1).key == Unit("قيمة  العقد ٢٤٠٠٠٠٠ ريال", 1).key
    same = compare_documents(v1, v1)
    assert not same.changes and same.relatedness == 1.0
    other = compare_documents(v1, load_path(S / "employment_contract_ar.docx"))
    assert other.relatedness < RELATED_MIN
    v2 = load_path(S / "contract_v2.docx")
    cmp = compare_documents(v1, v2)
    assert cmp.relatedness >= RELATED_MIN
    assert any("2,400,000" in s and "2,650,000" in s for s in cmp.summary("en"))


def test_brief_has_no_repeated_sentences():
    from collections import Counter

    from arabicdoc.brief import build_brief
    from arabicdoc.embeddings import get_embedder

    for f in ("meeting_minutes.pptx", "contract_v1.docx"):
        b = build_brief(load_path(S / f), get_embedder("hashing"))
        assert max(Counter(i.text.strip() for i in b.items).values()) == 1, f


def test_question_naming_a_file_searches_that_file(lib):
    for f in ("employment_contract_ar.docx", "service_agreement_en.docx", "contract_v1.docx"):
        lib.add_file(f, (S / f).read_bytes())
    ids = {r.filename: r.doc_id for r in lib.list_docs()}
    assert lib._named_docs("When does the service agreement end?", list(ids.values())) == [ids["service_agreement_en.docx"]]
    assert lib._named_docs("What is the contract value?", list(ids.values())) == []
    a = lib.ask("When does the service agreement end?")
    assert all(c.filename == "service_agreement_en.docx" for c in a.citations)


def test_salary_and_allowance_are_not_a_conflict(lib):
    lib.add_file("employment_contract_ar.docx", (S / "employment_contract_ar.docx").read_bytes())
    res = agent.run(lib, "كم الراتب الأساسي في عقد العمل؟", use_llm=False)
    assert res.answer.answered and not res.conflicts


def test_contract_term_question_cites_the_term_not_probation(lib):
    from arabicdoc.contracts import term_question, term_sentence

    assert term_question("كم مدة عقد العمل؟") and term_question("ما مدة العقد مع شركة رواسي؟")
    assert term_question("How long does the agreement run?")
    assert not term_question("ما مدة فترة التجربة؟") and not term_question("What is the notice period?")
    assert term_sentence("مدة هذا العقد (12) شهراً تبدأ من تاريخ 1 يناير 2025.")
    assert not term_sentence("يخضع الموظف لفترة تجربة مدتها 90 يوماً.")
    lib.add_file("employment_contract_ar.docx", (S / "employment_contract_ar.docx").read_bytes())
    res = agent.run(lib, "كم مدة عقد العمل؟", use_llm=False)
    assert res.answer.answered and "سنة واحدة" in res.answer.text and "تجربة" not in res.answer.text


def test_versions_with_the_same_start_date_but_different_terms_conflict(lib):
    lib.add_file("contract_v1.docx", (S / "contract_v1.docx").read_bytes())
    lib.add_file("contract_v2.docx", (S / "contract_v2.docx").read_bytes())
    res = agent.run(lib, "ما مدة العقد مع شركة رواسي؟", use_llm=False)
    assert res.answer.answered
    said = re.search(r"\b(12|18)\b", res.answer.text).group(1)  # the duration the answer states
    stated = {"12", "18"} - {said}
    # The CI hashing embedder scores these two sentences 0.78 (the real E5 model: 0.96, above the 0.8
    # threshold), so the conflict check is called directly with a lower similarity bar.
    found = agent._conflicts_for(res.answer.citations[0], res.answer, lib.embedder, 0.5)
    assert any(f"({v})" in c["other"] for c in found for v in stated)
