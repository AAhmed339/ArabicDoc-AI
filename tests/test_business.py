"""Contracts, comparison, briefs, tables and the agent on the synthetic business samples."""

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
    assert [s.name for s in res.trace] == ["route", "rewrite", "retrieve + answer", "verify"]
    assert res.checks["supported"] == res.checks["citations"] >= 1
    assert res.conflicts, "different totals in two documents should be reported"


def test_same_subject_overlap():
    assert agent._same_subject("قيمة العقد الإجمالية 2,500,000 ريال.", "قيمة العقد الإجمالية 2,650,000 ريال شاملة الضريبة.")
    assert not agent._same_subject("قيمة العقد الإجمالية 2,500,000 ريال.", "يدفع الطرف الأول دفعة مقدمة 600,000 ريال.")
