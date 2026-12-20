"""Regression tests for the bugs found in the 2026-12-17 manual tests and the synthetic test suite
(scripts/build_test_suite.py). Each test names the bug it guards against."""

import pandas as pd
from conftest import make_docx, make_pdf

from arabicdoc import agent, tabular
from arabicdoc.contracts import pay_facets, pay_question
from arabicdoc.grounding import field_type, latin_matches, unknown_names
from arabicdoc.ingest import Page, ocr_number_doubts
from arabicdoc.qa import date_role
from arabicdoc.text import page_units, reflow, split_sentences, tokenize
from arabicdoc.translate import fix_numbers, number_mismatches

PAY_AR = ("يتقاضى الموظف راتباً أساسياً قدره 7,500 ريال وبدل سكن قدره 1,500 ريال وبدل نقل قدره 500 ريال، "
          "وإجمالي الراتب الشهري 9,500 ريال.")
EXPENSES = "التاريخ,الفئة,البند,المبلغ\n2026-01-10,رواتب,رواتب 1,12000\n2026-01-11,بدلات,بدلات 1,1000\n2026-01-12,بدلات,بدلات 2,1200\n"


def test_named_file_is_the_scope_before_routing(lib):
    """Bug 1: a pay question that named a contract file went to an expense sheet (the word اجمالي and the
    category بدلات made it a table question) and answered with a wrong sum."""
    lib.add_file("master_contract.docx", make_docx([PAY_AR]))
    lib.add_file("expenses.csv", EXPENSES.encode())
    res = agent.run(lib, "ما إجمالي الراتب والبدلات في master_contract.docx؟")
    assert res.trace[0].name == "scope" and "master_contract.docx" in res.trace[0].detail
    assert res.intent == "qa" and res.answer.answered
    assert {c.filename for c in res.answer.citations} == {"master_contract.docx"}
    # and a question that names the sheet still goes to the table engine
    res = agent.run(lib, "ما مجموع المبلغ لفئة بدلات في expenses.csv؟")
    assert res.intent == "data" and res.answer.value == 2200


def test_pay_question_prefers_the_contract_over_an_expense_category(lib):
    """Bug 1 without a file name: labelled pay amounts in a contract answer a pay question."""
    lib.add_file("contract.docx", make_docx([PAY_AR]))
    lib.add_file("expenses.csv", EXPENSES.encode())
    res = agent.run(lib, "ما إجمالي الراتب والبدلات؟")
    assert res.intent == "qa", res.trace[1].detail


def test_table_filter_needs_every_number_of_the_cell_value():
    """A wrong query plan agreed in pandas and DuckDB: 'البدلات' matched the cell 'بدلات 1' too."""
    df = pd.DataFrame({"الفئة": ["بدلات", "بدلات", "رواتب"], "البند": ["بدلات 1", "بدلات 2", "رواتب 1"],
                       "المبلغ": [1000, 1200, 12000]})
    a = tabular.answer("ما مجموع المبلغ لفئة البدلات؟", df)
    assert a.plan.filters == [("الفئة", "بدلات")] and a.value == 2200
    assert tabular.mentioned_values("البند بدلات 2", df)["البند"] == ["بدلات 2"]


def test_compound_pay_question_asks_for_every_part():
    """Bug 2: 'الراتب الأساسي والبدلات وإجمالي الراتب' returned the allowances only (no basic, no total)."""
    names = [n for n, _ in pay_facets("ما الراتب الأساسي والبدلات وإجمالي الراتب؟")]
    assert names == ["basic_salary", "total_salary", "allowances"]
    assert pay_question("ما الراتب والبدلات؟") >= {"basic_salary", "total_salary", "housing_allowance"}
    assert pay_question("What are the basic salary, allowances and total salary?") >= {"basic_salary", "total_salary"}
    assert pay_question("اجمالي الراتب") == {"total_salary"}  # without hamza
    # not amount questions
    assert pay_facets("On which day of the month is the salary paid?") == []
    assert pay_question("What interest rate does the bank pay on the account?") is None


def test_pay_answer_is_complete_and_in_the_question_language(lib):
    """Bugs 2 and 3: every asked amount (with the total) and a lead line in the question's language."""
    lib.add_file("offer.docx", make_docx([PAY_AR]))
    ar = agent.run(lib, "ما الراتب الأساسي والبدلات وإجمالي الراتب؟").answer
    lead = ar.text.split("\n")[0]
    for v in ("7,500", "1,500", "500", "9,500"):
        assert v in ar.text
    assert lead.startswith("الراتب الأساسي: 7,500") and "إجمالي الراتب: 9,500" in lead
    assert ar.signals["complete"] and not ar.signals["missing"]
    en = agent.run(lib, "What are the basic salary and allowances?").answer
    assert en.text.startswith("Basic salary: 7,500")


def test_missing_pay_part_is_reported(lib):
    lib.add_file("offer.docx", make_docx(["يتقاضى الموظف راتباً أساسياً قدره 6,000 ريال."]))
    res = agent.run(lib, "ما الراتب الأساسي والبدلات؟")
    assert res.answer.answered and res.checks["missing"] == ["allowances"]
    assert "لا يذكر المستند: البدلات" in res.answer.text


def test_pdf_quote_is_the_whole_sentence_not_merged_with_a_table():
    """Bug 4: a compensation table above a paragraph became one 450-character unit, cut at 400 characters,
    so the quote ended mid-sentence ('... to the Employee's')."""
    page = ("Compensation\nItem\nMonthly amount\nBasic salary\n7,500 SAR\nTotal monthly salary\n9,500 SAR\n"
            "The Employee shall receive a total monthly salary of 9,500 SAR, consisting of a basic salary of \n"
            "7,500 SAR, a housing allowance of 1,500 SAR and a transportation allowance of 500 SAR, payable \n"
            "on the 27th day of each Gregorian month to the Employee's bank account.\n")
    units = page_units(page, by_line=False)
    assert units[0] == "Compensation" and "Basic salary" in units
    assert units[-1].startswith("The Employee shall") and units[-1].endswith("bank account.")
    assert reflow("a long line of running text that wraps here\nand ends.\nShort\n") == \
        "a long line of running text that wraps here and ends.\nShort"


def test_pdf_pay_answer_quotes_the_full_sentence(lib):
    lib.add_file("offer.pdf", make_pdf([
        "The Employee shall receive a total monthly salary of 9,500 SAR, consisting of a basic salary of 7,500 SAR, "
        "a housing allowance of 1,500 SAR and a transportation allowance of 500 SAR, payable on the 27th day of "
        "each Gregorian month to the Employee's bank account."]))
    a = agent.run(lib, "What are the salary and allowances?").answer
    assert a.citations[0].quote.endswith("bank account.")
    assert "Total salary: 9,500 SAR" in a.text.split("\n")[0]


def test_abbreviations_do_not_end_a_sentence():
    s = split_sentences("This contract is made between Sahra LLC (the Employer) and Mr. Omar Al-Harbi (the Employee). "
                        "It starts on 1 April 2026.")
    assert len(s) == 2 and "Sahra LLC" in s[0] and "Omar" in s[0]


def test_end_date_question_is_not_answered_with_a_start_date(lib):
    lib.add_file("agreement.docx", make_docx(["The maintenance service starts on 1 June 2026.",
                                              "The provider maintains the air-conditioning units."]))
    assert date_role("What is the end date of the agreement?") == "end"
    assert date_role("متى يبدأ العقد؟") == "start"
    assert not lib.ask("What is the end date of the maintenance service?").answered


def test_who_question_is_not_a_phone_number_question():
    """'من هو مخترع الهاتف؟' (who invented the phone) answered with a phone number line."""
    assert field_type("من هو مخترع الهاتف؟") is None
    assert field_type("Who invented the telephone?") is None
    assert field_type("ما رقم هاتف المورد؟") == "PHONE"


def test_arabic_name_matches_its_latin_spelling_and_unknown_names_do_not():
    toks = set(tokenize("between Sahra Digital Solutions LLC and Mr. Omar Khalid Al-Harbi (the Employee)"))
    assert unknown_names("كم إجمالي الراتب الشهري للموظف عمر الحربي؟", toks) == []
    assert unknown_names("كم راتب خالد العتيبي؟", toks) == ["خالد العتيبي"]
    assert latin_matches("صحراء", ["sahra", "digital"]) == ["sahra"]
    # a person is known only when every part of the name is (another document's "خالد" is not enough)
    assert unknown_names("كم راتب خالد العتيبي؟", toks | {"خالد"}) == ["خالد العتيبي"]


def test_translation_keeps_the_source_numbers():
    """The MT model wrote '000 23' for 23,000 and changed 1,350,000 to 3,479."""
    assert "23,000" in fix_numbers("The total amount due is 23,000 SAR.", "المبلغ المستحق 000 23 ريال سعودي.")
    fixed = fix_numbers("قيمة العقد الإجمالية 1,350,000 ريال سعودي", "The total contract value of SAR 3,479.")
    assert "1,350,000" in fixed and not number_mismatches([("1,350,000", fixed)])
    # a number written in words cannot be repaired: it stays flagged
    assert number_mismatches([("payable on the 27th day", "يدفع في اليوم السابع والعشرين")]) == [0]


def test_ocr_number_not_in_the_damaged_text_layer_is_doubted():
    """OCR read '20%' as '9020' on a page re-read because its Arabic text layer was damaged."""
    page = Page(2, "نسبتها 9020 من قيمة العقد خلال 15 يوماً", ocr=True, layer_numbers=["20", "15", "1350000"])
    assert ocr_number_doubts(page, "يدفع دفعة مقدمة نسبتها 9020 من قيمة العقد خلال 15 يوماً") == ["9020"]
    assert ocr_number_doubts(Page(1, "x"), "9020") == []


def test_plain_duration_values_conflict(lib):
    """Annual leave of 30 days in a contract and 21 days in a policy was not flagged."""
    from arabicdoc.agent import _values

    assert ("DURATION", "30 days") in _values("The Employee is entitled to 30 days of paid annual leave per year.")
    lib.add_file("policy.txt", b"Employees are entitled to 21 days of annual leave per year.")
    lib.add_file("contract.txt", b"The Employee is entitled to 30 days of paid annual leave per year.")
    a = lib.ask("How many days of annual leave does the employee get?")
    assert a.answered
    assert agent.find_conflicts(a, lib.embedder, min_sim=0.3)


def test_reference_whose_year_wrapped_is_kept():
    from arabicdoc.ingest import Document
    from arabicdoc.research import paper_map

    text = ("References\n[1] Robertson, S. The Probabilistic Relevance Framework: BM25 and Beyond.\n2009.\n"
            "[2] Karpukhin, V. et al. Dense Passage Retrieval. 2020.\n")
    pm = paper_map(Document("d", "p.pdf", "pdf", [Page(1, text)]))
    assert len(pm.references) == 2 and pm.references[0].endswith("2009.")
