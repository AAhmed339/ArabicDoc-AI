"""Question grounding: identifier questions, entity anchors, unknown names, tokenisation of punctuation.

The documents here are written for the tests and are not the sample or evaluation documents."""
from arabicdoc.grounding import field_type, match_anchors, name_terms, strip_anchor, unknown_names
from arabicdoc.text import tokenize


def test_field_type_first_cue_wins():
    assert field_type("ما الرقم الضريبي للمورد؟") == "VAT_NUMBER"
    assert field_type("What is the IBAN on the invoice?") == "IBAN"
    assert field_type("ما رقم السجل التجاري للشركة؟") == "CR_NUMBER"
    assert field_type("What is the contract value?") is None
    assert field_type("ما مدة العقد؟") is None


def test_arabic_punctuation_is_not_part_of_tokens():
    assert tokenize("هل الشركة تقنية؟")[-1] == tokenize("تقنية")[0]
    assert all("،" not in t and "؟" not in t for t in tokenize("أولاً، ثانياً؛ ثالثاً؟"))


def test_name_terms_drop_generic_words():
    assert name_terms("شركة الأفق للحلول التقنية") == tokenize("الأفق")
    assert name_terms("Harbor Analytics Ltd") == ["harbor"]


def test_anchor_matches_some_documents_only():
    index = {"افق": {"a"}, "harbor": {"b"}}  # name term -> documents that name it
    terms, docs = match_anchors("ما قيمة العقد مع شركة الأفق؟", index, {"a", "b", "c"})
    assert docs == {"a"} and terms == ["افق"]
    assert match_anchors("ما قيمة العقد؟", index, {"a", "b", "c"}) == ([], set())
    # A name that every document in scope shares does not narrow anything.
    assert match_anchors("ما قيمة العقد مع شركة الأفق؟", index, {"a"}) == ([], set())


def test_strip_anchor_keeps_the_question():
    terms, _ = match_anchors("What is the total value of the Harbor agreement?", {"harbor": {"b"}}, {"b", "c"})
    out = strip_anchor("What is the total value of the Harbor agreement?", terms)
    assert "harbor" not in out.lower() and "value" in out and out.endswith("?")


def test_unknown_names():
    toks = set(tokenize("شركة الأفق للحلول وقعت عقدا مع Harbor Analytics"))
    assert unknown_names("ما قيمة العقد مع شركة الأفق؟", toks) == []
    assert unknown_names("Who coaches the Toronto Raptors?", toks)


def _lib_with(lib, files):
    for name, text in files.items():
        lib.add_file(name, text.encode("utf-8"))
    return lib


def test_field_question_returns_validated_value_or_declines(lib):
    _lib_with(lib, {
        "supplier.txt": "فاتورة توريد. المورد شركة الأفق. الرقم الضريبي للمورد 311122233300003 والإجمالي 5,000 ريال.",
        "notes.txt": "ملاحظات الاجتماع: تمت مناقشة الجدول الزمني والميزانية ومراجعة المخاطر.",
    })
    a = lib.ask("ما الرقم الضريبي للمورد؟", use_llm=False)
    assert a.answered and a.mode == "field" and "311122233300003" in a.text
    b = lib.ask("What is the IBAN of the supplier?", use_llm=False)
    assert not b.answered


def test_field_question_does_not_fall_back_to_other_documents(lib):
    _lib_with(lib, {
        "a.txt": "Harbor Analytics service order. Harbor Analytics will deliver the dashboards in May.",
        "b.txt": "Invoice from Lumen Trading. IBAN SA0380000000608010167519 for payment.",
    })
    a = lib.ask("What is the IBAN of Harbor Analytics?", use_llm=False)
    assert not a.answered  # the only IBAN belongs to another company


def test_anchor_scopes_the_answer(lib):
    _lib_with(lib, {
        "x.txt": "Agreement with Harbor Analytics. The total contract value is SAR 90,000 payable in two parts.",
        "y.txt": "Agreement with Lumen Trading. The total contract value is SAR 410,000 payable monthly.",
    })
    a = lib.ask("What is the total contract value with Lumen Trading?", use_llm=False)
    assert a.answered and "410,000" in a.text and "90,000" not in a.text
    assert "lumen" in a.anchor.lower()


def test_missing_numbers():
    from arabicdoc.grounding import missing_numbers

    text = ["Brazil won the cup in 1958, 1962 and 2002. The final drew 715 million viewers."]
    assert missing_numbers("Who won the cup in 2022?", text) == ["2022"]
    assert missing_numbers("Who won the cup in 2002?", text) == []
    assert missing_numbers("What happened in the 1700s?", text) == []  # decades are not checked
    assert missing_numbers("كم بلغ المبلغ ٢٬٥٠٠ ريال؟", ["المبلغ 2,500 ريال"]) == []


def test_question_number_absent_from_documents_is_declined(lib):
    _lib_with(lib, {"cup.txt": "Brazil won the football world cup in 1958, 1962 and 2002. France won it in 2018."})
    assert not lib.ask("Who won the football world cup in 2022?", use_llm=False).answered
    assert lib.ask("Who won the football world cup in 2018?", use_llm=False).answered


def test_cross_script_names():
    from arabicdoc.grounding import cross_script_matches

    ar = tokenize("رواسي الأفق نخيل")
    assert cross_script_matches("rawasi", ar) == tokenize("رواسي")
    assert cross_script_matches("nakheel", ar) == tokenize("نخيل")
    assert cross_script_matches("harbor", ar) == []


def test_latin_name_finds_arabic_party(lib):
    _lib_with(lib, {
        "a.txt": "عقد توريد. الطرف الثاني: شركة رواسي للحلول، سجل تجاري رقم 1010999999.",
        "b.txt": "Agreement with Lumen Trading. Commercial Registration No. 2050112233 for the supplier.",
    })
    a = lib.ask("What is the commercial registration of Rawasi?", use_llm=False)
    assert a.answered and "1010999999" in a.text and "2050112233" not in a.text
