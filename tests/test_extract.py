from arabicdoc.extract import extract_entities, iban_ok


def values(text, typ):
    return [e.value for e in extract_entities(text) if e.type == typ]


def test_dates_gregorian_hijri_and_numeric():
    t = "وقع العقد في 15 رجب 1446هـ الموافق 15 يناير 2025، ويبدأ التنفيذ 2025-03-01. Signed on March 3, 2025."
    v = values(t, "DATE")
    assert "2025-01-15" in v and "2025-03-01" in v and "2025-03-03" in v
    assert any(x.startswith("2025-01-15") and "hijri" in x for x in v)


def test_money_scale_words_and_currencies():
    assert "1,250,000.00 SAR" in values("بقيمة 1.25 مليون ريال سعودي", "MONEY")
    assert "180,000.00 USD" in values("The total value is USD 180,000.", "MONEY")
    assert "600,000.00 SAR" in values("دفعة بمبلغ ٦٠٠٬٠٠٠ ريال", "MONEY")


def test_checksummed_identifiers():
    assert iban_ok("SA0380000000608010167519")
    assert not iban_ok("SA0380000000608010167518")
    t = "الهوية 1000000008 والآيبان SA0380000000608010167519 والرقم الضريبي 300000000000003 وسجل تجاري رقم 1010999999"
    assert values(t, "NATIONAL_ID") == ["1000000008"]
    assert values(t, "IBAN") == ["SA0380000000608010167519"]
    assert values(t, "VAT_NUMBER") == ["300000000000003"]
    assert values(t, "CR_NUMBER") == ["1010999999"]
    assert values("رقم الطلب 1012345678", "NATIONAL_ID") == []  # fails the Luhn check


def test_org_names_stop_at_line_end_and_function_words():
    t = "شركة رواسي للحلول التقنية المحدودة\nالرقم الضريبي: 300000000000003\nيتعين على إدارة تقنية المعلومات إعداد الخطة."
    orgs = values(t, "ORG")
    assert "شركة رواسي للحلول التقنية المحدودة" in orgs
    assert "إدارة تقنية المعلومات" in orgs


def test_english_entities():
    t = "Agreement between Northwind Demo Holdings Ltd and Mr John Smith, email j.smith@example.com, phone +44 20 7946 0958."
    assert "Northwind Demo Holdings Ltd" in values(t, "ORG")
    assert "John Smith" in values(t, "PERSON")
    assert "j.smith@example.com" in values(t, "EMAIL")


def test_durations_and_percentages():
    t = "مدة هذا العقد (12) شهراً، وغرامة 1% عن كل أسبوع، والتسليم خلال ثلاثين يوماً. Term: 24 months."
    d = values(t, "DURATION")
    assert "12 months" in d and "24 months" in d
    assert "1.0%" in values(t, "PERCENT")


def test_iban_ocr_country_code_is_corrected_only_with_valid_checksum():
    from arabicdoc.extract import extract_entities

    ok = [e for e in extract_entities("السداد إلى الآيبان $A4420000001234567891234", 1) if e.type == "IBAN"]
    assert [e.value for e in ok] == ["SA4420000001234567891234"]
    bad = [e for e in extract_entities("السداد إلى $A4420000001234567891235", 1) if e.type == "IBAN"]
    assert bad == []


def test_verification_levels_and_translation_number_check():
    from arabicdoc.extract import extract_entities, verification
    from arabicdoc.translate import number_mismatches

    lv = {e.type: verification(e.rule) for e in extract_entities(
        "الآيبان SA4420000001234567891234 والرقم الضريبي 300000000000003 مبلغ 500 ريال شركة رواسي المحدودة")}
    assert lv["IBAN"] == "checksum" and lv["VAT_NUMBER"] == "format" and lv["MONEY"] == "format" and lv["ORG"] == "heuristic"
    assert number_mismatches([("مدة ٣٠ يوماً بقيمة 2,400,000", "30 days for 2400000"), ("في 2025", "in 2026")]) == [1]
