from arabicdoc.text import clean_text, detect_language, normalize_arabic, split_sentences, tokenize


def test_normalize_arabic_unifies_letters_and_strips_diacritics():
    assert normalize_arabic("إِسْلامٌ") == "اسلام"
    assert normalize_arabic("مكتبة") == "مكتبه"
    assert normalize_arabic("مستشفى") == "مستشفي"
    assert normalize_arabic("الـــعربية") == "العربيه"


def test_detect_language():
    assert detect_language("هذا نص عربي واضح وطويل بما يكفي") == "ar"
    assert detect_language("This is a clear English sentence") == "en"
    assert detect_language("التقرير report السنوي annual للشركة company") == "mixed"
    assert detect_language("12 34") == "unknown"


def test_split_sentences_handles_arabic_question_mark_and_long_runs():
    s = split_sentences("ما هي العاصمة؟ إنها الرياض. Next sentence!")
    assert s == ["ما هي العاصمة؟", "إنها الرياض.", "Next sentence!"]
    long = " ".join(["كلمة"] * 300)
    assert all(len(x) <= 400 for x in split_sentences(long))


def test_tokenize_removes_stopwords_and_article():
    toks = tokenize("ذهب الطالب إلى المدرسة في الصباح")
    assert "في" not in toks and "الي" not in toks
    assert "طالب" in toks and "مدرسه" in toks


def test_clean_text_removes_controls_and_joins_hyphenation():
    assert clean_text("infor-\nmation‏  here\x07") == "information here"
