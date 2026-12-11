from streamlit.testing.v1 import AppTest

APP = "app/streamlit_app.py"


def test_app_loads_in_both_languages_and_answers():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert any("ArabicDoc-AI" in m.value for m in at.markdown)
    # Load the sample documents (includes OCR of the scanned PDF when Tesseract is present).
    [b for b in at.sidebar.button if "تجريبية" in b.label][0].click().run()
    assert not at.exception
    at.chat_input[0].set_value("متى وقعت معركة اليرموك؟").run()
    assert not at.exception
    assert len(at.session_state.chat) == 2
    for page in ("insights", "eval", "privacy"):
        at.radio(key="nav").set_value(page).run()
        assert not at.exception
    at.radio(key="lang").set_value("en").run()
    assert not at.exception
