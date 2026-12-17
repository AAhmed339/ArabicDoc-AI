from streamlit.testing.v1 import AppTest  # noqa: I001

from pathlib import Path

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
PAGES = ["library", "chat", "brief", "extract", "contract", "compare", "data", "translate", "graph", "research",
         "reports", "privacy", "eval", "home"]


def test_every_page_renders_in_both_languages():
    at = AppTest.from_file(APP, default_timeout=300).run()
    assert not at.exception
    # Load the samples from the home page button (includes OCR of the scanned PDF and invoice).
    [b for b in at.button if "التجريبية" in b.label][0].click().run()
    assert not at.exception
    assert len(at.session_state.lib.docs) >= 8
    for page in PAGES:
        at.radio(key="nav").set_value(page).run()
        assert not at.exception, page
    at.radio(key="lang").set_value("en").run()
    for page in PAGES:
        at.radio(key="nav").set_value(page).run()
        assert not at.exception, page


def test_chat_answers_with_citation():
    at = AppTest.from_file(APP, default_timeout=300).run()
    [b for b in at.button if "التجريبية" in b.label][0].click().run()
    at.radio(key="nav").set_value("chat").run()
    at.chat_input[0].set_value("ما مدة العقد؟").run()
    assert not at.exception
    chat = at.session_state.chat
    assert len(chat) == 2 and chat[1]["kind"] == "qa"
    at.chat_input[0].set_value("لخص المستند").run()
    assert not at.exception and at.session_state.chat[-1]["kind"] == "route"


def test_data_page_answers_and_verifies():
    at = AppTest.from_file(APP, default_timeout=300).run()
    [b for b in at.button if "التجريبية" in b.label][0].click().run()
    at.radio(key="nav").set_value("data").run()
    at.text_input(key="data_q").set_value("إجمالي التكلفة حسب المنطقة").run()
    assert not at.exception
    assert any("DuckDB" in s.value for s in at.success)


def test_refresh_reloads_samples_only():
    """A refresh starts a new session; with ?samples=1 the sample documents are loaded again."""
    at = AppTest.from_file(APP, default_timeout=300)
    at.query_params["samples"] = "1"
    at.run()
    assert not at.exception
    assert len(at.session_state.lib.docs) >= 8
    assert any("أُعيد تحميل الصفحة" in i.value for i in at.info)


def test_app_session_writes_no_user_file(tmp_path, monkeypatch):
    """Uploaded documents live in session memory only: a full ingest + question writes no file."""
    import dataclasses
    from pathlib import Path

    from arabicdoc.config import get_settings
    from arabicdoc.service import DocumentLibrary

    monkeypatch.chdir(tmp_path)
    before = {p for p in Path(tmp_path).rglob("*")}
    s = dataclasses.replace(get_settings(), store_dir="")  # as the app builds it (streamlit_app.lib)
    lib = DocumentLibrary(s)
    lib.add_file("note.txt", "عقد سري: الراتب الأساسي 9,000 ريال للموظف خالد.".encode())
    lib.ask("كم الراتب الأساسي؟", use_llm=False)
    lib.clear()
    assert {p for p in Path(tmp_path).rglob("*")} == before and not lib.docs and not lib.index.chunks


def test_sidebar_count_includes_files_processed_in_the_same_run():
    """The sidebar said 0 documents right after 'Process files' (it was drawn before the files were read)."""
    at = AppTest.from_file(APP, default_timeout=300).run()
    at.radio(key="nav").set_value("library").run()
    [b for b in at.button if "تحميل المستندات التجريبية" in b.label][0].click().run()
    n = len(at.session_state.lib.docs)
    assert n >= 8
    assert any(f"المستندات في هذه الجلسة: {n}" in c.value for c in at.sidebar.caption)
