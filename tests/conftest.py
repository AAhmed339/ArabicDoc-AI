import os

# Tests use the offline hashing embedder: fast, no model download, deterministic.
os.environ["ARABICDOC_EMBEDDER"] = "hashing"
os.environ["ARABICDOC_STORE_DIR"] = ""
os.environ["ARABICDOC_LLM_BASE_URL"] = ""
os.environ["ARABICDOC_API_KEY"] = ""
os.environ["ARABICDOC_TRANSLATE_QUOTES"] = "0"  # no translation-model download in unit tests
# Fixed thresholds so tests do not depend on reports/calibration.json.
os.environ["ARABICDOC_ABSTAIN_THRESHOLD"] = "0.30"
os.environ["ARABICDOC_DENSE_WEIGHT"] = "0.5"

import io  # noqa: E402

import pytest  # noqa: E402

AR_TEXT = (
    "الرياض هي عاصمة المملكة العربية السعودية وأكبر مدنها من حيث عدد السكان. "
    "تقع مدينة جدة على ساحل البحر الأحمر وتعد ميناء رئيسيا للحجاج. "
    "يعد النفط المصدر الأهم لإيرادات الدولة منذ اكتشافه في ثلاثينيات القرن العشرين."
)
EN_TEXT = (
    "Photosynthesis converts light energy into chemical energy stored in glucose. "
    "Chloroplasts contain chlorophyll, the pigment that absorbs red and blue light. "
    "The Calvin cycle fixes carbon dioxide using ATP and NADPH."
)


def make_pdf(pages: list[str]) -> bytes:
    import fitz

    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(50, 50, 550, 800), text, fontsize=11)
    return doc.tobytes()


def make_docx(paras: list[str]) -> bytes:
    import docx

    d = docx.Document()
    for p in paras:
        d.add_paragraph(p)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


@pytest.fixture
def lib():
    from arabicdoc.service import DocumentLibrary

    return DocumentLibrary()
