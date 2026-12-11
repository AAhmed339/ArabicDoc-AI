import pytest
from conftest import AR_TEXT, EN_TEXT, make_docx, make_pdf

from arabicdoc.config import SAMPLES_DIR
from arabicdoc.ingest import IngestError, load_document, tesseract_available, text_layer_problem


def test_pdf_pages_are_numbered():
    doc = load_document("a.pdf", make_pdf([EN_TEXT, "Second page about the Calvin cycle and carbon."]))
    assert [p.number for p in doc.pages] == [1, 2]
    assert "Calvin" in doc.pages[1].text
    assert doc.language == "en" and doc.file_type == "pdf"


def test_docx_and_txt_encodings():
    d = load_document("a.docx", make_docx([AR_TEXT, EN_TEXT]))
    assert d.language == "mixed" and "الرياض" in d.text
    t = load_document("b.txt", AR_TEXT.encode("cp1256"))
    assert "الرياض" in t.text and t.language == "ar"
    u = load_document("c.txt", AR_TEXT.encode("utf-8-sig"))
    assert u.text.startswith("الرياض")


def test_same_content_same_id():
    a = load_document("x.txt", EN_TEXT.encode())
    b = load_document("renamed.txt", EN_TEXT.encode())
    assert a.doc_id == b.doc_id


@pytest.mark.parametrize(
    "name,data",
    [("a.exe", b"MZ..."), ("a.pdf", b"not a pdf"), ("a.docx", b"%PDF-1.4"), ("a.txt", b""),
     ("a.txt", b"\x00\x01\x02" * 10)],
)
def test_rejects_bad_files(name, data):
    with pytest.raises(IngestError):
        load_document(name, data)


def test_rejects_oversized(monkeypatch):
    from arabicdoc.config import Settings

    s = Settings(max_file_mb=0)
    with pytest.raises(IngestError):
        load_document("a.txt", b"hello world", s)


def test_broken_arabic_text_layer_is_detected():
    broken = " ".join(["رسول اإلسالم في األرض والسالم"] * 20)
    assert "lam-alef" in text_layer_problem(broken)
    assert text_layer_problem(AR_TEXT * 3) is None
    assert text_layer_problem(EN_TEXT) is None


@pytest.mark.skipif(not tesseract_available(), reason="Tesseract not installed")
def test_scanned_pdf_uses_ocr():
    doc = load_document("scan.pdf", (SAMPLES_DIR / "scanned_arabic.pdf").read_bytes())
    assert all(p.ocr for p in doc.pages)
    assert "اليرموك" in doc.text
    assert any("OCR" in w for w in doc.warnings)
