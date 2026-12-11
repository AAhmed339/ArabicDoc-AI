"""Document ingestion: PDF (text layer + OCR fallback), DOCX and TXT, with validation.

Every document becomes a list of Page objects (1-based page numbers). DOCX/TXT have no
physical pages, so they are split into ~3,000-character "sections" that are cited as pages.
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from .config import Settings, get_settings
from .text import clean_text, detect_language

log = logging.getLogger(__name__)

SUPPORTED = {".pdf", ".docx", ".txt"}
SECTION_CHARS = 3000


class IngestError(ValueError):
    """Raised for files that are rejected (type, size, content)."""


@dataclass
class Page:
    number: int
    text: str
    ocr: bool = False


@dataclass
class Document:
    doc_id: str
    filename: str
    file_type: str
    pages: list[Page]
    language: str = "unknown"
    warnings: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text)

    @property
    def n_chars(self) -> int:
        return sum(len(p.text) for p in self.pages)


def sniff_type(filename: str, data: bytes) -> str:
    """Validate the extension against the file's magic bytes. Returns '.pdf', '.docx' or '.txt'."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED:
        raise IngestError(f"Unsupported file type '{ext}'. Allowed: PDF, DOCX, TXT.")
    if ext == ".pdf" and not data.startswith(b"%PDF"):
        raise IngestError("File has a .pdf extension but is not a PDF.")
    if ext == ".docx" and not data.startswith(b"PK\x03\x04"):
        raise IngestError("File has a .docx extension but is not a Word (OOXML) file.")
    if ext == ".txt" and b"\x00" in data[:4096] and not data.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise IngestError("File has a .txt extension but looks binary.")
    return ext


def _decode_txt(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16", "cp1256"):
        try:
            text = data.decode(enc)
        except UnicodeDecodeError:
            continue
        if enc == "utf-16" and not data.startswith((b"\xff\xfe", b"\xfe\xff")):
            continue
        return text
    return data.decode("utf-8", errors="replace")


def _sections(text: str) -> list[Page]:
    """Split long DOCX/TXT text into numbered sections on paragraph boundaries."""
    paras = [p for p in text.split("\n") if p.strip()]
    pages, buf = [], ""
    for para in paras:
        if buf and len(buf) + len(para) > SECTION_CHARS:
            pages.append(Page(len(pages) + 1, clean_text(buf)))
            buf = ""
        buf += para + "\n"
    if buf.strip():
        pages.append(Page(len(pages) + 1, clean_text(buf)))
    return pages


_PRESENTATION = re.compile(r"[\uFB50-\uFDFF\uFE70-\uFEFF]")
_ARABIC = re.compile(r"[\u0600-\u06FF\uFB50-\uFDFF\uFE70-\uFEFF]")
# "اإل", "األ", "اآل" at a word start cannot occur in Arabic: it is the signature of a PDF whose
# lam-alef ligature glyphs were mapped back in the wrong order ("الإسلام" -> "اإلسالم").
_LAMALEF_BUG = re.compile(r"(?:^|\s)[وفبكل]?ا[إأآ]ل")
_GARBAGE = re.compile(r"[\u0100-\u024F\uE000-\uF8FF\uFFFD]")


def text_layer_problem(text: str) -> str | None:
    """Return a reason if an Arabic text layer looks broken (so the page should be OCR'd), else None."""
    n_ar = len(_ARABIC.findall(text))
    if n_ar < 30:
        return None
    if len(_PRESENTATION.findall(text)) / n_ar > 0.2:
        return "presentation-form glyphs (visual-order text layer)"
    if len(_GARBAGE.findall(text)) / n_ar > 0.02:
        return "unmapped glyphs in text layer"
    words = max(1, len(text.split()))
    if len(_LAMALEF_BUG.findall(text)) >= max(2, 0.003 * words):
        return "reversed lam-alef ligatures in text layer"
    return None


def tesseract_available() -> bool:
    return shutil.which("tesseract") is not None


def ocr_image(png_bytes: bytes, langs: str, hint: str = "unknown") -> str:
    """OCR one page image. Mixing 'ara+eng' makes Tesseract misread some Arabic words as Latin
    noise, so a single-script model is used when the page script is known (from a broken text
    layer or from a first mixed pass)."""
    import pytesseract
    from PIL import Image

    # Tesseract's OpenMP threading is much slower than one thread when the CPU is busy (e.g. a server).
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    img = Image.open(io.BytesIO(png_bytes))
    single = {"ar": "ara", "en": "eng"}
    available = set(langs.split("+"))
    if hint not in single:
        text = pytesseract.image_to_string(img, lang=langs, config="--psm 3")
        hint = detect_language(text)
        if hint not in single or single[hint] not in available or single[hint] == langs:
            return text
    if single.get(hint) not in available:
        return pytesseract.image_to_string(img, lang=langs, config="--psm 3")
    return pytesseract.image_to_string(img, lang=single[hint], config="--psm 3")


def _read_pdf(data: bytes, settings: Settings, warnings: list[str]) -> list[Page]:
    import fitz  # PyMuPDF

    try:
        pdf = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:  # corrupt file
        raise IngestError(f"Could not open PDF: {exc}") from exc
    if pdf.needs_pass:
        raise IngestError("Password-protected PDFs are not supported.")
    if pdf.page_count > settings.max_pages:
        raise IngestError(f"PDF has {pdf.page_count} pages; the limit is {settings.max_pages}.")
    pages: list[Page] = []
    ocr_ok = tesseract_available()
    missing_ocr = broken_layer = 0
    for i, page in enumerate(pdf, start=1):
        # No sort=True: sorting by x-position reverses the word order of right-to-left lines.
        text = clean_text(page.get_text("text"))
        used_ocr = False
        problem = text_layer_problem(text)
        if len(text) < settings.ocr_min_chars or problem:
            if problem:
                broken_layer += 1
            if ocr_ok:
                pix = page.get_pixmap(dpi=300)
                text = clean_text(ocr_image(pix.tobytes("png"), settings.ocr_langs, detect_language(text)))
                used_ocr = True
            else:
                missing_ocr += 1
        pages.append(Page(i, text, ocr=used_ocr))
    if broken_layer:
        warnings.append(f"{broken_layer} page(s) had a damaged Arabic text layer and were read with OCR instead.")
    if missing_ocr:
        warnings.append(f"{missing_ocr} page(s) have no text layer and Tesseract OCR is not installed.")
    return pages


def _read_docx(data: bytes) -> list[Page]:
    import docx

    try:
        d = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise IngestError(f"Could not open DOCX: {exc}") from exc
    parts = [p.text for p in d.paragraphs]
    for table in d.tables:  # keep table text, one row per line
        for row in table.rows:
            parts.append(" | ".join(c.text.strip() for c in row.cells))
    return _sections("\n".join(parts))


def load_document(filename: str, data: bytes, settings: Settings | None = None) -> Document:
    settings = settings or get_settings()
    if not data:
        raise IngestError("Empty file.")
    if len(data) > settings.max_file_mb * 1024 * 1024:
        raise IngestError(f"File exceeds {settings.max_file_mb} MB.")
    ext = sniff_type(filename, data)
    warnings: list[str] = []
    if ext == ".pdf":
        pages = _read_pdf(data, settings, warnings)
    elif ext == ".docx":
        pages = _read_docx(data)
    else:
        pages = _sections(clean_text(_decode_txt(data)))
    # Content hash = stable id; the same file uploaded twice is de-duplicated.
    doc_id = hashlib.sha256(data).hexdigest()[:16]
    safe_name = Path(filename).name[:200]
    doc = Document(doc_id, safe_name, ext.lstrip("."), pages, warnings=warnings)
    if doc.n_chars == 0:
        raise IngestError("No extractable text in this file.")
    doc.language = detect_language(doc.text[:20000])
    if any(p.ocr for p in pages):
        doc.warnings.append(f"OCR used on {sum(p.ocr for p in pages)} page(s); check quotes against the original.")
    log.info("ingested doc=%s type=%s pages=%d chars=%d", doc_id, doc.file_type, len(pages), doc.n_chars)
    return doc


def load_path(path: str | Path, settings: Settings | None = None) -> Document:
    path = Path(path)
    return load_document(path.name, path.read_bytes(), settings)
