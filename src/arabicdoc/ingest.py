"""Document ingestion with validation, layout and tables.

Formats: PDF (text layer, OCR fallback, tables, headings), DOCX (headings, tables), PPTX (one page
per slide), XLSX and CSV (kept as data frames for analysis, plus a text view for search),
TXT, and JPG/PNG images (OCR with orientation fix and contrast clean-up).

Every document becomes a list of Page objects with 1-based numbers: physical pages for PDF,
slides for PPTX, sheets for XLSX, and ~3,000-character sections for DOCX/TXT/CSV.
Untrusted input rules: the declared extension must match the file's magic bytes, sizes and
page counts are capped, Office files are checked for zip bombs and macros are refused,
spreadsheet formulas are never evaluated (cached values only), and nothing in a file is executed.
"""

from __future__ import annotations

import csv
import hashlib
import io
import logging
import os
import re
import shutil
import statistics
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from .config import Settings, get_settings
from .text import clean_text, detect_language

log = logging.getLogger(__name__)

TEXT_TYPES = {".pdf", ".docx", ".pptx", ".txt"}
DATA_TYPES = {".xlsx", ".csv"}
IMAGE_TYPES = {".jpg", ".jpeg", ".png"}
SUPPORTED = TEXT_TYPES | DATA_TYPES | IMAGE_TYPES
SECTION_CHARS = 3000
MAX_UNZIPPED_MB = 200  # zip-bomb guard for DOCX/PPTX/XLSX
MAX_ROWS = 200_000
LOW_OCR_CONF = 60.0  # mean Tesseract word confidence below this is reported as low quality


class IngestError(ValueError):
    """Raised for files that are rejected (type, size, content)."""


@dataclass
class Table:
    page: int
    rows: list[list[str]]  # first row = header when ``header`` is True
    header: bool = True
    title: str = ""

    def to_frame(self):
        import pandas as pd

        if not self.rows:
            return pd.DataFrame()
        if self.header and len(self.rows) > 1:
            cols = _unique([c or f"col{i + 1}" for i, c in enumerate(self.rows[0])])
            return pd.DataFrame(self.rows[1:], columns=cols)
        return pd.DataFrame(self.rows)

    def as_text(self) -> str:
        return "\n".join(" | ".join(c for c in r) for r in self.rows)


@dataclass
class Page:
    number: int
    text: str
    ocr: bool = False
    headings: list[str] = field(default_factory=list)
    ocr_conf: float | None = None  # mean word confidence (0-100) when OCR was used
    # Numbers of a damaged text layer that was replaced by OCR: the digits there are usually right even
    # when the word order is not, so an OCR number missing from them is worth a warning.
    layer_numbers: list[str] | None = None


@dataclass
class Document:
    doc_id: str
    filename: str
    file_type: str
    pages: list[Page]
    language: str = "unknown"
    warnings: list[str] = field(default_factory=list)
    tables: list[Table] = field(default_factory=list)
    frames: dict = field(default_factory=dict)  # sheet name -> pandas DataFrame (XLSX/CSV)
    size_bytes: int = 0

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text)

    @property
    def n_chars(self) -> int:
        return sum(len(p.text) for p in self.pages)

    @property
    def is_tabular(self) -> bool:
        return bool(self.frames)


def _unique(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for n in names:
        n = str(n).strip() or "col"
        if n in seen:
            seen[n] += 1
            n = f"{n}_{seen[n]}"
        else:
            seen[n] = 0
        out.append(n)
    return out


# ------------------------------------------------------------------ validation
def sniff_type(filename: str, data: bytes) -> str:
    """Validate the extension against the file's magic bytes and return the normalised extension."""
    ext = Path(filename).suffix.lower()
    if ext in {".xlsm", ".docm", ".pptm"}:
        raise IngestError("Macro-enabled Office files are not accepted. Save the file without macros.")
    if ext not in SUPPORTED:
        raise IngestError(f"Unsupported file type '{ext}'. Allowed: PDF, DOCX, PPTX, XLSX, CSV, TXT, JPG, PNG.")
    if ext == ".pdf" and not data.startswith(b"%PDF"):
        raise IngestError("File has a .pdf extension but is not a PDF.")
    if ext in {".docx", ".pptx", ".xlsx"}:
        if not data.startswith(b"PK\x03\x04"):
            raise IngestError(f"File has a {ext} extension but is not an Office Open XML file.")
        _check_zip(data, ext)
    if ext in {".jpg", ".jpeg"} and not data.startswith(b"\xff\xd8\xff"):
        raise IngestError("File has a .jpg extension but is not a JPEG image.")
    if ext == ".png" and not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise IngestError("File has a .png extension but is not a PNG image.")
    if ext in {".txt", ".csv"} and b"\x00" in data[:4096] and not data.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise IngestError(f"File has a {ext} extension but looks binary.")
    return ".jpg" if ext == ".jpeg" else ext


def _check_zip(data: bytes, ext: str) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = z.namelist()
            total = sum(i.file_size for i in z.infolist())
    except zipfile.BadZipFile as exc:
        raise IngestError(f"Corrupt {ext} file: {exc}") from exc
    if total > MAX_UNZIPPED_MB * 1024 * 1024:
        raise IngestError(f"{ext} expands to more than {MAX_UNZIPPED_MB} MB when unzipped (possible zip bomb).")
    if any(n.lower().endswith("vbaproject.bin") for n in names):
        raise IngestError("The file contains macros (vbaProject.bin); macro files are not accepted.")
    expected = {".docx": "word/", ".pptx": "ppt/", ".xlsx": "xl/"}[ext]
    if not any(n.startswith(expected) for n in names):
        raise IngestError(f"File has a {ext} extension but its contents do not match.")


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


def _sections(text: str, headings: set[str] | None = None) -> list[Page]:
    """Split long text into numbered ~3,000-character sections on paragraph boundaries."""
    headings = headings or set()
    paras = [p for p in text.split("\n") if p.strip()]
    pages: list[Page] = []
    buf, heads = "", []
    for para in paras:
        if buf and len(buf) + len(para) > SECTION_CHARS:
            pages.append(Page(len(pages) + 1, clean_text(buf), headings=heads))
            buf, heads = "", []
        if para.strip() in headings:
            heads.append(para.strip())
        buf += para + "\n"
    if buf.strip():
        pages.append(Page(len(pages) + 1, clean_text(buf), headings=heads))
    return pages


# ------------------------------------------------------------------ OCR
_PRESENTATION = re.compile(r"[ﭐ-﷿ﹰ-﻿]")
_ARABIC = re.compile(r"[؀-ۿﭐ-﷿ﹰ-﻿]")
# "اإل", "األ", "اآل" at a word start cannot occur in Arabic: it is the signature of a PDF whose
# lam-alef ligature glyphs were mapped back in the wrong order ("الإسلام" -> "اإلسالم").
_LAMALEF_BUG = re.compile(r"(?:^|\s)[وفبكل]?ا[إأآ]ل")
_GARBAGE = re.compile(r"[Ā-ɏ-�]")


def _numbers(text: str) -> list[str]:
    """Digit strings with thousands separators removed ("1,350,000" -> "1350000")."""
    from .extract import ascii_digits

    return [re.sub(r"[,٬]", "", m) for m in re.findall(r"\d[\d,٬.]*\d|\d", ascii_digits(text))]


def ocr_number_doubts(page: Page, quote: str) -> list[str]:
    """Numbers in an OCR quote that the page's damaged text layer does not contain (e.g. "20%" read as
    "9020"). Empty when the page was not re-read from a damaged layer."""
    if not page.layer_numbers:
        return []
    have = set(page.layer_numbers)
    return [n for n in dict.fromkeys(_numbers(quote)) if n.rstrip(".") not in have]


def repair_ocr_percent(ocr: str, layer: str) -> str:
    """Tesseract often reads the "%" glyph of an Arabic "20%" (drawn "%20") as digits ("9020", "%020").
    When the damaged text layer of the same page holds "N" and a "%" sign, an OCR number that is
    "N" behind a one- or two-digit prefix of 9/0/6 and is not itself in the layer becomes "N%"."""
    if "%" not in layer and "٪" not in layer:
        return ocr
    have = set(_numbers(layer))
    lost = [len(re.findall("[%٪]", layer)) - len(re.findall("[%٪]", ocr))]  # signs OCR turned into digits

    def fix(m: re.Match) -> str:
        tok = m.group(0)
        mm = re.fullmatch(r"([960]{1,2}|%)(\d{1,3})", tok)
        if lost[0] <= 0 or tok in have or not mm or mm.group(2) not in have:
            return tok
        lost[0] -= 1
        return mm.group(2) + "%"

    return re.sub(r"(?<![\d,.])%?\d{2,5}(?![\d,.%])", fix, ocr)


def _visual_order(text: str) -> bool:
    """True if presentation-form Arabic is stored right-to-left as drawn (reversed words).

    In logical order a word never starts with a final or medial letter form; in a reversed (visual-order)
    layer most multi-letter words do. Logical-order presentation forms only need NFKC (see fold_presentation).
    """
    import unicodedata

    starts = bad = 0
    for w in re.findall(r"[ﭐ-﷿ﹰ-﻿]{2,}", text):
        name = unicodedata.name(w[0], "")
        starts += 1
        bad += "FINAL FORM" in name or "MEDIAL FORM" in name
    return starts >= 10 and bad / starts > 0.3


def fold_presentation(text: str) -> str:
    """Map Arabic presentation forms (logical order) to the base letters; other text is unchanged."""
    import unicodedata

    text = _PRESENTATION.sub(lambda m: unicodedata.normalize("NFKC", m.group()), text)
    text = re.sub(r"[ﬀ-ﬆ]", lambda m: unicodedata.normalize("NFKC", m.group()), text)  # fi/fl ligatures
    # Brackets are stored as drawn in right-to-left runs: ")صاحب العمل(" -> "(صاحب العمل)".
    return re.sub(r"\)([^()\n]*[\u0600-\u06ff][^()\n]*)\(", r"(\1)", text)


_BIDI_SPLIT = re.compile(
    r"(?<=\d)[ \t]*\n[ \t]*(?=(?:يوم|أيام|ايام|شهر|أشهر|اشهر|شهور|سن[ةو]|سنوات|عام|أعوام|أسبوع|أسابيع|ساع|دقيق|ريال|درهم|دولار|"  # noqa: E501
    r"يناير|فبراير|مارس|أبريل|ابريل|مايو|يونيو|يوليو|أغسطس|اغسطس|سبتمبر|أكتوبر|اكتوبر|نوفمبر|ديسمبر|٪|%|ر\.س)"
    r"|[.،,؛:)](?:\s*$|\s*\n))", re.M)


def layer_text(page) -> str:
    """Text of a PDF page with the pieces of one visual line joined. A right-to-left line that mixes numbers is
    stored as several "lines" on the same baseline (one per direction run); get_text("text") puts each on its
    own line, which cuts sentences at every number."""
    try:
        blocks = page.get_text("dict")["blocks"]
    except Exception:  # noqa: BLE001 - fall back to plain text
        return page.get_text("text")
    out = []
    for b in blocks:
        if b.get("type", 0) != 0:
            continue
        rows: list[list] = []
        for ln in b.get("lines", []):
            t = "".join(sp.get("text", "") for sp in ln.get("spans", [])).strip()
            if not t:
                continue
            y0, y1 = ln["bbox"][1], ln["bbox"][3]
            if rows and abs((rows[-1][0] + rows[-1][1]) / 2 - (y0 + y1) / 2) < 0.35 * max(1.0, y1 - y0):
                rows[-1][2].append(t)
            else:
                rows.append([y0, y1, [t]])
        out.extend(" ".join(r[2]) for r in rows)
        out.append("")
    return "\n".join(out)


def rejoin_bidi_splits(text: str) -> str:
    """A PDF text layer often breaks an Arabic line where a number run ends ("مدتها 90\nيوماً"): join a
    number to the unit, month or punctuation that starts the next line. Rows of an Arabic table that end with
    a number and start the next row with a label are left alone."""
    return _BIDI_SPLIT.sub(" ", text).replace(" .", ".").replace(" ،", "،")


def text_layer_problem(text: str) -> str | None:
    """Return a reason if an Arabic text layer looks broken (so the page should be OCR'd), else None."""
    n_ar = len(_ARABIC.findall(text))
    if n_ar < 30:
        return None
    if len(_PRESENTATION.findall(text)) / n_ar > 0.2 and _visual_order(text):
        return "presentation-form glyphs (visual-order text layer)"
    if len(_GARBAGE.findall(text)) / n_ar > 0.02:
        return "unmapped glyphs in text layer"
    words = max(1, len(text.split()))
    if len(_LAMALEF_BUG.findall(text)) >= max(2, 0.003 * words):
        return "reversed lam-alef ligatures in text layer"
    return None


def tesseract_available() -> bool:
    return shutil.which("tesseract") is not None


def preprocess_image(img):
    """Grayscale, upscale small images, stretch contrast and fix 90/180/270-degree rotation."""
    from PIL import Image, ImageOps

    img = ImageOps.exif_transpose(img)
    if img.mode not in ("L", "RGB"):
        img = img.convert("RGB")
    img = ImageOps.grayscale(img)
    w, h = img.size
    if max(w, h) < 1600:  # Tesseract needs ~25px x-height; upscale phone shots / small scans
        scale = 1600 / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    img = ImageOps.autocontrast(img, cutoff=1)
    angle = _osd_rotation(img)
    if angle:
        img = img.rotate(-angle, expand=True, fillcolor=255)
    return img, angle


def _osd_rotation(img) -> int:
    try:
        import pytesseract

        osd = pytesseract.image_to_osd(img, config="--psm 0 -c min_characters_to_try=10")
        m = re.search(r"Rotate: (\d+)", osd)
        conf = re.search(r"Orientation confidence: ([\d.]+)", osd)
        if m and conf and float(conf.group(1)) >= 1.0:
            return int(m.group(1)) % 360
    except Exception:  # OSD fails on pages with little text; keep the image as is
        return 0
    return 0


def _ocr(img, lang: str) -> tuple[str, float | None]:
    import pytesseract

    data = pytesseract.image_to_data(img, lang=lang, config="--psm 3", output_type=pytesseract.Output.DICT)
    confs = [float(c) for c, w in zip(data["conf"], data["text"]) if w.strip() and float(c) >= 0]
    # Rebuild text with line breaks from Tesseract's block/paragraph/line structure.
    lines: dict[tuple, list[str]] = {}
    for i, w in enumerate(data["text"]):
        if w.strip():
            key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            lines.setdefault(key, []).append(w)
    text = "\n".join(" ".join(ws) for ws in lines.values())
    return text, (round(statistics.mean(confs), 1) if confs else None)


def ocr_image(png_bytes: bytes, langs: str, hint: str = "unknown") -> tuple[str, float | None, int]:
    """OCR one page image -> (text, mean confidence, rotation applied).

    Mixing 'ara+eng' makes Tesseract misread some Arabic words as Latin noise, so a single-script
    model is used when the page script is known (from a broken text layer or a first mixed pass).
    """
    from PIL import Image

    os.environ.setdefault("OMP_THREAD_LIMIT", "1")  # OpenMP threading is slower on shared CPUs
    img, angle = preprocess_image(Image.open(io.BytesIO(png_bytes)))
    single = {"ar": "ara", "en": "eng"}
    available = set(langs.split("+"))
    mixed = None
    if hint not in single:
        text, conf = _ocr(img, langs)
        mixed = (text, conf)
        hint = detect_language(text)
        if hint not in single or single[hint] not in available or single[hint] == langs:
            return text, conf, angle
    if single.get(hint) not in available:
        text, conf = _ocr(img, langs)
        return text, conf, angle
    text2, conf2 = _ocr(img, single[hint])
    # Keep the single-script pass only when Tesseract is clearly more confident in it: on pages with
    # codes, IBANs or Latin names the Arabic-only model turns digits and Latin letters into noise.
    if mixed is not None and (conf2 or 0) < (mixed[1] or 0) + 2:
        return mixed[0], mixed[1], angle
    return text2, conf2, angle


# ------------------------------------------------------------------ readers
def _pdf_headings(page) -> list[str]:
    """Lines whose font is clearly larger than the page's body text (or bold and short)."""
    try:
        d = page.get_text("dict")
    except Exception:
        return []
    sizes, lines = [], []
    for b in d.get("blocks", []):
        for ln in b.get("lines", []):
            spans = [s for s in ln.get("spans", []) if s.get("text", "").strip()]
            if not spans:
                continue
            txt = " ".join(s["text"].strip() for s in spans)
            size = max(s["size"] for s in spans)
            bold = all(s.get("flags", 0) & 16 for s in spans)
            sizes += [size] * len(txt)
            lines.append((txt, size, bold))
    if not sizes:
        return []
    body = statistics.median(sizes)
    out = []
    for txt, size, bold in lines:
        if 3 <= len(txt) <= 120 and (size >= body * 1.18 or (bold and len(txt) <= 80)) and not txt.endswith((".", "،")):
            out.append(clean_text(txt))
    return out[:12]


def _pdf_tables(page, number: int) -> list[Table]:
    out = []
    try:
        found = page.find_tables()
    except Exception:  # older PyMuPDF or odd page
        return out
    for t in found.tables:
        rows = [[clean_text(c or "") for c in r] for r in t.extract()]
        rows = [r for r in rows if any(c for c in r)]
        if len(rows) >= 2 and max(len(r) for r in rows) >= 2:
            out.append(Table(number, rows, header=True))
    return out


def _read_pdf(data: bytes, settings: Settings, warnings: list[str], tables: list[Table]) -> list[Page]:
    import pymupdf as fitz  # PyMuPDF

    try:
        pdf = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:  # corrupt file
        raise IngestError(f"Could not open PDF: {exc}") from exc
    if pdf.needs_pass:
        raise IngestError("Password-protected PDFs are not supported.")
    if pdf.page_count == 0:
        raise IngestError("The PDF has no pages.")
    if pdf.page_count > settings.max_pages:
        raise IngestError(f"PDF has {pdf.page_count} pages; the limit is {settings.max_pages}.")
    pages: list[Page] = []
    ocr_ok = tesseract_available()
    missing_ocr = broken_layer = low_conf = 0
    for i, page in enumerate(pdf, start=1):
        # No sort=True: sorting by x-position reverses the word order of right-to-left lines.
        text = clean_text(layer_text(page))
        if _PRESENTATION.search(text) and not _visual_order(text):
            text = fold_presentation(text)
        text = rejoin_bidi_splits(text)
        used_ocr, conf, heads, layer_nums = False, None, [], None
        problem = text_layer_problem(text)
        layer = text
        if len(text) < settings.ocr_min_chars or problem:
            if problem:
                broken_layer += 1
                layer_nums = sorted(set(_numbers(text)))
            if ocr_ok:
                pix = page.get_pixmap(dpi=300)
                raw, conf, _ = ocr_image(pix.tobytes("png"), settings.ocr_langs, detect_language(text))
                text = repair_ocr_percent(clean_text(raw), layer) if problem else clean_text(raw)
                used_ocr = True
                low_conf += conf is not None and conf < LOW_OCR_CONF
            else:
                missing_ocr += 1
        else:
            heads = _pdf_headings(page)
            tables.extend(_pdf_tables(page, i))
        pages.append(Page(i, text, ocr=used_ocr, headings=heads, ocr_conf=conf,
                          layer_numbers=layer_nums if used_ocr else None))
    if broken_layer:
        warnings.append(f"{broken_layer} page(s) had a damaged Arabic text layer and were read with OCR instead.")
    if missing_ocr:
        warnings.append(f"{missing_ocr} page(s) have no text layer and Tesseract OCR is not installed.")
    if low_conf:
        warnings.append(f"Low OCR confidence on {low_conf} page(s); check quotes against the original.")
    return pages


def _read_docx(data: bytes, tables: list[Table]) -> list[Page]:
    import docx

    try:
        d = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise IngestError(f"Could not open DOCX: {exc}") from exc
    parts, heads = [], set()
    for p in d.paragraphs:
        parts.append(p.text)
        style = (p.style.name if p.style is not None else "") or ""
        if p.text.strip() and (style.lower().startswith(("heading", "title")) or "عنوان" in style):
            heads.add(p.text.strip())
    for ti, table in enumerate(d.tables):  # keep tables both as text (search) and structured (analysis)
        rows = [[c.text.strip() for c in row.cells] for row in table.rows]
        rows = [r for r in rows if any(r)]
        if rows:
            parts.append("\n".join(" | ".join(r) for r in rows))
            tables.append(Table(0, rows, header=True, title=f"Table {ti + 1}"))
    pages = _sections("\n".join(parts), heads)
    for t in tables:  # cite a DOCX table to the section that holds its first row
        first = " | ".join(t.rows[0])
        t.page = next((p.number for p in pages if first[:60] in p.text), 1)
    return pages


def _read_pptx(data: bytes, tables: list[Table]) -> list[Page]:
    from pptx import Presentation

    try:
        prs = Presentation(io.BytesIO(data))
    except Exception as exc:
        raise IngestError(f"Could not open PPTX: {exc}") from exc
    pages = []
    for n, slide in enumerate(prs.slides, start=1):
        texts, heads = [], []
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text_frame.text.strip():
                t = shape.text_frame.text.strip()
                texts.append(t)
                if getattr(shape, "is_placeholder", False) and shape.placeholder_format.type in (1, 3):  # title
                    heads.append(t.split("\n")[0])
            if getattr(shape, "has_table", False) and shape.has_table:
                rows = [[c.text.strip() for c in r.cells] for r in shape.table.rows]
                tables.append(Table(n, rows, header=True))
                texts.append("\n".join(" | ".join(r) for r in rows))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame.text.strip():
            texts.append(slide.notes_slide.notes_text_frame.text.strip())
        pages.append(Page(n, clean_text("\n".join(texts)), headings=heads))
    return pages


def _frame_text(name: str, df, max_rows: int = 300) -> str:
    """Searchable text view of a table: one 'column: value' line per row (first rows only)."""
    lines = [f"{name}: {len(df):,} rows x {df.shape[1]} columns. Columns: {', '.join(map(str, df.columns))}"]
    for _, row in df.head(max_rows).iterrows():
        lines.append("; ".join(f"{c}: {v}" for c, v in row.items() if str(v).strip() and str(v) != "nan"))
    return "\n".join(lines)


def _read_xlsx(data: bytes) -> tuple[list[Page], dict]:
    import pandas as pd

    try:
        # openpyxl reads cached cell values; formulas are never evaluated.
        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, engine="openpyxl", nrows=MAX_ROWS)
    except Exception as exc:
        raise IngestError(f"Could not open XLSX: {exc}") from exc
    frames, pages = {}, []
    for name, df in sheets.items():
        df = df.dropna(how="all").dropna(axis=1, how="all")
        if df.empty:
            continue
        df.columns = _unique([str(c) for c in df.columns])
        frames[str(name)] = df
        pages.append(Page(len(pages) + 1, clean_text(_frame_text(str(name), df)), headings=[str(name)]))
    return pages, frames


def _read_csv(data: bytes) -> tuple[list[Page], dict]:
    import pandas as pd

    text = _decode_txt(data)
    try:
        dialect = csv.Sniffer().sniff(text[:5000], delimiters=",;\t|")
        sep = dialect.delimiter
    except csv.Error:
        sep = ","
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep, nrows=MAX_ROWS)
    except Exception as exc:
        raise IngestError(f"Could not parse CSV: {exc}") from exc
    df = df.dropna(how="all").dropna(axis=1, how="all")
    if df.empty:
        raise IngestError("The CSV file has no data rows.")
    df.columns = _unique([str(c) for c in df.columns])
    return _sections(_frame_text("data", df)), {"data": df}


def _read_image(data: bytes, settings: Settings, warnings: list[str]) -> list[Page]:
    from PIL import Image, UnidentifiedImageError

    try:
        img = Image.open(io.BytesIO(data))
        img.verify()  # detects truncated/corrupt files without decoding everything
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise IngestError(f"Could not open image: {exc}") from exc
    if img.size[0] * img.size[1] > 60_000_000:
        raise IngestError("Image is too large (over 60 megapixels).")
    if not tesseract_available():
        raise IngestError("Images need OCR, and Tesseract is not installed on this server.")
    text, conf, angle = ocr_image(data, settings.ocr_langs)
    if angle:
        warnings.append(f"The image was rotated by {angle} degrees before OCR.")
    if conf is not None and conf < LOW_OCR_CONF:
        warnings.append(f"Low OCR confidence ({conf:.0f}/100); check quotes against the original.")
    return [Page(1, clean_text(text), ocr=True, ocr_conf=conf)]


# ------------------------------------------------------------------ entry point
def load_document(filename: str, data: bytes, settings: Settings | None = None) -> Document:
    settings = settings or get_settings()
    if not data:
        raise IngestError("Empty file.")
    if len(data) > settings.max_file_mb * 1024 * 1024:
        raise IngestError(f"File exceeds {settings.max_file_mb} MB.")
    ext = sniff_type(filename, data)
    warnings: list[str] = []
    tables: list[Table] = []
    frames: dict = {}
    if ext == ".pdf":
        pages = _read_pdf(data, settings, warnings, tables)
    elif ext == ".docx":
        pages = _read_docx(data, tables)
    elif ext == ".pptx":
        pages = _read_pptx(data, tables)
    elif ext == ".xlsx":
        pages, frames = _read_xlsx(data)
    elif ext == ".csv":
        pages, frames = _read_csv(data)
    elif ext in IMAGE_TYPES:
        pages = _read_image(data, settings, warnings)
    else:
        pages = _sections(clean_text(_decode_txt(data)))
    # Content hash = stable id; the same file uploaded twice is de-duplicated.
    doc_id = hashlib.sha256(data).hexdigest()[:16]
    safe_name = Path(filename).name[:200]
    doc = Document(doc_id, safe_name, ext.lstrip("."), pages, warnings=warnings, tables=tables, frames=frames,
                   size_bytes=len(data))
    if doc.n_chars == 0:
        raise IngestError("No extractable text in this file.")
    doc.language = detect_language(doc.text[:20000])
    n_ocr = sum(p.ocr for p in pages)
    if n_ocr and ext not in IMAGE_TYPES:
        doc.warnings.append(f"OCR used on {n_ocr} page(s); check quotes against the original.")
    log.info("ingested doc=%s type=%s pages=%d chars=%d tables=%d", doc_id, doc.file_type, len(pages),
             doc.n_chars, len(tables))
    return doc


def load_path(path: str | Path, settings: Settings | None = None) -> Document:
    path = Path(path)
    return load_document(path.name, path.read_bytes(), settings)
