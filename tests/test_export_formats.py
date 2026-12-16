import io
import zipfile

import pytest
from conftest import AR_TEXT

from arabicdoc.export import Report, export, to_csv
from arabicdoc.ingest import IngestError, load_document

REP = Report("تقرير تجريبي", "ar", {"الملف": "x.pdf"}).add(
    "الملخص", ["بلغت قيمة العقد 2,400,000 ريال."], ["بند أول"], [["النوع", "القيمة"], ["مبلغ", "=1+1"]])


@pytest.mark.parametrize("fmt", ["pdf", "docx", "xlsx", "json", "md"])
def test_every_format_builds(fmt):
    data, mime = export(REP, fmt)
    assert len(data) > 100 and mime


def test_pdf_contains_arabic_text():
    import fitz

    d = fitz.open(stream=export(REP, "pdf")[0], filetype="pdf")
    assert d.page_count >= 1 and "2,400,000" in d[0].get_text()


def test_xlsx_is_rtl_and_formula_safe():
    from openpyxl import load_workbook

    wb = load_workbook(io.BytesIO(export(REP, "xlsx")[0]))
    assert wb.worksheets[0].sheet_view.rightToLeft
    cells = [c.value for ws in wb.worksheets for row in ws.iter_rows() for c in row]
    assert "'=1+1" in cells and "=1+1" not in cells


def test_docx_is_rtl():
    with zipfile.ZipFile(io.BytesIO(export(REP, "docx")[0])) as z:
        xml = z.read("word/document.xml").decode()
    assert "w:bidi" in xml and "w:rtl" in xml


def test_csv_has_bom():
    assert to_csv([["a", "ب"]]).startswith("﻿".encode())


def _xlsx(sheets: dict) -> bytes:
    import pandas as pd

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=name, index=False)
    return buf.getvalue()


def test_xlsx_csv_pptx_ingest():
    import pandas as pd
    from pptx import Presentation

    d = load_document("t.xlsx", _xlsx({"s1": pd.DataFrame({"المدينة": ["الرياض", "جدة"], "القيمة": [10, 20]})}))
    assert d.frames["s1"]["القيمة"].sum() == 30 and "الرياض" in d.text
    c = load_document("t.csv", b"city;value\nRiyadh;1\nJeddah;2\n")
    assert list(next(iter(c.frames.values())).columns) == ["city", "value"]
    prs = Presentation()
    s = prs.slides.add_slide(prs.slide_layouts[1])
    s.shapes.title.text = "عنوان الشريحة"
    s.placeholders[1].text_frame.text = AR_TEXT
    buf = io.BytesIO()
    prs.save(buf)
    p = load_document("t.pptx", buf.getvalue())
    assert p.pages[0].headings == ["عنوان الشريحة"] and "الرياض" in p.text


def test_macro_and_mismatched_office_files_rejected():
    with pytest.raises(IngestError):
        load_document("t.xlsm", b"PK\x03\x04")
    with pytest.raises(IngestError):
        load_document("t.xlsx", b"%PDF-1.4 not a zip")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("[Content_Types].xml", "<x/>")
        z.writestr("xl/workbook.xml", "<x/>")
        z.writestr("xl/vbaProject.bin", b"\0" * 10)
    with pytest.raises(IngestError):
        load_document("t.xlsx", buf.getvalue())


def test_report_filename_and_fingerprint():
    from arabicdoc.export import Report

    r = Report("مراجعة عقد — contract_v1.docx", "ar").add("قسم", ["نص"])
    name = r.filename("pdf")
    assert name.startswith("arabicdoc_مراجعة-عقد-contract_v1_docx_") and name.endswith(".pdf")
    assert "/" not in name and " " not in name
    fp = r.fingerprint()
    r.add("قسم آخر", ["نص"])
    assert r.fingerprint() != fp
