"""Build the synthetic business samples in data/samples/ (contracts, budget, invoice scan, minutes).

Every name, number and amount here is invented for the demo (IDs and IBANs are generated to pass
their checksums but belong to no one). No real organisation's data is used.
Run: python scripts/build_business_samples.py
"""

from __future__ import annotations

import io
import random
from pathlib import Path

import docx
import numpy as np
import pandas as pd
import pymupdf as fitz
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from PIL import Image, ImageFilter

OUT = Path(__file__).resolve().parents[1] / "data" / "samples"
NOTE_AR = "مستند تجريبي اصطناعي لأغراض العرض: جميع الأسماء والأرقام افتراضية."
NOTE_EN = "Synthetic demo document: all names and numbers are fictitious."

BUYER = "هيئة المدينة الذكية التجريبية"
SUPPLIER = "شركة رواسي للحلول التقنية المحدودة"
IBAN = "SA4420000001234567891234"  # mod-97 valid, fictitious


def _rtl(par) -> None:
    ppr = par._p.get_or_add_pPr()
    b = OxmlElement("w:bidi")
    b.set(qn("w:val"), "1")
    ppr.append(b)
    par.alignment = 2
    for run in par.runs:
        rpr = run._r.get_or_add_rPr()
        e = OxmlElement("w:rtl")
        e.set(qn("w:val"), "1")
        rpr.append(e)


def contract(version: int) -> list[tuple[str, list[str]]]:
    v2 = version == 2
    value = "2,650,000" if v2 else "2,400,000"
    months, end = ("18", "30 يونيو 2026") if v2 else ("12", "31 ديسمبر 2025")
    secs = [
        ("التمهيد", [NOTE_AR,
                     "أُبرم هذا العقد في مدينة الرياض بتاريخ 1 يناير 2025 الموافق 1 رجب 1446هـ بين كل من:",
                     f"الطرف الأول: {BUYER}، ويمثلها الأستاذ سامي بن خالد العتيبي.",
                     f"الطرف الثاني: {SUPPLIER}، سجل تجاري رقم 1010999999، الرقم الضريبي 300000000000003."]),
        ("البند الأول: موضوع العقد", ["يلتزم الطرف الثاني بتوريد وتركيب وتشغيل منصة إدارة المستندات الرقمية في 8 مواقع تابعة للطرف الأول.",
                                     "يلتزم الطرف الثاني بتدريب 40 موظفاً من منسوبي الطرف الأول على استخدام المنصة."]),
        ("البند الثاني: مدة العقد", [f"مدة هذا العقد ({months}) شهراً تبدأ من تاريخ 1 يناير 2025 وتنتهي في {end}."
                                    + ("" if v2 else " ويتجدد العقد تلقائياً لمدة مماثلة ما لم يخطر أحد الطرفين الآخر.")]),
        ("البند الثالث: قيمة العقد وطريقة الدفع", [f"قيمة العقد الإجمالية {value} ريال سعودي شاملة ضريبة القيمة المضافة.",
                                                  "يدفع الطرف الأول دفعة مقدمة بمبلغ 600,000 ريال خلال 30 يوماً من توقيع العقد.",
                                                  f"تُحوّل الدفعات إلى حساب الطرف الثاني رقم الآيبان {IBAN}."]),
        ("البند الرابع: التسليم والغرامات", [f"يجب على الطرف الثاني تسليم المرحلة الأولى خلال {'45' if v2 else '30'} يوماً من تاريخ توقيع العقد.",
                                            "في حال التأخير يدفع الطرف الثاني غرامة قدرها 1% من قيمة العقد عن كل أسبوع تأخير"
                                            + ("، بحد أقصى 10% من قيمة العقد." if v2 else ".")]),
        ("البند الخامس: الإنهاء", ["يحق للطرف الأول إنهاء العقد بعد إشعار كتابي مدته 60 يوماً." if v2
                                  else "يحق للطرف الأول إنهاء العقد دون إشعار مسبق."]),
        ("البند السادس: أحكام عامة", ["لا يجوز للطرف الثاني التنازل عن العقد للغير دون موافقة كتابية من الطرف الأول.",
                                     "يخضع هذا العقد للأنظمة المعمول بها في المملكة العربية السعودية."]
         + ([] if v2 else ["قيمة العقد الإجمالية 2,500,000 ريال سعودي."])),
    ]
    if v2:
        secs.append(("البند السابع: السرية", ["يلتزم الطرفان بالمحافظة على سرية المعلومات المتبادلة طوال مدة العقد وبعد انتهائه."]))
    return secs


def employment_contract() -> list[tuple[str, list[str]]]:
    """A synthetic employment contract: the monthly salary must not be read as the contract value."""
    return [
        ("التمهيد", [NOTE_AR,
                     "حُرر هذا العقد في مدينة جدة بتاريخ 15 فبراير 2025 بين كل من:",
                     "الطرف الأول (صاحب العمل): شركة نسيم الشرق للتجارة المحدودة، سجل تجاري رقم 4030111111، ويمثلها مدير الموارد البشرية.",
                     "الطرف الثاني (العامل): السيد فهد بن سالم القحطاني، ويشار إليه فيما بعد بالموظف."]),
        ("المادة الأولى: الوظيفة", ["يعمل الطرف الثاني لدى الطرف الأول بوظيفة أخصائي مبيعات في مدينة جدة."]),
        ("المادة الثانية: مدة العقد", ["مدة هذا العقد سنة واحدة تبدأ من تاريخ 1 مارس 2025، ويتجدد العقد تلقائياً لمدة مماثلة ما لم يخطر أحد الطرفين الآخر كتابياً قبل انتهائه بستين يوماً.",
                                      "يخضع الموظف لفترة تجربة مدتها 90 يوماً تبدأ من تاريخ مباشرة العمل."]),
        ("المادة الثالثة: الأجر والبدلات", ["يتقاضى الطرف الثاني راتباً أساسياً شهرياً قدره 3,000 ريال سعودي.",
                                           "يُصرف للطرف الثاني بدل سكن شهري قدره 750 ريال سعودي وبدل نقل شهري قدره 300 ريال سعودي.",
                                           "يكون إجمالي الأجر الشهري 4,050 ريال سعودي، ويُصرف في نهاية كل شهر ميلادي."]),
        ("المادة الرابعة: ساعات العمل والإجازات", ["ساعات العمل 8 ساعات يومياً بحد أقصى 48 ساعة أسبوعياً.",
                                                  "يستحق الموظف إجازة سنوية مدتها 21 يوماً مدفوعة الأجر."]),
        ("المادة الخامسة: الالتزامات", ["يلتزم الطرف الثاني بالمحافظة على سرية معلومات الشركة وعدم إفشائها أثناء العمل وبعد انتهائه.",
                                       "يلتزم الطرف الأول بدفع الأجر في موعده وتوفير بيئة عمل آمنة."]),
        ("المادة السادسة: إنهاء العقد", ["يحق للطرف الأول إنهاء العقد دون إشعار في الحالات المنصوص عليها في نظام العمل.",
                                        "في حال إخلال الموظف بشرط السرية يتحمل غرامة قدرها 5,000 ريال سعودي."]),
        ("المادة السابعة: أحكام عامة", ["يخضع هذا العقد لنظام العمل في المملكة العربية السعودية، وتختص المحاكم العمالية بالنظر في أي نزاع ينشأ عنه."]),
    ]


def make_docx(sections, path: Path, rtl: bool = True, title: str | None = None) -> None:
    d = docx.Document()
    d.add_heading(title or ("عقد توريد وتشغيل منصة إدارة المستندات" if rtl else "Service Agreement"), level=0)
    if rtl:
        _rtl(d.paragraphs[-1])
    for head, paras in sections:
        h = d.add_heading(head, level=1)
        if rtl:
            _rtl(h)
        for p in paras:
            par = d.add_paragraph(p)
            if rtl:
                _rtl(par)
    d.save(path)


def english_contract() -> list[tuple[str, list[str]]]:
    return [
        ("Parties", [NOTE_EN, "This Service Agreement is made on 1 March 2025 between Northwind Demo Holdings Ltd (the Client) "
                     "and Bluepeak Analytics LLC (the Supplier)."]),
        ("1. Services", ["The Supplier shall deliver a monthly data-quality report within 10 business days of each month end.",
                         "The Client may request up to two revisions of each report."]),
        ("2. Fees", ["The total contract value is USD 180,000, payable quarterly in advance.",
                     "Late payments bear interest of 1.5% per month."]),
        ("3. Term and termination", ["This agreement runs for 24 months and renews automatically for successive 12-month terms.",
                                     "The Client may terminate this agreement at any time without cause."]),
        ("4. Liability", ["The Supplier shall indemnify and hold harmless the Client against all claims, without limit."]),
        ("5. Governing law", ["This agreement is governed by the laws of England and Wales; disputes go to arbitration in London."]),
    ]


def budget(path: Path) -> None:
    rng = random.Random(7)
    regions = ["الرياض", "جدة", "الدمام", "أبها"]
    depts = ["صيانة", "تشغيل", "تقنية"]
    items = {"صيانة": ["قطع غيار", "عقود صيانة"], "تشغيل": ["رواتب متعاقدين", "مستلزمات"], "تقنية": ["تراخيص", "أجهزة"]}
    rows = []
    for m in range(1, 13):
        for r in regions:
            for d in rng.sample(depts, 2):
                rows.append({"التاريخ": f"2025-{m:02d}-{rng.randint(1, 28):02d}", "المنطقة": r, "القسم": d,
                             "البند": rng.choice(items[d]), "التكلفة": rng.randrange(800, 9000, 50),
                             "الحالة": rng.choice(["معتمد", "معتمد", "قيد المراجعة"])})
    exp = pd.DataFrame(rows)
    proj = pd.DataFrame({"المشروع": ["منصة المستندات", "بوابة الخدمات", "مركز البيانات", "تطبيق الجوال"],
                         "الميزانية": [2400000, 1200000, 3100000, 650000], "المصروف": [1450000, 1320000, 2200000, 310000],
                         "نسبة الإنجاز": [55, 92, 70, 35]})
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        exp.to_excel(w, sheet_name="المصروفات", index=False)
        proj.to_excel(w, sheet_name="المشاريع", index=False)
        for ws in w.book.worksheets:
            ws.sheet_view.rightToLeft = True


INVOICE_HTML = f"""
<div dir="rtl" style="font-family:sans-serif; font-size:12pt">
<h2>فاتورة ضريبية</h2>
<p>{SUPPLIER}<br>الرقم الضريبي: 300000000000003 — سجل تجاري: 1010999999</p>
<p>رقم الفاتورة: INV-2025-0147<br>تاريخ الفاتورة: 15 يناير 2025 الموافق 15 رجب 1446هـ</p>
<p>العميل: {BUYER}</p>
<table border="1" cellpadding="4">
<tr><th>البند</th><th>الكمية</th><th>السعر</th><th>الإجمالي</th></tr>
<tr><td>تراخيص المنصة</td><td>8</td><td>45,000</td><td>360,000</td></tr>
<tr><td>التدريب</td><td>1</td><td>40,000</td><td>40,000</td></tr>
</table>
<p>الإجمالي قبل الضريبة: 400,000 ريال<br>ضريبة القيمة المضافة 15%: 60,000 ريال<br>الإجمالي المستحق: 460,000 ريال سعودي</p>
<p>يرجى السداد خلال 30 يوماً إلى الآيبان {IBAN}</p>
<p style="font-size:9pt">{NOTE_AR}</p>
</div>"""


def invoice_scan(path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page(width=595, height=560)
    page.insert_htmlbox(fitz.Rect(40, 30, 555, 540), INVOICE_HTML)
    img = Image.open(io.BytesIO(page.get_pixmap(dpi=150).tobytes("png"))).convert("L")
    img = img.rotate(-1.5, expand=True, fillcolor=255)  # a slightly skewed scan
    arr = np.asarray(img).astype("int16")
    noise = np.random.default_rng(3).normal(0, 9, arr.shape)
    img = Image.fromarray(np.clip(arr + noise, 0, 255).astype("uint8")).filter(ImageFilter.GaussianBlur(0.4))
    img.save(path, quality=82, optimize=True)


def minutes(path: Path) -> None:
    from pptx import Presentation
    from pptx.util import Inches, Pt

    prs = Presentation()
    slides = [
        ("محضر اجتماع لجنة التحول الرقمي", [NOTE_AR, "عُقد الاجتماع بتاريخ 10 فبراير 2025 برئاسة الأستاذ سامي بن خالد العتيبي."]),
        ("القرارات", ["قررت اللجنة اعتماد خطة إطلاق منصة إدارة المستندات على مرحلتين.",
                      "تمت الموافقة على تخصيص 350,000 ريال لتدريب الموظفين."]),
        ("المخاطر", ["يوجد خطر تأخير في توريد الأجهزة بسبب طول إجراءات الشراء.",
                     "انخفاض نسبة استخدام بوابة الخدمات قد يؤثر على مؤشرات الأداء."]),
        ("الإجراءات المطلوبة", ["يتعين على إدارة تقنية المعلومات إعداد خطة الترحيل في موعد أقصاه 30 مارس 2025.",
                                "تلتزم إدارة الموارد البشرية بتحديد قائمة المتدربين خلال 14 يوماً."]),
        ("التوصيات", ["نوصي بإجراء اختبار تجريبي في موقعين قبل التعميم.",
                      "يفضل اعتماد مؤشر شهري لنسبة رقمنة المعاملات."]),
    ]
    for title, lines in slides:
        s = prs.slides.add_slide(prs.slide_layouts[1])
        s.shapes.title.text = title
        tf = s.placeholders[1].text_frame
        tf.text = lines[0]
        for ln in lines[1:]:
            tf.add_paragraph().text = ln
        for p in tf.paragraphs:
            p.font.size = Pt(20)
    s = prs.slides.add_slide(prs.slide_layouts[5])
    s.shapes.title.text = "مؤشرات المشاريع"
    data = [["المشروع", "نسبة الإنجاز", "الحالة"], ["منصة المستندات", "55%", "في المسار"],
            ["بوابة الخدمات", "92%", "قرب الإغلاق"], ["تطبيق الجوال", "35%", "متأخر"]]
    tbl = s.shapes.add_table(4, 3, Inches(1), Inches(1.8), Inches(8), Inches(2)).table
    for i, row in enumerate(data):
        for j, v in enumerate(row):
            tbl.cell(i, j).text = v
    prs.save(path)


def paper_en() -> list[tuple[str, list[str]]]:
    return [
        ("Abstract", [NOTE_EN,
                      "This study examines whether lightweight retrieval models can answer questions over Arabic municipal "
                      "service documents on a standard CPU. We compare keyword search with a hybrid dense and keyword "
                      "retriever on a fictitious corpus of 600 service pages. The hybrid retriever improved the share of "
                      "questions answered from the correct page from 61% to 78% in this demo setting."]),
        ("Introduction", ["Government service portals publish long Arabic documents that citizens find hard to search. "
                          "The aim of this study is to measure how much a small multilingual embedding model adds to keyword search "
                          "when no GPU is available."]),
        ("Data", ["The dataset is a synthetic corpus of 600 Arabic service pages and 300 questions written by two annotators. "
                  "Each question was linked to the page that contains its answer."]),
        ("Method", ["We use BM25 as the keyword baseline and a multilingual embedding model with 118 million parameters as the "
                    "dense retriever. The two rankings are fused with reciprocal rank fusion, and a cross-encoder reorders "
                    "the top 20 passages."]),
        ("Results", ["The hybrid retriever answered 78% of questions from the correct page, compared with 61% for keyword search. "
                     "Adding the cross-encoder raised this to 83% at a median latency of 0.4 seconds per question."]),
        ("Limitations", ["The corpus is small and synthetic, and all questions were written by two annotators. "
                         "However, the results may not transfer to scanned documents with OCR errors, which future work should test."]),
        ("References", ["[1] Example, A. and Sample, B. (2023). A fictitious study of Arabic search. Demo Journal of Retrieval, 1(1).",
                        "[2] Placeholder, C. (2024). Hybrid retrieval for small hardware. Demo Proceedings, 12-19."]),
    ]


def paper_ar() -> list[tuple[str, list[str]]]:
    return [
        ("الملخص", [NOTE_AR,
                    "تهدف هذه الدراسة إلى قياس أثر التعرف الضوئي على جودة استخراج البيانات من الفواتير العربية الممسوحة ضوئياً. "
                    "استخدمنا عينة افتراضية من 200 فاتورة، وأظهرت النتائج أن تحسين جودة الصورة قبل التعرف رفع دقة استخراج الحقول من 71% إلى 86% في هذه التجربة التوضيحية."]),
        ("المقدمة", ["تعتمد كثير من الجهات على فواتير ورقية تُمسح ضوئياً، ويؤدي ضعف جودة المسح إلى أخطاء في الأرقام والتواريخ."]),
        ("البيانات", ["تتكون عينة الدراسة من 200 فاتورة اصطناعية باللغتين العربية والإنجليزية، أُضيف إليها تشويش وميلان بدرجات مختلفة."]),
        ("المنهجية", ["استخدمنا محرك Tesseract مع نموذج اللغة العربية، وقارنّا القراءة المباشرة بالقراءة بعد تصحيح الميلان وتحسين التباين. "
                      "ثم طبقنا قواعد للتحقق من الأرقام مثل خوارزمية Luhn للهوية و mod-97 للآيبان."]),
        ("النتائج", ["أظهرت النتائج أن دقة استخراج الحقول ارتفعت من 71% إلى 86% بعد المعالجة المسبقة، وانخفض معدل خطأ الحروف من 14% إلى 7%."]),
        ("القيود", ["إلا أن العينة اصطناعية وصغيرة، ولم تشمل الخطوط اليدوية، ويوصى مستقبلاً باختبار فواتير حقيقية بعد إزالة البيانات الشخصية."]),
        ("المراجع", ["[1] مؤلف افتراضي (2023). دراسة تجريبية عن التعرف الضوئي العربي. مجلة العرض التجريبية، 2(1).",
                     "[2] Placeholder, D. (2022). Fictitious notes on invoice OCR. Demo Workshop, 5-9."]),
    ]


def paper_pdf(sections, path: Path, title: str) -> None:
    html = f"<h1 style='font-size:18pt'>{title}</h1>" + "".join(
        f"<h2 style='font-size:14pt'>{h}</h2>" + "".join(f"<p style='font-size:10.5pt'>{p}</p>" for p in ps)
        for h, ps in sections)
    rect = fitz.paper_rect("a4") + (56, 56, -56, -56)
    w = fitz.DocumentWriter(str(path))
    story = fitz.Story(html)
    more = True
    while more:
        dev = w.begin_page(fitz.paper_rect("a4"))
        more, _ = story.place(rect)
        story.draw(dev)
        w.end_page()
    w.close()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    make_docx(contract(1), OUT / "contract_v1.docx")
    make_docx(contract(2), OUT / "contract_v2.docx")
    make_docx(english_contract(), OUT / "service_agreement_en.docx", rtl=False)
    make_docx(employment_contract(), OUT / "employment_contract_ar.docx", title="عقد عمل محدد المدة (نموذج تجريبي)")
    budget(OUT / "project_budget.xlsx")
    invoice_scan(OUT / "invoice_scan.jpg")
    minutes(OUT / "meeting_minutes.pptx")
    paper_pdf(paper_en(), OUT / "paper_hybrid_retrieval_en.pdf",
              "Hybrid Retrieval for Arabic Service Documents on CPU (synthetic demo paper)")
    make_docx(paper_ar(), OUT / "paper_invoice_ocr_ar.docx", title="أثر التعرف الضوئي على استخراج بيانات الفواتير (ورقة تجريبية)")
    print("written to", OUT)


if __name__ == "__main__":
    main()
