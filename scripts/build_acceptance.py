# ruff: noqa: E501
"""Build data/acceptance/: synthetic stand-ins for the owner's manual acceptance files (2026-12-20).

The owner tested the app with their own files (master_test.pdf, contract_v1/v2, expenses.csv, research_a/b.docx)
and wrote down the values the app must show. Those files are not in the repository (they stay private), so this
script writes synthetic files that carry exactly the facts the owner listed, in the same shape (a bilingual
employment contract, two contract versions, a city expense sheet, two research papers). Every name and number is
fictitious. answers.json holds the owner's expected values; the code under test never reads it.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import fitz

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_test_suite import write_docx  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "acceptance"
NOTE_EN = "Synthetic demonstration document: all names and figures are fictitious."
NOTE_AR = "مستند تجريبي اصطناعي: جميع الأسماء والأرقام افتراضية."

FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
CSS = "@font-face{font-family:D;src:url(DejaVuSans.ttf)} body{font-family:D} p{margin:0 0 7pt 0;font-size:10.5pt;line-height:1.35} h2{font-size:13pt;margin:4pt 0 8pt 0} .ar{direction:rtl;text-align:right}"


def _html(blocks: list) -> str:
    out = []
    for kind, text in blocks:
        cls = " class='ar'" if any("\u0600" <= c <= "\u06ff" for c in text) else ""
        tag = "h2" if kind == "h" else "p"
        out.append(f"<{tag}{cls}>{text}</{tag}>")
    return "".join(out)


def pdf_pages(pages: list[list], path: Path) -> None:
    doc = fitz.open()
    for blocks in pages:
        page = doc.new_page(width=595, height=842)
        page.insert_htmlbox(fitz.Rect(50, 50, 545, 800), _html(blocks), css=CSS, archive=fitz.Archive(str(FONT.parent)))
    doc.save(path, deflate=True)


# A bilingual employment contract: each clause in English, then in Arabic (the shape that produced the
# duplicated AR/EN answers in the owner's tests). No bank account anywhere in it.
MASTER = [
    [("h", "Employment Contract / عقد عمل"), ("p", NOTE_EN), ("p", NOTE_AR),
     ("p", "This contract is made between Nakhla Smart Services Co. (the Employer) and Mr. Faisal Saad Al-Qahtani (the Employee)."),
     ("p", "أُبرم هذا العقد بين شركة نخلة للخدمات الذكية (صاحب العمل) والسيد فيصل سعد القحطاني (الموظف)."),
     ("p", "The duration of this contract is 12 months, starting on 1 January 2027 and ending on 31 December 2027."),
     ("p", "مدة هذا العقد 12 شهراً، تبدأ في 1 يناير 2027 وتنتهي في 31 ديسمبر 2027."),
     ("p", "The Employee shall be subject to a probation period of 90 days from the start date."),
     ("p", "يخضع الموظف لفترة تجربة مدتها 90 يوماً من تاريخ المباشرة."),
     ("p", "The Employee is entitled to 24 paid days of annual leave per contract year."),
     ("p", "يستحق الموظف إجازة سنوية مدفوعة الأجر مدتها 24 يوماً عن كل سنة تعاقدية."),
     ("p", "Either party may terminate this contract by giving the other party 30 days written notice."),
     ("p", "يجوز لأي من الطرفين إنهاء هذا العقد بإشعار كتابي مدته 30 يوماً."),
     ("p", "Working hours are 8 hours per day, 5 days per week."),
     ("p", "ساعات العمل 8 ساعات يومياً، 5 أيام في الأسبوع.")],
    [("h", "Compensation / الأجر"),
     ("p", "The Employee shall receive a basic salary of 7,500 SAR per month."),
     ("p", "يتقاضى الموظف راتباً أساسياً قدره 7,500 ريال سعودي شهرياً."),
     ("p", "The Employee shall receive a housing allowance of 1,500 SAR and a transportation allowance of 500 SAR per month."),
     ("p", "يستحق الموظف بدل سكن قدره 1,500 ريال سعودي وبدل نقل قدره 500 ريال سعودي شهرياً."),
     ("p", "The total monthly salary is 9,500 SAR."),
     ("p", "إجمالي الراتب الشهري 9,500 ريال سعودي."),
     ("p", "The Employer shall register the Employee with the General Organization for Social Insurance."),
     ("p", "يلتزم صاحب العمل بتسجيل الموظف في المؤسسة العامة للتأمينات الاجتماعية."),
     ("p", "The Employee shall comply with the Employer's policies and keep its information confidential."),
     ("p", "يلتزم الموظف بسياسات صاحب العمل وبالمحافظة على سرية معلوماته.")],
]


def emp_contract(basic: str, total: str, leave: str) -> list:
    return [
        ("h", "عقد عمل"), ("p", NOTE_AR),
        ("p", "أُبرم هذا العقد بين شركة نخلة للخدمات الذكية (صاحب العمل) والسيد فيصل سعد القحطاني (الموظف)."),
        ("p", "مدة هذا العقد 12 شهراً، تبدأ في 1 يناير 2027 وتنتهي في 31 ديسمبر 2027."),
        ("p", f"يتقاضى الموظف راتباً أساسياً قدره {basic} ريال سعودي شهرياً."),
        ("p", "يستحق الموظف بدل سكن قدره 1,500 ريال سعودي وبدل نقل قدره 500 ريال سعودي شهرياً."),
        ("p", f"إجمالي الراتب الشهري {total} ريال سعودي."),
        ("p", f"يستحق الموظف إجازة سنوية مدفوعة الأجر مدتها {leave} يوماً."),
        ("p", "يخضع الموظف لفترة تجربة مدتها 90 يوماً."),
        ("p", "يجوز لأي من الطرفين إنهاء هذا العقد بإشعار كتابي مدته 30 يوماً."),
    ]


# expenses.csv: city totals 20,000 / 12,000 / 11,000 / 4,000 = 47,000 (the owner's figures).
EXPENSES = [
    ["المدينة", "البند", "التكلفة"],
    ["الرياض", "رواتب", 8000], ["الرياض", "إيجار", 6000], ["الرياض", "صيانة", 4000], ["الرياض", "نقل", 2000],
    ["المدينة المنورة", "رواتب", 7000], ["المدينة المنورة", "إيجار", 5000],
    ["جدة", "رواتب", 6000], ["جدة", "إيجار", 3000], ["جدة", "نقل", 2000],
    ["الدمام", "صيانة", 4000],
]

RESEARCH_A = [
    ("h", "Lightweight Retrieval for Arabic Contract Search"), ("p", NOTE_EN),
    ("h", "Abstract"),
    ("p", "This paper studies retrieval for Arabic contracts. Prior work such as Karpukhin et al. (2020) used dense retrievers [2]."),
    ("h", "1. Introduction"),
    ("p", "The objective of this study is to measure whether a hybrid BM25 and dense retriever improves search over Arabic contracts compared with BM25 alone."),
    ("h", "2. Data"),
    ("p", "We built a dataset of 1,200 synthetic Arabic contract clauses and 300 questions written by two annotators."),
    ("h", "3. Methodology"),
    ("p", "We combine BM25 with a multilingual E5 encoder using reciprocal rank fusion, and rerank the top 50 passages with a cross-encoder. Following Robertson and Zaragoza [1], BM25 parameters were k1 = 1.2 and b = 0.75."),
    ("h", "4. Results"),
    ("p", "The hybrid retriever reached a Recall@10 of 0.91 against 0.78 for BM25, and MRR@10 rose from 0.64 to 0.79."),
    ("h", "5. Limitations"),
    ("p", "The clauses are synthetic and the questions were written by only two annotators, so the results may not generalise to real contracts."),
    ("h", "References"),
    ("p", "[1] Robertson, S. and Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond."),
    ("p", "[2] Karpukhin, V. et al. (2020). Dense Passage Retrieval for Open-Domain Question Answering."),
    ("p", "[3] Wang, L. et al. (2022). Text Embeddings by Weakly-Supervised Contrastive Pre-training."),
]

RESEARCH_B = [
    ("h", "تصنيف الفواتير العربية الممسوحة ضوئياً"), ("p", NOTE_AR),
    ("h", "الملخص"),
    ("p", "تتناول هذه الدراسة تصنيف الفواتير العربية الممسوحة ضوئياً، وقد سبقتها أعمال مثل دراسة العتيبي (2021) [1]."),
    ("h", "هدف البحث"),
    ("p", "يهدف هذا البحث إلى قياس أثر التعرف الضوئي على الحروف في دقة استخراج حقول الفواتير العربية."),
    ("h", "البيانات"),
    ("p", "استخدمنا مجموعة بيانات من 850 فاتورة عربية اصطناعية ممسوحة بدقة 200 نقطة في البوصة."),
    ("h", "المنهجية"),
    ("p", "طبقنا محرك Tesseract للتعرف الضوئي ثم استخرجنا الحقول بقواعد ونموذج CRF، واعتمدنا تقسيم 80/20 للتدريب والاختبار كما في [2]."),
    ("h", "النتائج"),
    ("p", "بلغت دقة استخراج الرقم الضريبي 94.2% وبلغ مقياس F1 لإجمالي الفاتورة 0.88."),
    ("h", "القيود"),
    ("p", "اقتصرت الدراسة على فواتير اصطناعية بخط واحد، ولم تُختبر الفواتير المكتوبة بخط اليد."),
    ("h", "المراجع"),
    ("p", "[1] العتيبي، خالد (2021). استخراج البيانات من المستندات العربية. مجلة المعلوماتية."),
    ("p", "[2] Smith, J. (2019). Information Extraction from Invoices. Journal of Document Analysis."),
]

TRANSLATION_AR = ("تلتزم شركة الأفق بتسليم المشروع في المدينة المنورة بتاريخ 31/12/2027، بقيمة إجمالية قدرها 150,000 ريال سعودي، "
                  "ودفعة مقدمة بنسبة 20%. وفي حال التأخير تطبق غرامة قدرها 500 ريال عن كل يوم تأخير.")

ANSWERS = {
    "note": "Expected values written by the owner on 2026-12-20 for their own test files; these files are synthetic stand-ins.",
    "chat_terms_en": {
        "file": "master_test.pdf",
        "question": "In master_test.pdf, what are the contract duration, start date, end date, probation period, annual leave and notice period?",
        "expect": {"Contract duration": "12 months", "Start date": "1 January 2027", "End date": "31 December 2027",
                   "Probation period": "90 days", "Annual leave": "24", "Notice period": "30 days"},
        "page": 1, "forbid": ["7,500", "9,500", "salary"]},
    "chat_bank_missing": {"file": "master_test.pdf", "question": "What is the bank account number in master_test.pdf?"},
    "contract": {"file": "master_test.pdf",
                 "expect": {"basic_salary": "7,500", "housing": "1,500", "transport": "500", "total_salary": "9,500",
                            "duration": "12", "annual_leave": "24", "probation": "90", "notice": "30", "hours": "8"}},
    "compare": {"a": "contract_v1.docx", "b": "contract_v2.docx",
                "expect": [["7,500", "8,000"], ["9,500", "10,000"], ["24", "30"]]},
    "table": {"file": "expenses.csv",
              "by_city": {"الرياض": 20000, "المدينة المنورة": 12000, "جدة": 11000, "الدمام": 4000}, "total": 47000,
              "riyadh": {"sum": 20000, "count": 4, "avg": 5000}},
    "translation": {"source": TRANSLATION_AR, "must_keep": ["150,000", "20%", "500", "2027", "December", "SAR"],
                    "city_any": ["Madinah", "Medina"]},
    "research": {"research_a.docx": {"objective": "hybrid", "data": "1,200", "method": "reciprocal rank fusion",
                                     "results": "0.91", "limitations": "synthetic", "references": 3},
                 "research_b.docx": {"objective": "التعرف الضوئي", "data": "850", "method": "Tesseract",
                                     "results": "94.2%", "limitations": "اصطناعية", "references": 2}},
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pdf_pages(MASTER, OUT / "master_test.pdf")
    write_docx(emp_contract("7,500", "9,500", "24"), OUT / "contract_v1.docx", rtl=True)
    write_docx(emp_contract("8,000", "10,000", "30"), OUT / "contract_v2.docx", rtl=True)
    with open(OUT / "expenses.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(EXPENSES)
    write_docx(RESEARCH_A, OUT / "research_a.docx", rtl=False)
    write_docx(RESEARCH_B, OUT / "research_b.docx", rtl=True)
    (OUT / "answers.json").write_text(json.dumps(ANSWERS, ensure_ascii=False, indent=1), encoding="utf-8")
    # The owner's city totals, recomputed from the rows with a plain loop (no pandas).
    tot: dict[str, int] = {}
    for city, _, cost in EXPENSES[1:]:
        tot[city] = tot.get(city, 0) + cost
    assert tot == ANSWERS["table"]["by_city"] and sum(tot.values()) == ANSWERS["table"]["total"]
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
