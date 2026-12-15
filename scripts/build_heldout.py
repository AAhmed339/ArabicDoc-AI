"""Build the held-out business test set (data/heldout/).

These five documents and the questions in data/heldout/questions.json were written after the v2.1
changes and before the system was run on them, and were not used to tune anything. Companies, people,
numbers and identifiers are invented; VAT, CR and IBAN values only have a valid format/check digit.

    python scripts/build_heldout.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_business_samples import make_docx, paper_pdf  # noqa: E402

OUT = ROOT / "data" / "heldout"


def iban(bank: str, account: str) -> str:
    digits = "".join(str(int(c, 36)) for c in bank + account + "SA00")
    return f"SA{98 - int(digits) % 97:02d}{bank}{account}"


def purchase_order() -> list[tuple[str, list[str]]]:
    return [
        ("بيانات أمر الشراء", [
            "رقم أمر الشراء: PO-2026-0391، تاريخ الإصدار 12 يناير 2026.",
            "المشتري: مستشفى الواحة التخصصي، الرياض.",
            "المورد: شركة نخيل الشرق للتجهيزات الطبية، الرقم الضريبي للمورد 310245678900003، "
            "والسجل التجاري 2050112233.",
        ]),
        ("الأصناف المطلوبة", [
            "أجهزة مراقبة العلامات الحيوية: 24 جهازًا بسعر 9,800 ريال للجهاز.",
            "أسرّة عناية مركزة كهربائية: 10 أسرّة بسعر 18,340 ريال للسرير.",
            "إجمالي قيمة أمر الشراء 418,600 ريال شاملة ضريبة القيمة المضافة.",
        ]),
        ("التسليم والدفع", [
            "يلتزم المورد بالتسليم خلال 45 يومًا من تاريخ اعتماد أمر الشراء إلى مستودع المستشفى.",
            "تُدفع القيمة على دفعتين: 30% عند التوقيع و70% بعد التركيب والاختبار.",
            "تشمل الضمان سنتين على جميع الأجهزة من تاريخ التركيب.",
        ]),
    ]


def lease() -> list[tuple[str, list[str]]]:
    return [
        ("الأطراف", [
            "المؤجر: شركة ساحل الريادة العقارية، سجل تجاري رقم 1010654321، ومقرها جدة.",
            "المستأجر: مؤسسة قمم للاستشارات الإدارية.",
        ]),
        ("العين المؤجرة والمدة", [
            "مكتب إداري بمساحة 180 مترًا مربعًا في الدور الرابع من برج الساحل، حي الشاطئ.",
            "مدة العقد ثلاث (3) سنوات تبدأ من 1 مارس 2026 وتنتهي في 28 فبراير 2029.",
        ]),
        ("الأجرة والتأمين", [
            "الإيجار السنوي 240,000 ريال تُدفع على أقساط ربع سنوية مقدمًا.",
            "يدفع المستأجر مبلغ تأمين قدره 20,000 ريال يُسترد عند انتهاء العقد بعد خصم أي أضرار.",
            "لا يجوز للمستأجر التأجير من الباطن دون موافقة كتابية من المؤجر.",
        ]),
    ]


def offer_letter() -> list[tuple[str, list[str]]]:
    return [
        ("Offer of employment", [
            "Cedarline Logistics is pleased to offer Omar Haddad the position of Senior Data Analyst "
            "in the Dammam office.",
            "The employment starts on 1 February 2026.",
        ]),
        ("Compensation", [
            "The monthly basic salary is SAR 18,500, with a housing allowance of 25% of the basic salary "
            "and a transport allowance of SAR 1,200 per month.",
            "Medical insurance covers the employee, the spouse and up to three children.",
        ]),
        ("Terms", [
            "The probation period is 90 days from the start date.",
            "The employee is entitled to 30 days of paid annual leave per year.",
            "Either party may end the contract after probation with 60 days written notice.",
        ]),
    ]


def bank_letter(acct_iban: str) -> list[tuple[str, list[str]]]:
    return [
        ("Account confirmation letter", [
            "Gulfstone Bank confirms that Tamarisk Foods Trading Co. holds a current account in Saudi riyals "
            "with the bank since 4 June 2019.",
            f"Account IBAN: {acct_iban}. Branch: Al Khobar Corniche.",
            "The company's VAT registration number on file is 302118765400003.",
        ]),
        ("Purpose", [
            "This letter is issued at the customer's request for supplier registration purposes only and "
            "carries no liability for the bank.",
            "The letter is valid for 90 days from 20 October 2025.",
        ]),
    ]


MAINTENANCE = """تقرير الصيانة الربعي - مصنع الريان للبلاستيك
الفترة: الربع الثالث 2025

ملخص الأعطال
سُجل خلال الربع 14 عطلًا في خطوط الإنتاج، منها 9 أعطال في آلات الحقن و5 في السيور الناقلة.
بلغ متوسط زمن الإصلاح 3.2 ساعة لكل عطل، مقابل 4.1 ساعة في الربع السابق.

التوصيات
استبدال محامل آلة الحقن رقم 3 قبل نهاية نوفمبر.
تدريب فريق الوردية الليلية على إجراءات الإيقاف الآمن.

للتواصل
فريق الصيانة: maintenance@alrayyan-plastics.example
هاتف الطوارئ: 0138471122
"""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    make_docx(purchase_order(), OUT / "purchase_order_ar.docx", rtl=True, title="أمر شراء أجهزة طبية")
    paper_pdf(lease(), OUT / "office_lease_ar.pdf", "عقد إيجار مكتب")
    make_docx(offer_letter(), OUT / "offer_letter_en.docx", rtl=False, title="Offer Letter")
    paper_pdf(bank_letter(iban("80", "000123456789012345")), OUT / "bank_letter_en.pdf", "Gulfstone Bank")
    (OUT / "maintenance_report_ar.txt").write_text(MAINTENANCE, encoding="utf-8")
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
