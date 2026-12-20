"""Structured information extraction for Arabic and English business documents.

Rule-based, explainable and fast (no model download): every entity keeps the exact text span,
the page it came from, the rule that found it and a normalised value. Validation is used where
the format allows it, so look-alike numbers are rejected:
  * IBAN: ISO 13616 mod-97 check;  Saudi IBANs are 24 characters.
  * Saudi national / iqama ID: 10 digits starting with 1 or 2, Luhn check digit.
  * Saudi VAT number: 15 digits starting and ending with 3.
  * Dates: Gregorian (numeric and month names, Arabic and English) and Hijri (Umm al-Qura,
    converted with `hijridate`); impossible dates are dropped.
Organisation and person names are found from cue words (شركة / وزارة / Ltd / Dr. ...), so names
without a cue are missed; reports/evaluation.md gives measured precision and recall per type.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import date

from .text import normalize_arabic

# 1:1 digit mapping keeps string offsets valid.
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬", "01234567890123456789.,")


def ascii_digits(text: str) -> str:
    return text.translate(_DIGITS)


VERIFY_LEVELS = ("checksum", "format", "cue", "heuristic")


def verification(rule: str) -> str:
    """How a value was checked, from strongest to weakest: a checksum (IBAN mod-97, Saudi ID Luhn), a strict
    format (VAT, email, phone, a valid calendar date, an amount with its currency), a context cue (a keyword
    such as "سجل تجاري" or "لمدة" before it) or a heuristic (names and places; always review)."""
    if rule.startswith(("iban_mod97", "saudi_id_luhn")):
        return "checksum"
    if rule in ("saudi_vat", "email", "url", "phone", "percent", "amount_currency", "currency_amount") or rule in {r for r, _ in _RX_DATE}:
        return "format"
    if rule.startswith(("cr_", "ref_", "dur_")):
        return "cue"
    return "heuristic"


@dataclass
class Entity:
    type: str
    text: str
    value: str
    page: int
    start: int
    end: int
    rule: str
    context: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


TYPES = ["DATE", "MONEY", "PERCENT", "EMAIL", "PHONE", "IBAN", "NATIONAL_ID", "VAT_NUMBER", "CR_NUMBER",
         "REFERENCE", "ORG", "PERSON", "DURATION", "LOCATION", "URL"]
TYPE_AR = {"DATE": "تاريخ", "MONEY": "مبلغ", "PERCENT": "نسبة", "EMAIL": "بريد إلكتروني", "PHONE": "هاتف",
           "IBAN": "آيبان", "NATIONAL_ID": "هوية وطنية/إقامة", "VAT_NUMBER": "رقم ضريبي", "CR_NUMBER": "سجل تجاري",
           "REFERENCE": "رقم مرجعي", "ORG": "جهة", "PERSON": "شخص", "DURATION": "مدة", "LOCATION": "موقع",
           "URL": "رابط"}

# ------------------------------------------------------------------ dates
AR_MONTHS = {"يناير": 1, "فبراير": 2, "مارس": 3, "ابريل": 4, "أبريل": 4, "إبريل": 4, "مايو": 5, "يونيو": 6,
             "يوليو": 7, "اغسطس": 8, "أغسطس": 8, "سبتمبر": 9, "اكتوبر": 10, "أكتوبر": 10, "نوفمبر": 11,
             "ديسمبر": 12, "كانون الثاني": 1, "شباط": 2, "آذار": 3, "نيسان": 4, "أيار": 5, "حزيران": 6,
             "تموز": 7, "آب": 8, "أيلول": 9, "تشرين الأول": 10, "تشرين الثاني": 11, "كانون الأول": 12}
HIJRI_MONTHS = {"محرم": 1, "صفر": 2, "ربيع الأول": 3, "ربيع الاول": 3, "ربيع الآخر": 4, "ربيع الثاني": 4,
                "ربيع الاخر": 4, "جمادى الأولى": 5, "جمادى الاولى": 5, "جمادى الآخرة": 6, "جمادى الاخرة": 6,
                "جمادى الثانية": 6, "رجب": 7, "شعبان": 8, "رمضان": 9, "شوال": 10, "ذو القعدة": 11,
                "ذي القعدة": 11, "ذو الحجة": 12, "ذي الحجة": 12}
EN_MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                         "september", "october", "november", "december"], start=1)}
EN_MONTHS.update({m[:3]: i for m, i in list(EN_MONTHS.items())})
EN_MONTHS["sept"] = 9


def _alt(words) -> str:
    return "|".join(sorted((re.escape(w) for w in words), key=len, reverse=True))


_HIJRI_MARK = r"(?:\s*(?:هـ|ه\b|هجري(?:ة)?|AH\b))"
_RX_DATE = [
    ("hijri_named", re.compile(rf"\b(\d{{1,2}})\s+({_alt(HIJRI_MONTHS)})\s+(\d{{4}}){_HIJRI_MARK}?")),
    ("ar_named", re.compile(rf"\b(\d{{1,2}})\s+(?:من\s+)?({_alt(AR_MONTHS)})\s*(?:\(\s*\d{{1,2}}\s*\)\s*)?(?:من\s+)?(?:عام\s+|سنة\s+)?(\d{{4}})")),
    ("en_dmy", re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_alt(EN_MONTHS)})\.?,?\s+(\d{{4}})", re.I)),
    ("en_mdy", re.compile(rf"\b({_alt(EN_MONTHS)})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})", re.I)),
    ("iso", re.compile(r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\b(" + _HIJRI_MARK + ")?")),
    ("dmy", re.compile(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})\b(" + _HIJRI_MARK + ")?")),
]


def _hijri_to_iso(y: int, m: int, d: int) -> str | None:
    try:
        from hijridate import Hijri

        return Hijri(y, m, d).to_gregorian().isoformat()
    except Exception:
        return None


def _greg(y: int, m: int, d: int) -> str | None:
    try:
        return date(y, m, d).isoformat()
    except ValueError:
        return None


def _date_value(rule: str, g: tuple) -> tuple[str | None, str]:
    """Return (ISO Gregorian date, calendar) or (None, '') for impossible dates."""
    if rule == "hijri_named":
        y, m, d = int(g[2]), HIJRI_MONTHS[g[1]], int(g[0])
        return _hijri_to_iso(y, m, d), "hijri"
    if rule == "ar_named":
        return _greg(int(g[2]), AR_MONTHS[g[1]], int(g[0])), "gregorian"
    if rule == "en_dmy":
        return _greg(int(g[2]), EN_MONTHS[g[1].lower().rstrip(".")], int(g[0])), "gregorian"
    if rule == "en_mdy":
        return _greg(int(g[2]), EN_MONTHS[g[0].lower().rstrip(".")], int(g[1])), "gregorian"
    if rule == "iso":
        y, m, d, hij = int(g[0]), int(g[1]), int(g[2]), g[3]
    else:
        d, m, y, hij = int(g[0]), int(g[1]), int(g[2]), g[3]
    if hij or 1300 <= y <= 1500:  # Hijri years are 13xx-14xx; Gregorian business dates are 19xx-21xx
        return _hijri_to_iso(y, m, d), "hijri"
    return _greg(y, m, d), "gregorian"


# ------------------------------------------------------------------ money / numbers
CURRENCIES = {
    "SAR": ["ريال سعودي", "ريالات سعودية", "ريالاً سعودياً", "ريالا سعوديا", "ريال", "ريالات", "ريالاً", "ريالا",
            "ر.س", "ر. س", "رس", "﷼", "SAR", "SR", "S.R", "Saudi Riyals", "Saudi Riyal", "riyals", "riyal"],
    "USD": ["دولار أمريكي", "دولار", "دولارات", "USD", "US$", "$", "dollars", "dollar"],
    "EUR": ["يورو", "EUR", "€", "euros", "euro"],
    "AED": ["درهم إماراتي", "درهم", "AED", "dirhams"],
    "GBP": ["جنيه إسترليني", "GBP", "£", "pounds sterling"],
    "KWD": ["دينار كويتي", "KWD"],
    "EGP": ["جنيه مصري", "EGP"],
}
_CUR = {alias: code for code, aliases in CURRENCIES.items() for alias in aliases}
_CUR_RX = _alt(_CUR)
_SCALE = {"ألف": 1e3, "الف": 1e3, "آلاف": 1e3, "الاف": 1e3, "مليون": 1e6, "ملايين": 1e6, "مليار": 1e9,
          "مليارات": 1e9, "thousand": 1e3, "million": 1e6, "billion": 1e9, "k": 1e3, "m": 1e6, "bn": 1e9}
_SCALE_RX = _alt(_SCALE)
_NUM = r"\d{1,3}(?:[,،]\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_RX_MONEY = [
    ("amount_currency", re.compile(rf"(?<![\w.])({_NUM})\s*(?:({_SCALE_RX})\s*)?({_CUR_RX})(?![A-Za-z])", re.I)),
    ("currency_amount", re.compile(rf"(?<![A-Za-z])({_CUR_RX})\s?({_NUM})(?:\s*({_SCALE_RX})\b)?", re.I)),
]
_RX_PERCENT = re.compile(rf"(?<![\w.])({_NUM})\s*(?:%|٪|في\s*المائة|في\s*المئة|بالمائة|بالمئة|percent\b|per\s+cent\b)", re.I)


def _num(s: str) -> float:
    return float(s.replace(",", "").replace("،", ""))


# ------------------------------------------------------------------ identifiers
_RX_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_RX_URL = re.compile(r"\bhttps?://[^\s<>\"')\]]+|\bwww\.[^\s<>\"')\]]+", re.I)
_RX_PHONE = re.compile(r"(?<![\d+])(?:(?:\+|00)?966[\s-]?|0)(?:5\d|1[1-7])(?:[\s-]?\d){7}(?!\d)|(?<![\d])9200(?:[\s-]?\d){5}(?!\d)|(?<![\d+])\+(?!966)\d{1,3}[\s-]?\(?\d{1,4}\)?(?:[\s-]?\d{2,4}){2,4}(?!\d)")
_RX_IBAN = re.compile(r"\b([A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){3,7}(?:\s?[A-Z0-9]{1,4})?)\b")
# OCR often reads the country code of an IBAN wrongly ("$A44..." for "SA44..."). Such candidates are
# corrected and kept only if the corrected value passes the mod-97 check.
_RX_IBAN_OCR = re.compile(r"(?<![A-Za-z0-9])([A-Z$5][A-Z$51]\d{2}(?:\s?[A-Z0-9]{4}){3,7}(?:\s?[A-Z0-9]{1,4})?)(?![A-Za-z0-9])")
_OCR_LETTER = {"$": "S", "5": "S", "1": "I"}
_RX_ID = re.compile(r"(?<!\d)([12]\d{9})(?!\d)")
_RX_VAT = re.compile(r"(?<!\d)(3\d{13}3)(?!\d)")
_RX_CR = re.compile(r"(?:(?:ال)?سجل(?:\s+(?:ال)?تجاري)?|س\.ت|C\.?R\.?|Commercial\s+Registration)(?:\s*(?:رقم|No\.?|Number|#|:))*\s*:?\s*(\d{10})(?!\d)", re.I)
_REF_WORDS_AR = r"(?:فاتورة|الفاتورة|عقد|العقد|أمر\s+شراء|امر\s+شراء|طلب|خطاب|المعاملة|معاملة|القرار|قرار|المناقصة|مناقصة|المنافسة|منافسة|الخطاب|الصادر)"
_RX_REF = [
    ("ref_ar", re.compile(_REF_WORDS_AR + r"\s*(?:رقم|رقمها|رقمه|ذات\s+الرقم)\s*[:#]?\s*\(?([A-Z0-9][A-Z0-9\-/]{2,24}|\d[\d\-/]{2,24})\)?", re.I)),
    ("ref_en", re.compile(r"\b(?:invoice|contract|agreement|purchase\s+order|PO|tender|reference|ref|order|decision|letter)\s*(?:no\.?|number|#|ref\.?)\s*[:#]?\s*([A-Z0-9][A-Z0-9\-/]{2,24})", re.I)),
    ("ref_code", re.compile(r"\b((?:INV|PO|CNT|CTR|TND|REF|RFP|RFQ|SO)[-/]?\d[\d\-/]{2,20})\b")),
]

# ------------------------------------------------------------------ names, places, durations
_ORG_AR = ["شركة", "مؤسسة", "وزارة", "هيئة", "جامعة", "مستشفى", "بنك", "مصرف", "مجموعة", "مركز", "جمعية",
           "صندوق", "أمانة", "امانة", "بلدية", "مجلس", "إدارة", "ادارة", "معهد", "كلية", "مكتب", "الشركة",
           "المؤسسة", "الهيئة", "الوزارة", "الجامعة", "البنك", "المصرف", "المجموعة"]
_ORG_CUES = set(_ORG_AR)
_ORG_STOP = {"إعداد", "اعداد", "تحديد", "تنفيذ", "تقديم", "توريد", "تسليم", "مراجعة", "متابعة", "رفع", "بإعداد",
             "باعداد", "بتحديد", "بتنفيذ", "بتقديم", "بتوريد", "بتسليم", "بمراجعة", "بمتابعة", "الرقم", "رقم", "بمدينة", "بمحافظة", "بمنطقة", "بحي", "فرع", "فرعها", "بالمملكة", "بالرياض", "بجدة", "بالدمام","على", "في", "من", "إلى", "الى", "عن", "مع", "بين", "التي", "الذي", "وذلك", "حيث", "بموجب", "وفق",
             "وفقا", "وفقاً", "لمدة", "بمبلغ", "مقابل", "تاريخ", "بتاريخ", "ويمثلها", "ويمثله", "يمثلها",
             "ويشار", "ومقرها", "ومقره", "عنوانها", "و", "أو", "او", "هو", "هي", "قد", "لا", "كما", "ثم", "بل",
             "يلتزم", "تلتزم", "ويلتزم", "وتلتزم", "يجب", "التالية", "المذكورة", "المذكور", "طرف", "الطرف"}
_ORG_EN_SUFFIX = r"(?:Ltd\.?|Limited|LLC|L\.L\.C\.?|Inc\.?|Corp\.?|Corporation|Co\.|Company|Group|PLC|GmbH|S\.A\.)"
_RX_ORG_EN = [
    ("org_en_suffix", re.compile(r"\b((?:[A-Z][A-Za-z&'\-]+\s+){0,5}[A-Z][A-Za-z&'\-]+(?:,?\s+" + _ORG_EN_SUFFIX + r"){1,2})(?![A-Za-z])")),
    ("org_en_prefix", re.compile(r"\b((?:Ministry|Authority|University|Bank|Council|Commission|Agency|Department|Institute|Hospital|Municipality|Fund)\s+(?:of\s+(?:the\s+)?)?(?:[A-Z][A-Za-z&'\-]+\s?){1,5})")),
]
_TITLES_AR = ["السيد", "السيدة", "الأستاذ", "الاستاذ", "الأستاذة", "الدكتور", "الدكتورة", "د.", "المهندس", "المهندسة",
              "م.", "الشيخ", "معالي", "سعادة", "سمو", "صاحب السمو", "أ.", "أ.د.", "الأخ", "الأخت", "المكرم"]
_RX_PERSON_EN = re.compile(r"\b(?:Mr|Mrs|Ms|Miss|Dr|Eng|Prof|Sir|Sheikh|H\.E)\.?\s+((?:[A-Z][a-z'\-]+\s?){1,4})")
_AR_WORD = r"[ء-ي٠-٩]+"
_NAME_STOP = _ORG_STOP | {"المحترم", "المحترمة", "حفظه", "حفظها", "الله", "رئيس", "مدير", "مديرة", "المدير",
                         "بصفته", "بصفتها", "نائب", "عضو", "الرئيس", "التنفيذي", "العام", "وكيل"}
SAUDI_CITIES = ["الرياض", "جدة", "مكة المكرمة", "مكة", "المدينة المنورة", "الدمام", "الخبر", "الظهران", "الطائف",
                "تبوك", "أبها", "ابها", "بريدة", "حائل", "جازان", "نجران", "الجبيل", "ينبع", "الأحساء", "الاحساء",
                "القطيف", "خميس مشيط", "الباحة", "عرعر", "سكاكا", "القصيم", "نيوم", "العلا", "Riyadh", "Jeddah",
                "Makkah", "Mecca", "Madinah", "Medina", "Dammam", "Khobar", "Dhahran", "Taif", "Tabuk", "Abha",
                "Jubail", "Yanbu", "NEOM", "AlUla"]
COUNTRIES = ["المملكة العربية السعودية", "السعودية", "الإمارات", "الامارات", "قطر", "الكويت", "البحرين", "عمان",
             "مصر", "الأردن", "الاردن", "Saudi Arabia", "KSA", "United Arab Emirates", "UAE", "Qatar", "Kuwait",
             "Bahrain", "Oman", "Egypt", "Jordan", "United States", "USA", "United Kingdom", "UK"]
_RX_LOC = re.compile(r"(?<![A-Za-zء-ي])(" + _alt(SAUDI_CITIES + COUNTRIES) + r")(?![A-Za-zء-ي])")
_UNITS_AR = {"يوم": "day", "أيام": "day", "ايام": "day", "يوماً": "day", "يوما": "day", "أسبوع": "week", "اسبوع": "week",
             "أسابيع": "week", "اسابيع": "week", "شهر": "month", "أشهر": "month", "اشهر": "month", "شهور": "month",
             "شهراً": "month", "شهرا": "month", "سنة": "year", "سنوات": "year", "عام": "year", "أعوام": "year",
             "اعوام": "year", "سنتين": "year2", "عامين": "year2", "شهرين": "month2", "يومين": "day2", "أسبوعين": "week2",
             "اسبوعين": "week2"}
_AR_NUMBER_WORDS = {"واحد": 1, "واحدة": 1, "اثنين": 2, "اثنان": 2, "ثلاث": 3, "ثلاثة": 3, "أربع": 4, "اربع": 4,
                    "أربعة": 4, "اربعة": 4, "خمس": 5, "خمسة": 5, "ست": 6, "ستة": 6, "سبع": 7, "سبعة": 7, "ثمان": 8,
                    "ثمانية": 8, "تسع": 9, "تسعة": 9, "عشر": 10, "عشرة": 10, "عشرين": 20, "ثلاثين": 30, "ستين": 60,
                    "تسعين": 90}
_RX_DUR = [
    ("dur_ar", re.compile(r"(?:لمدة|مدة|مدته|مدتها|خلال|غضون|بعد|قبل|ومدته|ومدتها)\s*(?:(?:هذا\s+)?(?:العقد|الاتفاقية|الضمان)\s*(?:هي\s*)?)?(?:\(\s*)?(\d+|" + _alt(_AR_NUMBER_WORDS) + r")?\s*(?:\)\s*)?(" + _alt(_UNITS_AR) + r")(?![ء-ي])")),
    ("dur_en2", re.compile(r"\b(?:is|are|to|giving(?:\s+the\s+other\s+party)?)\s+\(?(\d+)\)?\s*(?:paid\s+|calendar\s+|working\s+|business\s+)?(days?|weeks?|months?|years?)\b", re.I)),  # noqa: E501
    ("dur_en", re.compile(r"\b(?:for\s+a\s+(?:period|term)\s+of|period\s+of|term\s+of|(?:term|duration|period)\s*:|within|after|before|for)\s*(?:\w+\s+)?\(?(\d+)\)?\s*(?:calendar\s+|working\s+|business\s+)?(days?|weeks?|months?|years?)\b", re.I)),
]


def _luhn_ok(num: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(num)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def iban_ok(iban: str) -> bool:
    s = iban.replace(" ", "").upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{10,30}", s):
        return False
    if s.startswith("SA") and len(s) != 24:
        return False
    rearranged = s[4:] + s[:4]
    digits = "".join(str(int(c, 36)) for c in rearranged)
    return int(digits) % 97 == 1


def _ctx(text: str, s: int, e: int, w: int = 60) -> str:
    return text[max(0, s - w):e + w].replace("\n", " ").strip()


def _trim_name(words: list[str], stop: set[str], max_words: int) -> list[str]:
    out = []
    for i, w in enumerate(words):
        w2 = w.strip("،,.:;()«»\"'")
        if i and w2.startswith("و") and w2[1:] in _ORG_CUES:  # "...المحدودة ووزارة" starts a second name
            break
        if not w2 or w2 in stop or normalize_arabic(w2) in {normalize_arabic(x) for x in stop} or w2.isdigit():
            break
        out.append(w2)
        if len(out) >= max_words:
            break
    return out


def extract_entities(text: str, page: int = 1) -> list[Entity]:
    """Find entities in one page of text. Overlapping matches keep the longer/more specific one."""
    raw = text
    t = ascii_digits(text)
    found: list[Entity] = []

    def add(typ: str, s: int, e: int, value: str, rule: str) -> None:
        found.append(Entity(typ, raw[s:e].strip(), value, page, s, e, rule, _ctx(raw, s, e)))

    for rule, rx in _RX_DATE:
        for m in rx.finditer(t):
            iso, cal = _date_value(rule, m.groups())
            if iso:
                add("DATE", m.start(), m.end(), f"{iso} ({cal})" if cal == "hijri" else iso, rule)
    for rule, rx in _RX_MONEY:
        for m in rx.finditer(t):
            if rule == "amount_currency":
                amt, scale, cur = m.group(1), m.group(2), m.group(3)
            else:
                cur, amt, scale = m.group(1), m.group(2), m.group(3)
            code = _CUR.get(cur) or _CUR.get(cur.upper()) or next((c for a, c in _CUR.items() if a.lower() == cur.lower()), "?")
            val = _num(amt) * (_SCALE.get((scale or "").lower(), 1.0) if scale else 1.0)
            add("MONEY", m.start(), m.end(), f"{val:,.2f} {code}", rule)
    for m in _RX_PERCENT.finditer(t):
        add("PERCENT", m.start(), m.end(), f"{_num(m.group(1))}%", "percent")
    for m in _RX_EMAIL.finditer(t):
        add("EMAIL", m.start(), m.end(), m.group(0).lower(), "email")
    for m in _RX_URL.finditer(t):
        add("URL", m.start(), m.end(), m.group(0).rstrip(".,;"), "url")
    for m in _RX_PHONE.finditer(t):
        digits = re.sub(r"\D", "", m.group(0))
        if 9 <= len(digits) <= 15:
            add("PHONE", m.start(), m.end(), digits, "phone")
    for m in _RX_IBAN.finditer(t):
        if iban_ok(m.group(1)):
            add("IBAN", m.start(1), m.end(1), m.group(1).replace(" ", "").upper(), "iban_mod97")
    for m in _RX_IBAN_OCR.finditer(t):
        head = m.group(1)[:2]
        if head.isalpha() or not any(c.isalpha() or c == "$" for c in head):
            continue  # already handled above, or no sign that this is a country code
        fixed = "".join(_OCR_LETTER.get(c, c) for c in head) + m.group(1)[2:].replace(" ", "").upper()
        if iban_ok(fixed):
            add("IBAN", m.start(1), m.end(1), fixed, "iban_mod97_ocr")
    for m in _RX_ID.finditer(t):
        if _luhn_ok(m.group(1)):
            add("NATIONAL_ID", m.start(1), m.end(1), m.group(1), "saudi_id_luhn")
    for m in _RX_VAT.finditer(t):
        add("VAT_NUMBER", m.start(1), m.end(1), m.group(1), "saudi_vat")
    for m in _RX_CR.finditer(t):
        add("CR_NUMBER", m.start(1), m.end(1), m.group(1), "cr_keyword")
    for rule, rx in _RX_REF:
        for m in rx.finditer(t):
            g = m.group(1).strip("-/")
            if len(g) >= 3 and not re.fullmatch(r"\d{4}", g):  # a bare year is not a reference
                add("REFERENCE", m.start(1), m.start(1) + len(g), g, rule)
    # Organisations (Arabic): cue word + up to 5 following words, stopping at function words.
    # The name is read with a look-ahead so one match never swallows the next cue word.
    for m in re.finditer(r"(?<![ء-ي])[وبل]?(" + _alt(_ORG_AR) + r")(?=[ \t]+((?:" + _AR_WORD + r"[ \t]*){1,6}))", t):
        words = _trim_name(m.group(2).split(), _ORG_STOP, 5)
        if words and not (len(words) == 1 and words[0] in {"العربية", "السعودية", "المحدودة"}):
            end = t.find(words[-1], m.start(2)) + len(words[-1])
            add("ORG", m.start(1), end, f"{m.group(1)} {' '.join(words)}", "org_ar_cue")
    for rule, rx in _RX_ORG_EN:
        for m in rx.finditer(t):
            add("ORG", m.start(1), m.end(1), m.group(1).strip(" ,"), rule)
    for m in re.finditer(r"(?<![ء-ي])(?:[وب](?=ال))?(" + _alt(_TITLES_AR) + r")[ \t]*/?[ \t]*((?:" + _AR_WORD + r"[ \t]*){1,5})", t):
        words = _trim_name(m.group(2).split(), _NAME_STOP, 4)
        if len(words) >= 2 or (words and m.group(1) in {"د.", "م.", "أ."}):
            name = " ".join(words)
            s = m.start(1)
            e = t.find(words[-1], m.start(2)) + len(words[-1])
            add("PERSON", s, e, name, "person_ar_title")
    for m in _RX_PERSON_EN.finditer(t):
        name = " ".join(m.group(1).split())  # a name broken over two lines is one name
        if name.split()[0] not in {"The", "This"}:
            add("PERSON", m.start(), m.start(1) + len(name), name, "person_en_title")
    for m in _RX_LOC.finditer(t):
        add("LOCATION", m.start(1), m.end(1), m.group(1), "gazetteer")
    for rule, rx in _RX_DUR:
        for m in rx.finditer(t):
            n_raw, unit = m.group(1), m.group(2)
            if rule == "dur_en2" and any(f.type == "DURATION" and f.start <= m.start(1) < f.end for f in found):
                continue
            if rule == "dur_ar":
                u = _UNITS_AR[unit]
                n = 2 if u.endswith("2") else (int(n_raw) if n_raw and n_raw.isdigit() else _AR_NUMBER_WORDS.get(n_raw or "", 1))
                u = u.rstrip("2")
            else:
                n, u = int(n_raw), unit.lower().rstrip("s")
            add("DURATION", m.start(), m.end(), f"{n} {u}{'s' if n != 1 else ''}", rule)
    return _resolve(found)


_PRIORITY = {"IBAN": 9, "VAT_NUMBER": 8, "NATIONAL_ID": 8, "CR_NUMBER": 8, "EMAIL": 9, "URL": 9, "DATE": 7,
             "MONEY": 7, "PERCENT": 6, "PHONE": 6, "REFERENCE": 5, "DURATION": 5, "ORG": 4, "PERSON": 4,
             "LOCATION": 3}


def _resolve(ents: list[Entity]) -> list[Entity]:
    """Remove overlaps: keep the higher-priority type, then the longer span."""
    ents.sort(key=lambda e: (-_PRIORITY[e.type], -(e.end - e.start), e.start))
    kept: list[Entity] = []
    for e in ents:
        clash = False
        for k in kept:
            if e.start < k.end and k.start < e.end:
                # A location inside an organisation name ("جامعة الملك سعود في الرياض") stays separate only if outside.
                clash = True
                break
        if not clash:
            kept.append(e)
    kept.sort(key=lambda e: (e.page, e.start))
    return kept


def extract_document(doc) -> list[Entity]:
    out: list[Entity] = []
    for p in doc.pages:
        out.extend(extract_entities(p.text, p.number))
    return out


def summarise(ents: list[Entity]) -> dict[str, list[tuple[str, int, list[int]]]]:
    """Distinct values per type with counts and pages, for display."""
    agg: dict[str, dict[str, tuple[int, set[int]]]] = {}
    for e in ents:
        d = agg.setdefault(e.type, {})
        n, pages = d.get(e.value, (0, set()))
        pages.add(e.page)
        d[e.value] = (n + 1, pages)
    return {t: sorted(((v, n, sorted(p)) for v, (n, p) in d.items()), key=lambda x: -x[1]) for t, d in agg.items()}


# Bilingual cues that say what an amount, duration or rate is for; two values are the same entity only
# when they share the cue (or, with no cue, stand on the same page). Equal values alone prove nothing.
_ROLE_CUES = [
    ("basic", r"basic|أساسي|اساسي"), ("housing", r"housing|سكن"), ("transport", r"transport|نقل|مواصلات"),
    ("total", r"\btotal|إجمالي|اجمالي|مجموع"), ("probation", r"probation|تجرب"),
    ("leave", r"leave|vacation|إجاز|اجاز"), ("notice", r"notice|إشعار|اشعار|إخطار"),
    ("duration", r"duration|term of|مدة (?:هذا )?ال(?:عقد|اتفاقي)"), ("advance", r"advance|مقدم"),
    ("penalty", r"penalt|delay|غرام|تأخير"), ("vat", r"\bvat\b|ضريب"),
]


def entity_role(e: Entity) -> str | None:
    """The cue closest before the value in its context, or None."""
    ctx = e.context or ""
    txt = " ".join((e.text or "").split())
    target = min(e.start, 60)  # where the value starts in its context window (see _ctx)
    hits = [m.start() for m in re.finditer(re.escape(txt), ctx)] if txt else []
    i = min(hits, key=lambda h: abs(h - target)) if hits else -1
    d = re.search(r"\d", txt)
    before = (ctx[:i + (d.start() if d else 0)] if i >= 0 else ctx)[-60:].lower()
    best, pos = None, -1
    for role, rx in _ROLE_CUES:
        for m in re.finditer(rx, before, re.I):
            if m.start() > pos:
                best, pos = role, m.start()
    if best is None and i >= 0:  # "24 paid days of annual leave", "30 days written notice"
        after = ctx[i + len(txt):i + len(txt) + 30].lower()
        first = [(m.start(), role) for role, rx in _ROLE_CUES if (m := re.search(rx, after, re.I))]
        best = min(first)[1] if first else None
    return best


def merge_key(e: Entity) -> tuple:
    """Key under which duplicates (e.g. the Arabic and English sentence of a bilingual contract) merge."""
    if e.type in ("MONEY", "DURATION", "PERCENT", "DATE"):
        r = entity_role(e)
        return (e.type, e.value, r) if r else (e.type, e.value, None, e.page)
    return (e.type, e.value)
