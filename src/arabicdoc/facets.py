"""Direct answers to questions that ask for one or more contract facts.

"What are the contract duration, start date, end date, probation period, annual leave and notice period?"
asks for six separate values. Each asked item (a facet) is detected in the question, then looked up on its
own in the document: the sentence that states it (its cue) and the value of the right kind inside that
sentence (a duration, a date, a number of days, an amount). The answer is one line per facet in the
question's language, each with its source, and the facets the document does not state are named. Nothing is
inferred: a value is shown only if it is written in a sentence that carries the facet's cue.

In a bilingual document the same clause exists in Arabic and English; the sentence in the question's language
is preferred, so the answer does not repeat the clause twice.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .text import split_sentences

_AR = re.compile(r"[\u0600-\u06ff]")
_AR_MONTHS = "يناير|فبراير|مارس|أبريل|ابريل|مايو|يونيو|يوليو|أغسطس|اغسطس|سبتمبر|أكتوبر|اكتوبر|نوفمبر|ديسمبر"
_EN_MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
_DATE = re.compile(rf"\b\d{{1,2}}\s+(?:{_EN_MONTHS})\s+\d{{4}}\b|\d{{1,2}}\s+(?:{_AR_MONTHS})\s+\d{{4}}"
                   rf"|\b(?:{_EN_MONTHS})\s+\d{{1,2}},\s*\d{{4}}\b|\b\d{{1,2}}/\d{{1,2}}/\d{{4}}\b|\b\d{{4}}-\d{{2}}-\d{{2}}\b", re.I)  # noqa: E501
_UNIT_EN = r"(?:calendar\s+|working\s+|paid\s+|business\s+)?(?:days?|weeks?|months?|years?)"
_UNIT_AR = r"(?:يوم(?:اً|ا)?|أيام|ايام|شهر(?:اً|ا)?|أشهر|اشهر|شهور|سن(?:ة|ه|وات)|أسبوع(?:اً|ا)?|أسابيع|عام(?:اً|ا)?|أعوام)"
_DUR = re.compile(rf"\(?\b\d+\)?\s*{_UNIT_EN}\b|\(?\d+\)?\s*{_UNIT_AR}", re.I)
_MONEY = re.compile(r"(?:SAR|SR|USD|US\$|EUR|ر\.س|\$|€)\s*\d[\d,٬.]*\d|\d[\d,٬.]*\d\s*(?:ريال(?:اً|ا)?(?:\s+سعودي(?:اً|ا)?)?|ر\.س|SAR|SR|Saudi\s+riyals?|riyals?|USD|EUR|دولار(?:اً|ا)?(?:\s+أمريكي(?:اً|ا)?)?|يورو)", re.I)  # noqa: E501
_PAYDAY = re.compile(r"\b(?:on\s+)?the\s+\d{1,2}(?:st|nd|rd|th)\s+(?:day\s+)?of\s+(?:each|every)\s+(?:\w+\s+)?month|\b(?:last|first)\s+(?:working\s+)?day\s+of\s+(?:each|every|the)\s+(?:\w+\s+)?month"  # noqa: E501
                     r"|(?:في\s+)?(?:ال)?يوم\s+(?:ال)?\d{1,2}\s+من\s+كل\s+شهر(?:\s+\S+)?|(?:في\s+)?(?:آخر|اخر|أول|اول)\s+يوم\s+(?:عمل\s+)?من\s+كل\s+شهر(?:\s+\S+)?", re.I)  # noqa: E501
_HOURS = re.compile(r"\b\d+\s+hours?\s+(?:per|a|each)\s+(?:day|week)(?:\s*,\s*\d+\s+days?\s+(?:per|a|each)\s+week)?"
                    r"|\d+\s+ساعات?\s+(?:يومياً|يوميا|في\s+اليوم)(?:\s*[،,]\s*\d+\s+أيام\s+(?:في|ب)\s*الأسبوع)?", re.I)

# Facet: (code, question cue, sentence cue, value pattern, labels ar/en). Order = answer order.
_START_Q = r"تاريخ\s+(?:ال)?(?:بد[اء]ي(?:[ةه]|ت)|بدء|سريان|مباشر[ةه])|(?:ال)?بداي[ةه]|متى\s+(?:ت|ي)بدأ|\bstart(?:ing)?\s+date|\bcommencement|\beffective\s+date|\bwhen\s+does\b.*\b(?:start|begin)"  # noqa: E501
_END_Q = r"تاريخ\s+(?:ال)?(?:انتهاء|نهاي(?:[ةه]|ت))|(?:ال)?نهاي(?:[ةه]|ت)|(?:ال)?انتهاء|متى\s+(?:ت|ي)نته[يى]|\bend(?:ing)?\s+date|\bexpir\w*|\bwhen\s+does\b.*\b(?:end|expire)"  # noqa: E501
# The value of a contract, agreement or purchase order ("إجمالي قيمة أمر الشراء", "total contract value").
_DOC_AR = r"(?:عقد|اتفاقي[ةه]|[أا]مر\s+(?:ال)?شراء|طلب\s+(?:ال)?شراء)"
_VALUE_RX = (rf"قيم[ةه]\s+(?:ال)?{_DOC_AR}|(?:ال)?قيم[ةه]\s+(?:ال)?[إا]جمالي[ةه]\s+(?:ل|في\s+)?(?:ال)?{_DOC_AR}"
             r"|\b(?:contract|agreement|order|total)\s+value|\bvalue\s+of\s+(?:the\s+|this\s+)?(?:contract|agreement|purchase\s+order|order)"
             r"|\bpurchase\s+order\s+(?:total|amount)")
FACETS = [
    ("duration", r"مد[ةه]\s+(?:هذا\s+)?(?:ال)?(?:عقد|اتفاقي[ةه])|\b(?:contract|agreement)\s+(?:duration|term|length)|\b(?:duration|term|length)\s+of\s+(?:the\s+|this\s+)?(?:contract|agreement)|\bhow\s+long\s+(?:is|does)\s+the\s+(?:contract|agreement)",  # noqa: E501
     r"مد[ةه]\s+(?:هذا\s+)?(?:ال)?(?:عقد|اتفاقي[ةه])|\b(?:duration|term)\s+of\s+(?:this\s+|the\s+)?(?:contract|agreement)|\b(?:contract|agreement)\s+(?:shall\s+)?(?:run|last)s?\s+for",
     "dur", ("مدة العقد", "Contract duration")),
    ("start_date", _START_Q, r"تبدأ|يبدأ|بداي[ةه]|بدء|اعتبار[اً]*\s+من|يسري|تسري|\bstart\w*|\bcommenc\w*|\beffective|\bbegin\w*", "date",  # noqa: E501
     ("تاريخ البداية", "Start date")),
    ("end_date", _END_Q, r"تنته[يى]|ينته[يى]|انتهاء|نهاي(?:[ةه]|ت)|\bend\w*|\bexpir\w*|\buntil\b", "date", ("تاريخ النهاية", "End date")),  # noqa: E501
    ("probation", r"تجرب|\bprobation", r"تجرب|\bprobation", "dur", ("فترة التجربة", "Probation period")),
    ("annual_leave", r"إجاز|اجاز|\b(?:annual\s+)?leave\b|\bvacation", r"إجاز[ةه]\s+سنوي|\bannual\s+leave|\bpaid\s+leave|\bvacation",  # noqa: E501
     "dur", ("الإجازة السنوية", "Annual leave")),
    ("notice", r"إشعار|اشعار|إخطار|إنذار|\bnotice", r"إشعار|إخطار|\bnotice", "dur", ("مدة الإشعار", "Notice period")),
    ("working_hours", r"ساعات\s+(?:ال)?عمل|دوام|\bworking\s+hours|\bwork(?:ing)?\s+hours|\bhours\s+of\s+work", r"ساعات|\bhours?\b",  # noqa: E501
     "hours", ("ساعات العمل", "Working hours")),
    ("pay_day", r"(?:which|what)\s+day\b.*\b(?:paid|salary|wages?|pay)|\bpay\s*day|\bwhen\s+is\s+the\s+salary\s+paid|(?:موعد|يوم|تاريخ)\s+(?:صرف|دفع|إيداع|ايداع)\s+(?:ال)?(?:راتب|رواتب|أجر|اجر)|متى\s+(?:ي|ت)(?:صرف|دفع|ودع)\s+(?:ال)?(?:راتب|أجر|اجر)",  # noqa: E501
     r"\b(?:paid|payable|pay|deposited|transferred)\b|(?:ي|ت)(?:صرف|دفع|ودع)|صرف|إيداع|ايداع", "payday",
     ("موعد صرف الراتب", "Salary payment day")),
    ("amount_due", r"(?:ال)?(?:إجمالي|اجمالي|مبلغ|المبلغ)\s+(?:ال)?مستحق|المستحق\s+(?:للدفع|سداده)|\b(?:total|amount|balance)\s+(?:due|payable)|\bgrand\s+total",  # noqa: E501
     r"(?:ال)?(?:إجمالي|اجمالي|مبلغ|المبلغ)\s+(?:ال)?مستحق|المستحق\s+(?:للدفع|سداده)|\b(?:total|amount|balance)\s+(?:due|payable)|\bgrand\s+total",  # noqa: E501
     "money", ("الإجمالي المستحق", "Amount due")),
    ("contract_value", _VALUE_RX, _VALUE_RX, "money", ("القيمة الإجمالية", "Total value")),
    ("rent", r"(?:ال)?[إا]يجار\s+(?:ال)?سنوي|(?:ال)?[أا]جر[ةه]\s+(?:ال)?سنوي[ةه]|قيم[ةه]\s+(?:ال)?[إا]يجار|\b(?:annual|yearly|monthly)\s+rent|\brent\s+(?:amount|value)|\bhow\s+much\s+is\s+the\s+rent",  # noqa: E501
     r"(?:ال)?[إا]يجار|(?:ال)?[أا]جر[ةه]|\brent\b", "money", ("الإيجار", "Rent")),
    ("deposit", r"مبلغ\s+(?:ال)?تأمين|(?:ال)?تأمين\s+(?:ال)?نقدي|\b(?:security\s+)?deposit", r"تأمين|\bdeposit",
     "money", ("مبلغ التأمين", "Security deposit")),
]
# Parties asked by role ("من هو المستأجر؟", "Who is the employer?"): the name written after the role.
_ROLES = [("tenant", "مستأجر", "tenant|lessee", ("المستأجر", "Tenant")),
          ("landlord", "مؤجر", "landlord|lessor", ("المؤجر", "Landlord")),
          ("employer", r"صاحب\s+(?:ال)?عمل", "employer", ("صاحب العمل", "Employer")),
          ("employee", "موظف|عامل", "employee", ("الموظف", "Employee")),
          ("buyer", r"مشتري|(?:ال)?طرف\s+(?:ال)?[أا]ول", "buyer|purchaser", ("المشتري", "Buyer")),
          ("supplier", "مورد|بائع", "supplier|vendor|seller", ("المورد", "Supplier"))]
for _code, _ar, _en, _lab in _ROLES:
    FACETS.append((f"party_{_code}", rf"(?:من\s+(?:هو|هي)\s+|ما\s+اسم\s+)(?:ال)?(?:{_ar})\b|\bwho\s+is\s+the\s+(?:{_en})\b|\bname\s+of\s+the\s+(?:{_en})\b",  # noqa: E501
                   rf"(?:ال)?(?:{_ar})\s*[:：]|\((?:the\s+)?(?:{_en})\)|\b(?:the\s+)?(?:{_en})\s*:", "party", _lab))
_FACETS = [(c, re.compile(q, re.I), re.compile(s, re.I), kind, lab) for c, q, s, kind, lab in FACETS]
_START_RX = re.compile(FACETS[1][2], re.I)
_END_RX = re.compile(FACETS[2][2], re.I)
_FACET_LABEL = {c: lab for c, *_, lab in FACETS}

# Values written in one language, shown in the other (labels are translated; numbers never change).
_EN_AR_UNITS = [(r"\bpaid days?\b", "يوماً مدفوعة"), (r"\bworking days?\b", "يوم عمل"), (r"\bdays?\b", "يوماً"),
                (r"\bweeks?\b", "أسابيع"), (r"\bmonths?\b", "شهراً"), (r"\byears?\b", "سنوات"),
                (r"\bhours? per day\b", "ساعات يومياً"), (r"\bdays? per week\b", "أيام في الأسبوع")]
_AR_EN_UNITS = [(r"يوماً مدفوعة|يوما مدفوعة", "paid days"), (r"يوم(?:اً|ا)?|أيام|ايام", "days"),
                (r"شهر(?:اً|ا)?|أشهر|اشهر|شهور", "months"), (r"سن(?:ة|ه|وات)|عام(?:اً|ا)?|أعوام", "years"),
                (r"أسبوع(?:اً|ا)?|أسابيع", "weeks"), (r"ساعات\s+(?:يومياً|يوميا|في\s+اليوم)", "hours per day"),
                (r"في\s+الأسبوع", "per week")]
_MONTHS_EN = _EN_MONTHS.split("|")
_MONTHS_AR = ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"]  # noqa: E501


def localize(value: str, lang: str) -> str:
    """Write a duration or a date in the answer's language without touching its numbers."""
    v = re.sub(r"\(\s*(\d+)\s*\)", r"\1", value.strip())
    is_ar = bool(_AR.search(v))
    pd_ = re.search(r"(\d{1,2})(?:st|nd|rd|th)\s+(?:day\s+)?of\s+(?:each|every)\s+(\w+\s+)?month|\b(last|first)\b.*\bmonth", v, re.I)  # noqa: E501
    if lang == "ar" and not is_ar and pd_:  # salary payment day
        greg = " ميلادي" if pd_.group(2) and "gregorian" in pd_.group(2).lower() else ""
        if pd_.group(1):
            return f"اليوم {pd_.group(1)} من كل شهر{greg}"
        return ("آخر" if pd_.group(3).lower() == "last" else "أول") + " يوم من كل شهر"
    pa = re.search(r"يوم\s+(?:ال)?(\d{1,2})\s+من\s+كل\s+شهر", v)
    if lang == "en" and pa:
        n = int(pa.group(1))
        suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
        return f"the {n}{suf} day of each month"
    if lang == "ar" and not is_ar:
        for i, m in enumerate(_MONTHS_EN):
            v = re.sub(rf"\b{m}\b", _MONTHS_AR[i], v, flags=re.I)
        for rx, rep in _EN_AR_UNITS:
            v = re.sub(rx, rep, v, flags=re.I)
        v = v.replace(", ", "، ")
    elif lang == "en" and is_ar:
        for i, m in enumerate(_MONTHS_AR):
            v = v.replace(m, _MONTHS_EN[i])
        v = v.replace("ابريل", "April").replace("اغسطس", "August").replace("اكتوبر", "October")
        for rx, rep in _AR_EN_UNITS:
            v = re.sub(rx, rep, v)
        v = v.replace("،", ",")
    return re.sub(r"\(\s*(\d+)\s*\)", r"\1", v)


def question_facets(question: str) -> list[str]:
    """Contract facts a question asks for, in answer order ('duration', 'start_date', ...)."""
    q = question
    out = [c for c, qrx, *_ in _FACETS if qrx.search(q)]
    # "the start and end dates" / "تاريخ البداية والنهاية": both.
    if re.search(r"\bstart\s+and\s+end\s+dates?\b|تاريخ\s+(?:ال)?بداي[ةه]\s+و\s*(?:ال)?نهاي(?:[ةه]|ت)", q, re.I):
        out += [c for c in ("start_date", "end_date") if c not in out]
    # A probation or notice question names "period"/"مدة" too: that is not the contract duration.
    if "duration" in out and not re.search(FACETS[0][1], re.sub(r"مد[ةه]\s+(?:ال)?(?:تجرب|إشعار|اشعار)\w*", "", q), re.I):  # noqa: E501
        out.remove("duration")
    order = [c for c, *_ in FACETS]
    return sorted(dict.fromkeys(out), key=order.index)


@dataclass
class FacetValue:
    facet: str
    value: str
    sentence: str
    page: int
    lang: str


def _dates_by_role(sent: str) -> dict[str, str]:
    """Dates in a sentence keyed by start/end, by the cue written closest before each date."""
    out: dict[str, str] = {}
    for m in _DATE.finditer(sent):
        before = sent[max(0, m.start() - 45): m.start()]
        s = [x.end() for x in _START_RX.finditer(before)]
        e = [x.end() for x in _END_RX.finditer(before)]
        role = "start" if (s and (not e or s[-1] > e[-1])) else "end" if e else None
        if role and role not in out:
            out[role] = m.group().strip()
    return out


def _value(code: str, kind: str, srx, sent: str) -> str | None:
    if not srx.search(sent):
        return None
    if kind == "date":
        return _dates_by_role(sent).get("start" if code == "start_date" else "end")
    if kind == "hours":
        m = _HOURS.search(sent)
        return m.group() if m else None
    if kind == "payday":
        if not re.search(r"salar|wage|راتب|رواتب|أجر|اجر", sent, re.I):
            return None
        m = _PAYDAY.search(sent)
        return m.group().strip() if m else None
    if kind == "party":
        m = srx.search(sent)
        if m.group().startswith("("):  # "Nakhla Co. (the Employer)": the name before the role
            before = re.split(r"\b(?:between|and)\b|\bبين\b|\sو(?=\S)", sent[:m.start()])[-1]
            name = before.strip(" ,.:")
        else:
            name = re.split(r"[.,،;؛(]|\s(?:و?مقر|ومقرها|سجل|CR\b|located)", sent[m.end():])[0].strip(" :")
        return name if 2 < len(name) <= 80 else None
    if kind == "money":
        m = _MONEY.search(sent[srx.search(sent).start():])
        return m.group().strip() if m else None
    # A duration close after the cue ("probation period of 90 days", "إشعار كتابي مدته 30 يوماً").
    cue = srx.search(sent)
    tail = sent[cue.start():]
    m = _DUR.search(tail) or _DUR.search(sent)
    if not m:
        return None
    if code == "annual_leave" and not re.search(r"day|يوم|أيام|ايام|week|أسبوع|أسابيع", m.group(), re.I):
        return None
    return m.group()


def find_facets(units: list[tuple[str, int]], facets: list[str], lang: str) -> dict[str, FacetValue]:
    """units: (sentence, page) of one document. The first sentence in the question's language that states a
    facet wins; a sentence in the other language is used when the document has none in it."""
    best: dict[str, FacetValue] = {}
    spec = {c: (kind, srx) for c, _, srx, kind, _ in _FACETS}
    for sent, page in units:
        s_lang = "ar" if _AR.search(sent) else "en"
        for code in facets:
            kind, srx = spec[code]
            if code in best and (best[code].lang == lang or s_lang != lang):
                continue
            # The contract-term sentence must not be the probation or the notice clause.
            if code == "duration" and re.search(r"تجرب|إشعار|probation|notice", sent, re.I):
                continue
            v = _value(code, kind, srx, sent)
            if v:
                best[code] = FacetValue(code, v, sent.strip(), page, s_lang)
    return best


def doc_units(chunks) -> list[tuple[str, int]]:
    """Sentences of a document's chunks, in reading order, with their page."""
    out, seen = [], set()
    for c in sorted(chunks, key=lambda c: (c.page, getattr(c, "chunk_id", 0) if isinstance(getattr(c, "chunk_id", 0), int) else 0)):  # noqa: E501
        for line in c.text.split("\n"):
            for s in split_sentences(line):
                key = (s.strip(), c.page)
                if s.strip() and key not in seen:
                    seen.add(key)
                    out.append(key)
    return out


def label(code: str, lang: str) -> str:
    return _FACET_LABEL[code][0 if lang == "ar" else 1]


# Words that say what kind of fact is asked, or are function words: not the subject of the question.
_GENERIC = set("""long شركة شركه مؤسسة موسسه company establishment est co corp what which when where who how many much
is are was the a an of in on for to and or with by from this that does do did there any its it their
contract contracts agreement agreements document file period date dates start end ending starting
duration term length notice probation annual leave paid days months years working hours salary basic
total allowance allowances housing transport transportation employee employer company party parties
please tell give state value amount ما ماذا متى كم هل أين اين من في على عن مع إلى الى و أو او هذا
هذه ذلك تلك هو هي العقد عقد الاتفاقية اتفاقية المستند الملف مدة مده تاريخ البداية البدايه النهاية
النهايه بداية نهاية فترة فتره التجربة التجربه الإجازة الاجازة الاجازه السنوية السنويه الإشعار
الاشعار ساعات العمل الراتب راتب الأساسي الاساسي إجمالي اجمالي بدل البدلات السكن النقل الموظف صاحب
الشركة الشركه الطرف الطرفين قيمة قيمه يوم أيام ايام شهر أشهر اشهر سنة سنه لعقد للعقد""".split())


def subject_terms(question: str) -> list[str]:
    """Content words of a question that name its subject ("maintenance", "المدار"), not the asked facts."""
    from .text import normalize_arabic

    for _, qrx, _, _, _ in _FACETS:  # the words that ask for a fact are not its subject
        question = qrx.sub(" ", question)
    question = re.sub(r"\S+\.(?:pdf|docx?|xlsx?|csv|txt|md|png|jpe?g)\b", " ", question, flags=re.I)
    # Words, not codes ("INV-2026-0117" is matched elsewhere).
    words = re.findall(r"\b[A-Za-z][A-Za-z'\-]{2,}[A-Za-z]\b(?![-\d])|[\u0621-\u064a]{3,}", question)
    def strip(n: str) -> str:
        return re.sub(r"^(?:وال|بال|لل|ال|و|ب|ل)(?=[\u0621-\u064a]{3,})", "", n)

    gen = {strip(normalize_arabic(g.lower())) for g in _GENERIC} | {normalize_arabic(g.lower()) for g in _GENERIC}
    out = []
    for w in words:
        n = normalize_arabic(w.lower())
        n2 = strip(n)
        if n in gen or n2 in gen or (n.endswith("s") and n[:-1] in gen):
            continue
        out.append(n2)
    return out


# Document-type and subject words with their usual spelling in the other language (for an English question over
# an Arabic document and back). Matching only; never shown.
SUBJECT_GLOSSARY = {
    "lease": ["ايجار", "مستاجر", "موجر"], "rent": ["ايجار"], "office": ["مكتب", "مكاتب"], "tenancy": ["ايجار"],
    "supply": ["توريد"], "maintenance": ["صيانه"], "purchase": ["شراء"], "order": ["امر", "طلب"],
    "invoice": ["فاتوره"], "employment": ["عمل", "توظيف"], "offer": ["عرض"], "service": ["خدمه", "خدمات"],
    "consulting": ["استشار"], "computers": ["حاسب"], "computer": ["حاسب"], "devices": ["اجهزه"],
    "medical": ["طبي"], "bank": ["بنك", "مصرف"], "letter": ["خطاب"], "report": ["تقرير"],
}
_REVERSE = {a: e for e, ars in SUBJECT_GLOSSARY.items() for a in ars}
# Of those, the words that name the kind of document (all must match); the rest are topic words.
DOC_TYPES = {"lease", "tenancy", "rent", "supply", "maintenance", "purchase", "invoice", "employment", "offer",
             "letter", "report"}


def mentions_subject(question: str, doc_text: str) -> bool:
    """True if the document contains at least one subject word of the question (or the question has none)."""
    from .text import normalize_arabic

    terms = subject_terms(question)
    if not terms:
        return True
    t = normalize_arabic(doc_text.lower())

    def found(x: str) -> bool:
        if x[:6] in t:
            return True
        alts = SUBJECT_GLOSSARY.get(x, []) or SUBJECT_GLOSSARY.get(x.rstrip("s"), [])
        alts += [e for a, e in _REVERSE.items() if x.startswith(a)]
        return any(a[:6] in t for a in alts)

    # Document-type words ("lease", "عقد إيجار", "offer") must all match; of the other words (names, topics)
    # at least half must: one shared word ("مؤسسة") does not make another party's document the subject.
    kinds = [x for x in terms if is_doc_kind(x)]
    others = [x for x in terms if not is_doc_kind(x)]
    if kinds and not all(found(x) for x in kinds):
        return False
    return not others or 2 * sum(found(x) for x in others) >= len(others)


def is_doc_kind(term: str) -> bool:
    """A word that names a kind of document ("lease", "عقد إيجار", "invoice", "فاتورة"), in either language."""
    if term in DOC_TYPES or term.rstrip("s") in DOC_TYPES:
        return True
    return any(term.startswith(a) and e in DOC_TYPES for a, e in _REVERSE.items())
