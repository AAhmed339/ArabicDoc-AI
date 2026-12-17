"""Question analysis that ties a question to the documents before and after retrieval.

Three general mechanisms, none of them written for a particular document or question:

* **Field questions.** A question that asks for an identifier with a fixed, checkable format (VAT number,
  IBAN, commercial registration, national ID, email, phone, reference number) is answered from the
  validated values the extractor finds in the retrieved passages, never from free text. If no valid value
  of that type is retrieved, the honest answer is "not found".
* **Entity anchors (two-step questions).** "What is the contract value with company X?" needs two facts
  that may sit in different clauses: which document is about X, and what the value is. When the question
  names an organisation or person that appears in some (not all) documents, the search is limited to those
  documents, and the sentence is chosen on the rest of the question, so a sentence that only repeats the
  name no longer wins.
* **Unknown names.** A capitalised English name or an Arabic name after an organisation word (شركة، وزارة،
  ...) that occurs nowhere in the documents in scope is a strong sign the question is about something else.
  It is one input of the abstention model, not a rule on its own.
"""
from __future__ import annotations

import re

from .text import normalize_arabic, tokenize

# ------------------------------------------------------------------ field questions
FIELD_CUES: dict[str, list[str]] = {
    "VAT_NUMBER": [r"الرقم\s+الضريبي", r"رقم(?:ها|ه)?\s+الضريبي", r"الرقم\s+الضريبى", r"ضريبة\s+القيمة\s+المضافة\s+رقم",
                   r"\bVAT\s*(?:number|no\.?|#|registration)", r"\btax\s+(?:number|id|registration)", r"\bTRN\b"],
    "IBAN": [r"آيبان|ايبان|أيبان", r"\bIBAN\b", r"رقم\s+الحساب\s+(?:البنكي|المصرفي)", r"\bbank\s+account\s+(?:number|no)"],
    "CR_NUMBER": [r"السجل\s+التجاري|سجل(?:ها|ه)?\s+التجاري|رقم\s+السجل", r"\bcommercial\s+registration\b", r"\bCR\s*(?:number|no\.?)"],
    "NATIONAL_ID": [r"رقم\s+(?:ال)?هوية|رقم\s+(?:ال)?إقامة|رقم\s+(?:ال)?اقامة|السجل\s+المدني",
                    r"\bnational\s+id\b", r"\biqama\b", r"\bid\s+number\b"],
    "EMAIL": [r"البريد\s+(?:ال)?إلكتروني|البريد\s+(?:ال)?الكتروني|الإيميل|الايميل", r"\be-?mail\b"],
    "PHONE": [r"رقم\s+(?:ال)?(?:هاتف|جوال|تواصل|اتصال)|هاتف|جوال", r"\bphone\b|\bmobile\b|\btelephone\b|\bcontact\s+number\b"],
    "REFERENCE": [r"رقم\s+(?:ال)?فاتورة|رقم\s+(?:ال)?مرجع|الرقم\s+المرجعي|رقم\s+(?:ال)?عقد|رقم\s+(?:ال)?طلب|رقم\s+(?:ال)?أمر|رقم\s+(?:ال)?امر",
                  r"\binvoice\s+(?:number|no\.?|#)|\breference\s+(?:number|no\.?)|\bcontract\s+(?:number|no\.?)|\bPO\s+number"
                  r"|\b(?:purchase\s+)?order\s+(?:number|no\.?|#)"],
}
_FIELD_RX = {t: re.compile("|".join(cues), re.I) for t, cues in FIELD_CUES.items()}
_WHO_Q = re.compile(r"^\s*(?:who(?:m|se)?\b|من\s+(?!أين|اين))", re.I)


def field_type(question: str) -> str | None:
    """The identifier type a question asks for, if any. The first cue in reading order wins, so
    "the IBAN in the invoice" asks for an IBAN, not an invoice number. A "who" question asks for a
    person, not an identifier ("من هو مخترع الهاتف؟" is not a phone-number question)."""
    if _WHO_Q.match(question):
        return None
    best = None
    for typ, rx in _FIELD_RX.items():
        m = rx.search(question)
        if m and (best is None or m.start() < best[1]):
            best = (typ, m.start())
    return best[0] if best else None


def find_fields(text: str, typ: str, page: int = 1) -> list:
    """Validated entities of one type in a passage (the extractor only emits values that pass their check)."""
    from .extract import extract_entities

    return [e for e in extract_entities(text, page) if e.type == typ]


# ------------------------------------------------------------------ names and anchors
# Words that appear in organisation names but say nothing about which organisation it is.
GENERIC = {normalize_arabic(w) for w in (
    "شركة شركه مؤسسة مؤسسه هيئة هيئه وزارة وزاره جامعة جامعه بنك مصرف مجموعة مجموعه مكتب مركز إدارة اداره "
    "المحدودة المحدوده محدودة القابضة القابضه للحلول حلول التقنية التقنيه تقنية للتجارة تجارة للمقاولات "
    "العربية العربيه السعودية السعوديه الوطنية الوطنيه الدولية الدوليه المتحدة المتحده العامة العامه "
    "للخدمات خدمات الرقمية الرقميه الذكية الذكيه التجريبية التجريبيه التجريبي المدينة المدينه "
    "مساهمة مساهمه ذات مسؤولية مسؤوليه الأستاذ الاستاذ الدكتور السيد المهندس "
    "company co ltd llc inc trading plc corp corporation group holdings holding limited the of and for demo "
    "services solutions technologies technology analytics international national bank ministry authority "
    "university center centre office mr mrs ms dr eng").split()}
GENERIC |= {t for w in list(GENERIC) for t in tokenize(w)}

_ORG_WORDS = r"(?:شركة|شركه|مؤسسة|مؤسسه|وزارة|وزاره|هيئة|هيئه|بنك|مصرف|جامعة|جامعه|مجموعة|مجموعه|مستشفى|نادي|منتخب)"
_AR_ORG_NAME = re.compile(_ORG_WORDS + r"\s+([^\s؟?،,.]+(?:\s+[^\s؟?،,.]+)?)")
_EN_NAME = re.compile(r"(?<![.?!]\s)(?<!^)\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})*)")
_EN_NOT_NAMES = {"what", "when", "where", "which", "who", "whom", "whose", "why", "how", "does", "did", "is", "are",
                 "the", "and", "according", "under", "in", "on", "for", "from", "with", "per"}


def name_terms(name: str) -> list[str]:
    """Distinctive tokens of a name ("شركة رواسي للحلول التقنية" -> ["رواسي"])."""
    return [t for t in tokenize(name) if t not in GENERIC and len(t) >= 3 and not t.isdigit()]


def match_anchors(question: str, name_index: dict[str, set[str]], scope: set[str]) -> tuple[list[str], set[str]]:
    """Name terms of the question that belong to some documents in scope. Returns (terms, documents that
    mention all of them). Nothing is returned when the terms are in every document (no narrowing)."""
    q_terms = set(tokenize(question))
    terms = [t for t in q_terms if t in name_index and name_index[t] & scope]
    if not terms:
        return [], set()
    docs = set(scope)
    for t in terms:
        docs &= name_index[t]
    if not docs or docs == scope:
        return [], set()
    return sorted(terms), docs


def strip_anchor(question: str, terms: list[str]) -> str:
    """Remove the anchor name, with the organisation words and 'with/مع' that lead up to it, so the
    sentence is chosen on what is asked about the anchor."""
    words = question.split()
    drop = [bool((n := tokenize(w)) and n[0] in terms) for w in words]
    for i in range(len(words)):
        if drop[i]:
            j = i - 1
            while j >= 0 and not drop[j] and _connector(words[j]):
                drop[j] = True
                j -= 1
            j = i + 1
            while j < len(words) and not drop[j] and (n := tokenize(words[j])) and n[0] in GENERIC \
                    and re.sub(r"[?؟.,،]", "", words[j]).lower() not in _QWORDS:
                drop[j] = True
                j += 1
    res = " ".join(w for w, d in zip(words, drop) if not d).strip()
    if res and question.rstrip()[-1:] in "?؟" and res[-1:] not in "?؟":
        res += question.rstrip()[-1]
    return res if len(tokenize(res)) >= 2 else question


_LINKS = {"مع", "لدى", "عند", "من", "في", "with", "for", "of", "from", "by", "at", "to", "the"}
_QWORDS = {"agreement", "contract", "invoice", "عقد", "العقد", "اتفاقية", "الاتفاقية", "فاتورة", "الفاتورة"}


def _connector(word: str) -> bool:
    w = re.sub(r"[?؟.,،]", "", word)
    return normalize_arabic(w.lower()) in _LINKS or re.fullmatch(r"[وفلب]?" + _ORG_WORDS, w) is not None


# Arabic person names: the words after a title ("للموظف عمر الحربي", "السيد خالد") or after a pay word
# ("راتب خالد العتيبي"). Words that describe the pay itself are not names.
_AR_W = r"[\u0621-\u064A]{2,}"
_AR_PERSON = re.compile(r"(?:^|\s)(?:لل|ل|وال|ال)?(?:موظف[ةه]?|سيد[ةه]?|أستاذ[ةه]?|استاذ[ةه]?|مهندس[ةه]?|دكتور[ةه]?|مدعو|عامل[ةه]?)"
                        rf"\s+({_AR_W}(?:\s+{_AR_W}){{0,2}})"
                        rf"|(?:^|\s)(?:راتب|أجر|رواتب|مستحقات)\s+(?!ال)({_AR_W}(?:\s+{_AR_W}){{0,2}})")
_NOT_PERSON = {normalize_arabic(w) for w in (
    "شهري شهريا سنوي أساسي اساسي إجمالي اجمالي كامل الشهري الأساسي الإجمالي الموظف موظف الموظفين في من مع لدى عند "
    "على عن هو هي هذا هذه ذلك كم ما وما وكم شهر الشهر يوم سنة العقد عقد حسب وفق ضمن").split()}


def _person_names(question: str) -> list[str]:
    out = []
    for m in _AR_PERSON.finditer(question):
        words = []
        for w in (m.group(1) or m.group(2)).split():
            if normalize_arabic(w) in _NOT_PERSON:
                break
            words.append(w)
        if words:
            out.append(" ".join(words))
    return out


def question_names(question: str) -> list[str]:
    """Names the question refers to: Arabic names after an organisation word or a person's title,
    and capitalised English words that are not the first word. Acronyms (VAT, IBAN) are not names."""
    names = [m.group(1) for m in _AR_ORG_NAME.finditer(question)] + _person_names(question)
    for m in _EN_NAME.finditer(question):
        words = [w for w in m.group(1).split() if w.lower() not in _EN_NOT_NAMES]
        if words:
            names.append(" ".join(words))
    return names


def unknown_names(question: str, scope_text_tokens: set[str]) -> list[str]:
    """Question names none of whose distinctive tokens occur in the documents in scope."""
    out = []
    lat: dict[str, str] | None = None
    persons = set(_person_names(question))
    for n in question_names(question):
        terms = name_terms(n)
        # An organisation is known by any distinctive word of its name; a person needs every part of the
        # name ("خالد العتيبي" is not known because another document mentions a "خالد").
        found = all if n in persons else any
        if not terms or found(t in scope_text_tokens for t in terms):
            continue
        # An Arabic name in the question can be written in Latin letters in the document ("عمر الحربي" /
        # "Omar Al-Harbi"): every term of the name must then match a Latin token by its consonant skeleton.
        if lat is None:
            lat = {}
            for t in scope_text_tokens:
                if t.isascii() and t.isalpha() and len(t) >= 3:
                    lat.setdefault(_skeleton_lat(t), t)
        terms = [t for t in terms if t not in scope_text_tokens]  # the parts not found as written
        sk = [_skeleton_ar(t) for t in terms if not t.isascii()]
        if not (sk and len(sk) == len(terms) and all(len(k) >= 2 and k.replace("g", "j") in lat for k in sk)):
            out.append(n)
    return out


# ------------------------------------------------------------------ names across scripts
# Consonant skeletons let "Rawasi" in an English question match "رواسي" in an Arabic document. Vowels and
# the letters that often stand for them (ا و ي ه ع ء / a e i o u w y h) are dropped; similar sounds share a class.
_AR_SK = str.maketrans({"ب": "b", "ت": "t", "ث": "t", "ط": "t", "ج": "j", "ح": "", "خ": "k", "د": "d", "ض": "d",
                        "ذ": "z", "ز": "z", "ظ": "z", "ر": "r", "س": "s", "ص": "s", "ش": "x", "غ": "g", "ف": "f",
                        "ق": "k", "ك": "k", "ل": "l", "م": "m", "ن": "n", "ا": "", "أ": "", "إ": "", "آ": "",
                        "و": "", "ي": "", "ى": "", "ة": "", "ه": "", "ع": "", "ء": "", "ئ": "", "ؤ": ""})
_LAT_SK = [("sh", "x"), ("kh", "k"), ("gh", "g"), ("th", "t"), ("dh", "z"), ("ph", "f"), ("q", "k"), ("c", "k"),
           ("p", "b"), ("v", "f"), ("g", "j")]


def _skeleton_ar(term: str) -> str:
    return re.sub(r"(.)\1+", r"\1", term.translate(_AR_SK))


def _skeleton_lat(term: str) -> str:
    t = term.lower()
    for a, b in _LAT_SK[:6]:
        t = t.replace(a, b)
    t = re.sub(r"[aeiouwyh'-]", "", t)
    for a, b in _LAT_SK[6:]:
        t = t.replace(a, b)
    return re.sub(r"(.)\1+", r"\1", t)


def cross_script_matches(latin_term: str, arabic_terms) -> list[str]:
    """Arabic name terms whose consonant skeleton equals that of a Latin-script term (at least two
    consonants, so short names do not collide). "g" and "j" share a class because ج is written both ways."""
    lat = _skeleton_lat(latin_term)
    if len(lat) < 2 or not latin_term.isascii():
        return []
    return [a for a in arabic_terms if not a.isascii() and _skeleton_ar(a).replace("g", "j") == lat]


def latin_matches(arabic_term: str, latin_terms) -> list[str]:
    """Latin name terms with the consonant skeleton of an Arabic term ("صحراء" -> "sahra")."""
    if arabic_term.isascii():
        return []
    sk = _skeleton_ar(arabic_term).replace("g", "j")
    if len(sk) < 2:
        return []
    return [t for t in latin_terms if t.isascii() and _skeleton_lat(t) == sk]


# ------------------------------------------------------------------ numbers the question depends on
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_Q_NUM = re.compile(r"(?<![\d.])(\d{3,})(?![\d]|s\b|'s|ات)")


def _numbers(text: str) -> set[str]:
    t = text.translate(_AR_DIGITS)
    t = re.sub(r"(?<=\d)[,٬](?=\d{3})", "", t)
    return set(_Q_NUM.findall(t))


def missing_numbers(question: str, passages: list[str]) -> list[str]:
    """Numbers of three or more digits (years, amounts, codes) in the question that occur in none of the
    passages the answer would come from. "Who won the 2022 cup?" over a text that lists earlier winners is
    the typical case. Decades ("1700s") are not checked. On SQuAD 2.0 this fires for 139 of 5,945 unanswerable
    questions and 8 of 5,928 answerable ones (number absent from the gold paragraph)."""
    q = _numbers(question)
    if not q:
        return []
    have: set[str] = set()
    for p in passages:
        have |= set(re.findall(r"\d{3,}", re.sub(r"(?<=\d)[,٬](?=\d{3})", "", p.translate(_AR_DIGITS))))
    return sorted(q - have)
