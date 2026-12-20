"""Contract and administrative-document review (Arabic and English).

Outputs, each cited to page and clause:
  * clauses: numbered sections (البند / المادة / أولاً / Clause / Article / 1.)
  * parties, start / end dates and duration
  * obligations (who must do what), rights and prohibitions
  * payments and deadlines
  * review flags: risky wording and missing standard clauses, with the reason
  * contradictions: the same item (total value, duration) stated with different values

This is a review aid built from transparent rules, not legal advice. Every finding points to the
text it came from so a person can check it.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from .extract import Entity, ascii_digits, extract_entities
from .text import by_line, normalize_arabic, page_units, split_sentences

DISCLAIMER = {
    "ar": "هذه أداة مساعدة للمراجعة والتحليل، وليست بديلاً عن الاستشارة القانونية المتخصصة. تحقق من كل نتيجة في النص الأصلي.",
    "en": "This is a review aid, not a substitute for professional legal advice. Check every finding against the original text.",
}

_ORD_AR = ("الأول|الاول|الثاني|الثالث|الرابع|الخامس|السادس|السابع|الثامن|التاسع|العاشر|الحادي عشر|الثاني عشر|"
           "الثالث عشر|الرابع عشر|الخامس عشر|السادس عشر|السابع عشر|الثامن عشر|التاسع عشر|العشرون|الأولى|الاولى|"
           "الثانية|الثالثة|الرابعة|الخامسة|السادسة|السابعة|الثامنة|التاسعة|العاشرة")
_ORD_ADV = "أولاً|أولا|ثانياً|ثانيا|ثالثاً|ثالثا|رابعاً|رابعا|خامساً|خامسا|سادساً|سادسا|سابعاً|سابعا|ثامناً|ثامنا|تاسعاً|تاسعا|عاشراً|عاشرا"
CLAUSE_RX = re.compile(
    r"^\s*(?:"
    rf"(?:البند|المادة|الفقرة|الفصل)\s*(?:\(?\s*\d+\s*\)?|{_ORD_AR})"
    rf"|(?:{_ORD_ADV})\s*[:：\-–]"
    r"|(?:Clause|Article|Section|Part)\s+\d+(?:\.\d+)*"
    r"|\d{1,2}(?:\.\d{1,2})?[.\-)]\s+(?=\S)"
    r")",
    re.IGNORECASE | re.MULTILINE,
)


@dataclass
class Clause:
    number: int
    heading: str
    text: str
    page: int


@dataclass
class Finding:
    kind: str  # obligation | right | prohibition | payment | deadline | term
    text: str
    page: int
    clause: str
    party: str = ""
    values: list[str] = field(default_factory=list)


@dataclass
class Flag:
    code: str
    severity: str  # high | medium | info
    title_ar: str
    title_en: str
    evidence: str
    page: int | None
    clause: str = ""
    category: str = "risk"  # risk: a clause that is there and may be unfavourable | missing: a usual clause not found


@dataclass
class ContractReport:
    parties: list[str]
    start: str | None
    end: str | None
    duration: str | None
    total_value: str | None
    clauses: list[Clause]
    findings: list[Finding]
    flags: list[Flag]
    contradictions: list[dict]
    entities: list[Entity]
    party_roles: list[dict] = field(default_factory=list)  # [{position, role, name}]
    compensation: list[dict] = field(default_factory=list)  # money amounts with their role
    end_computed: bool = False  # True: end = start + duration (not written in the contract)
    terms: list[dict] = field(default_factory=list)  # probation, leave, hours, notice, ... (quoted)
    kind: str = "general"  # employment | general

    def to_dict(self) -> dict:
        d = asdict(self)
        d["entities"] = [e.to_dict() for e in self.entities]
        return d

    def by_kind(self, kind: str) -> list[Finding]:
        return [f for f in self.findings if f.kind == kind]


# ------------------------------------------------------------------ clauses
def split_clauses(doc) -> list[Clause]:
    clauses: list[Clause] = []
    cur_head, cur_lines, cur_page = "Preamble / التمهيد", [], doc.pages[0].number if doc.pages else 1
    for p in doc.pages:
        for line in p.text.split("\n"):
            m = CLAUSE_RX.match(line)
            if m and len(line.strip()) < 400:
                if cur_lines:
                    clauses.append(Clause(len(clauses) + 1, cur_head, "\n".join(cur_lines).strip(), cur_page))
                cur_head = line.strip()[:120]
                cur_lines, cur_page = [line], p.number
            else:
                if not cur_lines:
                    cur_page = p.number
                cur_lines.append(line)
    if cur_lines and "\n".join(cur_lines).strip():
        clauses.append(Clause(len(clauses) + 1, cur_head, "\n".join(cur_lines).strip(), cur_page))
    return clauses


# ------------------------------------------------------------------ cues
_N = normalize_arabic
OBLIGATION = [_N(w) for w in ("يلتزم", "تلتزم", "يتعهد", "تتعهد", "يجب على", "يتوجب على", "على الطرف", "يتحمل",
                              "تتحمل", "يقوم الطرف", "تقوم الشركة", "ملزم", "ملزمة")] + \
    ["shall ", "must ", "agrees to", "undertakes to", "is responsible for", "will be responsible", "is obliged to"]
PROHIBITION = [_N(w) for w in ("لا يجوز", "لا يحق", "يحظر", "يمنع", "يُمنع", "لا يحق")] + \
    ["shall not", "must not", "may not", "is not permitted", "is prohibited"]
RIGHT = [_N(w) for w in ("يحق", "يجوز", "له الحق", "لها الحق", "من حق")] + ["may ", "is entitled to", "has the right", "reserves the right"]
PAYMENT = [_N(w) for w in ("يدفع", "تدفع", "دفعة", "الدفعة", "سداد", "يسدد", "تسدد", "قيمة العقد", "المقابل المالي",
                           "مستخلص", "فاتورة", "التعويض")] + ["pay", "payment", "instalment", "installment", "invoice", "fee", "consideration"]
DEADLINE = [_N(w) for w in ("خلال", "في موعد", "موعد أقصاه", "قبل تاريخ", "في غضون", "مهلة", "تاريخ التسليم", "يوم عمل")] + \
    ["within", "no later than", "deadline", "by the date", "prior to", "before the"]
PARTY_PATTERNS = [
    (re.compile(r"(?:ال|لل)طرف\s+(?:الأول|الاول)"), "الطرف الأول"), (re.compile(r"(?:ال|لل)طرف\s+الثاني"), "الطرف الثاني"),
    (re.compile(r"(?:ال|لل)طرف\s+الثالث"), "الطرف الثالث"), (re.compile(r"\bthe\s+(Supplier|Contractor|Vendor|Provider|Consultant)\b", re.I), None),
    (re.compile(r"\bthe\s+(Client|Customer|Buyer|Purchaser|Owner|Employer|Company)\b", re.I), None),
    (re.compile(r"\b(Party\s+[AB12]|First\s+Party|Second\s+Party)\b", re.I), None),
    (re.compile(r"المقاول|المورد|المورّد|المستشار|المالك|العميل|صاحب\s+العمل|المشتري|البائع|المؤجر|المستأجر"), None),
]


def _has(sent_norm: str, cues: list[str]) -> bool:
    low = sent_norm.lower()
    return any(c in low for c in cues)


_PARTY_TERMS = re.compile(
    r"(?:ال|لل)طرف\s+(?:الأول|الاول|الثاني|الثالث)|(?:أي|اي)\s+من\s+الطرفين|الطرفان|الطرفين"
    r"|\b(?:either|each|both)\s+part(?:y|ies)\b|\bthe\s+parties\b"
    r"|\bthe\s+(?:Supplier|Contractor|Vendor|Provider|Consultant|Client|Customer|Buyer|Purchaser|Owner|Employer|Employee|Company|Lessor|Lessee|Landlord|Tenant)\b"
    r"|\b(?:Party\s+[AB12]|First\s+Party|Second\s+Party)\b"
    r"|المقاول|المورد|المورّد|المستشار|المالك|العميل|صاحب\s+العمل|الموظف|العامل|المشتري|البائع|المؤجر|المستأجر|الشركة", re.I)
_EN_VERB = re.compile(r"\b(?:shall|must|will|agrees?|undertakes?|is\s+(?:entitled|subject|responsible|required|obliged)|may|has\s+the\s+right)\b", re.I)
_AR_VERB = re.compile(r"(?:^|\s)(?:يلتزم|تلتزم|يتعهد|تتعهد|يحق|تحق|يستحق|تستحق|يجوز|يخضع|تخضع|يتقاضى|يدفع|تدفع|على)\s")


def _party_label(m: str) -> str:
    t = m.strip()
    if re.match(r"(?:أي|اي)\s+من\s+الطرفين|الطرفان|الطرفين", t):
        return "الطرفان"
    if re.match(r"(?:either|each|both)\s+part|the\s+parties", t, re.I):
        return "Both parties"
    t = re.sub(r"^(?:لل|ال)طرف", "الطرف", t)
    return re.sub(r"^the\s+", "", t, flags=re.I).strip().title() if t.isascii() else t


def _party(sent: str) -> str:
    """The party a sentence obliges or entitles: the subject of its obligation verb, not merely the first
    party named ("The Employee shall comply with the Employer's policies" -> Employee)."""
    ments = [(m.start(), m.group()) for m in _PARTY_TERMS.finditer(sent)]
    if not ments:
        return ""
    if re.search(r"[\u0600-\u06ff]", sent):
        v = _AR_VERB.search(sent)
        if v:
            after = [x for x in ments if x[0] >= v.end() - 1]
            if after:
                return _party_label(after[0][1])
        return _party_label(ments[0][1])
    v = _EN_VERB.search(sent)
    if v:
        before = [x for x in ments if x[0] < v.start()]
        if before:
            return _party_label(before[-1][1])
    return _party_label(ments[0][1])


# ------------------------------------------------------------------ flags
FLAG_RULES = [
    ("auto_renewal", "medium", "تجديد تلقائي للعقد", "Automatic renewal",
     re.compile(r"يتجدد\s+(?:العقد\s+)?تلقائي|يجدد\s+تلقائي|تجديد\s+تلقائي|automatic(?:ally)?\s+renew|renew\w*\s+automatically|auto-renew", re.I)),
    ("unlimited_liability", "high", "مسؤولية أو تعويض غير محدود", "Unlimited liability or indemnity",
     re.compile(r"مسؤولية\s+(?:كاملة|غير\s+محدودة|مطلقة)|تعويض\s+كامل|دون\s+حد\s+أقصى|unlimited\s+liability|indemnif(?:y|ies)\s+and\s+hold\s+harmless|without\s+limit", re.I)),
    ("unilateral_termination", "high", "إنهاء من طرف واحد دون إشعار أو سبب", "One-sided termination without notice or cause",
     re.compile(r"(?:يحق|يجوز)\s+ل(?:لطرف|ـ?ل)?[\w\s]{0,25}إنهاء[\w\s]{0,40}(?:دون|بدون)\s+(?:إشعار|سبب|إنذار)|terminate[\w\s,]{0,40}(?:at\s+any\s+time|without\s+(?:notice|cause))", re.I)),
    ("penalty", "medium", "غرامات أو تعويضات تأخير", "Penalties or delay damages",
     re.compile(r"غرام(?:ة|ات)|تعويض(?:ات)?\s+(?:عن\s+)?التأخير|liquidated\s+damages|penalt(?:y|ies)", re.I)),
    ("exclusivity", "medium", "حصرية أو عدم منافسة", "Exclusivity or non-compete",
     re.compile(r"حصري|عدم\s+المنافسة|عدم\s+منافسة|exclusiv|non-?compete", re.I)),
    ("advance_payment", "info", "دفعة مقدمة", "Advance payment",
     re.compile(r"دفعة\s+مقدمة|دفعة\s+أولى\s+مقدم|advance\s+payment|upfront|in\s+advance", re.I)),
    ("one_sided_amendment", "high", "تعديل الشروط من طرف واحد", "One-sided right to change terms",
     re.compile(r"(?:يحق|يجوز)\s+ل[\w\s]{0,25}تعديل[\w\s]{0,30}(?:منفرد|دون\s+موافقة)|may\s+(?:amend|modify|change)[\w\s]{0,40}(?:sole\s+discretion|without\s+(?:consent|notice))", re.I)),
]
EXPECTED = [  # standard clauses whose absence is flagged
    ("no_termination", "إنهاء العقد", "Termination", re.compile(r"إنهاء|فسخ|terminat", re.I)),
    ("no_governing_law", "النظام الواجب التطبيق", "Governing law", re.compile(r"يخضع\s+هذا\s+العقد|الأنظمة\s+المعمول|النظام\s+الواجب|القانون\s+الواجب|governing\s+law|governed\s+by", re.I)),
    ("no_disputes", "تسوية النزاعات", "Dispute resolution", re.compile(r"نزاع|تحكيم|المحكمة|المحاكم|dispute|arbitrat|court", re.I)),
    ("no_confidentiality", "السرية", "Confidentiality", re.compile(r"سري|سرية|confidential", re.I)),
    ("no_force_majeure", "القوة القاهرة", "Force majeure", re.compile(r"القوة\s+القاهرة|ظروف\s+قاهرة|force\s+majeure", re.I)),
]


def _clause_of(clauses: list[Clause], page: int, snippet: str) -> str:
    for c in clauses:
        if c.page <= page and snippet in c.text.replace("\n", " ") or snippet in c.text:
            return c.heading
    return next((c.heading for c in clauses if c.page == page), "")


def analyse_contract(doc) -> ContractReport:
    clauses = split_clauses(doc)
    ents = [e for p in doc.pages for e in extract_entities(p.text, p.number)]
    findings: list[Finding] = []
    for c in clauses:
        body = c.text.split("\n", 1)[1] if CLAUSE_RX.match(c.text) and "\n" in c.text else c.text
        if CLAUSE_RX.match(body.strip()) and len(body) < 120:  # clause that is only a heading
            continue
        for sent in split_sentences(body):
            if len(sent) < 20:
                continue
            sn = normalize_arabic(ascii_digits(sent))
            sent_ents = extract_entities(sent, c.page)
            vals = [e.text for e in sent_ents if e.type in ("MONEY", "DATE", "DURATION", "PERCENT")]
            party = _party(sent)
            if re.search(r"\b(?:shall|will)\s+(?:receive|be\s+paid)\b|\bis\s+entitled\b|يتقاضى|يستحق", sent, re.I):
                findings.append(Finding("right", sent, c.page, c.heading, party, vals))
            elif _has(sn, PROHIBITION):
                findings.append(Finding("prohibition", sent, c.page, c.heading, party, vals))
            elif _has(sn, OBLIGATION):
                findings.append(Finding("obligation", sent, c.page, c.heading, party, vals))
            elif _has(sn, RIGHT):
                findings.append(Finding("right", sent, c.page, c.heading, party, vals))
            if any(e.type == "MONEY" for e in sent_ents) and _has(sn, PAYMENT):
                findings.append(Finding("payment", sent, c.page, c.heading, party,
                                        [e.value for e in sent_ents if e.type in ("MONEY", "PERCENT")]))
            if any(e.type in ("DATE", "DURATION") for e in sent_ents) and _has(sn, DEADLINE):
                findings.append(Finding("deadline", sent, c.page, c.heading, party,
                                        [e.value for e in sent_ents if e.type in ("DATE", "DURATION")]))

    full = doc.text
    flags: list[Flag] = []
    for code, sev, t_ar, t_en, rx in FLAG_RULES:
        for p in doc.pages:
            m = rx.search(p.text)
            if m:
                # Quote a full sentence, not a clause heading such as "Clause 4: Delivery and penalties".
                hits = [u for u in page_units(p.text, by_line(doc, p)) if rx.search(u)]
                body = [u for u in hits if len(u.split()) >= 6]
                ev = ((body or hits or [p.text[max(0, m.start() - 80):m.end() + 120]])[0]).replace("\n", " ")
                if body:
                    m = rx.search(body[0]) or m
                flags.append(Flag(code, sev, t_ar, t_en, ev, p.number, _clause_of(clauses, p.number, m.group(0))))
                break
    if re.search(r"عقد|اتفاقي|contract|agreement", full, re.I):
        for code, t_ar, t_en, rx in EXPECTED:
            if not rx.search(full):
                flags.append(Flag(code, "medium", f"لا يوجد بند واضح: {t_ar}", f"No clear clause: {t_en}", "", None,
                                  category="missing"))
    penalty = next((f for f in flags if f.code == "penalty"), None)
    if penalty and not re.search(r"بحد\s+أقصى|حد\s+أعلى|لا\s+تتجاوز|لا\s+يتجاوز|cap(?:ped)?\b|maximum|not\s+exceed", full, re.I):
        flags.append(Flag("uncapped_penalty", "high", "غرامات دون حد أقصى", "Penalties with no stated cap",
                          penalty.evidence, penalty.page, penalty.clause))

    parties = _parties(doc, ents)
    start, end, duration = _term(doc, ents)
    end_computed = False
    if end is None and (ce := computed_end(start, duration)):
        end, end_computed = ce, True
    roles = money_roles(doc, ents)
    kind = "employment" if re.search(r"عقد\s+عمل|نظام\s+العمل|صاحب\s+العمل|employment\s+(?:contract|agreement)|employer", full, re.I) else "general"
    total, contradictions = _value_and_contradictions(doc, ents, clauses, roles)
    contradictions += _pay_checks(roles)
    if not start and not end and not duration:
        flags.append(Flag("no_term", "medium", "لا توجد مدة أو تواريخ واضحة للعقد", "No clear term or dates", "", None,
                          category="missing"))
    if start and end and end < start:
        contradictions.append({"item": "term", "values": [start, end], "pages": [],
                               "note_en": "End date is before start date", "note_ar": "تاريخ الانتهاء يسبق تاريخ البداية"})
    durations = {e.value for e in ents if e.type == "DURATION" and re.search(r"مدة\s+(?:هذا\s+)?العقد|مدة\s+الاتفاقية|term\s+of\s+(?:this\s+)?(?:agreement|contract)", e.context, re.I)}
    if len(durations) > 1:
        contradictions.append({"item": "duration", "values": sorted(durations), "pages": sorted({e.page for e in ents if e.value in durations}),
                               "note_en": "The contract term is stated with different durations",
                               "note_ar": "مدة العقد مذكورة بقيم مختلفة"})
    return ContractReport(parties, start, end, duration, total, clauses, _one_language(findings), flags, contradictions,
                          ents, party_roles(doc), _unique_roles(roles), end_computed, key_terms(doc), kind)


def _nums(text: str) -> tuple:
    return tuple(sorted(re.sub(r"[,٬]", "", n) for n in re.findall(r"\d[\d,٬.]*", ascii_digits(text))))


def _one_language(findings: list[Finding]) -> list[Finding]:
    """A bilingual contract states each clause twice (Arabic and English): keep the first statement of a
    finding when the other one has the same kind, party side, page and numbers. Findings without numbers are
    kept (two different obligations can both have no numbers)."""
    out, seen = [], set()
    for f in findings:
        key = (f.kind, f.page, _nums(f.text))
        if key[2] and key in seen:
            continue
        prev = out[-1] if out else None
        # The translation right after its clause: same kind and page, the same party, other language.
        if (prev and not key[2] and prev.kind == f.kind and prev.page == f.page and not _nums(prev.text)
                and _same_party(prev.party, f.party) and _is_ar(prev.text) != _is_ar(f.text)):
            continue
        seen.add(key)
        out.append(f)
    return out


_PARTY_EQ = [{"employer", "صاحب العمل", "الشركة", "company"}, {"employee", "الموظف", "العامل"},
             {"both parties", "الطرفان"}, {"first party", "الطرف الأول"}, {"second party", "الطرف الثاني"},
             {"supplier", "المورد", "المورّد"}, {"contractor", "المقاول"}, {"client", "العميل"},
             {"lessor", "landlord", "المؤجر"}, {"lessee", "tenant", "المستأجر"}]


def _same_party(a: str, b: str) -> bool:
    a, b = a.lower().strip(), b.lower().strip()
    return a == b or any(a in g and b in g for g in _PARTY_EQ)


def _is_ar(t: str) -> bool:
    return bool(re.search(r"[\u0600-\u06ff]", t))


def _unique_roles(roles: list[dict]) -> list[dict]:
    """One entry per (role, amount): the Arabic and English statements of the same salary are one item;
    the other wordings are kept in "texts"."""
    out: dict[tuple, dict] = {}
    for r in roles:
        k = (r["role"], r["value"])
        if k in out:
            out[k].setdefault("texts", [out[k]["text"]]).append(r["text"])
        else:
            out[k] = dict(r)
    return list(out.values())


def _amount(v: str) -> float | None:
    m = re.match(r"([\d,]+(?:\.\d+)?)", v or "")
    return float(m.group(1).replace(",", "")) if m else None


def _pay_checks(roles: list[dict]) -> list[dict]:
    """Different basic salaries, or a stated total salary that differs from basic + allowances."""
    out = []
    basics = sorted({r["value"] for r in roles if r["role"] == "basic_salary"})
    if len(basics) > 1:
        out.append({"item": "basic_salary", "values": basics, "pages": sorted({r["page"] for r in roles if r["role"] == "basic_salary"}),
                    "note_en": "The basic salary is stated with different amounts", "note_ar": "الراتب الأساسي مذكور بمبالغ مختلفة"})
    totals = [r for r in roles if r["role"] == "total_salary"]
    parts = [r for r in roles if r["role"] in ("basic_salary", "housing_allowance", "transport_allowance", "other_allowance")]
    if len(totals) == 1 and basics and len(basics) == 1 and len(parts) > 1:
        tot, sm = _amount(totals[0]["value"]), sum(_amount(r["value"]) or 0 for r in parts)
        if tot is not None and abs(tot - sm) > 0.5:
            out.append({"item": "total_salary", "values": [totals[0]["value"], f"{sm:,.2f}"], "pages": [totals[0]["page"]],
                        "note_en": "The stated total salary differs from basic salary + allowances",
                        "note_ar": "إجمالي الراتب المذكور لا يساوي مجموع الراتب الأساسي والبدلات"})
    return out


_HONORIFIC = re.compile(r"^(?:السيد(?:ة)?|الأستاذ(?:ة)?|المهندس(?:ة)?|الدكتور(?:ة)?|Mr\.?|Mrs\.?|Ms\.?|Dr\.?)\s*/?\s*", re.I)
_ORD = {"الأول": 1, "الاول": 1, "الثاني": 2, "الثالث": 3}
_PARTY_LINE = re.compile(r"(?:^|\n)\s*(?:\d+\s*[-.)]\s*)?الطرف\s+(الأول|الاول|الثاني|الثالث)\s*(?:\(([^)]{2,30})\))?\s*[:：\-–]\s*([^\n،,:(]{3,90})")
_PARTY_REF = re.compile(r"([^\n.:؛]{3,120}?)[،,]?\s*(?:و)?(?:يشار|يُشار)\s+(?:إليه|إليها|اليه|اليها)\s+(?:فيما\s+بعد\s+)?(?:في\s+هذا\s+العقد\s+)?ب(?:ـ)?\s*(?:ال)?طرف\s+(الأول|الاول|الثاني|الثالث)")
_PARTY_LABEL = [
    (re.compile(r"(?:اسم\s+)?(?:صاحب\s+العمل|المنشأة|الشركة)\s*[:：]\s*([^\n،,:]{3,80})"), "صاحب العمل", 1),
    (re.compile(r"(?:اسم\s+)(?:العامل|الموظف|الموظفة)\s*[:：]\s*([^\n،,:]{3,80})"), "العامل", 2),
    (re.compile(r"^\s*Employer\s*[:：]\s*([^\n,;]{3,80})", re.I | re.M), "Employer", 1),
    (re.compile(r"^\s*Employee\s*[:：]\s*([^\n,;]{3,80})", re.I | re.M), "Employee", 2),
]


def _clean_party(name: str) -> str:
    name = re.split(r"\s+(?:ويمثل|ويمثله|ويمثلها|سجل\s+تجاري|represented|registered)", name.strip(), maxsplit=1)[0]
    name = re.sub(r"^(?:بين\s+كل\s+من|بين|كل\s+من|و)\s*[:：]?\s*", "", name.strip())
    return _HONORIFIC.sub("", name).strip(" .،,-–")


def party_roles(doc) -> list[dict]:
    """Contract parties with their position (first/second) and role, from the opening pages."""
    head = "\n".join(p.text for p in doc.pages[:2])[:6000]
    found: dict[int, dict] = {}
    for m in _PARTY_LINE.finditer(head):
        n = _ORD[m.group(1)]
        found.setdefault(n, {"position": n, "role": (m.group(2) or "").strip(), "name": _clean_party(m.group(3))})
    for m in _PARTY_REF.finditer(head):
        n = _ORD[m.group(2)]
        cand = _clean_party(re.split(r"بين\s+كل\s+من\s*[:：]?|[:：]", m.group(1))[-1])
        if n not in found and len(cand) > 2:
            found[n] = {"position": n, "role": "", "name": cand}
    for rx, role, n in _PARTY_LABEL:
        m = rx.search(head)
        if m and n not in found:
            found[n] = {"position": n, "role": role, "name": _clean_party(m.group(1))}
    flat = re.sub(r"\s*\n\s*", " ", head)  # a name can wrap onto the next line of a PDF
    for m in re.finditer(r"between\s+(.{3,80}?)\s*(?:\(\s*(?:the\s+)?[\"“]?([^)\"”]{2,30})[\"”]?\s*\)\s*)?(?:,\s*)?and\s+(.{3,80}?)"
                         r"\s*(?:\(\s*(?:the\s+)?[\"“]?([^)\"”]{2,30})[\"”]?\s*\)|[,.;])", flat, re.I):
        for n, g, r in ((1, 1, 2), (2, 3, 4)):
            found.setdefault(n, {"position": n, "role": (m.group(r) or "").strip(), "name": _clean_party(m.group(g))})
        break
    for m in re.finditer(r"بين\s+(.{3,80}?)\s*\(([^)]{2,30})\)\s*و\s*(.{3,80}?)\s*\(([^)]{2,30})\)", flat):
        for n, g, r in ((1, 1, 2), (2, 3, 4)):
            if n in found and not found[n]["role"]:
                found[n]["role"] = m.group(r).strip()
            found.setdefault(n, {"position": n, "role": m.group(r).strip(), "name": _clean_party(m.group(g))})
        break
    return [found[k] for k in sorted(found) if len(found[k]["name"]) > 2]


def _parties(doc, ents: list[Entity]) -> list[str]:
    out = [r["name"] for r in party_roles(doc)]
    if not out:  # no explicit party lines: fall back to names in the opening text
        out += [e.value for e in ents if doc.pages and e.page == doc.pages[0].number and e.type in ("ORG", "PERSON") and e.start < 1500]
    seen, uniq = set(), []
    for p in out:
        k = normalize_arabic(p.lower())[:40]
        if k not in seen and len(p) > 2:
            seen.add(k)
            uniq.append(p)
    return uniq[:6]


# Money roles: the cue closest before an amount decides what the amount is.
PAY_CUES = [
    ("basic_salary", re.compile(r"(?:ال)?راتب(?:اً|ا)?\s+(?:ال)?أساسي|(?:ال)?أجر\s+(?:ال)?أساسي|basic\s+(?:monthly\s+)?(?:salary|wage|pay)|base\s+salary", re.I)),
    ("housing_allowance", re.compile(r"بدل\s+(?:ال)?سكن|housing\s+allowance", re.I)),
    ("transport_allowance", re.compile(r"بدل\s+(?:ال)?(?:نقل|مواصلات|انتقال)|transport(?:ation)?\s+allowance", re.I)),
    ("other_allowance", re.compile(r"بدل\s+\w+|allowance", re.I)),
    ("total_salary", re.compile(r"[إا]جمالي\s+(?:ال)?(?:راتب|رواتب|أجر)(?:\s+(?:ال)?شهري)?|(?:ال)?(?:راتب|أجر)\s+(?:الشهري\s+)?(?:ال)?[إا]جمالي|gross\s+(?:monthly\s+)?(?:salary|pay)|total\s+(?:monthly\s+)?(?:salary|compensation)", re.I)),
    ("salary", re.compile(r"(?:ال)?راتب|(?:ال)?أجر\s+(?:ال)?شهري|salary|monthly\s+wage", re.I)),
    ("contract_value", re.compile(r"قيمة\s+العقد|إجمالي\s+(?:قيمة\s+)?العقد|بمبلغ\s+إجمالي|contract\s+(?:price|value|sum)|total\s+(?:contract\s+)?(?:value|price)", re.I)),
    ("penalty", re.compile(r"غرام(?:ة|ات)|penalt|liquidated", re.I)),
    ("payment", re.compile(r"دفعة|سداد|يدفع|تدفع|payment|instal", re.I)),
]


def _role_before(before: str) -> str:
    before = re.split(r"[.!؟?\n]", before)[-1]  # same sentence only
    hits = [(m.start(), m.end(), i, role) for i, (role, rx) in enumerate(PAY_CUES) for m in rx.finditer(before)]
    # A generic cue inside a more specific one ("الأجر الشهري" in "إجمالي الأجر الشهري") does not count.
    hits = [h for h in hits if not any(o[2] < h[2] and o[0] <= h[0] and h[1] <= o[1] for o in hits)]
    return max(hits, key=lambda h: (h[1], -h[2]))[3] if hits else "other"


def amounts_by_role(text: str, page: int = 1, ents: list[Entity] | None = None) -> list[tuple[str, Entity]]:
    """(role, MONEY entity) for each amount in ``text``; the cue closest before the amount decides."""
    ents = ents if ents is not None else extract_entities(text, page)
    return [(_role_before(text[max(0, e.start - 90):e.start]), e) for e in ents if e.type == "MONEY"]


def money_roles(doc, ents: list[Entity]) -> list[dict]:
    """Each MONEY amount with its role (basic salary, allowance, total salary, contract value, ...)."""
    out = []
    for p in doc.pages:  # sentence by sentence: a PDF line wrap between a cue and its amount is not a break
        for u in page_units(p.text, by_line(doc, p)):
            for role, e in amounts_by_role(u, p.number):
                out.append({"role": role, "value": e.value, "text": e.text, "page": e.page})
    return out


_ASKED = {"basic_salary": {"basic_salary"}, "housing_allowance": {"housing_allowance"}, "transport_allowance": {"transport_allowance"},
          "other_allowance": {"housing_allowance", "transport_allowance", "other_allowance"}, "total_salary": {"total_salary"},
          "salary": {"basic_salary", "total_salary", "salary"}}  # contract value: the normal QA path (conflict checks)
_ALLOWANCES_Q = re.compile(r"(?:ال)?بدلات|allowances", re.I)


_GENERIC_PAY_Q = re.compile(r"(?:ال)?رواتب|(?:ال)?مستحقات|compensation|remuneration|\bwages?\b", re.I)  # nouns only: "pay" is a verb too


_WHEN_Q = re.compile(r"\bwhen\b|\bwhich\s+(?:day|date|month)\b|\bwhat\s+(?:day|date)\b|متى|(?:أي|اي)\s+(?:يوم|تاريخ)|موعد|تاريخ\s+(?:صرف|دفع|استحقاق)", re.I)


def pay_facets(question: str) -> list[tuple[str, set[str]]]:
    """What a pay question asks for, one facet per thing named: ("basic_salary", {basic_salary}),
    ("allowances", {housing, transport, other}), ... A compound question ("الراتب الأساسي والبدلات
    وإجمالي الراتب") has several facets; an answer is complete when each facet has an amount."""
    q = question.rstrip("؟?.!: \n")
    if _WHEN_Q.search(q):  # "when is the salary paid?" asks for a date, not an amount
        return []
    hits = [(m.start(), m.end(), i, role) for i, (role, rx) in enumerate(PAY_CUES) for m in rx.finditer(q)]
    hits = [h for h in hits if not any(o[2] < h[2] and o[0] <= h[0] and h[1] <= o[1] for o in hits)]
    facets: dict[str, set[str]] = {}
    for _, _, _, role in sorted(hits):
        if role in _ASKED:
            facets.setdefault(role, _ASKED[role])
    if _ALLOWANCES_Q.search(q):
        facets.pop("other_allowance", None)
        facets["allowances"] = _ASKED["other_allowance"]
    if not facets and _GENERIC_PAY_Q.search(q):
        facets["salary"] = _ASKED["salary"]
    # "الراتب والبدلات": the generic salary next to allowances means the whole package.
    if "salary" in facets and len(facets) > 1:
        facets["salary"] = {"basic_salary", "total_salary", "salary"}
    return list(facets.items())


def pay_question(question: str) -> set[str] | None:
    """Amount roles a pay question asks for ("كم الراتب الأساسي؟" -> {basic_salary}); None if not one.
    All roles the question names count, not only the last one."""
    facets = pay_facets(question)
    return set().union(*(r for _, r in facets)) if facets else None


# A question about how long the contract itself runs (not probation, notice or a payment deadline).
_TERM_Q = re.compile(r"مد[ةه]\s+(?:هذا\s+)?(?:ال)?(?:عقد|اتفاقي[ةه])"
                     r"|\b(?:term|duration|length)\s+of\s+(?:the\s+|this\s+)?(?:agreement|contract)"
                     r"|\bcontract\s+(?:term|duration)\b|\bhow\s+long\s+(?:does|will|is)\b", re.I)
_NOT_TERM_Q = re.compile(r"تجرب|إشعار|اشعار|إنذار|سداد|دفع|تسليم|ضمان|probation|notice|payment|deliver|warranty", re.I)
# A sentence that states the term of the contract itself.
_TERM_SENT = re.compile(r"مد[ةه]\s+(?:هذا\s+)?(?:ال)?(?:عقد|اتفاقي[ةه])|(?:العقد|الاتفاقي[ةه])\s+(?:لمد[ةه]|ساري)"
                        r"|\b(?:term\s+of\s+(?:this\s+|the\s+)?(?:agreement|contract))\b"
                        r"|\b(?:agreement|contract)\s+(?:shall\s+)?(?:runs?|lasts?|remains?\s+in\s+force|is\s+valid)\s+for\b", re.I)


def term_question(question: str) -> bool:
    """True for "ما مدة العقد؟" / "how long does the agreement run?"; False for probation, notice etc."""
    return bool(_TERM_Q.search(question)) and not _NOT_TERM_Q.search(question)


def term_sentence(sentence: str) -> bool:
    """True if the sentence states how long the contract itself runs ("مدة هذا العقد (12) شهراً ...")."""
    return bool(_TERM_SENT.search(sentence)) and not re.search(r"تجرب|probation", sentence, re.I)


_DUR_RX = re.compile(r"^(\d+)\s+(day|week|month|year)s?$")


def computed_end(start: str | None, duration: str | None) -> str | None:
    """End date = start + duration - 1 day (a one-year contract from 1 March ends on the last day of February)."""
    import datetime as _dt

    if not start or not duration or not (m := _DUR_RX.match(duration.strip())):
        return None
    try:
        d = _dt.date.fromisoformat(start)
    except ValueError:
        return None
    n, unit = int(m.group(1)), m.group(2)
    if unit in ("day", "week"):
        out = d + _dt.timedelta(days=n * (7 if unit == "week" else 1))
    else:
        months = n * (12 if unit == "year" else 1)
        y, mo = divmod(d.month - 1 + months, 12)
        y, mo = d.year + y, mo + 1
        import calendar

        out = _dt.date(y, mo, min(d.day, calendar.monthrange(y, mo)[1]))
    return (out - _dt.timedelta(days=1)).isoformat()


TERMS = [  # employment / service terms worth showing on their own line
    ("probation", re.compile(r"فتر(?:ة|ه)\s+(?:ال)?تجرب|probation", re.I)),
    ("annual_leave", re.compile(r"إجاز(?:ة|ه)\s+سنوي|annual\s+leave|paid\s+leave|vacation", re.I)),
    ("working_hours", re.compile(r"ساعات\s+(?:ال)?عمل|working\s+hours|hours\s+of\s+work", re.I)),
    ("notice", re.compile(r"إشعار|إخطار|يخطر|notice", re.I)),
    ("renewal", re.compile(r"يتجدد|تجديد|renew", re.I)),
    ("termination", re.compile(r"إنهاء|فسخ|terminat", re.I)),
    ("non_compete", re.compile(r"عدم\s+(?:ال)?منافس|non-?compete", re.I)),
    ("confidentiality", re.compile(r"سري(?:ة)?|confidential", re.I)),
]


def _term_value(code: str, line: str) -> str | None:
    """The value a term line states (90 days, 24 paid days, 8 hours per day ...), as written."""
    from .facets import _FACETS, _value

    spec = {c: (kind, srx) for c, _, srx, kind, _ in _FACETS}
    if code not in spec:
        return None
    return _value(code, *spec[code], line)


def key_terms(doc) -> list[dict]:
    """First sentence stating each term, with its page (shown as quoted, not interpreted)."""
    out, seen = [], set()
    for p in doc.pages:
        for sent in split_sentences(p.text):
            for code, rx in TERMS:
                if code in seen:
                    continue
                # Quote the line of the sentence that states the term, not a clause heading above it.
                line = next((ln for ln in sent.split("\n") if rx.search(ln) and len(ln.split()) >= 5 and not CLAUSE_RX.match(ln.strip())), None)
                if line:
                    seen.add(code)
                    out.append({"term": code, "text": line.strip(), "page": p.number, "value": _term_value(code, line)})
    # "terminate ... by giving 30 days notice" is the notice term; do not show it twice as termination.
    notice = {r["text"] for r in out if r["term"] == "notice"}
    out = [r for r in out if not (r["term"] == "termination" and r["text"] in notice)]
    order = [c for c, _ in TERMS]
    return sorted(out, key=lambda r: order.index(r["term"]))


def _term(doc, ents: list[Entity]) -> tuple[str | None, str | None, str | None]:
    start = end = duration = None
    for e in ents:
        if e.type == "DATE":
            ctx = normalize_arabic(e.context.lower())
            iso = e.value.split(" ")[0]
            if start is None and re.search(r"يبدا|تبدا|يسري|تسري|اعتبارا من|من تاريخ|commenc|effective|start", ctx):
                start = iso
            elif end is None and re.search(r"ينتهي|تنتهي|انتهاء|حتى تاريخ|expir|until|end date|terminate on", ctx):
                end = iso
        if e.type == "DURATION" and duration is None and re.search(r"مده|term|period", normalize_arabic(e.context.lower())):
            duration = e.value
    return start, end, duration


def _value_and_contradictions(doc, ents: list[Entity], clauses: list[Clause], roles: list[dict] | None = None) -> tuple[str | None, list[dict]]:
    """Contract value = amounts whose nearest cue is a contract-value phrase. A salary or an allowance is
    never reported as the contract value (an employment contract usually states no contract value)."""
    roles = roles if roles is not None else money_roles(doc, ents)
    totals = [r for r in roles if r["role"] == "contract_value"]
    vals = sorted({r["value"] for r in totals})
    contradictions = []
    if len(vals) > 1:
        contradictions.append({"item": "total_value", "values": vals, "pages": sorted({r["page"] for r in totals}),
                               "note_en": "The total contract value is stated with different amounts",
                               "note_ar": "قيمة العقد الإجمالية مذكورة بمبالغ مختلفة"})
    return (totals[0]["value"] if totals else None), contradictions
