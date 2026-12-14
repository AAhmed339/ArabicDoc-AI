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


def _party(sent: str) -> str:
    for rx, label in PARTY_PATTERNS:
        m = rx.search(sent)
        if m:
            return label or m.group(m.lastindex or 0).strip()
    return ""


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
            if _has(sn, PROHIBITION):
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
                flags.append(Flag(code, "medium", f"لا يوجد بند واضح: {t_ar}", f"No clear clause: {t_en}", "", None))
    penalty = next((f for f in flags if f.code == "penalty"), None)
    if penalty and not re.search(r"بحد\s+أقصى|حد\s+أعلى|لا\s+تتجاوز|لا\s+يتجاوز|cap(?:ped)?\b|maximum|not\s+exceed", full, re.I):
        flags.append(Flag("uncapped_penalty", "high", "غرامات دون حد أقصى", "Penalties with no stated cap",
                          penalty.evidence, penalty.page, penalty.clause))

    parties = _parties(doc, ents)
    start, end, duration = _term(doc, ents)
    total, contradictions = _value_and_contradictions(doc, ents, clauses)
    if start and end and end < start:
        contradictions.append({"item": "term", "values": [start, end], "pages": [],
                               "note_en": "End date is before start date", "note_ar": "تاريخ الانتهاء يسبق تاريخ البداية"})
    durations = {e.value for e in ents if e.type == "DURATION" and re.search(r"مدة\s+(?:هذا\s+)?العقد|مدة\s+الاتفاقية|term\s+of\s+(?:this\s+)?(?:agreement|contract)", e.context, re.I)}
    if len(durations) > 1:
        contradictions.append({"item": "duration", "values": sorted(durations), "pages": sorted({e.page for e in ents if e.value in durations}),
                               "note_en": "The contract term is stated with different durations",
                               "note_ar": "مدة العقد مذكورة بقيم مختلفة"})
    return ContractReport(parties, start, end, duration, total, clauses, findings, flags, contradictions, ents)


def _parties(doc, ents: list[Entity]) -> list[str]:
    first = doc.pages[0].text[:3000] if doc.pages else ""
    out: list[str] = []
    for m in re.finditer(r"^\s*(?:الطرف\s+(?:الأول|الاول|الثاني))\s*[:：\-–]\s*([^\n،,:]{3,80})", first, re.M):
        out.append(m.group(1).strip())
    for m in re.finditer(r"between\s+(.{3,80}?)\s*(?:\([^)]{0,30}\)\s*)?(?:,\s*)?and\s+(.{3,80}?)\s*(?:\(|[,.;\n])", first, re.I):
        out += [m.group(1).strip(), m.group(2).strip()]
    if not out:  # no explicit party lines: fall back to names in the opening text
        out += [e.value for e in ents if e.page == doc.pages[0].number and e.type in ("ORG", "PERSON") and e.start < 1500]
    seen, uniq = set(), []
    for p in out:
        k = normalize_arabic(p.lower())[:40]
        if k not in seen and len(p) > 2:
            seen.add(k)
            uniq.append(p)
    return uniq[:6]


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


def _value_and_contradictions(doc, ents: list[Entity], clauses: list[Clause]) -> tuple[str | None, list[dict]]:
    total_rx = re.compile(r"قيمة\s+العقد|إجمالي\s+(?:قيمة\s+)?العقد|المبلغ\s+الإجمالي|بمبلغ\s+إجمالي|contract\s+(?:price|value|sum)|total\s+(?:contract\s+)?(?:value|price|amount)", re.I)
    totals = [e for e in ents if e.type == "MONEY" and total_rx.search(e.context)]
    vals = sorted({e.value for e in totals})
    contradictions = []
    if len(vals) > 1:
        contradictions.append({"item": "total_value", "values": vals, "pages": sorted({e.page for e in totals}),
                               "note_en": "The total contract value is stated with different amounts",
                               "note_ar": "قيمة العقد الإجمالية مذكورة بمبالغ مختلفة"})
    return (totals[0].value if totals else None), contradictions
