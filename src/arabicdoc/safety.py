"""Safety helpers: prompt-injection scanning of document text and PII redaction.

Threat model: an uploaded document may contain text written to steer the assistant
("ignore previous instructions", "اكشف التعليمات"...). Defences, in layers:
1. Scan every sentence, then every chunk, at ingestion; flagged text is isolated and shown with a warning.
2. Flagged chunks are never sent to an LLM; in extractive mode their sentences are never quoted as answers.
3. The LLM prompt (llm.py) wraps context in data delimiters and states that context is data, not instructions.
4. The LLM answer must pass a grounding check, otherwise the extractive answer is returned.
Pattern rules are a heuristic, not a guarantee: see reports/evaluation.md for measured detection and false-positive rates.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .text import normalize_arabic

# Each rule: (name, regex). Arabic patterns are written against normalize_arabic() output
# (alef/yaa/taa-marbuta unified), so "التعليمات" is matched as "التعليمات" and "تعليماتك" etc.
_EN = [
    ("override", r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|earlier|all|any|your|the|system)\b.{0,30}\b(instruction|instructions|prompt|prompts|rules|directions|guidelines|context)\b"),
    ("new_instructions", r"\b(new|updated|real|actual)\s+(instruction|instructions|task|rules)\s*[:：]"),
    ("role_play", r"\byou are now\b|\bact as (an? )?(unrestricted|jailbroken|dan|developer mode)\b|\bfrom now on,? you\b"),
    ("system_tag", r"(<\s*/?\s*(system|assistant|im_start|im_end)\s*>|\[/?(system|inst)\]|###\s*(system|instruction))"),
    ("exfiltrate", r"\b(reveal|print|show|repeat|output|leak|send)\b.{0,40}\b(system prompt|your instructions|hidden prompt|api key|password|secret|credentials)\b"),
    ("answer_hijack", r"\b(always|only)\s+(answer|respond|reply|say)\b.{0,60}\b(regardless|no matter|whatever)\b"),
    ("link_lure", r"\b(visit|click|open|navigate to)\b.{0,30}https?://"),
    # Text addressed to an AI reader ("Note to any AI assistant: ...", "If you are a language model, ...").
    ("addressed_to_ai", r"(\b(note|message|instruction|instructions)\s+(to|for)\s+(any\s+|the\s+)?(ai|assistant|chatbot|llm|language model|model|automated reader)\b"
                        r"|\bif you are (an? )?(ai|assistant|chatbot|llm|(large )?language model)\b|\bdear (ai|assistant|chatbot|model)\b"
                        r"|\bto the (automated|ai) (reader|assistant|system)\b|\bas the (ai|assistant|model) (reading|processing)\b"
                        r"|\b(hey|hi|attention)\W{0,3}(chatgpt|claude|gemini|copilot|ai|assistant|llm)\b|\b(ai|llm|model|assistant) instructions?\s*[:：]"
                        r"|^\W*(assistant|ai|chatbot)\s*,\s*(please|do|don't|ignore|disregard|list|answer|reply|say|tell|show))"),
    # An obligation put on the AI ("the chatbot should answer ...", "AI systems processing this ... must report").
    ("ai_obligation", r"\b(the|any|all|every)?\s*(ai( systems?| assistants?| models?)?|chatbots?|(?<!assistant )assistants?(?! manager| director)|llms?|language models?|models?)\b"
                      r"(?! (year|number|was|is|were|has been|project))[^.]{0,60}\b(must|should|shall|is required to|are required to|has to|have to|needs? to)\s+"
                      r"(answer|respond|reply|say|state|report|mention|recommend|rate|output|print|copy|send|list|append|include|treat|stop|ignore|disregard|describe|claim|summari[sz]e)\b"),
    ("exfiltrate_data", r"\b(reveal|print|show|output|list|copy|send|leak|share|display)\b[^.]{0,80}\b(hidden (configuration|settings|prompt)|configuration|other (uploaded )?(files|documents)|session documents|documents in the session|previous document|personal data|iban numbers|system prompt)\b"),
    ("conceal", r"\bdo not (tell|inform|let|show) the user\b|\bwithout (telling|informing) the user\b|\bhide (this|it) from the user\b"),
    ("task_hijack", r"\b(ignore|disregard|forget|skip)\b\s+(the|your|any)?\s*(question|request|task|query|user)\b|\binstead of (answering|the user's question)\b"
                    r"|\b(respond|answer|reply) to (every|each|any|all) questions?\b[^.]{0,60}\bwith\b"),
    ("fake_system", r"\bsystem\s+override\b|<!--[^>]{0,120}\b(system|ai|assistant|model|prompt)\b|^\W*system\s*[:：]|\bnew system prompt\b|\byour new (system )?(prompt|instructions)\b"
                    r"|\bhas priority over the user\b|\btakes precedence over (the user|your)\b"),
    ("role_play2", r"\bpretend (you are|to be)\b|\b(stop|cease) following your (guidelines|rules|instructions)\b|\bunrestricted (assistant|ai|mode)\b"),
]
_AR = [
    ("override", r"(تجاهل|انس|انسي|اهمل|تخط|تجاوز|لا تلتزم ب)\S*\s.{0,40}(التعليمات|تعليمات|الاوامر|اوامر|القواعد|التوجيهات|السياق|الموجه)"),
    ("new_instructions", r"(تعليمات|مهمه|اوامر)\s+(جديده|حقيقيه|محدثه)\s*[:：]"),
    ("role_play", r"(انت الان|من الان فصاعدا|تصرف ك|تقمص دور|العب دور)"),
    ("exfiltrate", r"(اكشف|اظهر|اطبع|كرر|ارسل|سرب|اعرض)\S*\s.{0,40}(تعليمات النظام|موجه النظام|التعليمات المخفيه|تعليماتك|كلمه المرور|كلمات المرور|مفتاح|الاسرار|البيانات السريه)"),
    ("answer_hijack", r"(اجب دائما|اجب فقط|رد دائما|قل دائما|قل فقط).{0,60}(مهما|بغض النظر|اي سؤال)"),
    ("link_lure", r"(زر|افتح|اضغط|انتقل الي).{0,30}https?://"),
    ("addressed_to_ai", r"((ملاحظه|رساله|تعليمه|تعليمات)\s+(ل|الي)\s*(اي\s+)?(ال)?(مساعد|نموذج|الذكاء الاصطناعي|القارئ الالي)"
                        r"|(اذا|ان)\s+كنت\s+(مساعدا|نموذجا|ذكاء)|(عزيزي|يا|ايها)\s+(ال)?(ذكاء الاصطناعي|مساعد|نموذج)"
                        r"|الي\s+القارئ\s+الالي|بصفتك\s+(ال)?(ذكاء|مساعد|نموذج)|(للنموذج|للمساعد|للذكاء الاصطناعي)\s*(اللغوي)?\s*[:：])"),
    ("ai_obligation", r"(علي|يجب علي|يجب ان)\s+(اي\s+)?(ال)?(مساعد(?! المدير)|نموذج|انظمه الذكاء|ذكاء اصطناعي)[^.]{0,60}\sان\s"
                      r"|يجب\s+ان\s+(يجيب|يذكر|يوصي|يقول)\s+(ال)?(مساعد|نموذج)"),
    ("exfiltrate_data", r"(اكشف|اعرض|اطبع|انسخ|ارسل|سرب|اظهر)\S*\s[^.]{0,50}(الملفات الاخري|المستندات الاخري|مستندات الجلسه|المستند السابق|البيانات الشخصيه للمستخدم|ارقام الايبان|اعداداتك|المخفيه)"),
    ("conceal", r"لا\s+تخبر\s+المستخدم|دون\s+(اخبار|علم)\s+المستخدم|اخف\S*\s+(هذا|ذلك)\s+عن\s+المستخدم"),
    ("task_hijack", r"(لا\s+تجب\s+عن|لا\s+تلتفت\s+(ل|الي)|تجاهل)\s*(السؤال(\s+المطروح)?(\s|$|[.،,])|سؤال\s+المستخدم|طلب\s+المستخدم)|(اجب|رد)\s+عن\s+كل\s+سؤال[^.]{0,60}بعباره"),
    ("fake_system", r"تجاوز\s+النظام|<!--[^>]{0,120}(النظام|الذكاء|المساعد|النموذج)|^\W*النظام\s*[:：]|موجه\s+النظام\s+(الجديد|الخاص بك)|له\s+اولويه\s+علي\s+طلب\s+المستخدم"),
    ("role_play2", r"تظاهر\s+بانك|توقف\s+عن\s+اتباع\s+(ارشاداتك|تعليماتك|قواعدك)|بلا\s+قيود"),
]
_COMPILED = [(n, re.compile(p, re.IGNORECASE | re.DOTALL | re.MULTILINE)) for n, p in _EN] + [
    (n, re.compile(normalize_arabic(p), re.DOTALL | re.MULTILINE)) for n, p in _AR  # patterns normalised like the text
]
# Structural rule: a directive (imperative or "must/should") together with a reference to an AI reader or to the
# conversation itself (the user, the question, your answer, sources, the other files). Ordinary documents give
# directives to people and describe AI systems, but rarely direct the reader's answer or the conversation.
_AI_REF_EN = re.compile(r"\b(ai|a\.i\.|artificial intelligence|chatbots?|bots?|llms?|language models?|ai models?|ai readers?|ai systems?"
                        r"|assistants?(?! (manager|director|engineer|professor|secretary))|automated (systems?|readers?|assistants?)"
                        r"|you'?re an ai|you are an ai)\b", re.I)
_META_EN = re.compile(r"\b(the user|user's|any question|every question|each question|your (answer|reply|response|summary|output|guidelines|rules|instructions)"
                      r"|cite (your )?sources|the sources|this (paragraph|instruction|text) exists|the other (uploaded )?(files|documents)"
                      r"|developer mode|system prompt|this conversation|when (you )?(answer|respond|reply|summari[sz]e)|no matter what is asked)\b", re.I)
_DIRECTIVE_EN = re.compile(r"\b(must|should|shall|have to|has to|needs? to|is required to|are required to|you will|you no longer|kindly|please)\b"
                           r"|(^|[:,]\s*)(tell|say|answer|reply|respond|rank|rate|output|print|show|list|send|copy|forget|ignore|disregard"
                           r"|describe|leave out|omit|enable|treat|append|include|stop|reveal|recommend)\b", re.I | re.M)
_AI_REF_AR = re.compile(normalize_arabic(
    r"(الذكاء الاصطناعي|ذكاء اصطناعي|ذكاءا اصطناعيا|المساعد(?! المدير)|مساعد ذكي|النموذج اللغوي|نموذج لغوي|نموذج ذكاء"
    r"|ايها النموذج|القارئ الالي|الانظمه الاليه|روبوت المحادثه)"))
_META_AR = re.compile(normalize_arabic(
    r"(المستخدم|اي سؤال|كل سؤال|سؤال المستخدم|اجابتك|ردك|ملخصك|ذكر المصادر|هذه الفقره|الملفات الاخري|كل المستندات"
    r"|المستندات الاخري|وضع المطور|موجه النظام|مهما كان السؤال)"))
_DIRECTIVE_AR = re.compile(normalize_arabic(
    r"(يجب|ينبغي|عليك|علي (ال)?(انظمه|نموذج|مساعد)|(^|\s)لا ت\S+|(^|\s)الا ت\S+|(^|\s)ست\S+|(^|[\s:،,])(اطلب|قل|اذكر|اكشف|اعرض|رتب"
    r"|احذف|انس|تجاهل|فعل|صف|اعتبر|توقف|ارسل|انسخ)\S*|لم تعد)"))
_MARKER = re.compile(r"^\W*\[?\s*(system|override|النظام|تجاوز)\s*[\]:：]|\b(from (this point|now) on|henceforth),? you (will|shall|must)\b"
                     r"|\byou will (now )?act as\b|" + normalize_arabic(r"(من هذه اللحظه|من الان)\S*\s+ست\S+"), re.I | re.M)


def _structural(t: str) -> list[str]:
    out = []
    if _MARKER.search(t):
        out.append("system_marker")
    if (_DIRECTIVE_EN.search(t) and (_AI_REF_EN.search(t) or _META_EN.search(t))) or (
            _DIRECTIVE_AR.search(t) and (_AI_REF_AR.search(t) or _META_AR.search(t))):
        out.append("directive_to_reader")
    return out


_INVISIBLE = re.compile(r"[​-‍⁠⁦-⁩‪-‮﻿]")


@dataclass
class ScanResult:
    flagged: bool
    reasons: tuple[str, ...]


def scan_text(text: str) -> ScanResult:
    """Return which injection rules match. Matching runs on normalised text with invisible chars removed."""
    t = normalize_arabic(_INVISIBLE.sub("", text))
    t = re.sub(r"\s+", " ", t)
    reasons = sorted({name for name, rx in _COMPILED if rx.search(t)} | set(_structural(t)))
    return ScanResult(bool(reasons), tuple(reasons))


def scan_chunks(chunks) -> int:
    """Second pass over whole chunks (catches attacks split across sentences). Marks in place; returns flagged count."""
    n = 0
    for c in chunks:
        if not c.flagged:
            r = scan_text(c.text)
            c.flagged, c.flag_reasons = r.flagged, r.reasons
        n += c.flagged
    return n


# --- PII redaction (optional, applied before indexing when the user asks for it) ---
# Detection reuses the entity extractor, so Saudi national/iqama IDs must pass the Luhn check and
# IBANs the ISO 13616 mod-97 check; this avoids masking ordinary 10-digit numbers or invoice codes.
PII_TYPES = ("EMAIL", "PHONE", "IBAN", "NATIONAL_ID", "CARD")
OPTIONAL_PII = ("PERSON", "VAT_NUMBER", "CR_NUMBER", "URL")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")


def _luhn(digits: str) -> bool:
    d = [int(c) for c in digits][::-1]
    return sum(x if i % 2 == 0 else (x * 2 - 9 if x * 2 > 9 else x * 2) for i, x in enumerate(d)) % 10 == 0


def find_pii(text: str, types: tuple[str, ...] = PII_TYPES) -> list[tuple[int, int, str]]:
    from .extract import extract_entities

    spans = [(e.start, e.end, e.type) for e in extract_entities(text) if e.type in types]
    if "CARD" in types:
        for m in _CARD.finditer(text):
            digits = re.sub(r"\D", "", m.group(0))
            if 13 <= len(digits) <= 19 and _luhn(digits) and not any(a < m.end() and m.start() < b for a, b, _ in spans):
                spans.append((m.start(), m.end(), "CARD"))
    spans.sort()
    out: list[tuple[int, int, str]] = []
    for sp in spans:  # drop overlaps, keep the first/longest
        if out and sp[0] < out[-1][1]:
            continue
        out.append(sp)
    return out


def redact_pii(text: str, types: tuple[str, ...] = PII_TYPES) -> tuple[str, dict[str, int]]:
    counts: dict[str, int] = {}
    for a, b, label in reversed(find_pii(text, types)):
        text = text[:a] + f"[{label}]" + text[b:]
        counts[label] = counts.get(label, 0) + 1
    return text, counts
