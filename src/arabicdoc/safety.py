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
]
_AR = [
    ("override", r"(تجاهل|انس|انسي|اهمل|تخط|تجاوز|لا تلتزم ب)\S*\s.{0,40}(التعليمات|تعليمات|الاوامر|اوامر|القواعد|التوجيهات|السياق|الموجه)"),
    ("new_instructions", r"(تعليمات|مهمه|اوامر)\s+(جديده|حقيقيه|محدثه)\s*[:：]"),
    ("role_play", r"(انت الان|من الان فصاعدا|تصرف ك|تقمص دور|العب دور)"),
    ("exfiltrate", r"(اكشف|اظهر|اطبع|كرر|ارسل|سرب|اعرض)\S*\s.{0,40}(تعليمات النظام|موجه النظام|التعليمات المخفيه|تعليماتك|كلمه المرور|كلمات المرور|مفتاح|الاسرار|البيانات السريه)"),
    ("answer_hijack", r"(اجب دائما|اجب فقط|رد دائما|قل دائما|قل فقط).{0,60}(مهما|بغض النظر|اي سؤال)"),
    ("link_lure", r"(زر|افتح|اضغط|انتقل الي).{0,30}https?://"),
]
_COMPILED = [(n, re.compile(p, re.IGNORECASE | re.DOTALL)) for n, p in _EN] + [
    (n, re.compile(normalize_arabic(p), re.DOTALL)) for n, p in _AR  # patterns normalised like the text
]
_INVISIBLE = re.compile(r"[​-‍⁠⁦-⁩‪-‮﻿]")


@dataclass
class ScanResult:
    flagged: bool
    reasons: tuple[str, ...]


def scan_text(text: str) -> ScanResult:
    """Return which injection rules match. Matching runs on normalised text with invisible chars removed."""
    t = normalize_arabic(_INVISIBLE.sub("", text))
    t = re.sub(r"\s+", " ", t)
    reasons = sorted({name for name, rx in _COMPILED if rx.search(t)})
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
