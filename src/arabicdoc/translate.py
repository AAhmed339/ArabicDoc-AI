"""Arabic <-> English machine translation with MarianMT (Helsinki-NLP opus-mt, Apache-2.0),
run as int8 ONNX models with greedy decoding. No PyTorch, no external API.

Measured on 300 sentences of the OPUS-100 test split (reports/evaluation.md): ar->en BLEU 47.3 /
chrF 67.0, en->ar BLEU 27.2 / chrF 53.8. OPUS-100 comes from the same OPUS collection the models
were trained on, so these scores are likely optimistic. Long documents are translated sentence
by sentence, so cross-sentence context (pronouns, terminology) is not carried over.
"""

from __future__ import annotations

import json
import re

import numpy as np

from . import models
from .text import detect_language, split_sentences

MAX_SENTENCES = 400  # per request, to keep the free tier responsive


class MarianTranslator:
    def __init__(self, key: str) -> None:
        self.key = key
        self.enc = models.session(key, "onnx/encoder_model_quantized.onnx")
        self.dec = models.session(key, "onnx/decoder_model_quantized.onnx")
        self.tok = models.tokenizer(key)
        cfg = json.loads(models.model_file(key, "config.json").read_text(encoding="utf-8"))
        self.start, self.eos, self.pad = cfg["decoder_start_token_id"], cfg["eos_token_id"], cfg["pad_token_id"]

    def translate(self, texts: list[str], batch_size: int = 8, max_new: int = 256) -> list[str]:
        out: list[str] = []
        for s in range(0, len(texts), batch_size):
            batch = texts[s:s + batch_size]
            encs = [self.tok.encode(t).ids[:400] for t in batch]
            L = max(len(e) for e in encs)
            ids = np.array([e + [self.pad] * (L - len(e)) for e in encs], dtype=np.int64)
            mask = np.array([[1] * len(e) + [0] * (L - len(e)) for e in encs], dtype=np.int64)
            hidden = self.enc.run(None, {"input_ids": ids, "attention_mask": mask})[0]
            dec = np.full((len(batch), 1), self.start, dtype=np.int64)
            done = np.zeros(len(batch), dtype=bool)
            for _ in range(min(max_new, int(L * 1.6) + 10)):
                logits = self.dec.run(["logits"], {"encoder_attention_mask": mask, "input_ids": dec,
                                                   "encoder_hidden_states": hidden})[0][:, -1, :]
                logits[:, self.pad] = -np.inf
                nxt = np.where(done, self.pad, logits.argmax(-1))
                dec = np.concatenate([dec, nxt[:, None]], axis=1)
                done |= nxt == self.eos
                if done.all():
                    break
            for row in dec[:, 1:]:
                toks = [int(t) for t in row if t != self.pad]
                if self.eos in toks:
                    toks = toks[:toks.index(self.eos)]
                out.append(self.tok.decode(toks).replace("▁", " ").strip())
        return out


_cache: dict[str, MarianTranslator] = {}


def translator(src: str, tgt: str) -> MarianTranslator:
    key = f"mt-{src}-{tgt}"
    if key not in models.REGISTRY:
        raise ValueError(f"No translation model for {src}->{tgt}")
    if key not in _cache:
        # Keep one direction in memory at a time (~250-350 MB each) to stay inside free-hosting limits.
        for other in [k for k in _cache if k != key]:
            models.release(other)
            del _cache[other]
        _cache[key] = MarianTranslator(key)
    return _cache[key]


def release_all() -> None:
    for key in list(_cache):
        models.release(key)
    _cache.clear()


# ---------------------------------------------------------------- protected values
# Dates, amounts with their currency, percentages and known place names are taken out of a sentence before
# translation and written back in the target language by rule, so the model cannot reorder a date, merge a year
# into an amount or rename a city. The masked translation is accepted only if every placeholder comes back
# exactly once; otherwise the plain translation is used and number checks flag it (fix_numbers, number_mismatches).
_MONTHS_EN = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
              "November", "December"]
_MONTHS_AR = ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"]  # noqa: E501
_AR_MONTH_ALT = {"ابريل": 3, "اغسطس": 7, "اكتوبر": 9}
CITIES = {  # Saudi cities: Arabic -> the usual English spelling
    "المدينة المنورة": "Al Madinah", "مكة المكرمة": "Makkah", "الرياض": "Riyadh", "جدة": "Jeddah", "الدمام": "Dammam",
    "الخبر": "Al Khobar", "الظهران": "Dhahran", "الطائف": "Taif", "تبوك": "Tabuk", "أبها": "Abha", "بريدة": "Buraidah",
    "حائل": "Hail", "جازان": "Jazan", "نجران": "Najran", "الأحساء": "Al Ahsa", "ينبع": "Yanbu", "الجبيل": "Jubail",
    "القصيم": "Al Qassim", "خميس مشيط": "Khamis Mushait", "مكة": "Makkah", "المدينة": None,
}
_CUR_AR = r"ريال(?:اً|ا)?\s+سعودي(?:اً|ا)?|ريال(?:اً|ا)?|ر\.س\.?|﷼"
_CUR = {"ar": _CUR_AR, "en": r"SAR|SR|Saudi\s+Riyals?|riyals?"}
_NUMV = r"\d[\d,٬.]*\d|\d"
_SPANS = [
    ("money", re.compile(rf"(?P<n>{_NUMV})\s*(?:{_CUR_AR})|(?:SAR|SR)\s*(?P<n2>{_NUMV})|(?P<n3>{_NUMV})\s*(?:SAR|SR|Saudi\s+Riyals?|riyals?)\b", re.I)),  # noqa: E501
    ("date", re.compile(r"\b(?P<d>\d{1,2})/(?P<m>\d{1,2})/(?P<y>\d{4})\b"
                        rf"|(?P<d2>\d{{1,2}})\s+(?P<mn>{'|'.join(_MONTHS_AR + list(_AR_MONTH_ALT) + _MONTHS_EN)})\s+(?P<y2>\d{{4}})", re.I)),  # noqa: E501
    ("pct", re.compile(rf"(?P<n>{_NUMV})\s*[%٪]|(?P<n2>{_NUMV})\s+(?:في\s+المائة|بالمائة|بالمئة|percent)\b", re.I)),
    ("city", re.compile("|".join(sorted((re.escape(c) for c, e in CITIES.items() if e), key=len, reverse=True)))),
]


def _render(kind: str, m: re.Match, target: str) -> str:
    g = m.groupdict()
    if kind == "money":
        n = g.get("n") or g.get("n2") or g.get("n3")
        return f"SAR {n}" if target == "en" else f"{n} ريال سعودي"
    if kind == "pct":
        return f"{g.get('n') or g.get('n2')}%"
    if kind == "city":
        return CITIES[m.group()] if target == "en" else m.group()
    if g.get("d"):
        d, mo, y = int(g["d"]), int(g["m"]), g["y"]
        if not 1 <= mo <= 12:
            return m.group()
    else:
        d, y, name = int(g["d2"]), g["y2"], g["mn"]
        mo = (_MONTHS_AR.index(name) + 1 if name in _MONTHS_AR else _AR_MONTH_ALT[name] + 1 if name in _AR_MONTH_ALT
              else [x.lower() for x in _MONTHS_EN].index(name.lower()) + 1)
    return f"{d} {_MONTHS_EN[mo - 1]} {y}" if target == "en" else f"{d} {_MONTHS_AR[mo - 1]} {y}"


def protect(sentence: str, target: str) -> tuple[str, list[str]]:
    """Replace protected spans with @@0@@, @@1@@, ... and return their target-language renderings."""
    vals: list[str] = []
    out = sentence
    for kind, rx in _SPANS:
        def sub(m: re.Match, kind=kind) -> str:
            vals.append(_render(kind, m, target))
            return f"@@{len(vals) - 1}@@"
        out = rx.sub(sub, out)
    return out, vals


_STYLES = [("ENT{}", r"\bE?N[Tt]0*{}\b"), ("X{}", r"\bX{}\b")]
_LETTERS = "ABCDEFGHJKLMNPQRSTUVWYZ"


def _restore(tr: str, vals: list[str], style: int) -> str | None:
    for i, v in enumerate(vals):
        key = str(i + 1) if style == 0 else _LETTERS[i % len(_LETTERS)]
        rx = re.compile(_STYLES[style][1].format(re.escape(key)), re.I)
        if len(rx.findall(tr)) != 1:
            return None
        tr = rx.sub(lambda _m, v=v: v, tr)
    return tr


def glossary(tr: str, target: str) -> str:
    """Saudi business terms the models translate loosely."""
    if target == "en":
        for a, b in [(r"\bprobationary period\b", "probation period"), (r"\btest period\b", "probation period"),
                     (r"\btrial period\b", "probation period"), (r"\bhousing allowance\b", "housing allowance"),
                     (r"\btransport allowance\b", "transportation allowance"),
                     (r"\b(?:rials?|riyals?)\b(?! \d)", "SAR"), (r"\bMedina\b", "Al Madinah")]:
            tr = re.sub(a, b, tr, flags=re.I)
        cities = "|".join(re.escape(e) for e in CITIES.values() if e)
        tr = re.sub(rf"\b(?:on|at) (?=(?:{cities})\b)", "in ", tr)
    else:
        for a, b in [(r"فترة الاختبار|فترة تجريبية|الفترة التجريبية", "فترة التجربة"), (r"علاوة السكن|بدل الإسكان", "بدل السكن"),  # noqa: E501
                     (r"علاوة النقل|بدل المواصلات", "بدل النقل")]:
            tr = re.sub(a, b, tr)
        # "آذار/مارس" (Levantine/Gulf pair) -> the Gulf name; "10 في المائة" -> "10%".
        tr = re.sub(rf"[\u0600-\u06ff]+(?:\s[\u0600-\u06ff]+)?/({'|'.join(_MONTHS_AR)})", r"\1", tr)
        tr = re.sub(r"(\d[\d,.]*)\s*(?:في\s+المائة|في\s+المئة|بالمائة|بالمئة)", r"\1%", tr)
    return tr


def translate_sentences(sents: list[str], source: str, target: str) -> list[str]:
    """Translate with protected values; see protect()."""
    model = translator(source, target)
    masked = [protect(s, target) for s in sents]
    out: list[str | None] = [None] * len(sents)
    for style, (fmt, _) in enumerate(_STYLES):
        todo = [i for i in range(len(sents)) if out[i] is None]
        if not todo:
            break
        texts = []
        for i in todo:
            m, vals = masked[i]
            if not vals:
                texts.append(m)
                continue
            for j in range(len(vals)):
                key = str(j + 1) if style == 0 else _LETTERS[j % len(_LETTERS)]
                m = m.replace(f"@@{j}@@", fmt.format(key))
            texts.append(m)
        for i, t in zip(todo, model.translate(texts)):
            vals = masked[i][1]
            out[i] = t if not vals else _restore(t, vals, style)
    plain = [i for i, t in enumerate(out) if t is None]
    if plain:
        for i, t in zip(plain, model.translate([sents[i] for i in plain])):
            out[i] = fix_numbers(sents[i], t)
    return [glossary(t or "", target) for t in out]


def translate_text(text: str, target: str, source: str | None = None) -> list[tuple[str, str]]:
    """Translate text sentence by sentence. Returns (source sentence, translation) pairs so the
    original is always shown next to the translation. Sentences already in the target language are kept."""
    source = source or ("ar" if detect_language(text) in ("ar", "mixed") else "en")
    if source == target:
        return [(s, s) for s in split_sentences(text)]
    sents = [s for line in text.split("\n") for s in split_sentences(line) if s.strip()][:MAX_SENTENCES]
    todo = [i for i, s in enumerate(sents) if detect_language(s) not in (target,)]
    tr = translate_sentences([sents[i] for i in todo], source, target) if todo else []
    out = [(s, s) for s in sents]
    for i, t in zip(todo, tr):
        out[i] = (sents[i], t)
    return out


_NUM = re.compile(r"\d[\d,٬.]*\d|\d")


def fix_numbers(src: str, tr: str) -> str:
    """Put the source's numbers back into a translation. The MT models drop or rewrite long numbers
    ("1,350,000" -> "3,479") and write thousands groups the Arabic way round ("000 23" for 23,000).
    Groups are first rejoined; if the translation then has as many numbers as the source but different
    ones, each is replaced, in order, by the source number as written. Counts that still differ are
    left alone and flagged by number_mismatches."""
    from .extract import ascii_digits

    def flat(x: str) -> str:
        return re.sub(r"(?<=\d)[,٬](?=\d{3})", "", ascii_digits(x))

    # "000 350 1" -> "1,350,000" (the model writes the lowest group first)
    tr = re.sub(r"(?<![\d,.])(\d{3}(?: \d{3})*) (\d{1,3})(?![\d,.])",
                lambda m: ",".join(reversed((m.group(1) + " " + m.group(2)).split(" "))), tr)
    a, b = _NUM.findall(ascii_digits(src)), list(_NUM.finditer(tr))
    if len(a) != len(b) or [flat(x) for x in a] == [flat(m.group(0)) for m in b]:
        return tr
    if sorted(flat(x) for x in a) == sorted(flat(m.group(0)) for m in b):
        return tr  # same numbers, another order: the sentence was reordered, not corrupted
    src_nums = _NUM.findall(src)
    out, last = [], 0
    for m, n in zip(b, src_nums):
        out += [tr[last:m.start()], n]
        last = m.end()
    return "".join(out) + tr[last:]


def number_mismatches(pairs: list[tuple[str, str]]) -> list[int]:
    """Indices of pairs whose translation lost or changed a number (digits compared after unifying
    Arabic-Indic digits and dropping thousands separators). Shown to the user for review."""
    from .extract import ascii_digits

    def nums(t: str) -> list[str]:
        return sorted(re.sub(r"(?<=\d)[,٬](?=\d{3})", "", m) for m in re.findall(r"\d[\d,٬.]*\d|\d", ascii_digits(t)))

    return [i for i, (a, b) in enumerate(pairs) if a != b and nums(a) != nums(b)]
