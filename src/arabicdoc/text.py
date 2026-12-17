"""Arabic/English text utilities: normalisation, language detection, sentence splitting, tokens."""

from __future__ import annotations

import re
import unicodedata

ARABIC_CHARS = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿]")
LATIN_CHARS = re.compile(r"[A-Za-z]")
TASHKEEL = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
TATWEEL = "ـ"
# Letters and digits only: the Arabic block U+0600-U+06FF also holds punctuation (، ؛ ؟ ٪ ۔), which
# used to stick to the last word of every Arabic question ("تقنية؟") and break its keyword match.
TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
# Sentence ends: Latin/Arabic full stop, question marks (incl. Arabic ؟), exclamation, Arabic semicolon, newlines.
SENT_SPLIT = re.compile(r"(?<=[.!?؟。])\s+|(?<=[؛])\s+|\n{2,}|\n(?=[-•*\d])")

AR_STOPWORDS = set(
    """
    في من على إلى الى عن مع هذا هذه ذلك تلك التي الذي الذين اللذين اللتين اللواتي هو هي هم هن انا أنا نحن انت أنت
    كان كانت يكون تكون كانوا ما ماذا لماذا كيف متى أين اين هل لا لم لن إن ان أن إنه انه قد قد كل بعض غير بين حتى
    ثم او أو أم بل لكن لكنه عند عندما منذ خلال حول ضد دون فوق تحت قبل بعد أي اي أيضا ايضا كما وقد وكان وهو وهي وفي
    ومن وعلى والتي والذي وأن وان فى الى إلي ليس ليست به بها له لها لهم فيه فيها منه منها عليه عليها إليه اليه هناك
    هنا وهذا وهذه تم يتم حيث إذ اذا إذا كذلك سوف كي لدى لدي ب ل و ف ك يا مثل جدا عام اول أول ذات وذلك ولا وما
    بالإضافة بالاضافة إضافة اضافة أكثر اكثر أكبر اكبر أقل اقل بدأ بدأت أصبح أصبحت اصبح يعد تعد يعتبر تعتبر وكانت
    كانوا ولم ولن وقد فقد لقد حوالي نحو أحد احد إحدى احدى بعض جميع عدة عدد خاصة خاصه أما اما إلا الا أنها انها أنه
    فيما بينما حين حيثما التي اللذان وهي وهو وهم كما ومع ومنذ عليها عليه لديها لديه هذه هذا ذلك تلك أيضاً ايضاً منها منه عنها عنه بشكل
    """.split()
)
EN_STOPWORDS = set(
    """
    a an the and or but if then else of to in on at by for with from as is are was were be been being this that these
    those it its it's he she they them his her their we our you your i me my not no nor so than too very can could
    should would will shall may might must do does did done have has had having which who whom whose what when where
    why how all any both each few more most other some such only own same into over under again further once here there
    about above below up down out off between through during before after also just
    """.split()
)
STOPWORDS = AR_STOPWORDS | EN_STOPWORDS


def normalize_arabic(text: str) -> str:
    """Normalise Arabic orthography for matching (not for display).

    Removes diacritics and tatweel, unifies alef variants, alef maqsura -> yaa,
    taa marbuta -> haa, and hamza carriers on waw/yaa.
    """
    text = unicodedata.normalize("NFKC", text)
    text = TASHKEEL.sub("", text).replace(TATWEEL, "")
    text = re.sub("[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    return text


def clean_text(text: str) -> str:
    """Display-safe cleaning: unicode NFC, drop control chars, collapse whitespace, re-join hyphenated breaks."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("­", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C" or ch in "‏‎")
    text = text.replace("‏", "").replace("‎", "")
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def detect_language(text: str) -> str:
    """Return 'ar', 'en', 'mixed' or 'unknown' from the share of Arabic vs Latin letters."""
    ar = len(ARABIC_CHARS.findall(text))
    en = len(LATIN_CHARS.findall(text))
    total = ar + en
    if total < 10:
        return "unknown"
    share = ar / total
    if share >= 0.7:
        return "ar"
    if share <= 0.3:
        return "en"
    return "mixed"


# A period after these does not end a sentence ("Mr. Omar", "Co. Ltd.", "No. 5", "e.g. the").
_ABBREV = re.compile(r"(?:^|\s)(?:Mr|Mrs|Ms|Dr|Prof|Eng|Co|Ltd|Inc|No|Nos|St|Ave|vs|etc|e\.g|i\.e|approx|Art|Sec|Fig|Ref|Jr|Sr|[A-Z])\.$")


def split_sentences(text: str) -> list[str]:
    parts: list[str] = []
    for p in SENT_SPLIT.split(text):
        if not p or not p.strip():
            continue
        if parts and _ABBREV.search(parts[-1]) and "\n" not in p[:1]:
            parts[-1] = f"{parts[-1]} {p.strip()}"
        else:
            parts.append(p.strip())
    out: list[str] = []
    for p in parts:
        # Very long "sentences" (tables, OCR without punctuation) are cut at ~400 chars on a space.
        while len(p) > 400:
            cut = p.rfind(" ", 0, 400)
            cut = cut if cut > 100 else 400
            out.append(p[:cut].strip())
            p = p[cut:].strip()
        if p:
            out.append(p)
    return out


def strip_prefix(tok: str) -> str:
    """Light Arabic prefix stripping (definite article and common conjunction/preposition clitics)."""
    for pre in ("وال", "بال", "كال", "فال", "لل", "ال"):
        if tok.startswith(pre) and len(tok) - len(pre) >= 2:
            return tok[len(pre):]
    return tok


def tokenize(text: str, normalize: bool = True, remove_stopwords: bool = True) -> list[str]:
    if normalize:
        # Tanween alef ("راتباً أساسياً") is a case ending, not part of the word: "راتب أساسي".
        text = normalize_arabic(re.sub(r"(?<=\w)(?:اً|ًا)(?!\w)", "", text.lower()))
    else:
        text = text.lower()
    toks = TOKEN_RE.findall(text)
    stop = _NORM_STOPWORDS if normalize else STOPWORDS
    out = []
    for t in toks:
        if remove_stopwords and t in stop:
            continue
        if normalize:
            t = strip_prefix(t)
        if len(t) > 1 or t.isdigit():
            out.append(t)
    return out


_NORM_STOPWORDS = {normalize_arabic(w) for w in STOPWORDS}


def page_units(text: str, by_line: bool) -> list[str]:
    """Sentences of one page. ``by_line``: a line break also ends a unit (DOCX paragraphs, slides,
    OCR lines, table rows). In PDF text layers lines are layout wraps, so only punctuation splits."""
    if not by_line:
        return [s for line in reflow(text).split("\n") for s in split_sentences(line)]
    return [s for line in soft_join(text.split("\n")) for s in split_sentences(line)]


def soft_join(lines: list[str]) -> list[str]:
    """Line-based text (OCR, slides) can still wrap a long sentence: a line of full width (the page's
    longest lines) with no end punctuation and no "label:" runs on into the next line. Short lines,
    form fields and punctuated lines keep their own line."""
    width = max((len(ln.strip()) for ln in lines), default=0)
    out: list[str] = []
    carry = ""
    for ln in lines:
        ln = ln.strip()
        cur = f"{carry} {ln}".strip() if carry else ln
        if ln and len(ln) >= 40 and len(ln) >= 0.85 * width and not _UNIT_END.search(ln) and ":" not in ln:
            carry = cur
            continue
        carry = ""
        out.append(cur)
    if carry:
        out.append(carry)
    return out


_UNIT_END = re.compile(r"[.!?؟:؛。]\s*$")


def reflow(text: str, full: float = 0.7) -> str:
    """Join the layout wraps of a PDF text layer and keep its real line ends. A line that stops well
    short of the page's line width without wrapping (a heading, a table cell, a list item) ends its
    unit; a near-full-width line runs on into the next one. Without this, a compensation table above
    a paragraph becomes one 450-character "sentence" whose quote is cut in the middle."""
    lines = [ln.strip() for ln in text.split("\n")]
    lens = sorted(len(ln) for ln in lines if ln)
    if not lens:
        return ""
    width = lens[int(0.9 * (len(lens) - 1))]
    out, cur = [], []
    for ln in lines:
        if not ln:
            if cur:
                out.append(" ".join(cur))
                cur = []
            continue
        cur.append(ln)
        if len(ln) < full * width or _UNIT_END.search(ln):
            out.append(" ".join(cur))
            cur = []
    if cur:
        out.append(" ".join(cur))
    return "\n".join(out)


def wrapped_lines(text: str) -> bool:
    """True when the line breaks of a page are layout wraps inside sentences: most long lines are
    full-width and do not end with punctuation (an OCR'd page of running text). Forms, invoices and
    lists have short or punctuated lines, where a line break does end a unit."""
    lines = [ln.strip() for ln in text.split("\n") if len(ln.strip()) >= 30]
    if len(lines) < 4 or sum(map(len, lines)) / len(lines) < 50:
        return False
    return sum(bool(_UNIT_END.search(ln)) for ln in lines) / len(lines) < 0.4


def by_line(doc, page) -> bool:
    if doc.file_type != "pdf":
        return True
    # A PDF text layer wraps lines inside sentences; an OCR'd PDF page does too when it is running text.
    return bool(getattr(page, "ocr", False)) and not wrapped_lines(page.text)
