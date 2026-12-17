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


def translate_text(text: str, target: str, source: str | None = None) -> list[tuple[str, str]]:
    """Translate text sentence by sentence. Returns (source sentence, translation) pairs so the
    original is always shown next to the translation. Sentences already in the target language are kept."""
    source = source or ("ar" if detect_language(text) in ("ar", "mixed") else "en")
    if source == target:
        return [(s, s) for s in split_sentences(text)]
    sents = [s for line in text.split("\n") for s in split_sentences(line) if s.strip()][:MAX_SENTENCES]
    todo = [i for i, s in enumerate(sents) if detect_language(s) not in (target,)]
    tr = translator(source, target).translate([sents[i] for i in todo]) if todo else []
    out = [(s, s) for s in sents]
    for i, t in zip(todo, tr):
        out[i] = (sents[i], fix_numbers(sents[i], t))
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
