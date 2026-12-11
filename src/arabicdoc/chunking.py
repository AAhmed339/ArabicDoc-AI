"""Sentence-aware chunking that never crosses a page, so every chunk has one page citation."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .ingest import Document
from .safety import scan_text
from .text import split_sentences


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    filename: str
    page: int
    text: str
    ocr: bool = False
    flagged: bool = False  # set by the prompt-injection scanner
    flag_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        d = asdict(self)
        d["flag_reasons"] = list(self.flag_reasons)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Chunk:
        d = dict(d)
        d["flag_reasons"] = tuple(d.get("flag_reasons", ()))
        return cls(**d)


def chunk_document(doc: Document, max_chars: int = 900, overlap_sentences: int = 1, scan: bool = True) -> list[Chunk]:
    """Pack sentences into chunks of at most ``max_chars`` within each page.

    With ``scan=True`` every sentence is checked for prompt-injection patterns first; a flagged
    sentence is isolated in its own flagged chunk so the clean text around it stays usable.
    """
    chunks: list[Chunk] = []
    for page in doc.pages:
        sents = split_sentences(page.text)
        cur: list[str] = []
        for s in sents:
            res = scan_text(s) if scan else None
            if res is not None and res.flagged:
                if cur:
                    chunks.append(_make(doc, page.number, page.ocr, cur, len(chunks)))
                    cur = []
                bad = _make(doc, page.number, page.ocr, [s], len(chunks))
                bad.flagged, bad.flag_reasons = True, res.reasons
                chunks.append(bad)
                continue
            if cur and sum(len(x) + 1 for x in cur) + len(s) > max_chars:
                chunks.append(_make(doc, page.number, page.ocr, cur, len(chunks)))
                cur = cur[-overlap_sentences:] if overlap_sentences else []
                # Drop the overlap if it alone would overflow the next chunk.
                if sum(len(x) + 1 for x in cur) + len(s) > max_chars:
                    cur = []
            cur.append(s)
        if cur:
            chunks.append(_make(doc, page.number, page.ocr, cur, len(chunks)))
    return chunks


def _make(doc: Document, page: int, ocr: bool, sents: list[str], i: int) -> Chunk:
    return Chunk(f"{doc.doc_id}-{i:05d}", doc.doc_id, doc.filename, page, " ".join(sents), ocr=ocr)
