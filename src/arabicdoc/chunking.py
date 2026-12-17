"""Sentence-aware chunking that never crosses a page, so every chunk has one page citation."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .ingest import Document
from .safety import scan_text
from .text import by_line, page_units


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
    section: str = ""  # nearest heading above the chunk (PDF font size/bold, DOCX styles, slide titles)

    @property
    def context(self) -> str:
        """Short header prepended before embedding ("contextual chunk headers"): file name and section.
        It is used only for retrieval; answers quote ``text`` unchanged."""
        name = self.filename.rsplit(".", 1)[0].replace("_", " ").replace("-", " ")
        return f"{name} | {self.section}" if self.section else name

    def to_dict(self) -> dict:
        d = asdict(self)
        d["flag_reasons"] = list(self.flag_reasons)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Chunk:
        d = dict(d)
        d["flag_reasons"] = tuple(d.get("flag_reasons", ()))
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def chunk_document(doc: Document, max_chars: int = 900, overlap_sentences: int = 1, scan: bool = True) -> list[Chunk]:
    """Pack sentences into chunks of at most ``max_chars`` within each page.

    With ``scan=True`` every sentence is checked for prompt-injection patterns first; a flagged
    sentence is isolated in its own flagged chunk so the clean text around it stays usable.
    """
    chunks: list[Chunk] = []
    section = ""
    for page in doc.pages:
        # Outside PDFs a line break ends a unit (DOCX paragraph, slide bullet, OCR line, table row);
        # in PDFs lines are layout wraps inside sentences, so only punctuation splits.
        sents = page_units(page.text, by_line(doc, page))
        heads = [h for h in page.headings if h.strip()]
        cur: list[str] = []
        cur_section = section
        for s in sents:
            head = next((h for h in heads if s.strip().startswith(h.strip()[:60])), None)
            if head:
                if cur:  # a new section starts: close the running chunk so it keeps its own heading
                    chunks.append(_make(doc, page, cur, len(chunks), cur_section))
                    cur = []
                section = head.strip()[:120]
                cur_section = section
            res = scan_text(s) if scan else None
            if res is not None and res.flagged:
                if cur:
                    chunks.append(_make(doc, page, cur, len(chunks), cur_section))
                    cur = []
                bad = _make(doc, page, [s], len(chunks), section)
                bad.flagged, bad.flag_reasons = True, res.reasons
                chunks.append(bad)
                continue
            if cur and sum(len(x) + 1 for x in cur) + len(s) > max_chars:
                chunks.append(_make(doc, page, cur, len(chunks), cur_section))
                cur_section = section
                cur = cur[-overlap_sentences:] if overlap_sentences else []
                # Drop the overlap if it alone would overflow the next chunk.
                if sum(len(x) + 1 for x in cur) + len(s) > max_chars:
                    cur = []
            cur.append(s)
        if cur:
            chunks.append(_make(doc, page, cur, len(chunks), cur_section))
    return chunks


def _make(doc: Document, page, sents: list[str], i: int, section: str = "") -> Chunk:
    # Line-based sources (OCR, Word, slides, tables) keep their line breaks so answers can quote one
    # line; in a PDF text layer the layout wraps inside a unit become spaces (see text.reflow) and each
    # unit (sentence, heading, table cell) keeps its own line, so it is never merged with its neighbour.
    text = "\n".join(" ".join(x.split()) for x in sents)
    return Chunk(f"{doc.doc_id}-{i:05d}", doc.doc_id, doc.filename, page.number, text, ocr=page.ocr,
                 section=section)
