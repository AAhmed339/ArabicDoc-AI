"""DocumentLibrary: one object that the API, the Streamlit app and the scripts all use."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .chunking import chunk_document
from .classify import classify_text
from .config import Settings, get_settings
from .embeddings import get_embedder
from .index import HybridIndex
from .ingest import Document, Page, load_document
from .keywords import extract_keywords
from .qa import Answer, answer_question
from .safety import redact_pii, scan_chunks
from .summarize import summarize

log = logging.getLogger(__name__)


@dataclass
class IngestReport:
    doc_id: str
    filename: str
    file_type: str
    language: str
    pages: int
    ocr_pages: int
    chunks: int
    flagged_chunks: int
    chars: int
    duplicate: bool = False
    redactions: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class DocumentLibrary:
    def __init__(self, settings: Settings | None = None, embedder=None) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder or get_embedder(self.settings.embedder, self.settings.embed_model)
        self.index = HybridIndex(self.embedder)
        self.docs: dict[str, Document] = {}
        self.reports: dict[str, IngestReport] = {}
        if self.settings.store_dir and (Path(self.settings.store_dir) / "meta.json").exists():
            self._load(Path(self.settings.store_dir))

    # ---------- documents ----------
    def add_file(self, filename: str, data: bytes, redact: bool = False) -> IngestReport:
        doc = load_document(filename, data, self.settings)
        if doc.doc_id in self.docs:
            rep = self.reports[doc.doc_id]
            return IngestReport(**{**asdict(rep), "duplicate": True})
        redactions: dict[str, int] = {}
        if redact:
            new_pages = []
            for p in doc.pages:
                txt, counts = redact_pii(p.text)
                for k, v in counts.items():
                    redactions[k] = redactions.get(k, 0) + v
                new_pages.append(Page(p.number, txt, p.ocr))
            doc.pages = new_pages
        chunks = chunk_document(doc, self.settings.chunk_chars, self.settings.chunk_overlap_sentences)
        flagged = scan_chunks(chunks)  # sentence-level flags come from chunking; this adds chunk-level ones
        self.index.add(chunks)
        self.docs[doc.doc_id] = doc
        warnings = list(doc.warnings)
        if flagged:
            warnings.append(f"{flagged} passage(s) contain instruction-like text (possible prompt injection); "
                            "they are kept searchable but never used to build answers.")
        rep = IngestReport(doc.doc_id, doc.filename, doc.file_type, doc.language, len(doc.pages),
                           sum(p.ocr for p in doc.pages), len(chunks), flagged, doc.n_chars,
                           redactions=redactions, warnings=warnings)
        self.reports[doc.doc_id] = rep
        self._persist()
        return rep

    def delete(self, doc_id: str) -> bool:
        if doc_id not in self.docs:
            return False
        self.index.delete_doc(doc_id)
        del self.docs[doc_id]
        del self.reports[doc_id]
        self._persist()
        return True

    def clear(self) -> None:
        for d in list(self.docs):
            self.delete(d)

    def list_docs(self) -> list[IngestReport]:
        return list(self.reports.values())

    def _doc(self, doc_id: str) -> Document:
        if doc_id not in self.docs:
            raise KeyError(doc_id)
        return self.docs[doc_id]

    # ---------- tasks ----------
    def ask(self, question: str, doc_ids: list[str] | None = None, use_llm: bool = True) -> Answer:
        return answer_question(self.index, question, self.settings, doc_ids=set(doc_ids) if doc_ids else None,
                               use_llm=use_llm)

    def summarize(self, doc_id: str, n_sentences: int = 5):
        return summarize(self._doc(doc_id), self.embedder, n_sentences)

    def keywords(self, doc_id: str, top_n: int = 10):
        # Keywords come from clean passages only (flagged injection text is left out).
        text = " ".join(c.text for c in self.index.chunks if c.doc_id == doc_id and not c.flagged)
        return extract_keywords(text or self._doc(doc_id).text, self.embedder, top_n)

    def classify(self, doc_id: str) -> dict:
        text = " ".join(c.text for c in self.index.chunks if c.doc_id == doc_id and not c.flagged)
        return classify_text(text or self._doc(doc_id).text, self.embedder)

    # ---------- optional persistence ----------
    def _persist(self) -> None:
        if not self.settings.store_dir:
            return
        d = Path(self.settings.store_dir)
        self.index.save(d)
        payload = {k: {"report": asdict(self.reports[k]),
                       "pages": [asdict(p) for p in v.pages]} for k, v in self.docs.items()}
        (d / "documents.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def _load(self, d: Path) -> None:
        self.index = HybridIndex.load(d, self.embedder)
        payload = json.loads((d / "documents.json").read_text(encoding="utf-8"))
        for k, v in payload.items():
            rep = IngestReport(**v["report"])
            self.reports[k] = rep
            self.docs[k] = Document(k, rep.filename, rep.file_type, [Page(**p) for p in v["pages"]], rep.language)
