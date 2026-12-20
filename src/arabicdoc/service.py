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
    tables: int = 0
    ocr_conf: float | None = None
    size_bytes: int = 0
    redactions: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class DocumentLibrary:
    def __init__(self, settings: Settings | None = None, embedder=None) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder or get_embedder(self.settings.embedder, self.settings.embed_model)
        self.index = HybridIndex(self.embedder)
        self.docs: dict[str, Document] = {}
        self.reports: dict[str, IngestReport] = {}
        self._entities: dict[str, list] = {}  # doc_id -> list[Entity] (user corrections are stored here)
        self._cache: dict[tuple, object] = {}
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
                new_pages.append(Page(p.number, txt, p.ocr, p.headings, p.ocr_conf, p.layer_numbers))
            doc.pages = new_pages
        chunks = chunk_document(doc, self.settings.chunk_chars, self.settings.chunk_overlap_sentences)
        flagged = scan_chunks(chunks)  # sentence-level flags come from chunking; this adds chunk-level ones
        self.index.add(chunks)
        self.docs[doc.doc_id] = doc
        warnings = list(doc.warnings)
        if flagged:
            warnings.append(f"{flagged} passage(s) contain instruction-like text (possible prompt injection); "
                            "they are kept searchable but never used to build answers.")
        confs = [p.ocr_conf for p in doc.pages if p.ocr and p.ocr_conf is not None]
        rep = IngestReport(doc.doc_id, doc.filename, doc.file_type, doc.language, len(doc.pages),
                           sum(p.ocr for p in doc.pages), len(chunks), flagged, doc.n_chars,
                           redactions=redactions, warnings=warnings, tables=len(doc.tables) + len(doc.frames),
                           ocr_conf=round(sum(confs) / len(confs), 1) if confs else None, size_bytes=doc.size_bytes)
        self.reports[doc.doc_id] = rep
        self._persist()
        return rep

    def delete(self, doc_id: str) -> bool:
        if doc_id not in self.docs:
            return False
        self.index.delete_doc(doc_id)
        del self.docs[doc_id]
        del self.reports[doc_id]
        self._entities.pop(doc_id, None)
        self._cache = {k: v for k, v in self._cache.items() if doc_id not in k}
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
    def ask(self, question: str, doc_ids: list[str] | None = None, use_llm: bool = True,
            retrieval_query: str | None = None, anchors: bool = True) -> Answer:
        """Answer from the documents. When the question names an organisation or person that only some
        documents mention, the search is limited to those documents and the answer sentence is chosen on
        the rest of the question (see grounding.py); if that finds nothing, the full scope is searched."""
        from .contracts import pay_question, term_question
        from .grounding import (
            cross_script_matches,
            field_type,
            latin_matches,
            match_anchors,
            name_terms,
            question_names,
            strip_anchor,
        )

        scope = [d for d in (doc_ids or self.docs) if d in self.docs]
        named = self.named_docs(question, scope)
        if named:  # "the service agreement", "the employment contract": search the document the question names
            scope, doc_ids = named, named
        tokens = set().union(*(self._tokens(d) for d in scope)) if scope else set()
        kw = {"use_llm": use_llm, "retrieval_query": retrieval_query, "scope_tokens": tokens}
        idx = self._name_index(scope)
        # Names written as names in the question (capitalised, or after شركة/مؤسسة...) count even when the
        # entity extractor did not tag them in the document: the document only has to contain the word.
        for n in question_names(question):
            for t in name_terms(n):
                have = {d for d in scope if t in self._tokens(d)}
                if have:
                    idx[t] = idx.get(t, set()) | have
                elif field_type(question) or term_question(question) or pay_question(question):
                    # A Latin spelling of a name the documents write in Arabic ("Rawasi" / "رواسي"). Only for
                    # identifier questions, whose answers are validated values: for free-text answers the
                    # cross-encoder judges English questions against Arabic sentences too loosely.
                    for a in cross_script_matches(t, list(idx)) or latin_matches(t, list(idx)):
                        idx[t] = idx.get(t, set()) | idx[a]
                        kw["scope_tokens"].add(t)
        terms, adocs = match_anchors(question, idx, set(scope)) if anchors else ([], set())
        if adocs:
            ans = answer_question(self.index, question, self.settings, doc_ids=adocs,
                                  ce_query=strip_anchor(question, terms), **kw)
            names = ", ".join(sorted(self.docs[d].filename for d in adocs))
            ans.anchor = f"{' '.join(terms)} → {names}"
            # An identifier of a named party is either in that party's documents or not known: another
            # document's value would be a wrong answer, so there is no fallback for field questions.
            if ans.answered or field_type(question):
                return ans
        return answer_question(self.index, question, self.settings, doc_ids=set(doc_ids) if doc_ids else None, **kw)

    _FILE_STOP = {"ar", "en", "v1", "v2", "v3", "final", "draft", "copy", "new", "doc", "file", "scan", "sample"}

    def named_docs(self, question: str, scope: list[str]) -> list[str]:
        """Documents the question names by file name: the full name ("expenses.csv"), the name without
        its extension when it is distinctive (5+ characters, e.g. "master_test"), or every word of the
        name (at least two words of 4+ letters, ignoring version and language tags)."""
        import re as _re

        ql = question.lower()
        qflat = " ".join(_re.findall(r"\w+", ql))
        exact = []
        for d in scope:
            fn = self.docs[d].filename.lower()
            stem = fn.rsplit(".", 1)[0]
            stem_flat = " ".join(_re.findall(r"\w+", stem))
            if fn in ql or (len(stem) >= 5 and _re.search(rf"(?<!\w){_re.escape(stem_flat)}(?!\w)", qflat)):
                exact.append(d)
        if exact:
            return exact
        qw = set(_re.findall(r"[a-z]+", ql))
        out = []
        for d in scope:
            stem = self.docs[d].filename.rsplit(".", 1)[0].lower()
            words = [w for w in _re.split(r"[^a-z]+", stem) if w and w not in self._FILE_STOP]
            if len(words) >= 2 and all(len(w) >= 4 for w in words) and set(words) <= qw:
                out.append(d)
        return out

    _named_docs = named_docs

    def pay_roles(self, doc_id: str) -> set[str]:
        """Pay roles (basic salary, allowances, total) the document states amounts for."""
        from .contracts import amounts_by_role
        from .text import by_line, page_units

        d = self.docs[doc_id]
        return self._cached(("pay", doc_id), lambda: {r for p in d.pages for u in page_units(p.text, by_line(d, p))
                                                      for r, _ in amounts_by_role(u, p.number)} - {"other"})

    def _tokens(self, doc_id: str) -> set[str]:
        from .text import tokenize

        return self._cached(("tokens", doc_id), lambda: set(tokenize(self.docs[doc_id].text)))

    def _name_index(self, scope: list[str]) -> dict[str, set[str]]:
        from .grounding import name_terms

        idx: dict[str, set[str]] = {}
        for d in scope:
            terms = self._cached(("names", d), lambda d=d: {t for e in self.entities(d) if e.type in ("ORG", "PERSON")
                                                             for t in name_terms(e.text)})
            for t in terms:
                idx.setdefault(t, set()).add(d)
        return idx

    def _cached(self, key: tuple, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    def brief(self, doc_id: str, level: str = "detailed", lang: str | None = None):
        from .brief import build_brief

        return self._cached(("brief", doc_id, level, lang),
                            lambda: build_brief(self._doc(doc_id), self.embedder, level, lang))

    def entities(self, doc_id: str) -> list:
        if doc_id not in self._entities:
            from .extract import extract_document

            self._entities[doc_id] = extract_document(self._doc(doc_id))
        return self._entities[doc_id]

    def set_entities(self, doc_id: str, ents: list) -> None:
        """Store the user-reviewed entity list (after edits in the review table)."""
        self._doc(doc_id)
        self._entities[doc_id] = list(ents)
        self._cache.pop(("names", doc_id), None)

    def contract(self, doc_id: str):
        from .contracts import analyse_contract

        return self._cached(("contract", doc_id), lambda: analyse_contract(self._doc(doc_id)))

    def compare(self, doc_a: str, doc_b: str):
        from .compare import compare_documents

        return self._cached(("compare", doc_a, doc_b), lambda: compare_documents(self._doc(doc_a), self._doc(doc_b)))

    def frames(self, doc_id: str) -> dict:
        """Tables of a document as DataFrames: spreadsheet sheets, else tables found in PDF/DOCX/PPTX."""
        d = self._doc(doc_id)
        if d.frames:
            return dict(d.frames)
        return {(t.title or f"p{t.page}-table{i + 1}"): t.to_frame() for i, t in enumerate(d.tables)}

    def data_answer(self, doc_id: str, question: str, table: str | None = None):
        from .tabular import answer, answer_best

        frames = self.frames(doc_id)
        if not frames:
            raise ValueError("no tables in this document")
        return answer(question, frames[table]) if table in frames else answer_best(question, frames)[1]

    def translate(self, text: str, target: str):
        from .translate import translate_text

        return translate_text(text, target)

    def graph(self, doc_ids: list[str] | None = None, types: tuple | None = None):
        from .graph import GRAPH_TYPES, build_graph

        ids = doc_ids or list(self.docs)
        ids = [d for d in ids if d in self.docs]
        return build_graph([self.docs[d] for d in ids], {d: self.entities(d) for d in ids}, types=types or GRAPH_TYPES)

    def redacted_text(self, doc_id: str, types=None) -> tuple[str, dict[str, int]]:
        from .safety import PII_TYPES

        return redact_pii(self._doc(doc_id).text, tuple(types or PII_TYPES))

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
            # Tables/DataFrames are not persisted; re-upload spreadsheets to analyse them again.
