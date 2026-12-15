"""FastAPI service. Run: uvicorn arabicdoc.api:app --app-dir src --port 8000  (docs at /docs).

Auth: if ARABICDOC_API_KEY is set, every endpoint except /health needs header X-API-Key.
"""

from __future__ import annotations

import hmac
from dataclasses import asdict

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from . import __version__
from .ingest import IngestError
from .service import DocumentLibrary

app = FastAPI(
    title="ArabicDoc-AI API",
    version=__version__,
    description="Upload Arabic/English documents (PDF, Word, Excel, PowerPoint, text, images), then ask questions "
    "and get answers with file and page citations. Also: briefs, entities, contract review, version comparison, "
    "translation, keywords and topic classification. Fully local by default.",
)
_LIB: DocumentLibrary | None = None


def get_library() -> DocumentLibrary:
    global _LIB
    if _LIB is None:
        _LIB = DocumentLibrary()
    return _LIB


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = get_library().settings.api_key
    if expected and not (x_api_key and hmac.compare_digest(x_api_key, expected)):
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key")


class QueryIn(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000, examples=["ما هي عاصمة المملكة؟"])
    doc_ids: list[str] | None = Field(default=None, description="Restrict the search to these documents")


class CitationOut(BaseModel):
    tag: str
    doc_id: str
    filename: str
    page: int
    quote: str


class AnswerOut(BaseModel):
    answer: str
    answered: bool
    mode: str
    confidence: float
    citations: list[CitationOut]
    warnings: list[str]
    anchor: str = ""  # entity the search was limited to, if any
    signals: dict = {}  # inputs of the answer/decline decision


@app.get("/health", tags=["meta"])
def health() -> dict:
    lib = _LIB
    return {"status": "ok", "version": __version__, "documents": len(lib.docs) if lib else 0}


@app.post("/documents", tags=["documents"], dependencies=[Depends(require_key)])
async def upload(files: list[UploadFile] = File(...), redact_pii: bool = Query(False)) -> dict:
    lib = get_library()
    limit = lib.settings.max_file_mb * 1024 * 1024
    results, errors = [], []
    for f in files:
        data = await f.read(limit + 1)
        try:
            if len(data) > limit:
                raise IngestError(f"File exceeds {lib.settings.max_file_mb} MB.")
            results.append(asdict(lib.add_file(f.filename or "upload", data, redact=redact_pii)))
        except IngestError as exc:
            errors.append({"filename": f.filename, "error": str(exc)})
    if errors and not results:
        raise HTTPException(status_code=422, detail=errors)
    return {"documents": results, "errors": errors}


@app.get("/documents", tags=["documents"], dependencies=[Depends(require_key)])
def list_documents() -> list[dict]:
    return [asdict(r) for r in get_library().list_docs()]


@app.delete("/documents/{doc_id}", tags=["documents"], dependencies=[Depends(require_key)])
def delete_document(doc_id: str) -> dict:
    if not get_library().delete(doc_id):
        raise HTTPException(status_code=404, detail="Unknown document")
    return {"deleted": doc_id}


@app.post("/query", tags=["qa"], response_model=AnswerOut, dependencies=[Depends(require_key)])
def query(body: QueryIn) -> AnswerOut:
    a = get_library().ask(body.question, body.doc_ids)
    return AnswerOut(answer=a.text, answered=a.answered, mode=a.mode, confidence=round(a.confidence, 4),
                     citations=[CitationOut(tag=c.tag, doc_id=c.doc_id, filename=c.filename, page=c.page,
                                            quote=c.quote) for c in a.citations], warnings=a.warnings,
                     anchor=a.anchor, signals={k: v for k, v in a.signals.items() if not isinstance(v, list)})


def _known(doc_id: str) -> DocumentLibrary:
    lib = get_library()
    if doc_id not in lib.docs:
        raise HTTPException(status_code=404, detail="Unknown document")
    return lib


@app.get("/documents/{doc_id}/summary", tags=["analysis"], dependencies=[Depends(require_key)])
def summary(doc_id: str, sentences: int = Query(5, ge=1, le=15)) -> dict:
    lines = _known(doc_id).summarize(doc_id, sentences)
    return {"doc_id": doc_id, "summary": [{"text": s.text, "page": s.page} for s in lines]}


@app.get("/documents/{doc_id}/keywords", tags=["analysis"], dependencies=[Depends(require_key)])
def keywords(doc_id: str, top_n: int = Query(10, ge=1, le=30)) -> dict:
    kws = _known(doc_id).keywords(doc_id, top_n)
    return {"doc_id": doc_id, "keywords": [{"phrase": p, "score": s} for p, s in kws]}


@app.get("/documents/{doc_id}/classification", tags=["analysis"], dependencies=[Depends(require_key)])
def classification(doc_id: str) -> dict:
    return {"doc_id": doc_id, **_known(doc_id).classify(doc_id)}


@app.get("/documents/{doc_id}/brief", tags=["analysis"], dependencies=[Depends(require_key)])
def brief(doc_id: str, level: str = Query("detailed", pattern="^(quick|detailed|executive)$")) -> dict:
    """Extractive brief: key points, decisions, risks, actions and recommendations, each with its page."""
    return _known(doc_id).brief(doc_id, level).to_dict()


@app.get("/documents/{doc_id}/entities", tags=["analysis"], dependencies=[Depends(require_key)])
def entities(doc_id: str) -> dict:
    """Dates (Gregorian and Hijri), amounts, IDs (checksum-validated), IBANs, organisations, people..."""
    return {"doc_id": doc_id, "entities": [asdict(e) for e in _known(doc_id).entities(doc_id)]}


@app.get("/documents/{doc_id}/contract", tags=["analysis"], dependencies=[Depends(require_key)])
def contract(doc_id: str) -> dict:
    """Parties, term, value, obligations and risk flags. A review aid, not legal advice."""
    return _known(doc_id).contract(doc_id).to_dict()


@app.get("/compare", tags=["analysis"], dependencies=[Depends(require_key)])
def compare(doc_a: str, doc_b: str) -> dict:
    """Added, removed and modified clauses between two versions, with the values that changed."""
    _known(doc_a)
    return _known(doc_b).compare(doc_a, doc_b).to_dict()


class TranslateIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=20_000)
    target: str = Field(..., pattern="^(ar|en)$")


@app.post("/translate", tags=["analysis"], dependencies=[Depends(require_key)])
def translate(body: TranslateIn) -> dict:
    """Sentence-by-sentence Arabic<->English translation with local OPUS-MT models."""
    pairs = get_library().translate(body.text, body.target)
    return {"target": body.target, "sentences": [{"source": s, "translation": t} for s, t in pairs]}
