from conftest import AR_TEXT, EN_TEXT, make_docx
from fastapi.testclient import TestClient

from arabicdoc import api
from arabicdoc.service import DocumentLibrary


def _client():
    api._LIB = DocumentLibrary()
    return TestClient(api.app)


def test_full_flow():
    c = _client()
    assert c.get("/health").json()["status"] == "ok"
    files = [("files", ("a.docx", make_docx([AR_TEXT]), "application/octet-stream")),
             ("files", ("b.txt", EN_TEXT.encode(), "text/plain")),
             ("files", ("bad.pdf", b"nope", "application/pdf"))]
    r = c.post("/documents", files=files)
    assert r.status_code == 200
    body = r.json()
    assert len(body["documents"]) == 2 and body["errors"][0]["filename"] == "bad.pdf"
    ar_id = body["documents"][0]["doc_id"]
    q = c.post("/query", json={"question": "ما هي عاصمة السعودية؟"}).json()
    assert q["answered"] and q["citations"][0]["filename"] == "a.docx" and q["citations"][0]["page"] == 1
    assert c.get(f"/documents/{ar_id}/summary?sentences=2").json()["summary"]
    assert c.get(f"/documents/{ar_id}/keywords").json()["keywords"]
    assert "label" in c.get(f"/documents/{ar_id}/classification").json()
    assert len(c.get("/documents").json()) == 2
    assert c.delete(f"/documents/{ar_id}").status_code == 200
    assert c.delete(f"/documents/{ar_id}").status_code == 404
    assert c.get(f"/documents/{ar_id}/summary").status_code == 404


def test_validation_errors():
    c = _client()
    assert c.post("/documents", files=[("files", ("x.exe", b"MZ", "application/octet-stream"))]).status_code == 422
    assert c.post("/query", json={"question": ""}).status_code == 422


def test_api_key(monkeypatch):
    c = _client()
    object.__setattr__(api._LIB.settings, "api_key", "test-key")
    assert c.get("/documents").status_code == 401
    assert c.get("/documents", headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.get("/documents", headers={"X-API-Key": "test-key"}).status_code == 200
    assert c.get("/health").status_code == 200


def test_v2_endpoints():
    from pathlib import Path

    c = _client()
    root = Path(__file__).resolve().parents[1] / "data" / "samples"
    files = [("files", (n, (root / n).read_bytes(), "application/octet-stream"))
             for n in ("contract_v1.docx", "contract_v2.docx")]
    ids = [d["doc_id"] for d in c.post("/documents", files=files).json()["documents"]]
    assert len(ids) == 2
    assert c.get(f"/documents/{ids[0]}/brief?level=quick").status_code == 200
    assert c.get(f"/documents/{ids[0]}/brief?level=nope").status_code == 422
    ents = c.get(f"/documents/{ids[0]}/entities").json()["entities"]
    assert any(e["type"] == "IBAN" for e in ents)
    assert c.get(f"/documents/{ids[0]}/contract").json()["flags"]
    cmp = c.get("/compare", params={"doc_a": ids[0], "doc_b": ids[1]}).json()
    assert cmp["counts"]["modified"] >= 1
    assert c.get("/documents/missing/entities").status_code == 404
