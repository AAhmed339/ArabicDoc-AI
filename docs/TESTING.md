# Testing

Three levels, each answering a different question.

| Level | Question it answers | Where | When it runs |
|---|---|---|---|
| Unit and integration tests | Does each module do what it says? | `tests/` (pytest, 66 tests) | Every push to `main` and every pull request (GitHub Actions, Python 3.12 and 3.13) |
| Clean-install check | Do the pinned requirements install from wheels and does the app start, as on Streamlit Cloud? | `.github/workflows/cloud-install.yml` | Pushes that touch code or requirements; Python 3.12, 3.13, 3.14, from both `requirements.txt` and `pyproject.toml` |
| Measured evaluation | How good is it, on data it was not tuned on? | `scripts/evaluate.py` → `reports/evaluation.md` | By hand (about an hour on a 4-core CPU) |
| Live browser check | Does the deployed app work for a visitor, on desktop and phone? | Playwright scripts run against https://arabicdoc-ai.streamlit.app | After each deployment |

Local tests passing is not taken as proof that the deployed app works; the live check is a separate step and
its result is recorded in `PROGRESS.md`.

## Unit and integration tests

```bash
pip install -r requirements-dev.txt
sudo apt-get install -y tesseract-ocr tesseract-ocr-ara   # OCR tests
pytest            # offline: tests use a hashing embedder, no model download
ruff check .
```

| File | Covers |
|---|---|
| `test_ingest.py` | File validation, magic bytes, encodings, PDF/DOCX/PPTX/XLSX/CSV/image reading, OCR fallback |
| `test_text.py` | Arabic normalisation, language detection, sentence splitting |
| `test_chunking_safety.py` | Page-bounded chunks, injection isolation, PII redaction (Luhn-valid IDs masked, invoice numbers kept) |
| `test_index_qa.py` | Hybrid retrieval, citations, abstention, delete, save/load |
| `test_extract.py` | Entity types, checksums, Hijri dates, line-bounded names |
| `test_business.py` | Contract analysis, comparison, table answers and the DuckDB sandbox (file access, multiple statements and extension installs are refused), routing, conflicts |
| `test_export_formats.py` | PDF/Word/Excel/CSV/JSON/Markdown/HTML exports, RTL settings, Excel formula-injection guard |
| `test_api.py` | Upload, query, delete, auth and validation errors, brief/entities/contract/compare endpoints |
| `test_app.py` | Streamlit AppTest: every page renders in Arabic and English with sample documents, the chat answers, the data page computes |

## What the tests do not cover

- Answer quality with the real models: measured by `scripts/evaluate.py`, not asserted in unit tests.
- Visual layout: checked in a real browser (desktop 1440 px, mobile 390 px) for horizontal overflow and errors.
- Load: the free host is single-instance; concurrent users were not load-tested.
