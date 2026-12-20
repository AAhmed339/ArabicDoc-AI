# Testing

Three levels, each answering a different question.

| Level | Question it answers | Where | When it runs |
|---|---|---|---|
| Unit and integration tests | Does each module do what it says? | `tests/` (pytest, 124 tests) | Every push to `main` and every pull request (GitHub Actions, Python 3.12 and 3.13) |
| Clean-install check | Do the pinned requirements install from wheels and does the app start, as on Streamlit Cloud? | `.github/workflows/cloud-install.yml` | Pushes that touch code or requirements; Python 3.12, 3.13, 3.14, from both `requirements.txt` and `pyproject.toml` |
| Measured evaluation | How good is it, on data it was not tuned on? | `scripts/evaluate.py` → `reports/evaluation.md` | By hand (about an hour on a 4-core CPU) |
| Held-out business set | Does it work on documents and questions nobody tuned it on? | `data/heldout/` (5 documents, 32 questions), section 11b of the report | Part of the evaluation run |
| Synthetic end-to-end suite | Do the answers hold on new multi-page files of every type, against references the system did not produce? | `scripts/build_test_suite.py` → `data/testsuite/`, `scripts/run_test_suite.py` → `reports/testsuite.md` | By hand (about 3 minutes) |
| Browser end-to-end | Upload, chat on the reported bug questions, and layout on phone/tablet/desktop | `scripts/e2e_testsuite.js`, `scripts/live_check.js` | Against a local server and the deployed app |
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
| `test_grounding.py` | Identifier-question detection, validated-value answers, no fallback to another party's value, entity anchors, unknown names, Arabic punctuation in tokens |
| `test_regressions.py` | One test per bug of 2026-12-17: named file before routing, compound pay questions with the total, lead line in the question's language, whole-sentence PDF quotes, table filters, start/end dates, who-questions, cross-script and unknown person names, MT number repair, OCR number doubts, duration conflicts, wrapped references |
| `test_security.py` | Upload limits, spoofed and macro files, zip bombs, session isolation, deletion, redaction before indexing, injection |
| `test_app.py` | Streamlit AppTest: every page renders in Arabic and English with sample documents, the chat answers, the data page computes |

## Independent checks

- **Held-out business set.** `scripts/build_heldout.py` writes five new documents (purchase order, office
  lease, offer letter, bank letter, maintenance report; invented companies and numbers) and
  `data/heldout/questions.json` holds 32 questions: identifier look-ups, identifiers that are not in the
  documents, two-step questions that name a party, plain questions, questions on the right topic whose answer
  is absent, off-topic questions and follow-ups. Both were written before the system was run on them and were
  not used to change it. They are asked over the samples (13 until 2026-12-16, 14 since) plus the 5 new files, and the result is reported
  as measured.
- **SQuAD 2.0** (external benchmark) unanswerable questions, on articles never used for calibration.
- **Hard negatives** built from ARCD and SQuAD: the question's own paragraph is removed from the index.

- **Synthetic multi-format suite** (2026-12-17). `scripts/build_test_suite.py` generates 13 files from facts
  written in the script: an English employment contract PDF with a compensation table (multi-page), two
  versions of an Arabic supply contract (text PDF from Word), a scanned Arabic invoice and a scanned English letter
  (image-only PDFs), a receipt image, a bilingual HR policy with synthetic PII, an agreement with missing terms,
  a vendor note with a prompt injection, a research paper with references, slides, a 2,400-row sales workbook
  and an expense CSV whose categories (رواتب، بدلات) are deliberate distractors for pay questions. The
  35 reference answers in `answers.json` come from those facts; table references are computed with plain
  Python loops, not pandas or DuckDB. Checks are on completeness (every expected value present), cited file
  and page, answer language, conflict flags, abstention and injected text, not on text similarity.

## What the tests do not cover

- Answer quality with the real models: measured by `scripts/evaluate.py`, not asserted in unit tests.
- Visual layout: checked in a real browser (desktop 1440 px, mobile 390 px) for horizontal overflow and errors.
- Load: the free host is single-instance; concurrent users were not load-tested.
