# Security review (2026-12-17)

What was checked, how, and what is left. Commands can be re-run from the repository root.

## Dependencies

`pip-audit -r requirements.txt` (PyPI advisory database, 2026-12-17):

| Package | Was | Advisories | Now |
|---|---|---|---|
| pillow | 11.3.0 | 13 (image decoders) | 13.0.0 |
| pyarrow | 22.0.0 | 1 | 23.0.1 |
| python-multipart | 0.0.19 | 6 (form parsing, used by the FastAPI upload endpoint) | 0.0.36 |

After the upgrade `pip-audit` reports **no known vulnerabilities**. The new pins have wheels for CPython 3.12, 3.13
and 3.14 (the cloud-install workflow checks this); the 119 + 5 tests pass on Python 3.13 and 3.14 with them.

## Uploads

| Control | Where | Test |
|---|---|---|
| Size limit 20 MB per file (`ARABICDOC_MAX_FILE_MB`), 300 pages per PDF, 15 documents per session | `ingest.load_document`, `.streamlit/config.toml` | `test_security.py::test_upload_limits_and_spoofed_files` |
| Extension must match the magic bytes (PDF, Office ZIP, JPEG, PNG, text) | `ingest.sniff_type` | same |
| Macro-enabled Office files refused (`.docm/.xlsm/.pptm`, `vbaProject.bin`) | `ingest._check_zip` | `test_zip_bomb_and_macros_are_refused` |
| Office files that expand past the unzip limit refused (zip bomb) | `ingest._check_zip` | same |
| Password-protected PDFs refused | `ingest._read_pdf` | existing tests |

## Sessions and personal data

- Each browser session has its own `DocumentLibrary` in memory; nothing is shared between sessions
  (`test_sessions_are_isolated_and_deletion_removes_everything`).
- Deleting a document removes its pages, chunks and index entries; "clear" empties the session.
- The Streamlit app writes no user file to disk (`test_app.py::test_app_session_writes_no_user_file`); the
  optional on-disk store (`ARABICDOC_STORE_DIR`) is off in the app and only used by the API when configured.
- Optional PII redaction (national ID, phone, e-mail, IBAN, card) runs before indexing, so redacted values are not
  in the index either (`test_redacted_upload_keeps_no_pii_in_the_index`).
- No document text leaves the machine: models run locally (ONNX); the only network calls download the open
  models from Hugging Face. The optional LLM endpoint is off unless the owner configures a local one.
- Prompt-injection sentences are flagged and never used as answers (`test_injected_instructions_are_flagged_not_followed`,
  and the `injection` category of the synthetic suite: 2/2).

This is a technical review, not a legal assessment: the project does not claim compliance with the Saudi
Personal Data Protection Law (see [PRIVACY.md](PRIVACY.md)).

## Not covered

- No penetration test or fuzzing of the PDF/Office parsers beyond the cases above; the parsers themselves
  (MuPDF, python-docx, openpyxl, Pillow) are third-party code kept current with `pip-audit`.
- The public demo has no authentication; anyone with the link can upload. Uploads stay in that visitor's session.
- Streamlit Community Cloud's own logging and infrastructure are outside this repository.
