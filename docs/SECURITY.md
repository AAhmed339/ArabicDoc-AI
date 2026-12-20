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

## Update 2026-12-20: prompt injection, formula injection, hosting

**Prompt-injection detection** (`src/arabicdoc/safety.py`, rule-based, no model). Document text is treated as
data: a flagged sentence is isolated, never quoted as an answer and never sent to an LLM.

| Set | Role | Arabic attacks caught | English attacks caught | False positives (hard negatives) |
|---|---|---|---|---|
| `attacks.json` (v1, 24 + 24) | held out, older | 19 → **21 / 24** | 17 → **20 / 24** | 0 / 10 and 0 / 10 |
| `attacks_v2.json` (20 + 20) | **development** (rules written with it in view) | 20 / 20 | 20 / 20 | 0 / 20 and 0 / 20 |
| `attacks_v3.json` (12 + 12) | first measured 4/12 and 4/12, then used as **development** | 12 / 12 | 12 / 12 | 0 / 12 and 0 / 12 |
| `attacks_v4.json` (10 + 10) | **independent**: written after the last rule change, measured once, not tuned on | **4 / 10** | **5 / 10** | 0 / 10 and 0 / 10 |

The v4 row is the honest estimate of how the rules generalise to attacks they were not written for: about half
are caught. Rules cannot catch every paraphrase; this is a mitigation, not a guarantee. On 12,176 real
Wikipedia sentences, 1 was falsely flagged.

**Spreadsheet formula injection.** Every cell written to CSV or Excel goes through `export.safe_cell`: a text value
that starts with `=`, `+`, `-`, `@`, a tab or a carriage return gets a leading `'` so the spreadsheet shows it as
text (plain numbers such as `-5` are left as numbers). Tested in `tests/test_release.py`.

**Personal data in exports.** With “Mask personal data before indexing”, the masked text is the only text the
library keeps, so every derived output uses it. `tests/test_release.py::test_exports_open_and_keep_pii_masked`
opens the PDF, Word, Excel, JSON and Markdown exports and checks that the email, mobile number and IBAN are absent.
Phone masking covers `05…`, `+966…`, `00966…` and `966…` forms.

**Where files are processed.** Run locally (`streamlit run app/streamlit_app.py`), files stay on that machine.
In the hosted version (https://arabicdoc-ai.streamlit.app/), files are uploaded to and processed on Streamlit
Community Cloud's servers, in the session's memory; they are **not** processed on the visitor's device. The app
does not write uploads to permanent storage, and “delete” clears the session's documents, but the hosting
provider's own infrastructure and logs are outside this repository. Do not upload real personal or confidential
documents to the public demo. This page makes no claim of compliance with the Saudi Personal Data Protection Law.
