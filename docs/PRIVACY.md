# Privacy and security

## Data flow

1. A file is uploaded to the app (or the API) and read into memory. It is never written to disk unless the
   operator sets `ARABICDOC_STORE_DIR` for the API.
2. Text, page images for the viewer and the vectors stay in the user's session. Deleting a document, or the end
   of the session, removes them.
3. All models run in the same process on CPU: embeddings, reranker, translation and OCR. No document text is
   sent to any external service. The only outbound requests are the one-time model downloads from Hugging Face.
4. Logs record a SHA-256 file id, page counts and timings, never questions or file contents.

## Controls

| Risk | Control |
|---|---|
| Personal data in documents | Optional redaction before indexing: e-mail, mobile, national/iqama ID (Luhn), IBAN (mod-97), card number (Luhn) |
| Prompt injection in documents | Sentence-level scanner (Arabic and English); flagged text isolated and never used in answers, summaries or reports; answers are quoted, not generated |
| Hallucinated answers | Calibrated abstention on two signals; citations verified against the source; conflicting sources flagged |
| Malicious files | Extension + magic-byte check, size and page limits, zip-bomb check for Office files, macro-enabled formats refused |
| Spreadsheet formula injection in exports | Cells starting with `=`, `+`, `-` or `@` are prefixed so Excel shows them as text |
| SQL over uploaded tables | Read-only DuckDB connection with external access and extension loading disabled; one SELECT statement only |
| API access | Optional `ARABICDOC_API_KEY`, compared in constant time |
| Secrets in the repository | None: configuration comes from environment variables (`.env.example` lists them, without values) |

## Saudi Personal Data Protection Law (PDPL)

Local processing without storage fits the PDPL principles of data minimisation and purpose limitation, and
avoids cross-border transfer when the app runs on a server inside the Kingdom. This is a design note, not a
compliance certification.

The public demo at https://arabicdoc-ai.streamlit.app runs on Streamlit Community Cloud, shared hosting outside
the Kingdom. **Do not upload real personal, confidential or government data there.** The bundled samples are
fictitious. For real use, run the app on an internal server (see the README).

## Limits

- Redaction is pattern-based. Names and addresses are not redacted automatically.
- The injection scanner misses some indirect attacks (measured in `reports/evaluation.md`); it is one layer of several.
- Contract risk flags support a human review; they are not legal advice.
