# ArabicDoc-AI · Arabic/English document intelligence with page citations

[![CI](https://github.com/AAhmed339/ArabicDoc-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/AAhmed339/ArabicDoc-AI/actions)
· [العربية](README.ar.md) · [Evaluation report](reports/evaluation.md) · [Architecture](docs/ARCHITECTURE.md) · [Learning guide (AR)](docs/GUIDE_AR.md)

Upload contracts, invoices, reports, slides, spreadsheets or scanned pages in Arabic or English.
Ask questions and get answers **quoted from the files, with file and page citations**. When the files
do not contain the answer, the assistant says so. The same documents can be summarised, compared,
reviewed as contracts, mined for entities, queried as tables and translated.

Everything runs on CPU with free, open models in ONNX format: no paid API, no PyTorch, and no document
leaves the server.

**Live app:** [arabicdoc-ai.streamlit.app](https://arabicdoc-ai.streamlit.app) (Streamlit Community Cloud, free tier, no sign-in).
The app sleeps after a period without visits; waking it takes up to a minute. Use the built-in sample
documents (all synthetic or from public datasets), not real personal or confidential files.

<!-- media:start -->
![Demo: questions with page citations, a follow-up, an Arabic question and a declined question](assets/demo/arabicdoc-demo.gif)

Full walkthrough, 1080p, 116 s: [arabicdoc-demo.mp4](assets/demo/arabicdoc-demo.mp4) · 36-second cut: [arabicdoc-short.mp4](assets/demo/arabicdoc-short.mp4)
<!-- media:end -->

## Problem

Government and business teams keep policies, contracts, invoices and reports as PDF, Word and Excel files,
often in both Arabic and English and sometimes as scans. Finding one clause, value or date means reading by
hand, and general chatbots answer confidently from outside the documents. This project answers only from the
uploaded files, shows the page each answer came from, and declines when the files do not hold the answer.

## What it does

| Page | What you get | How it works |
|---|---|---|
| Documents | PDF, DOCX, PPTX, TXT, XLSX, CSV, JPG/PNG; OCR quality per page | PyMuPDF, python-docx, python-pptx, openpyxl; Tesseract (ara+eng) for scans, photos and PDFs with a damaged Arabic text layer; zip-bomb and macro checks |
| Chat with documents | Quoted answers with `[S1]` → file, page; follow-up questions; conflict alerts; visible step trace; strict/balanced answer policy | E5 + BM25 hybrid search → cross-encoder rerank → sentence selection → citation check; identifier questions answered only from validated values; questions naming a party searched in that party's documents |
| Summaries & insights | Quick, detailed and executive briefs; keywords; topic | Extractive (centrality + MMR), every sentence keeps its page |
| Data extraction | Names, organisations, dates (Hijri and Gregorian), amounts, IDs, IBANs, VAT numbers, emails, phones; repeated values merged with all their pages | Patterns plus checks (Luhn for Saudi IDs, mod-97 for IBANs); each value shows how it was verified (checksum / format / context cue / heuristic) instead of an uncalibrated percentage; an editable table to review before export |
| Contract review | First and second party with their role; term, start and end (a computed end date is marked as computed); contract value kept apart from basic salary, allowances and total salary; probation, leave, working hours, notice, renewal, termination; obligations; risk flags with the triggering sentence; pay and value contradictions | Rule-based clause detection; each amount is labelled by the nearest cue before it; a legal disclaimer is shown, and “no flags” is not presented as “no risk” |
| Compare documents | Added, removed and modified clauses; changed amounts, dates, percentages and durations with old and new values; a change summary; a warning when the two documents look unrelated | Clause alignment with RapidFuzz; formatting-only differences (spacing, punctuation, Arabic/Latin digits, thousands separators) are ignored |
| Table analysis | Answers about Excel/CSV in Arabic or English with the sheet, plan and SQL shown; a data-quality index that is explained (completeness is not correctness) | Question → explicit plan (whole-word column and value matching, Arabic prefixes stripped) → plan validation (a value named in the question must be applied as a filter) → run in pandas **and** in a sandboxed DuckDB. The chat and the Tables page call the same function |
| Translation | Arabic ↔ English, target chosen automatically from the detected language; translating into the text's own language is blocked; sentences whose numbers changed are marked | opus-mt int8 ONNX (one direction loaded at a time), sentence by sentence next to the original |
| Knowledge map | Entities shared across documents; filter by type; every link with its type and source page | NetworkX graph; links are only “document mentions entity” or “appear on the same page” (no inferred relations); spelling variants merged |
| Research assistant | Paper sections, references, comparison matrix | Section detection and sentence ranking per aspect |
| Reports & export | PDF, Word, Excel, CSV, JSON, Markdown, HTML; Arabic shaped RTL | Spreadsheet formula-injection guard on every export |
| Privacy & security | What is stored, what is not, how to run it privately; one button deletes every document, index entry, chat turn and cached result of the session | Injection scanner, PII redaction option, in-memory sessions; page images cached per session only |
| Evaluation | The numbers below, read from `reports/metrics.json`, per task with sample sizes; answer-decision precision/recall/F1; downloadable report | |

A FastAPI service exposes the same functions (see [API](#api)).

## Results

All numbers come from `scripts/evaluate.py` (seed 42, CPU, 2 ONNX threads; full run of 2026-12-20 on code c0e59b9, 59 min; the 2026-12-16 results are kept in reports/v2.1-20261216/) and are in
[reports/evaluation.md](reports/evaluation.md). The v1 column is the release-1 configuration run on the
same questions in the same script.

| Metric | v1 | v2.1 | Test set |
|---|---|---|---|
| Arabic retrieval MRR@10, with cross-encoder | 0.793 | **0.851** | ARCD, first 300 questions |
| English retrieval MRR@10, with cross-encoder | 0.888 | **0.942** (0.949 on 2026-12-16) | SQuAD v1.1, first 300 questions |
| Arabic answer contains the gold span | 0.685 | **0.770** | ARCD, 200 questions |
| English answer contains the gold span | 0.835 | **0.900** (0.895 on 2026-12-16) | SQuAD, 200 questions |
| Declines off-topic questions, AR / EN | 0.760 / 0.973 | **0.853 / 1.000** | held-out half, 75 + 75 per language (balanced policy) |
| Declines when the answer paragraph is missing, AR / EN | 0.493 / 0.480 | **0.760 / 0.747** | hard negatives, test half (strict policy) |
| Declines SQuAD 2.0 unanswerable questions | 0.433 | **0.500** | 150 + 150, articles not used for calibration (strict) |
| Answered and correct, answerable, AR / EN | 0.600 / 0.787 | 0.640 / 0.733 | strict policy; balanced: 0.680 / 0.800 |
| Median answer time, SQuAD | 0.13 s | 0.96 s (1.12 s on 2026-12-16) | CPU, index built; times vary between runs |
| Topic classification macro-F1 | 0.923 | 0.916 | SANAD, 7 classes, 700 articles |
| OCR character error, scanned Arabic PDF | 0.142 | 0.116 | lower is better |

The app has two answer policies. **Strict** (default) also scores the sentence it would quote, so it declines
much more often when the topic is in the files but the answer is not; it also declines some questions it would
have answered correctly. **Balanced** is the v2 rule and answers more. The chat page has a switch.

New in v2, measured on the sets described in the report:

| Feature | Result | Set |
|---|---|---|
| Held-out business questions | **28 / 32** (first, independent run) | 5 new documents and 32 questions written before the run; its errors then led to general fixes (29/32 on 2026-12-16 and 31/32 on 2026-12-20, not independent) |
| Identifier questions (VAT, IBAN, CR, e-mail, phone) | 6 / 7, both absent identifiers declined | part of the held-out set |
| Two-step questions naming a party | 8 / 8 | part of the held-out set |
| End-to-end business questions | 12 / 12 (11/12 on 2026-12-15) | 14 sample documents |
| Entity extraction | F1 0.989 | 108 template texts with distractor numbers (a template set: not an estimate of general accuracy on real documents) |
| Clause comparison | added 0.975 · removed 0.925 · modified 0.825 | 40 contract variants with planted edits |
| Translation ar→en / en→ar | BLEU 48.9 / 28.2 · chrF 67.6 / 54.8 | OPUS-100 test, 200 pairs |
| Table questions | 14 / 14 exact, pandas and DuckDB agree | hand-written, gold from pandas |
| Question router | 0.932 | 44 questions (10 paraphrases added after the rules, not tuned) |

What the numbers do not say:
- The cross-encoder costs about one second per question on CPU. v1 answered in 0.13 s.
- The tuned hybrid weight (0.6 in this run, 0.8 before: the tokenizer change of 2026-12-16 moved it) is below
  equal fusion on ARCD (0.813 vs 0.818 MRR); the weight is chosen on ARCD train and the test sets are not used to change it.
- The held-out run found two general faults, fixed afterwards: "order number" was not read as an identifier
  question, and a single shared word sent a document question to the table engine. Re-running the same
  questions after the fixes gives 29/32 (strict) and 30/32 (balanced); that re-run is not independent.
  The live check then showed that OCR had read the invoice IBAN as "$A44…"; IBAN country codes are now
  corrected for common OCR confusions, and kept only if the mod-97 check passes. These three fixes came after
  the full evaluation run, so the other numbers above do not include them.
- Later general additions (included in the final run of 2026-12-15, 62 min): a question that depends on a number (year, amount) found in
  no retrieved passage is declined (on SQuAD 2.0 this check fires for 139 of 5,945 unanswerable and 8 of 5,928
  answerable questions); cross-script names for identifier questions. The held-out set scored 30/32 on
  2026-12-15 and 29/32 on 2026-12-16 (strict), neither independent: 28/32 was the first run. The extra miss on
  2026-12-16 is an English question naming "Nakheel Al Sharq", a supplier the document writes in Arabic, about a
  late-delivery penalty the purchase order does not have: it should be declined but quotes the warranty sentence.
  The decline model re-fitted on the training split gives the "name not found" signal less weight than before;
  no rule was added for this one question.
- Strict still answers one near-miss (the 2022 World Cup winner, from a text that lists earlier winners), and
  declines two answerable held-out questions. Balanced answers both of those but also two questions whose
  answer is absent.
- "Contract duration with Rawasi" has two true answers: contract v1 says 12 months and v2 says 18. Since
  2026-12-16 a term question is answered from the term clause and the other version is shown as a conflict
  (it used to be hidden because both versions share the start date). The set expects 12 (v1); which version is
  quoted first depends on ranking, and the other value is always shown next to it.
- Entity, comparison, table and router sets were written by me with the rules in view. They show the rules
  work; they do not measure real-world variety.
- Topic classification dropped slightly (0.923 → 0.916) after moving the embedder to int8 ONNX.
- Summaries, briefs and contract flags have no reference data, so they are not scored.

### Synthetic multi-format suite (2026-12-17)

`scripts/build_test_suite.py` builds 13 new files (text and scanned PDF, Word, Excel, CSV, PowerPoint, TXT, an image;
Arabic, English and mixed; two contract versions, conflicting and missing information, a prompt injection,
synthetic personal data) and 35 questions whose reference answers come from the generator's facts, with table
numbers computed by plain Python loops. `scripts/run_test_suite.py` scores completeness (every expected value
present), the cited file and page, the answer language, conflict flags and declines; similarity is not used.

| | Before the fixes (commit 9613dbe) | After |
|---|---|---|
| Questions passed | 20 / 35 | **31 / 35** |
| Mean completeness of multi-value answers | 0.591 | 0.864 |
| Named document respected | 3 / 4 | 4 / 4 |
| Declines (missing data, off-topic) | 2 / 4 | 4 / 4 |
| Tables | 3 / 5 | 5 / 5 |
| OCR questions | 1 / 4 | 3 / 4 |
| Exports re-opened and read back (PDF by OCR of the rendered page) | 11 / 12 | 12 / 12 |
| Mean answer time | 0.89 s | 1.18 s |

By category after the fixes: tables 5/5, named document 4/4, contracts 4/4, declines 4/4, pay 2/2, research 2/2,
injection 2/2, OCR 3/4, conflicts 2/3, extraction 3/5. The four misses are reported as they are in
[reports/testsuite.md](reports/testsuite.md): "20%" read by OCR as "9020" on an Arabic Word-exported PDF (now
flagged as an OCR number the text layer does not confirm), the invoice total question declined, "which day is the
salary paid" declined (the 27th is written as an ordinal), and one contract-value question declined. The suite was
written for this round and the fixes were made after seeing its failures, so 31/35 is not an independent score;
the held-out set (29/32) and the business set (12/12) were re-run after the fixes and did not change.

Memory, measured in a fresh process (run of 2026-12-20): 483 MB after loading the embedder, 615 MB with the reranker,
789 MB after ingesting the 14 samples, 955 MB with a translation model. Details in [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

<!-- gallery:start -->
## Screenshots

Captured with Playwright from the app running the current code with the sample documents only (1440 px at 1.5×; phones at 390 px), 16 December 2026: all 14 sections, light and dark themes.

### English interface

<table>
<tr><td width="50%"><a href="assets/screenshots/en/02_chat.jpg"><img src="assets/screenshots/en/02_chat.jpg" alt="Answers quoted with file and page; a follow-up question"></a><br><sub>Answers quoted with file and page; a follow-up question</sub></td><td width="50%"><a href="assets/screenshots/en/03_chat_abstain.jpg"><img src="assets/screenshots/en/03_chat_abstain.jpg" alt="Declining when the documents do not hold the answer"></a><br><sub>Declining when the documents do not hold the answer</sub></td></tr>
<tr><td width="50%"><a href="assets/screenshots/en/04_contract.jpg"><img src="assets/screenshots/en/04_contract.jpg" alt="Contract review: term, value and risk flags with the clause"></a><br><sub>Contract review: term, value and risk flags with the clause</sub></td><td width="50%"><a href="assets/screenshots/en/05_compare.jpg"><img src="assets/screenshots/en/05_compare.jpg" alt="Two contract versions compared, changed values highlighted"></a><br><sub>Two contract versions compared, changed values highlighted</sub></td></tr>
<tr><td width="50%"><a href="assets/screenshots/en/06_extract.jpg"><img src="assets/screenshots/en/06_extract.jpg" alt="Entities from a scanned invoice (OCR), with validation"></a><br><sub>Entities from a scanned invoice (OCR), with validation</sub></td><td width="50%"><a href="assets/screenshots/en/07_tables.jpg"><img src="assets/screenshots/en/07_tables.jpg" alt="“Total cost in Riyadh only”: sheet, filter and plan shown, checked in pandas and DuckDB"></a><br><sub>“Total cost in Riyadh only”: sheet, filter and plan shown, checked in pandas and DuckDB</sub></td></tr>
<tr><td width="50%"><a href="assets/screenshots/en/08_translate.jpg"><img src="assets/screenshots/en/08_translate.jpg" alt="Arabic to English translation"></a><br><sub>Arabic to English translation</sub></td><td width="50%"><a href="assets/screenshots/en/09_graph.jpg"><img src="assets/screenshots/en/09_graph.jpg" alt="Knowledge map of entities shared across documents"></a><br><sub>Knowledge map of entities shared across documents</sub></td></tr>
<tr><td width="50%"><a href="assets/screenshots/en/10_evaluation.jpg"><img src="assets/screenshots/en/10_evaluation.jpg" alt="Evaluation page: v1 vs v2"></a><br><sub>Evaluation page: v1 vs v2</sub></td><td width="50%"><a href="assets/screenshots/en/01_home.jpg"><img src="assets/screenshots/en/01_home.jpg" alt="Home"></a><br><sub>Home</sub></td></tr>
<tr><td width="50%"><a href="assets/screenshots/en/11_contract_employment.jpg"><img src="assets/screenshots/en/11_contract_employment.jpg" alt="Employment contract: basic salary (not contract value), both parties, computed end date"></a><br><sub>Employment contract: basic salary (not contract value), both parties, computed end date</sub></td><td width="50%"><a href="assets/screenshots/en/12_documents.jpg"><img src="assets/screenshots/en/12_documents.jpg" alt="Documents: the session library with pages, OCR and tables"></a><br><sub>Documents: the session library with pages, OCR and tables</sub></td></tr>
<tr><td width="50%"><a href="assets/screenshots/en/13_summaries.jpg"><img src="assets/screenshots/en/13_summaries.jpg" alt="Summaries & insights: key points, decisions, risks, actions"></a><br><sub>Summaries & insights: key points, decisions, risks, actions</sub></td><td width="50%"><a href="assets/screenshots/en/14_research.jpg"><img src="assets/screenshots/en/14_research.jpg" alt="Research assistant: paper sections and references"></a><br><sub>Research assistant: paper sections and references</sub></td></tr>
<tr><td width="50%"><a href="assets/screenshots/en/15_reports.jpg"><img src="assets/screenshots/en/15_reports.jpg" alt="Reports & export: PDF, DOCX, XLSX, JSON, MD"></a><br><sub>Reports & export: PDF, DOCX, XLSX, JSON, MD</sub></td><td width="50%"><a href="assets/screenshots/en/16_privacy.jpg"><img src="assets/screenshots/en/16_privacy.jpg" alt="Privacy & security: what is kept and for how long"></a><br><sub>Privacy & security: what is kept and for how long</sub></td></tr>
</table>

### Arabic interface (RTL)

<table>
<tr><td width="50%"><a href="assets/screenshots/ar/02_chat.jpg"><img src="assets/screenshots/ar/02_chat.jpg" alt="Answers quoted with file and page; a follow-up question"></a><br><sub>Answers quoted with file and page; a follow-up question</sub></td><td width="50%"><a href="assets/screenshots/ar/03_chat_abstain.jpg"><img src="assets/screenshots/ar/03_chat_abstain.jpg" alt="Declining when the documents do not hold the answer"></a><br><sub>Declining when the documents do not hold the answer</sub></td></tr>
<tr><td width="50%"><a href="assets/screenshots/ar/04_contract.jpg"><img src="assets/screenshots/ar/04_contract.jpg" alt="Contract review: term, value and risk flags with the clause"></a><br><sub>Contract review: term, value and risk flags with the clause</sub></td><td width="50%"><a href="assets/screenshots/ar/05_compare.jpg"><img src="assets/screenshots/ar/05_compare.jpg" alt="Two contract versions compared, changed values highlighted"></a><br><sub>Two contract versions compared, changed values highlighted</sub></td></tr>
<tr><td width="50%"><a href="assets/screenshots/ar/06_extract.jpg"><img src="assets/screenshots/ar/06_extract.jpg" alt="Entities from a scanned invoice (OCR), with validation"></a><br><sub>Entities from a scanned invoice (OCR), with validation</sub></td><td width="50%"><a href="assets/screenshots/ar/07_tables.jpg"><img src="assets/screenshots/ar/07_tables.jpg" alt="“Total cost in Riyadh only”: sheet, filter and plan shown, checked in pandas and DuckDB"></a><br><sub>“Total cost in Riyadh only”: sheet, filter and plan shown, checked in pandas and DuckDB</sub></td></tr>
<tr><td width="50%"><a href="assets/screenshots/ar/08_translate.jpg"><img src="assets/screenshots/ar/08_translate.jpg" alt="Arabic to English translation"></a><br><sub>Arabic to English translation</sub></td><td width="50%"><a href="assets/screenshots/ar/09_graph.jpg"><img src="assets/screenshots/ar/09_graph.jpg" alt="Knowledge map of entities shared across documents"></a><br><sub>Knowledge map of entities shared across documents</sub></td></tr>
<tr><td width="50%"><a href="assets/screenshots/ar/10_evaluation.jpg"><img src="assets/screenshots/ar/10_evaluation.jpg" alt="Evaluation page: v1 vs v2"></a><br><sub>Evaluation page: v1 vs v2</sub></td><td width="50%"><a href="assets/screenshots/ar/01_home.jpg"><img src="assets/screenshots/ar/01_home.jpg" alt="Home"></a><br><sub>Home</sub></td></tr>
<tr><td width="50%"><a href="assets/screenshots/ar/11_contract_employment.jpg"><img src="assets/screenshots/ar/11_contract_employment.jpg" alt="Employment contract: basic salary (not contract value), both parties, computed end date"></a><br><sub>Employment contract: basic salary (not contract value), both parties, computed end date</sub></td><td width="50%"><a href="assets/screenshots/ar/12_documents.jpg"><img src="assets/screenshots/ar/12_documents.jpg" alt="Documents: the session library with pages, OCR and tables"></a><br><sub>Documents: the session library with pages, OCR and tables</sub></td></tr>
<tr><td width="50%"><a href="assets/screenshots/ar/13_summaries.jpg"><img src="assets/screenshots/ar/13_summaries.jpg" alt="Summaries & insights: key points, decisions, risks, actions"></a><br><sub>Summaries & insights: key points, decisions, risks, actions</sub></td><td width="50%"><a href="assets/screenshots/ar/14_research.jpg"><img src="assets/screenshots/ar/14_research.jpg" alt="Research assistant: paper sections and references"></a><br><sub>Research assistant: paper sections and references</sub></td></tr>
<tr><td width="50%"><a href="assets/screenshots/ar/15_reports.jpg"><img src="assets/screenshots/ar/15_reports.jpg" alt="Reports & export: PDF, DOCX, XLSX, JSON, MD"></a><br><sub>Reports & export: PDF, DOCX, XLSX, JSON, MD</sub></td><td width="50%"><a href="assets/screenshots/ar/16_privacy.jpg"><img src="assets/screenshots/ar/16_privacy.jpg" alt="Privacy & security: what is kept and for how long"></a><br><sub>Privacy & security: what is kept and for how long</sub></td></tr>
</table>

### Dark theme

<p><a href="assets/screenshots/dark/ar_chat.jpg"><img src="assets/screenshots/dark/ar_chat.jpg" width="420" alt="ar_chat"></a> <a href="assets/screenshots/dark/ar_contract.jpg"><img src="assets/screenshots/dark/ar_contract.jpg" width="420" alt="ar_contract"></a> <a href="assets/screenshots/dark/en_tables.jpg"><img src="assets/screenshots/dark/en_tables.jpg" width="420" alt="en_tables"></a> <a href="assets/screenshots/dark/en_contract.jpg"><img src="assets/screenshots/dark/en_contract.jpg" width="420" alt="en_contract"></a></p>
<sub>Dark theme follows the browser or the ⋮ menu → Settings</sub>

### Phone (390 px)

<p><img src="assets/screenshots/ar/mobile_home.jpg" width="200" alt="mobile home ar"> <img src="assets/screenshots/ar/mobile_chat.jpg" width="200" alt="mobile chat ar"> <img src="assets/screenshots/ar/mobile_contract.jpg" width="200" alt="mobile contract ar"> <img src="assets/screenshots/en/mobile_chat.jpg" width="200" alt="mobile chat en"></p>

### Tablet (820 px) and a compound pay question

<p><img src="assets/screenshots/ar/tablet_chat.jpg" width="300" alt="tablet chat ar"> <img src="assets/screenshots/en/tablet_chat.jpg" width="300" alt="tablet chat en"> <a href="assets/screenshots/ar/17_chat_pay_answer.jpg"><img src="assets/screenshots/ar/17_chat_pay_answer.jpg" width="420" alt="Arabic question on an English contract: every amount, the total, an Arabic summary line, the verbatim quote and its machine translation"></a></p>
<sub>Synthetic files from data/testsuite: an Arabic question about an English contract gets every asked amount with the total, an Arabic summary line, the verbatim quote and a checked machine translation.</sub>
<!-- gallery:end -->

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
sudo apt-get install -y tesseract-ocr tesseract-ocr-ara   # OCR (optional)
cp .env.example .env                                     # optional settings

streamlit run app/streamlit_app.py                       # web app → "Load sample documents"
uvicorn arabicdoc.api:app --app-dir src --port 8000      # API → http://localhost:8000/docs
pytest                                                   # 103 tests, offline (hashing embedder)
```

Models download once from Hugging Face on first use: the embedder and reranker (about 113 MB each) and,
only when you translate, an opus-mt model (about 110 MB per direction).

Reproduce the evaluation (about 70 minutes on 2 CPU threads):

```bash
python scripts/prepare_eval_data.py         # ARCD, SQuAD, SANAD, OPUS-100 → data/eval/ (not committed)
python scripts/build_business_samples.py    # synthetic contracts, invoice, paper, budget
python scripts/build_heldout.py             # the 5 held-out documents (questions in data/heldout/)
python scripts/evaluate.py                  # → reports/ and calibration.json
python scripts/evaluate.py --quick          # smaller samples, about 25 minutes
```

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/documents` | Upload files (`files`), optional `redact_pii=true` |
| GET | `/documents` | List documents with page, OCR and flag counts |
| DELETE | `/documents/{id}` | Remove a document and its vectors |
| POST | `/query` | `{"question": "...", "doc_ids": [...]}` → answer, mode, confidence, citations, warnings, anchor, decision inputs |
| GET | `/documents/{id}/summary` · `/keywords` · `/classification` | Document analysis |
| GET | `/documents/{id}/brief?level=quick\|detailed\|executive` | Brief |
| GET | `/documents/{id}/entities` | Extracted entities with validation flags |
| GET | `/documents/{id}/contract` | Contract review |
| GET | `/compare?doc_a=…&doc_b=…` | Clause comparison |
| POST | `/translate` | `{"text": "...", "target": "ar" \| "en"}` |
| GET | `/health` | Liveness |

Set `ARABICDOC_API_KEY` to require an `X-API-Key` header.

## Deployment

Streamlit Community Cloud (free): repository `AAhmed339/ArabicDoc-AI`, branch `main`, main file
`app/streamlit_app.py`. `packages.txt` installs Tesseract with Arabic. `requirements.txt` has no PyTorch;
every pin has wheels for Python 3.12–3.14, checked by `.github/workflows/cloud-install.yml`
(the cloud currently runs 3.14). `ARABICDOC_THREADS` (default 2) sets ONNX Runtime threads.

To keep documents inside your organisation, run the same app or API on your own server; nothing calls an
outside service except the one-time model download. See [docs/PRIVACY.md](docs/PRIVACY.md).

## Limitations

- Answers are extractive: they quote sentences and do not paraphrase. An optional OpenAI-compatible local
  endpoint (e.g. Ollama) can generate answers, which must pass a grounding check; a 0.6B local model was
  tested and rejected (25% correct on ARCD with the gold paragraph).
- Two-step questions are handled when the question names a party that some documents mention; other joins
  (for example, a value in one file and the condition for it in another) are not reasoned over.
- Abstention is a trade-off, not solved: strict mode declines more unanswerable questions and also some
  answerable ones (see Results).
- Names are matched across scripts ("Rawasi" ↔ "رواسي", "عمر الحربي" ↔ "Omar Al-Harbi", by consonant skeleton)
  for identifier, contract-term and pay questions, and for person names. For other free-text answers it is not
  used: the cross-encoder judges English questions against Arabic sentences too loosely.
- When the question and the quoted sentence are in different languages, the quote is shown as written and a
  machine translation is added under it; its numbers are put back from the source, and a number the
  translation writes in words (27th → "السابع والعشرين") is flagged for checking.
- Arabic PDFs exported from Word/LibreOffice often have a damaged text layer (reversed lam-alef, misplaced
  digits); those pages are read with OCR, which can misread symbols such as "%". OCR numbers that the damaged layer
  does not contain are flagged in the answer.
- Conflicts are found between sentences in the same language; an Arabic and an English sentence that disagree
  are not compared.
- In exported PDFs, Arabic is drawn correctly but its text layer holds shaped glyphs, so copying or searching
  Arabic text in the PDF is unreliable; use the Word export for editing.
- Entity names and organisations come from patterns, not a trained NER model; review them before export.
- Contract flags are rules, not legal advice.
- OCR quality drops on low-resolution scans (11.6% character error at 200 dpi).
- Sessions live in memory. There is no user management or persistent store. A browser refresh starts a new
  session: the sample documents are reloaded automatically, uploaded files are not (they are never stored).
- English questions over Arabic sheets match through a small glossary of business words and Saudi city names;
  other English column names need the Arabic word.
- Cross-lingual questions depend on the multilingual embedder; when retrieval misses the one document that
  states the asked pay amounts, that document is asked directly. The CI tests use a hashing embedder.
- The free tier has limited memory, so uploads are capped (20 MB and 300 pages per file, 15 documents per session).
- Hosted version: files are processed on Streamlit Community Cloud's servers (in session memory), not on the
  visitor's device. Run it locally to keep files on your own machine. Use synthetic or non-sensitive files in the demo.
- Prompt-injection detection is rule-based: on an independent set written after the last rule change it caught
  4/10 Arabic and 5/10 English attacks, with no false positives ([docs/SECURITY.md](docs/SECURITY.md)).
- Translation keeps numbers, dates, percentages, amounts (SAR) and Saudi city names exactly, but the local Marian
  model can still misspell transliterated company names (e.g. "الأفق" came out as "Al-Faq", not "Al-Ofoq").
- Direct fact answers (contract duration, dates, probation, leave, notice, hours, pay, contract value, amount due,
  salary day) come from patterns over the cited sentence; other questions get an extractive quote.

## Project structure

```
src/arabicdoc/   ingest · text · chunking · embeddings · rerank · index · qa · grounding · agent · extract · contracts
                 compare · tabular · translate · summarize · brief · research · graph · export · safety · api
app/             Streamlit app (14 pages), i18n, UI helpers
scripts/         prepare_eval_data · build_samples · build_business_samples · build_heldout · evaluate · eval_tasks
data/            samples (13 files) · heldout (5 files + questions) · safety_eval · eval (downloaded, not committed)
reports/         evaluation.md · metrics.json · calibration.json · v1/ (release-1 report)
docs/            ARCHITECTURE · RESEARCH · PERFORMANCE · TESTING · PRIVACY · GUIDE_AR · CAREER_CONTENT
tests/           80 pytest tests
```

## Data and licences

Evaluation data: ARCD (MIT), SQuAD v1.1 (CC BY-SA 4.0), SANAD (CC BY 4.0), OPUS-100 (see
[data/README.md](data/README.md)). Sample business documents are synthetic, with fictitious names and
check-digit-valid but invented numbers ([data/samples/README.md](data/samples/README.md)). Models:
multilingual-e5-small (MIT), mmarco-mMiniLMv2 cross-encoder (Apache-2.0), opus-mt ar↔en
(Apache-2.0). No employer, government or personal data is used.

## Author

**Ahmed Mesfer Aljabri**, Data Analyst · BI · AI. Personal portfolio project.
[Portfolio](https://aahmed339.github.io) · [GitHub](https://github.com/AAhmed339)

MIT licence.
