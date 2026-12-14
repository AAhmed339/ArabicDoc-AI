# ArabicDoc-AI · Arabic/English document Q&A with page citations

[![CI](https://github.com/AAhmed339/ArabicDoc-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/AAhmed339/ArabicDoc-AI/actions)
· [العربية](README.ar.md) · [Learning guide (AR)](docs/GUIDE_AR.md) · [Evaluation report](reports/evaluation.md) · [Architecture](docs/ARCHITECTURE.md)

Upload PDF, Word or text files in Arabic or English, ask questions, and get answers **quoted from
the files with file and page citations**. When the files do not contain the answer, the assistant
says so instead of guessing. It also summarises, extracts keywords and classifies documents.
Everything runs locally on CPU with free, open models: no paid API, and no document leaves the machine.

<!-- media:start -->
**Documentation:** English · [العربية](README.ar.md)

![Demo of the app](assets/demo/arabicdoc-demo.gif)

Full 1080p walkthrough (MP4): [assets/demo/arabicdoc-demo.mp4](assets/demo/arabicdoc-demo.mp4)

**Live app:** [arabicdoc-ai.streamlit.app](https://arabicdoc-ai.streamlit.app) (Streamlit Community Cloud, no sign-in needed). The free tier sleeps after a period without visits; the first load then takes up to a minute.
<!-- media:end -->

## Problem

Teams keep policies, contracts and reports as PDF and Word files in Arabic and English. Finding a specific answer means reading the files by hand, and general chatbots answer confidently from outside the documents. This project answers only from the uploaded files, shows the exact page each answer came from, and declines when the files do not contain the answer.

## What it does

| Capability | How |
|---|---|
| PDF, DOCX, TXT ingestion | PyMuPDF per page, python-docx (paragraphs + tables), UTF-8/UTF-16/CP1256 text |
| OCR | Tesseract (ara + eng) for scanned pages **and** for PDFs whose Arabic text layer is damaged (reversed lam-alef ligatures, presentation forms), with script-adaptive language choice |
| Arabic NLP | Diacritic/tatweel removal, alef/yaa/taa-marbuta unification, clitic stripping, AR/EN stopwords, Arabic-aware sentence splitting |
| Retrieval | `multilingual-e5-small` embeddings in **FAISS** + BM25, fused with weighted RRF (weight tuned on separate data) |
| Grounded answers | Extractive answers with `[S1]` citations to file + page; calibrated abstention threshold |
| Optional LLM | Any OpenAI-compatible local endpoint (e.g. Ollama); context passed as data, answer must pass a grounding check |
| Summaries / keywords / topic | Centrality + MMR summary with page numbers; KeyBERT-style keywords; logistic regression on E5 embeddings (SANAD news topics) |
| Safety & privacy | Prompt-injection scanning and isolation, PII redaction option, magic-byte validation, size/page limits, in-memory sessions, optional API key |
| Interfaces | Bilingual Streamlit app (RTL Arabic / LTR English) and a documented FastAPI service (`/docs`) |

## Results (all from `scripts/evaluate.py`, seed 42, CPU)

| What | Data | Result |
|---|---|---|
| Arabic retrieval | ARCD: 702 questions over 234 paragraphs | Recall@5 **0.933**, MRR 0.778 (95% CI 0.755–0.801) |
| English retrieval | SQuAD v1.1: 1,000 questions over 2,067 paragraphs | Recall@5 **0.965**, MRR 0.867 (0.851–0.884) |
| Arabic normalisation (BM25) | ARCD | MRR +0.097 (95% CI +0.074 to +0.119) vs no normalisation |
| Answer contains the gold span | ARCD / SQuAD | **0.715** / **0.815** (ceiling given retrieval: 0.929 / 0.958) |
| Abstention on out-of-scope questions (held-out half) | Questions about articles not indexed | AR: declines 87.9%, still answers 78.1% of answerable (AUROC 0.902); EN: 98.4% / 85.6% (AUROC 0.981) |
| Topic classification (7 classes) | SANAD Arabic news, 700 test articles | Macro-F1 **0.923** (TF-IDF+LR 0.914, zero-shot 0.773, majority 0.036) |
| Prompt-injection scanner | 48 held-out synthetic attacks; 12,478 real sentences | Detects 79% AR / 71% EN; flags 0.01% of real sentences |
| OCR character error rate | Sample PDFs | 0.7% (damaged text layer re-read by OCR), 14.2% (200-dpi image-only scan) |

Honest notes, also in the report:
- Equal-weight hybrid search was **worse** than dense alone on Arabic (BM25 is weaker there). The
  dense weight (0.95) was chosen on ARCD *train*; on the test sets it gives a small, non-significant gain on Arabic
  (+0.006 MRR, CI −0.002 to +0.014) and is slightly below equal fusion on English.
- The injection scanner misses indirect attacks ("note to the AI: ..."). It is one layer: answers are
  extractive by default, so document text is never executed as instructions.
- Summaries and keywords have no reference data, so they are not scored.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # CPU-only torch
pip install -r requirements-dev.txt
sudo apt-get install -y tesseract-ocr tesseract-ocr-ara                       # OCR (optional)
cp .env.example .env                                                          # optional settings

streamlit run app/streamlit_app.py                    # web app → "Load sample documents"
uvicorn arabicdoc.api:app --app-dir src --port 8000   # API → http://localhost:8000/docs
pytest                                                # 33 tests, offline (hashing embedder)
```

The embedding model (~470 MB) downloads once from Hugging Face on first use.

Reproduce the evaluation:

```bash
python scripts/prepare_eval_data.py   # ARCD, SQuAD, SANAD → data/eval/ (not committed)
python scripts/build_samples.py       # demo documents (needs LibreOffice)
python scripts/evaluate.py            # ~5 min on 4 CPU cores → reports/
```

### API

| Method | Path | Purpose |
|---|---|---|
| POST | `/documents` | Upload one or more files (`files`), optional `redact_pii=true` |
| GET | `/documents` | List documents with page/OCR/flag counts |
| DELETE | `/documents/{id}` | Remove a document and its vectors |
| POST | `/query` | `{"question": "...", "doc_ids": [...]}` → answer, mode, confidence, citations, warnings |
| GET | `/documents/{id}/summary` · `/keywords` · `/classification` | Document analysis |
| GET | `/health` | Liveness |

Set `ARABICDOC_API_KEY` to require an `X-API-Key` header.

## Deployment

Streamlit Community Cloud (free): choose New app, then this repository, branch `main`, main file `app/streamlit_app.py`, and Python 3.12. `packages.txt` installs Tesseract (Arabic + English) for OCR. On first start the app downloads `intfloat/multilingual-e5-small` (about 470 MB) from Hugging Face. The CPU build of PyTorch and the embedding model are close to the free tier's memory limit, so the first start is slow. The deployed app is at https://arabicdoc-ai.streamlit.app. The evaluation parquet files are not needed to run the app.

## Limitations

- Answers are extractive by default: they quote sentences and do not paraphrase. The optional local LLM mode needs an OpenAI-compatible endpoint such as Ollama.
- Arabic retrieval is weaker than English (MRR 0.778 vs 0.867), and BM25 adds little for Arabic.
- The injection scanner misses indirect attacks. Extractive answering is the main safeguard.
- OCR quality drops on low-resolution scans (14.2% character error at 200 dpi).
- Documents are held in memory per session. There is no user management or persistent store.

## Tech stack

Python 3.12 · sentence-transformers (multilingual-e5-small) · FAISS · BM25 · scikit-learn · PyMuPDF · python-docx · Tesseract OCR · FastAPI · Streamlit · Plotly · pytest · GitHub Actions

<!-- gallery:start -->
## Screenshots

Real captures of the running app at 1920 px width, taken with Playwright.

### English interface

<table>
<tr><td width="50%"><img src="assets/screenshots/en/01_chat.png" alt="Question answering with page citations"><br><sub>Question answering with page citations</sub></td><td width="50%"><img src="assets/screenshots/en/01_chat_abstain.png" alt="Declining a question the documents do not answer"><br><sub>Declining a question the documents do not answer</sub></td></tr>
<tr><td width="50%"><img src="assets/screenshots/en/02_document_insights.png" alt="Document insights: summary, keywords, classification"><br><sub>Document insights: summary, keywords, classification</sub></td><td width="50%"><img src="assets/screenshots/en/03_evaluation.png" alt="Evaluation dashboard (retrieval, QA and classification)"><br><sub>Evaluation dashboard (retrieval, QA and classification)</sub></td></tr>
<tr><td width="50%"><img src="assets/screenshots/en/04_privacy.png" alt="Privacy and security notes"><br><sub>Privacy and security notes</sub></td><td></td></tr>
</table>

### Arabic interface (RTL)

<table>
<tr><td width="50%"><img src="assets/screenshots/ar/01_chat.png" alt="Question answering with page citations"><br><sub>Question answering with page citations</sub></td><td width="50%"><img src="assets/screenshots/ar/01_chat_abstain.png" alt="Declining a question the documents do not answer"><br><sub>Declining a question the documents do not answer</sub></td></tr>
<tr><td width="50%"><img src="assets/screenshots/ar/02_document_insights.png" alt="Document insights: summary, keywords, classification"><br><sub>Document insights: summary, keywords, classification</sub></td><td width="50%"><img src="assets/screenshots/ar/03_evaluation.png" alt="Evaluation dashboard (retrieval, QA and classification)"><br><sub>Evaluation dashboard (retrieval, QA and classification)</sub></td></tr>
<tr><td width="50%"><img src="assets/screenshots/ar/04_privacy.png" alt="Privacy and security notes"><br><sub>Privacy and security notes</sub></td><td></td></tr>
</table>

<p><img src="assets/screenshots/ar/mobile_home.png" width="260" alt="Mobile"><br><sub>Mobile view (Arabic)</sub></p>

<!-- gallery:end -->

## Project structure

```
src/arabicdoc/   ingest · text · chunking · safety · embeddings · index · qa · llm · summarize · keywords · classify · service · api
app/             Streamlit app + i18n
scripts/         prepare_eval_data · build_samples · evaluate
data/            samples (committed) · safety_eval (committed) · eval (downloaded)
reports/         evaluation.md · metrics.json · calibration.json
models/          classifier.joblib (23 KB, trained by evaluate.py)
docs/            ARCHITECTURE · GUIDE_AR · CAREER_CONTENT
tests/           33 pytest tests (ingestion, OCR, safety, retrieval, QA, API, app)
```

## Data and licences

Evaluation data: ARCD (MIT), SQuAD v1.1 (CC BY-SA 4.0), SANAD (CC BY 4.0); see [data/README.md](data/README.md).
Sample documents are built from Wikipedia text in those datasets ([data/samples/README.md](data/samples/README.md)).
Embedding model: `intfloat/multilingual-e5-small` (MIT). No employer or personal data is used.

## Author

**Ahmed Mesfer Aljabri**, Data Analyst · BI · AI. Personal portfolio project.
[Portfolio](https://aahmed339.github.io) · [GitHub](https://github.com/AAhmed339)

MIT licence.

