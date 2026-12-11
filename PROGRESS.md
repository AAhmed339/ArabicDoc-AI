# Progress log: five-project portfolio

Last updated: 2026-12-11. A copy of this file is placed in every project repository.

## Blockers needing the owner

| Blocker | Status | What is needed |
|---|---|---|
| Creating repositories on GitHub | Refused: `403 Resource not accessible by integration`; the session can only create **private** repos | Grant the Claude GitHub App **Administration: Read and write** (claude.ai/connect-github) and start a new session, **or** create the five empty repos manually |
| Public visibility | The session cannot create public repos | Switch each repo to Public in Settings → Danger Zone |
| Live demos | Need the owner's Streamlit Community Cloud login | Deploy each `app/streamlit_app.py` from share.streamlit.io (free) |
| Power BI `.pbix` | Power BI Desktop is not available (Windows only) | Rebuild from each `dashboards/powerbi/` kit |

## Status

| # | Project | Status | Tests | Pushed |
|---|---|---|---|---|
| 1 | CreditIQ-Risk-Analytics | Complete, tested locally | 36 passed | No (blocked) |
| 2 | GameScope-Analytics | Complete, tested locally | 22 passed | No (blocked) |
| 3 | ArabicDoc-AI | Complete, tested locally | 33 passed | No (blocked) |
| 4 | Saudi-Job-Insights | Not started | – | – |
| 5 | Smart-Maintenance-AI | Not started | – | – |

## Project 2: GameScope checklist

- [x] Data: 124,146 Steam games (HF, MIT) → 122,940 cleaned; data dictionary, quality table
- [x] SQL star schema with bridge tables, 10 named queries, integrity checks
- [x] Statistics: Kruskal-Wallis, Mann-Whitney, Spearman, chi-square, Wilson CIs
- [x] Segmentation: K-Means k=5 (silhouette 0.22); genre-PCA variant tested and rejected (0.11); PCA projection
- [x] Success model: temporal split 2014–21 / 2022 / 2023; 5 models; leakage-check strict model
- [x] Streamlit app (dark theme, AR/EN, 6 views), screenshots, mobile check
- [x] Notebook with error analysis; README EN/AR; Arabic guide + interview Q&A; career content
- [x] Discount analysis: not possible (no price history in the data); documented
- [ ] Push / deploy (blocked)

## Project 3: ArabicDoc-AI checklist

- [x] Ingestion: PDF (per page), DOCX (+tables), TXT (UTF-8/16, CP1256); magic-byte, size and page limits
- [x] OCR: Tesseract ara+eng for scans and for damaged Arabic text layers; script-adaptive language
- [x] Arabic normalisation, sentence splitting, page-bounded chunking with overlap
- [x] E5 embeddings + FAISS + BM25, weighted RRF tuned on ARCD train; delete and persistence
- [x] Extractive answers with file/page citations; calibrated abstention; optional local LLM with grounding check
- [x] Summary (centrality + MMR), keywords, topic classifier (SANAD, macro-F1 0.923)
- [x] Prompt-injection isolation (measured on held-out attacks), PII redaction, optional API key
- [x] Evaluation on ARCD / SQuAD / SANAD with bootstrap CIs → reports/evaluation.md
- [x] FastAPI (/docs), bilingual Streamlit app, screenshots; README EN/AR, guide, career content, CI
- [ ] Push / deploy (blocked)

## Resume point

Next: project 4, Saudi-Job-Insights (independent of the Masar Jobs repo). Allowed data and model hosts: archive.ics.uci.edu, huggingface.co,
us.aws.cdn.hf.co, cdn-lfs.hf.co, cas-bridge.xethub.hf.co, open.data.gov.sa, www.stats.gov.sa.
