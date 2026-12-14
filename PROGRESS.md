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
| 4 | Saudi-Job-Insights | Complete, tested locally | 15 passed | No (blocked) |
| 5 | Smart-Maintenance-AI | Complete, tested locally | 16 passed | No (blocked) |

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

## Project 4: Saudi-Job-Insights checklist

- [x] Sources: 22 GASTAT register workbooks + latest LFS (public pages, manifest with SHA-256); HF postings sample (CC BY 4.0, pinned)
- [x] Parsing by table title; reconciliation checks (all pass); 2 source errors repaired and logged
- [x] SQLite star schema, 5 views, 13 named queries; Power BI CSV exports
- [x] KPIs, trend tests (Mann-Kendall/Theil-Sen), Spearman + bootstrap, Wilson/Cohen's h/Cramér's V
- [x] Forecast: 5 models, rolling-origin backtest (drift MAPE 1.71%), empirical intervals
- [x] NLP: 51 skills, 17 role families (EN/AR); blind test accuracy 0.71 (baseline 0.15)
- [x] Salary: no salary field in source, documented; LFS wages used instead
- [x] Streamlit app (7 pages, AR/EN, mobile checked), Power BI kit (DAX, M, model), refresh script + monthly workflow
- [x] Tests, CI, README EN/AR, guide, career content, data dictionary
- [ ] Push / deploy (blocked)

## Project 5: Smart-Maintenance-AI checklist

- [x] Documented synthetic simulator (10 buildings, 592 assets, 33 technicians, 8,470 work orders) with a ground-truth file
- [x] AI4I 2020 (UCI, CC BY 4.0) with checksum
- [x] 11 quality checks; SQLite star schema; 4 views (LAG/ROW_NUMBER/RANK); 12 named SQL queries
- [x] KPIs: SLA, MTTR, MTBF, FTF, repeat, cost, parts; daily/weekly/monthly reports and a CLI
- [x] Bilingual ticket classifier (0.914 vs 0.823 rules), risk model (PR-AUC 0.46 vs 0.386), AI4I (PR-AUC 0.881)
- [x] Streamlit app (7 pages, AR/EN), 9 screenshots
- [x] Power BI kit (not a PBIX), CI, pinned deps, .env.example
- [x] README EN/AR, data README, GUIDE_AR, CAREER_CONTENT
- [ ] Push to GitHub / public / Streamlit Cloud / PBIX (blocked: needs the owner)

## Final packaging (2026-12-11)

- GameScope-Analytics: added the missing Power BI build kit (`dashboards/powerbi/`) and `scripts/export_powerbi.py`. Nothing else was rebuilt.
- ArabicDoc-AI is a document Q&A app, so it has no Power BI kit (no BI star schema). Evaluation is in its reports.
- Each project zip holds every git-tracked file plus the `.git` history. Git-ignored files are left out: SQLite `.db` files (run `scripts/run_pipeline.py`) and raw downloads that the scripts fetch again from the documented source.
- `All-Projects.zip` holds the five project zips and this file.

## Resume point

All five projects are built and tested locally and delivered as zips. Remaining work needs the owner: GitHub repo creation (Administration: Read and write for the Claude GitHub App, or create the empty repos), public visibility, Streamlit Cloud deploys and building the PBIX files from the kits. When the repos exist: `git remote add origin https://github.com/AAhmed339/<repo>.git && git push -u origin main` in each project folder.

## Publishing phase (2026-12-13)

GitHub repo creation is still refused (`403 Resource not accessible by integration`; the session may only create private repos and even that returns 403). Do not retry until access changes.

Per project: real EN/AR screenshots (1920 px) in `assets/screenshots/{en,ar}/`, a demo MP4 + GIF in `assets/demo/`, and README updates.

| Project | Media | README | Committed |
|---|---|---|---|
| Smart-Maintenance-AI | done | done | yes |
| Saudi-Job-Insights | done | done | yes |
| CreditIQ-Risk-Analytics | done | done | yes |
| GameScope-Analytics | done | done | yes |
| ArabicDoc-AI | done | done | yes |

Fresh-clone smoke run (AppTest, default page): all five apps start with 0 exceptions.

## Resume point (publishing)

2026-12-13: all five repositories were created under github.com/AAhmed339 and `main` was pushed (normal push, full history). CI passes on all five (GameScope needed a lint fix for the pinned ruff 0.8.1).

The session could create **private** repositories only. Changing repository settings (visibility, description, topics) is blocked from the session (`Repository settings writes are not permitted through this proxy`).

Remaining steps for the owner:
1. In each repo, go to Settings → General → Danger Zone → Change visibility → Public.
2. Add the description and topics from `publish.sh` (About → gear icon).
3. Deploy on share.streamlit.io (main file `app/streamlit_app.py`, Python 3.12), then replace the "Live app: not deployed yet" line in both READMEs.

## 2026-12-14: Streamlit Cloud dependency fix

- Cause of `ModuleNotFoundError: plotly` (CreditIQ): `pyproject.toml` had an empty `[project]` dependency list, and Streamlit Cloud can install from it. Pinned dependencies were added to `pyproject.toml` in all five repos. ArabicDoc now installs CPU-only PyTorch (extra index in requirements.txt and `[tool.uv.sources]`).
- New workflow `Cloud install check` (uv, clean Python 3.12, installs from requirements.txt and from pyproject.toml, runs the app with AppTest): passes in all five repos. CI also passes.
- Not verified from the session: the deployed apps. `*.streamlit.app` and `share.streamlit.io` are blocked by the session network, and the app URLs are not known yet.
- Next: the owner reboots or deploys the apps and sends the five URLs. Then add the URLs to README.md / README.ar.md (replace "Live app: not deployed yet"). To check the apps from a session, allow those exact hosts in the environment network.

## 2026-12-14 (later): Python 3.13/3.14 support for Streamlit Cloud

- Root cause of the persistent `ModuleNotFoundError: plotly` and the CPU warning on CreditIQ: the app runs on a newer Python than 3.12. shap 0.46.0 (3.13) and pandas 2.2.3 (3.14) have no wheels, so the platform tried to build them from source, the install failed and the app started without its packages.
- Fix: version-conditional pins. Python 3.12 keeps the exact versions behind the reported results; Python 3.13+ uses pinned versions with wheels. CreditIQ and Smart-Maintenance got `_sklearn_compat.py` so the scikit-learn 1.5 models load on scikit-learn 1.7.
- The `Cloud install check` now runs on Python 3.12, 3.13 and 3.14 × requirements.txt / pyproject.toml, using wheels only, then the app and model tests. It passes on all 5 repos; CI passes too.
- Still open: the deployed apps were not checked from the session (`*.streamlit.app` is blocked by the network). Live links are not yet in the READMEs.

## 2026-12-14: live app check

Each app was opened as an anonymous visitor (no sign-in; Streamlit Cloud only sets a cookie through share.streamlit.io). The check went through every page in English and Arabic, ran the filters, the scoring/prediction forms and the document Q&A, recorded any Streamlit exception, and measured horizontal overflow at a 390 px phone width.

| App | URL | First load | Checks | Errors | Phone overflow |
|---|---|---|---|---|---|
| CreditIQ | https://creditiq-risk-analytics.streamlit.app | 12 s | 16 | 0 | 0 px |
| GameScope | https://gamescope-analytics.streamlit.app | 10 s | 18 | 0 | 0 px |
| Saudi Job Insights | https://saudi-job-insights.streamlit.app | 11 s | 16 | 0 | 0 px |
| ArabicDoc AI | https://arabicdoc-ai.streamlit.app | 11 s | 10 | 0 | 0 px |
| Smart Maintenance AI | https://smart-maintenance-ai-hkcmv3h4djf5iaqnappfqok.streamlit.app | 10 s | 22 | 0 | 0 px |

- The four working links were added to README.md and README.ar.md.
- Smart Maintenance AI: the app at that address does not run this repository. Its session data names the main file `/mount/src/maintenance-project/app.py` (a different repository), and the script ends without output, so the page stays blank. The repository itself passes AppTest and the Python 3.12/3.13/3.14 install checks. Fix (owner, on share.streamlit.io): delete the app, then deploy again with repository `AAhmed339/Smart-Maintenance-AI`, branch `main`, main file `app/streamlit_app.py`, custom subdomain `smart-maintenance-ai`. Then add the link to its READMEs.

### Update: Smart Maintenance AI

The address `smart-maintenance-ai.streamlit.app` belongs to another app. The owner deployed this repository at https://smart-maintenance-ai-hkcmv3h4djf5iaqnappfqok.streamlit.app. The same live check passed there: 22 checks in English and Arabic (all seven pages, filters, ticket triage and failure prediction), no exceptions, no horizontal overflow at 390 px. The link was added to both READMEs. All five live apps now pass.
