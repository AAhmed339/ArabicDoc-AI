# Progress log: five-project portfolio

Last updated: 2026-12-20. A copy of this file is placed in every project repository.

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

## ArabicDoc-AI v2 (platform upgrade) — work log

Backup: branch `claude/backup-v1-baseline` on GitHub (= v1 commit 624efcf) and /home/user/backups/ArabicDoc-AI-v1.0.0.zip. (Pushing a tag or a `backup/*` branch was refused with HTTP 403.)

Decisions from measured experiments (2026-12-14, local CPU, scripts in the session scratchpad, re-run in scripts/evaluate.py):
- Embedder: ONNX int8 multilingual-e5-small replaces PyTorch. ARCD MRR 0.780 vs 0.778, SQuAD 0.863 vs 0.867; load 1.1 s vs 4.8 s; RSS 622 vs 1,136 MB. Torch removed from the deployed requirements.
- Reranker: mMiniLMv2-L12 mMARCO cross-encoder (int8 ONNX) on the top hybrid passages: ARCD MRR 0.771 -> 0.836, SQuAD 0.877 -> 0.935 (300 q each, top-20); p50 1.3 s / 0.7 s for 20 passages. Adopted, top-10.
- Local LLM: Qwen3-0.6B int4 (onnxruntime-genai) answers only 25% of ARCD questions correctly even with the gold paragraph (SQuAD 67.5%), vs 71.5% for the extractive answerer with retrieval. Not used as the default answerer.
- Translation: opus-mt ar<->en int8 ONNX, greedy: OPUS-100 test (300 sentences) ar->en BLEU 47.3 / chrF 67.0, en->ar BLEU 27.2 / chrF 53.8, ~0.6 s per sentence.
- Network note: Hugging Face downloads in this session need HF_HUB_DISABLE_XET=1 (cas-server.xethub.hf.co is not allowed here).

Built so far: models.py (registry, on-demand download), embeddings.py (ONNX), ingest.py (PDF tables/headings, DOCX headings/tables, PPTX, XLSX, CSV, JPG/PNG OCR with rotation + contrast, OCR confidence, zip-bomb and macro checks), extract.py (bilingual entities with validation).

Update 2026-12-14 (later):
- Built: contracts, compare, tabular QA (pandas + DuckDB sandbox), brief, knowledge map, research assistant,
  translation, agent pipeline with trace, conflict detection, exports (PDF/Word/Excel/CSV/JSON/MD/HTML),
  14-page bilingual UI with light/dark theme, FastAPI endpoints for the new features.
- Speed: reranker batch 1 (0.85 s vs 2.65 s for 20 passages, no padding); embedder batch 4 (2.9 s vs 10.8 s for 120 paragraphs).
- Answer quality fixes found on the business samples: OCR/Word line breaks kept inside chunks; answer sentences only
  from passages within 4 logits of the best; follow-ups scoped to the documents cited in the previous answer;
  copula "ما هي" no longer read as a follow-up; small answer-type boost (amount/date/duration).
- Answer selector experiment (100 q each): ARCD cosine 0.81 vs cross-encoder 0.86; SQuAD 0.83 vs 0.83. Cross-encoder kept.
- Samples: 13 files (8 synthetic business/research documents added). MAX_DOCS 15.
- Lint (ruff 0.8.1) clean; 66 tests pass locally.
- Evaluation script extended (12 sections, v1 vs v2 table). v1 numbers kept in reports/v1/.
Next: full evaluation run, commit/push, CI, live check, docs, media, final report.

Update 2026-12-14 (evening):
- Abstention: a quick run showed that two separate thresholds (cosine and cross-encoder) traded too much
  recall for Arabic (abstain 0.633). Replaced by a logistic model of both signals, fitted on the calibration
  half and measured on the held-out half; stored in reports/calibration.json. Follow-ups use the cosine threshold.
- UI fixes after the 390 px browser check: duration shown as "12 شهراً" in Arabic, KPI cards two per row on phones,
  knowledge map labels only on document nodes and shared entities.
- Only one translation direction is kept in memory at a time.
- Docs: RESEARCH, ARCHITECTURE (diagram updated for the logistic model), TESTING, PRIVACY, GUIDE_AR section 12–13.
- WIP branch `claude/v2-platform` pushed (normal push). Full evaluation started 19:09 UTC.

Update 2026-12-14 (night):
- Full evaluation done (39 min): v1 vs v2 table in reports/evaluation.md; business QA 10/12.
- Pushed to main (fast-forward, no force). CI passed after fixing one test import. Live app redeployed.
- Live checks on https://arabicdoc-ai.streamlit.app: EN 1440 px and AR 390 px, all 14 pages, no page errors,
  no horizontal overflow; 4/4 chat questions correct (value, follow-up, Arabic question, declined question).
- Fixes from the checks: home KPI showed the v1 abstention rate; contract flags quoted clause headings;
  chat viewer kept the previous document; Arabic headers on the evaluation table.
- Media: 26 screenshots (EN/AR desktop, phones), 116 s 1080p MP4, 36 s cut, GIF, cover and thumbnail.

## ArabicDoc-AI v2.1 — 2026-12-15

Goal of this round: identifier (VAT) extraction, declining when the answer is absent, and questions that join
two facts. The fixes are general rules with their own tests; no evaluation question was special-cased.

- `grounding.py`: identifier questions answered only from validated values; entity anchors for questions that
  name a party; names absent from the documents. Tokenizer no longer keeps Arabic punctuation inside words.
- Strict answer policy (default): logistic model over the chosen-sentence score, passage score, cosine and
  unknown names, trained with hard negatives (answer paragraph removed). Balanced (v2) policy behind a switch.
- Evaluation run (68 min): hard negatives declined AR 0.64 → 0.83, EN 0.61 → 0.77; SQuAD 2.0 unanswerable
  declined 0.21 → 0.49; correct answers −8 points in each language. Business QA 11/12.
- Held-out set (5 new documents, 32 questions written before the run): 28/32. Two general faults it exposed were
  fixed afterwards (order-number cue; table routing on a single shared word); re-run 29/32 strict, 30/32
  balanced, labelled as not independent.
- Live check after deploy (app woken from sleep): phone AR 5/5 correct, no page errors. Desktop EN found the
  invoice IBAN misread by OCR as "$A…" (fixed: OCR-confusion correction under mod-97) and a Latin-script
  company name that does not match the Arabic name (documented as a limitation).
- Tests: 76 pass; ruff clean. CI and the clean-install check pass on all three v2.1 commits.
- Deployment status: the live app runs commit 3fdbc55 (all v2.1 features above, checked live). The two later
  commits (dd59363 OCR-corrected IBAN; fb5648c trace note for follow-up scoping) were pushed to `main`, but the
  app had not picked them up after about 45 minutes of polling, so the invoice-IBAN follow-up is fixed in the
  repository and not yet verified live. Owner action if it stays old: share.streamlit.io → the app → Reboot.

### 2026-12-15 (later)
- Added: decline when a number in the question (year, amount) is in no retrieved passage; Latin↔Arabic name
  matching by consonant skeleton, for identifier questions only (free-text use quoted a wrong clause in a check).
- Regression checks (not independent): business 11/12, held-out 30/32 strict. 80 tests pass; ruff clean.
- Final full run (62 min) includes these: SQuAD 2.0 unanswerable declined 0.507 (strict); other numbers unchanged within noise; business 11/12; held-out 30/32 (not independent; first run 28/32).

## Improvement pass — 2026-12-16
Restore point: branch `claude/backup-pre-improvement-20261216` (= 7aa5f04). Full details: FINAL-IMPROVEMENT-REPORT.md.
- Fixed: chat answered "total expenses in Riyadh only" with 5,280,000 (wrong sheet by substring match, no
  filter); now whole-word matching, sheet choice by named columns/values, plan validation, one function for
  chat and Tables page → 127,200 (tests compute the expected value from the file).
- Fixed: a monthly salary shown as contract value; one party only; no end date. Pay roles, both parties with
  role, computed end date (marked), probation/leave/hours; chat answers salary/allowance questions.
- Fixed: chat table answers needed `tabulate` (not in requirements); stale downloads after a new question.
- Added: refresh reloads samples (never uploads) with a notice; full session wipe; per-session page-image cache;
  fonts/contrast/number formats; compare summary and unrelated-document warning; translation auto-detect and
  same-language guard; extraction verification levels and merged duplicates; graph relation types and sources;
  evaluation per task with sample sizes; briefs without repeated sentences.
- Tests: 99 pass; ruff clean. The evaluation numbers are from the 2026-12-15 run (not re-run after this pass).

### 2026-12-16 (round 2)
- Fixed: contract-term questions answered with the probation period; version conflicts hidden when both
  versions share a start date (now compared per kind of value); OCR'd PDF prose split into half sentences;
  accent colours below WCAG AA (now ≥ 4.5:1 in light and dark).
- Full evaluation re-run (66 min): business 12/12 (was 11/12); held-out 29/32 (was 30/32, not independent;
  cause in README); other numbers within noise. Python 3.14 memory peak 864 MB with 14 samples.
- Browser check on Python 3.14: 46/46 in each language (14 pages, chat, tables, 27 exports). All 14 sections
  captured, plus dark theme. Tests: 103 pass; ruff clean; CI green.
- Live app: still 503 ("Error running app"); needs the owner to reboot it at share.streamlit.io and read the logs.
- 2026-12-17: owner rebooted the app. Live check (scripts/live_check.js): 48/48 in Arabic and in English,
  latest commit confirmed on the deployed app; answers 1.1–3.1 s, 14 samples ingested in 17.9 s.

## Test-suite and accuracy pass — 2026-12-17

Restore point: branch `claude/backup-pre-testsuite-20261217` (9613dbe).

- [x] Synthetic suite: `scripts/build_test_suite.py` -> `data/testsuite/` (13 files: text and scanned PDF, DOCX,
      XLSX, CSV, PPTX, TXT, PNG; AR/EN/mixed; contract versions, conflicts, missing data, injection, synthetic PII)
      and `answers.json` (references written from the generator's facts; table numbers by plain Python loops).
- [x] Runner: `scripts/run_test_suite.py` -> `reports/testsuite.{json,md}`. Baseline 20/35 (measured on 9613dbe) -> 31/35.
- [x] Root-cause fixes (named file before routing, compound pay questions, lead line in the question's language,
      PDF reflow, abbreviations, table filter digits, start/end dates, who-questions, cross-script names,
      MT number repair, OCR number doubts, plain-duration conflicts, wrapped references, Arabic tables in PDF).
- [x] 16 regression tests (`tests/test_regressions.py`); 119 tests pass. Held-out 29/32 and business 12/12 unchanged.
- [x] Security: pip-audit clean after pinning pillow/pyarrow/python-multipart; `tests/test_security.py` (5); docs/SECURITY.md.
- [x] UI: `<bdi>` for Latin/number runs in Arabic lines; sidebar document count fixed (found by E2E). 125 tests pass.
- [x] Browser E2E `scripts/e2e_testsuite.js`: 21/21 locally and 21/21 on https://arabicdoc-ai.streamlit.app/.
- [x] Live 14-section check: 48/48 AR, 48/48 EN. 50 screenshots and the demo video (128 s) regenerated.
- [x] Eval harness: `_ScopeTokens` made iterable (the cross-script name check walks the tokens).
- [x] FINAL-IMPROVEMENT-REPORT.md section 17.

## 2026-12-20 — Final quality release

- [x] Restore point `claude/backup-pre-release-20261220` (52e45e4).
- [x] Synthetic stand-ins for the user's files: `scripts/build_acceptance.py` -> `data/acceptance/` (the user's own files were not available).
- [x] P0 chat (direct compound facts with sources, not-stated answers, subject check, strict unknown names), translation
      value protection, research matrix, injection rules + formula-injection guard.
- [x] P1 contracts, extraction (roles, merge by role/page), compound tables (multi-op, grand total, labels), summaries.
- [x] P2 compare differences, knowledge map (per-document amounts, AR/EN names, confirmed party links), exports with masking
      tested, evaluation page release check (date + code version), 18 vs 19 documents explained.
- [x] New independent set `data/heldout2` (first run 6/10 kept; 10/10 after fixes, not independent).
- [x] pytest 145/145; suite 35/35; business 12/12; held-out 31/32.
- [x] Full public-data evaluation re-run 2026-12-20 (59 min, code c0e59b9); 2026-12-16 results kept in `reports/v2.1-20261216/`.
      Calibration re-fitted; pytest 145/145, suite 35/35, business 12/12, held-out 31/32, heldout2 10/10 with it.
- [x] Deployed app showed ImportError after the push (a running process kept the old modules); the app now reloads its
      modules when the source files changed (bffd28b, 3460442). Live: e2e_release 8/8, live_check 48/48 AR and EN, e2e_testsuite 21/21.
