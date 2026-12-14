# Research behind version 2

Written in December 2026 before the v2 implementation. It records what was searched, what was found and
what was decided. Where a source is a vendor page or a blog, it says so. Decisions that depended on a
measurement were measured in this repository (see `reports/evaluation.md`); a web result alone was not taken
as proof.

## 1. Method and limits

- 23 web searches (Dec 2026) on techniques, open-source projects, competitors, jobs and regulation, plus
  measurements on local CPU for every model choice.
- **LinkedIn could not be read.** LinkedIn pages need a signed-in account and were not reachable from this
  environment, so no LinkedIn posts, job ads or profiles were analysed directly. Job-market notes below come
  from public job boards (GulfTalent, Foundit, careers.sa, startup.jobs) and portfolio-advice pages.
- Star counts of GitHub projects are not given: the sources found disagree by a factor of two or more, and the
  numbers change weekly.

## 2. Techniques (2025–2026) and what was adopted

| Topic | Finding | Source | Decision |
|---|---|---|---|
| Hosting limits | Streamlit Community Cloud: about 0.078–2 CPU cores and 690 MB–2.7 GB RAM (figures from Feb 2024, "may change") | [Streamlit docs](https://docs.streamlit.io/knowledge-base/deploy/resource-limits) | Hard budget: no PyTorch, int8 ONNX models, models loaded on demand; 956 MB measured with a translation model loaded |
| Embeddings | multilingual-e5 remains a strong small multilingual choice; Granite paper reports e5-small ahead of its 107M model on Arabic retrieval; gte-multilingual-base and bge-m3 are larger | [MMTEB](https://openreview.net/forum?id=zl3pfz4VCV), [Granite Embedding](https://arxiv.org/pdf/2502.20204), [mE5 report](https://arxiv.org/pdf/2402.05672) | Kept multilingual-e5-small, exported to int8 ONNX. Measured: ARCD MRR 0.780 vs 0.778 for PyTorch, load 1.1 s vs 4.8 s, RAM 622 vs 1,136 MB |
| Contextual retrieval | Anthropic reports 35% fewer retrieval failures with contextual embeddings, 49% with contextual BM25 as well, 67% with reranking; deterministic heading "breadcrumbs" are a cheap relative | [Anthropic](https://www.anthropic.com/engineering/contextual-retrieval), [dev.to write-up](https://dev.to/kartikeyraj/free-contextual-chunk-headers-heading-aware-chunking-for-hybrid-retrieval-560) | Chunk headers (file name + section) prepended for embedding and reranking; no LLM-generated context (no free LLM within budget) |
| Reranking | Multilingual cross-encoders are competitive on Arabic; jina-reranker-v2 is CC-BY-NC (not usable commercially); bge-reranker-v2-m3 is 568M (too large) | [OSACT 2026 GATE-Reranker](https://aclanthology.org/2026.osact-1.5/), [jina card](https://jina.ai/models/jina-reranker-v2-base-multilingual/) | mMiniLMv2-L12 mMARCO cross-encoder (Apache-2.0, 118M, int8 ONNX). Measured gain in `reports/evaluation.md` |
| Small local LLM | No published CPU speed for Qwen3-0.6B ONNX | [onnx-community model](https://huggingface.co/onnx-community/Qwen3-0.6B-ONNX) | Measured here: Qwen3-0.6B int4 answered 25% of ARCD questions correctly even with the gold paragraph. Not used; answers stay extractive. An optional local endpoint (e.g. Ollama) is still supported |
| Arabic LLM | ALLaM-7B (SDAIA) is on Hugging Face with a custom licence | [ALLaM card](https://huggingface.co/ALLaM-AI/ALLaM-7B-Instruct-preview), [paper](https://arxiv.org/abs/2407.15390v1) | Too large for the free tier; documented as an option for self-hosted deployments |
| Arabic OCR | Qari-OCR (VLM) reports CER 0.061 vs 0.436 for Tesseract on its test set; KITAB-Bench finds Tesseract and Surya weak on tables and charts | [QARI-OCR](https://arxiv.org/pdf/2506.02295), [KITAB-Bench](https://github.com/mbzuai-oryx/KITAB-Bench) | VLM OCR needs a GPU. Kept Tesseract and improved it (mixed-script pass, rotation, contrast, confidence); limitation documented |
| Document parsing | Docling and MinerU lead on layout and tables, Marker on speed; most benchmarks are vendor-run | [Docling paper](https://arxiv.org/html/2501.17887v1), [MarkTechPost summary](https://www.marktechpost.com/2026/07/24/datalab-marker-v2-vs-mineru-docling-and-liteparse-benchmark-breakdown/) | Their layout models are too heavy for the free tier. Used PyMuPDF (text, tables, font-size headings), python-docx, python-pptx, openpyxl |
| Arabic NER | CAMeLBERT NER models are BERT-base, no ONNX release found | [CAMeL-Lab](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-msa-ner), [survey](https://arxiv.org/pdf/2302.03512) | Rule-based extraction with validation (Luhn, mod-97, Hijri dates) for typed entities; names shown for human review before export |
| Translation | One model card reports NLLB-600M about 3 BLEU above opus-mt-ar-en on FLORES | [quickmt card](https://huggingface.co/quickmt/quickmt-ar-en) | NLLB-600M is CC-BY-NC and 4× larger. Used OPUS-MT (Apache-2.0 on Hugging Face) int8 ONNX; measured BLEU/chrF in the report |
| Graph RAG | LightRAG cuts query tokens vs GraphRAG; both need an LLM to build the graph | [LightRAG](https://arxiv.org/html/2410.05779v3) | No LLM in budget: entity co-occurrence graph from the extractor, labelled as such |
| Agentic RAG | Surveys describe router / planner / verifier patterns | [Singh et al. 2025](https://arxiv.org/abs/2501.09136), [SoK 2026](https://arxiv.org/html/2603.07379) | Deterministic agent: router, follow-up rewrite, retrieval, citation check, conflict check, each step timed and shown |
| Prompt injection | Spotlighting cut attack success from >50% to <2% on GPT models; DeepMind notes it is weaker in under-represented languages; OWASP ranks prompt injection first | [Spotlighting](https://arxiv.org/abs/2403.14720v1), [Gemini defences](https://arxiv.org/pdf/2505.14534) | Kept scanner + isolation, and extractive answers by default (no text is executed) |
| Evaluation | RAGAS faithfulness and relevancy need an LLM judge | [RAGAS](https://arxiv.org/pdf/2309.15217) | No paid judge. Measured with gold answers instead: retrieval MRR, answer-contains-gold, abstention, citation check |
| Regulation | PDPL fully enforceable since 14 Sep 2024; applies when AI processes personal data; cross-border transfer rules | [CMS](https://cms.law/en/int/expert-guides/ai-regulation-scanner/kingdom-of-saudi-arabia), [DLA Piper](https://www.dlapiperdataprotection.com/?c=SA) | Local processing, no storage, PII redaction; the public demo is labelled as not for real personal data |
| Tool protocol | MCP Python SDK implements tools/resources over stdio and HTTP | [MCP SDK](https://pypi.org/project/mcp/) | Not implemented in v2 (listed as future work); the FastAPI service covers programmatic use |

## 3. Open-source projects compared

| Project | What it does | Licence | Relevant lesson | Fit for this project |
|---|---|---|---|---|
| [RAGFlow](https://github.com/infiniflow/ragflow) | RAG engine with deep document parsing, OCR, GraphRAG, agents | Apache-2.0 | Parsing quality decides answer quality | Needs Docker + several GB RAM |
| [kotaemon](https://github.com/Cinnamon/kotaemon) | Chat with documents, citation highlighting | Apache-2.0 | Show the cited passage next to the answer | Idea adopted (page viewer with highlight) |
| [AnythingLLM](https://github.com/Mintplex-Labs/anything-llm) | All-in-one desktop/server RAG app | MIT | Workspaces, many connectors | Needs an LLM |
| [LightRAG](https://github.com/HKUDS/LightRAG) | Graph-based RAG | MIT | Entity graph helps cross-document questions | LLM needed to build graph |
| [R2R](https://github.com/SciPhi-AI/R2R) | Agentic RAG with REST API | MIT | API-first design | Maintenance status unclear |
| [Docling](https://github.com/docling-project/docling) | Document conversion (layout, tables) | MIT | Keep headings and tables as structure | Too heavy for 1 GB RAM |
| [Marker](https://github.com/datalab-to/marker) | PDF to Markdown | Code GPL; model weights paid above a revenue threshold (per search results) | Fast layout | Licence and size |
| [MinerU](https://github.com/opendatalab/MinerU) | PDF parsing with layout models | Free below a revenue threshold (per search results; check the repo) | Rotated tables | Size |
| [Unstructured](https://github.com/Unstructured-IO/unstructured) | Partitioning many file types | Apache-2.0 | Element types per file format | Heavy dependencies |
| [KITAB-Bench](https://github.com/mbzuai-oryx/KITAB-Bench) | Arabic OCR benchmark | — | Tesseract fails on tables/charts | Used to set expectations |
| QARI-OCR ([paper](https://arxiv.org/pdf/2506.02295)) | Arabic OCR with a VLM | — | Large accuracy gap vs Tesseract | GPU needed |
| [CAMeL Tools](https://github.com/CAMeL-Lab/camel_tools) | Arabic NLP toolkit incl. NER | MIT | Arabic morphology matters | Model size |
| [arabic-rag-toolkit](https://pypi.org/project/arabic-rag-toolkit/) | Arabic-first RAG toolkit | MIT | Normalisation + chunking | No OCR/layout |
| [fennec-rag](https://pypi.org/project/fennec-rag/0.1.5/) | RAG framework with Arabic extras | — | Hybrid search | Could not verify the repo |
| [ArRagExperiments](https://github.com/SElBeltagy/ArRagExperiments) | Arabic RAG case study code ([paper](https://arxiv.org/pdf/2408.07425)) | — | Off-the-shelf embeddings work for Arabic RAG | Confirms the approach |

None of the projects found combines Arabic OCR, layout, tables, entity validation, contract review, version
comparison and grounded QA in a package that runs on a free 1 GB host. That is the gap v2 targets.

## 4. Competing products

| Product | Strength | Limitation found | Source |
|---|---|---|---|
| Google NotebookLM | Source-grounded answers with inline citations, audio overviews, mind maps | Sources conflict on Arabic support; data goes to Google | [Google help](https://support.google.com/notebooklm/answer/16164461) |
| Adobe Acrobat AI Assistant | Built into Acrobat | Arabic not in the supported-language list; scanned PDFs need OCR first | [Adobe](https://www.adobe.com/acrobat/online/pdf-ai.html) |
| ChatPDF | Simple chat over PDFs | Free plan 2 documents/day; scans and dense tables need another tool | [Learn Prompting review](https://learnprompting.org/blog/ai-tools-for-chatting-with-pdfs) |
| Humata | Citations, OCR | Free tier 60 pages / 10 answers | same review |
| AskYourPDF | OCR for scans | Weaker on contracts and office documents per reviews | same review |

What this project offers that they do not, in its scope: Arabic-first processing, checksum-validated Saudi
identifiers, Hijri dates, contract version comparison with value changes, table answers verified by two engines,
and fully local processing. What they offer that this project does not: a generative LLM, larger file limits and
polished collaboration.

## 5. Job market and portfolio signals

From public postings for AI/GenAI engineers in Saudi Arabia ([GulfTalent](https://www.gulftalent.com/saudi-arabia/jobs/ai-engineer-621678),
[Mozn via careers.sa](https://www.careers.sa/en/jobs/ai-engineer-mozn-14f09c5f),
[Lucidya](https://startup.jobs/generative-ai-engineer-saudi-based-only-lucidya-7121260),
[Foundit](https://www.founditgulf.com/job/gen-ai-engineer-highbrow-technology-inc-saudi-arabia-36011149)):

- RAG, agents and prompt engineering appear often; evaluation frameworks, guardrails and shipped products are common asks.
- Python is universal; Azure AI services appear in some postings.
- Arabic fluency is required in some roles but Arabic NLP is rarely an explicit requirement.

Portfolio advice pages ([DataTalks.Club](https://datatalks.club/wiki/rag-portfolio-projects),
[checklist](https://datatalks.club/wiki/search-and-rag-project-checklist)) say the same thing in different
words: show the evaluation, the failure cases and the citations, not a tool list. v2 is built around that:
every feature on the showcase has a number in `reports/evaluation.md` or is labelled as unmeasured.

## 6. Project identity

ArabicDoc AI is positioned as an Arabic/English document review assistant for teams that handle contracts,
invoices, minutes, reports and spreadsheets (government entities, consultancies, finance and legal teams), where
documents cannot be sent to an external AI service. It is a portfolio project, not a certified product: no claim
of regulatory compliance is made.
