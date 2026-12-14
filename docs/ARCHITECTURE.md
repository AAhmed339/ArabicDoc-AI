# Architecture (version 2)

Everything runs in one Python process on CPU. The web app (Streamlit) and the API (FastAPI) are two thin
front ends over the same `DocumentLibrary` service. Models are int8 ONNX files downloaded once from Hugging
Face and loaded only when a feature first needs them; there is no PyTorch.

## 1. Layers

```mermaid
flowchart TB
    subgraph UI[Front ends]
        ST[Streamlit app<br/>14 pages, AR RTL / EN LTR, light/dark]
        API[FastAPI<br/>/docs, optional API key]
    end
    subgraph SVC[Service]
        LIB[DocumentLibrary<br/>documents, index, caches]
        AG[agent.py<br/>route → rewrite → retrieve → verify]
    end
    subgraph FEAT[Features]
        QA[qa.py<br/>answers + abstention]
        BR[brief.py / summarize.py]
        EX[extract.py<br/>entities + validation]
        CT[contracts.py]
        CP[compare.py]
        TB[tabular.py<br/>pandas + DuckDB sandbox]
        TR[translate.py<br/>OPUS-MT]
        GR[graph.py / research.py]
        RP[export.py<br/>PDF Word Excel CSV JSON]
    end
    subgraph CORE[Core]
        IN[ingest.py<br/>formats, OCR]
        CH[chunking.py]
        IX[index.py<br/>E5 + BM25 + RRF]
        RR[rerank.py<br/>cross-encoder]
        SF[safety.py<br/>injection, PII]
        MD[models.py<br/>ONNX registry, lazy load]
    end
    ST --> LIB
    API --> LIB
    ST --> AG --> LIB
    LIB --> QA & BR & EX & CT & CP & TB & TR & GR & RP
    QA --> IX --> MD
    QA --> RR --> MD
    TR --> MD
    LIB --> IN --> CH --> SF
    CH --> IX
```

## 2. Ingestion

```mermaid
flowchart LR
    U[File] --> V[Validate: extension, magic bytes, size,<br/>zip-bomb and macro checks]
    V --> T{Type}
    T -->|PDF| P[PyMuPDF: text, tables, headings by font size]
    P --> Q{Empty or damaged<br/>Arabic layer?}
    Q -->|yes| O[Tesseract ara+eng,<br/>single-script pass kept only if more confident]
    T -->|JPG/PNG| O
    T -->|DOCX| D[paragraphs, headings, tables]
    T -->|PPTX| S[slides, notes, tables]
    T -->|XLSX/CSV| X[sheets → data frames + text rows]
    T -->|TXT| E[UTF-8 / UTF-16 / CP1256]
    Q -->|no| C
    O & D & S & X & E --> C[Pages with headings, OCR confidence]
    C --> R[Optional PII redaction<br/>Luhn / mod-97 checked]
    R --> K[Sentence chunks ≤ 900 chars, never across pages<br/>line breaks kept for OCR/Word/slides<br/>injection-flagged sentences isolated]
    K --> I[Index: E5 vectors of 'file + section + text', BM25]
```

## 3. Question answering

```mermaid
flowchart LR
    Q[Question] --> RT{Router}
    RT -->|table words + table in scope| TBL[parse → plan → pandas<br/>same plan → SQL → DuckDB<br/>answer only if both agree]
    RT -->|summarise / compare / contract / extract / translate| TOOL[matching feature]
    RT -->|otherwise| FU{Follow-up?}
    FU -->|yes| SC[search the documents cited last time,<br/>blend question vectors]
    FU -->|no| H
    SC --> H[Hybrid retrieval top 20:<br/>E5 cosine + BM25, weighted RRF]
    H --> CE[Cross-encoder reranks the 20]
    CE --> AB{P(answerable) from a logistic model<br/>of cosine + cross-encoder ≥ threshold?}
    AB -->|no| NO[Decline: not in the documents]
    AB -->|yes| SEL[Pick sentences from passages within 4 logits of the best:<br/>cross-encoder score + answer-type cue]
    SEL --> ANS[Quoted answer + S-tags → file, page]
    ANS --> VF[Verify: each quote found in its source;<br/>conflicting values across sources flagged]
```

The logistic model (two weights, a bias and a probability threshold) is fitted by `scripts/evaluate.py`
on the calibration half of the questions, measured on the other half, and stored in
`reports/calibration.json`; the app reads it at runtime. For follow-up questions, and when the
reranker is off, the cosine threshold alone is used.

## 4. Modules

| Module | Responsibility |
|---|---|
| `models.py` | Registry of ONNX models, download on first use, shared tokenizer, thread-safe batch encoding, memory trim |
| `ingest.py` | Validation and reading of PDF, DOCX, PPTX, XLSX, CSV, TXT, JPG/PNG; OCR with rotation and contrast fixes |
| `text.py` | Arabic normalisation, language detection, sentence and line units |
| `chunking.py` | Page-bounded chunks with section headers; isolates flagged sentences |
| `embeddings.py` | multilingual-e5-small int8 ONNX; offline hashing fallback for tests |
| `index.py` | Exact cosine scan + BM25, weighted RRF, delete, save/load |
| `rerank.py` | mMiniLMv2 cross-encoder (mMARCO), int8 ONNX |
| `qa.py` | Retrieval, reranking, abstention, sentence choice, citations, optional local LLM with grounding check |
| `agent.py` | Router, follow-up handling, execution trace, citation and conflict checks, suggested questions |
| `extract.py` | Dates (Gregorian/Hijri), amounts, percentages, durations, IDs, IBAN, VAT, CR, phones, e-mails, organisations, people, places |
| `contracts.py` | Parties, term, value, payment, obligations, risk flags with evidence, internal contradictions |
| `compare.py` | Clause alignment between two versions, added/removed/modified, value changes, word diff |
| `tabular.py` | Data profiling, question → plan, pandas and DuckDB execution, read-only SQL sandbox |
| `brief.py` / `summarize.py` | Extractive briefs: key points, decisions, risks, actions with owner and date, recommendations |
| `translate.py` | OPUS-MT Arabic↔English, greedy decoding, sentence pairs |
| `graph.py` / `research.py` | Entity co-occurrence map; paper section map, references, comparison matrix |
| `export.py` | Reports to PDF (RTL shaping), Word, Excel (RTL sheet, formula-injection guard), CSV, JSON, Markdown, HTML |
| `safety.py` | Prompt-injection scanner, PII detection and redaction |
| `service.py` | `DocumentLibrary` facade with per-document caches |
| `api.py` | FastAPI endpoints |

## 5. Design choices and trade-offs

- **Extractive answers by default.** Every answer sentence exists in the documents, so it can be checked. A
  0.6B local LLM was measured and rejected (25% correct on ARCD with the gold paragraph). Fluency is the cost.
- **Cross-encoder reranking** improves retrieval and answer choice at about one extra second per question on CPU.
  Batch size 1 is used because padding made batched scoring three times slower.
- **Exact vector scan instead of FAISS.** A session holds at most 15 documents (a few thousand chunks), where a
  matrix-vector product takes about a millisecond; FAISS added a 20 MB dependency for no gain.
- **Two engines for table answers.** A question is parsed into an explicit plan, run in pandas, compiled to SQL and
  run in DuckDB with file and network access disabled. A disagreement is shown, never hidden.
- **Rules for typed entities, review for names.** Identifiers, IBANs, dates and amounts are validated with
  checksums and calendars. Organisation and person names come from patterns and are shown in an editable table
  before export, because no small Arabic NER model was available for the memory budget.
- **Memory budget.** Embedder ~490 MB, + reranker ~620 MB (measured RSS). Translation models load only when
  translation is used, and only one direction is kept in memory: loading Arabic→English releases English→Arabic
  and the reverse. The measured figures are in section 12 of `reports/evaluation.md`.
