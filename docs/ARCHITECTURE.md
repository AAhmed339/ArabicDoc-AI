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
    FU -->|no| AN{Names a party that only<br/>some documents mention?}
    AN -->|yes| LIM[search only those documents;<br/>pick the sentence on the rest of the question]
    AN -->|no| H
    LIM --> H
    SC --> H[Hybrid retrieval top 20:<br/>E5 cosine + BM25, weighted RRF]
    H --> CE[Cross-encoder reranks the 20]
    CE --> FT{Asks for an identifier?<br/>VAT, IBAN, CR, ID, e-mail, phone, reference}
    FT -->|yes| FV[Quote only values that pass the format check<br/>in the top 3 passages, else decline]
    FT -->|no| SEL[Pick sentences from passages within 4 logits of the best:<br/>cross-encoder score + answer-type cue]
    SEL --> AB{Strict: P(answer is right) from cosine, passage score,<br/>chosen-sentence score, unknown names ≥ threshold?<br/>Balanced: P from cosine + passage score}
    AB -->|no| NO[Decline: not in the documents]
    AB -->|yes| ANS[Quoted answer + S-tags → file, page]
    ANS --> VF[Verify: each quote found in its source;<br/>conflicting values across sources flagged]
```

Both logistic models (weights, a bias and a probability threshold) are fitted by `scripts/evaluate.py`
on the calibration half of the questions, measured on the other half, and stored in
`reports/calibration.json`; the app reads them at runtime. The balanced model (v2) sees the best cosine and
the best passage score. The strict model (v2.1, default) is trained to tell "the sentence it would quote
contains the answer" from "the answer is not there", including **hard negatives**: questions whose own
paragraph was removed while the rest of the article stays indexed. It adds the score of the chosen sentence
and whether the question names something that occurs in no document. The chat page has a switch between the
two; `ARABICDOC_ANSWER_POLICY` sets the default. For follow-up questions, and when the reranker is off, the
cosine threshold alone is used.

`grounding.py` holds the three question-side mechanisms. None of them lists particular documents or questions:

- **Identifier questions** are recognised from cue words in Arabic and English and answered only from values
  the entity extractor has validated (Saudi VAT format, IBAN mod-97, 10-digit CR, Luhn-checked IDs, e-mail and
  phone patterns). No valid value in the best passages means "not found", never a nearby number.
- **Entity anchors** handle two-step questions ("the contract value with company X"): the name is matched to
  the documents that mention it, the search is limited to them, and the sentence is chosen on the question
  without the name, so a sentence that only repeats the name does not win. Other questions fall back to the
  full scope if the anchored search finds nothing; identifier questions do not, because another party's
  number would be a wrong answer.
- **Unknown names**: a capitalised English name, or an Arabic name after شركة/وزارة/مؤسسة..., that occurs in no
  document in scope is one input of the strict model.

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
| `grounding.py` | Identifier questions, entity anchors for two-step questions, names absent from the documents |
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
