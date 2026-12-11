# Architecture

```mermaid
flowchart LR
    U[Upload PDF / DOCX / TXT] --> V[Validate<br/>extension + magic bytes + size]
    V --> X{Type}
    X -->|PDF| P[PyMuPDF text layer per page]
    P --> Q{Empty or damaged<br/>Arabic layer?}
    Q -->|yes| O[Tesseract OCR<br/>script-adaptive ara / eng]
    Q -->|no| C
    O --> C
    X -->|DOCX| D[python-docx paragraphs + tables] --> C
    X -->|TXT| T[UTF-8 / UTF-16 / CP1256 decode] --> C
    C[Clean + optional PII redaction] --> S[Sentence split<br/>+ injection scan per sentence]
    S --> K[Chunks ≤ 900 chars, never across pages<br/>flagged sentences isolated]
    K --> E[multilingual-e5-small<br/>passage embeddings]
    K --> B[BM25 with Arabic normalisation]
    E --> F[(FAISS IndexFlatIP)]
    Qn[Question] --> QE[query embedding]
    QE --> F
    Qn --> B
    F --> R[Weighted RRF fusion]
    B --> R
    R --> A{best cosine ≥ calibrated threshold?}
    A -->|no| N[Decline: not in documents]
    A -->|yes| X2[Rank sentences of clean passages]
    X2 --> ANS[Verbatim answer + S1/S2 citations<br/>file + page]
    X2 -.optional.-> L[Local LLM via OpenAI-compatible API<br/>context as delimited data]
    L --> G{grounding ≥ 0.6 and cites S-tags?}
    G -->|yes| ANS2[Generated answer + citations]
    G -->|no| ANS
```

## Components

| Module | Responsibility |
|---|---|
| `ingest.py` | File validation, PDF/DOCX/TXT reading, damaged-layer detection, OCR fallback, SHA-256 ids |
| `text.py` | Arabic normalisation, language detection, sentence splitting, tokenisation, stopwords |
| `chunking.py` | Page-bounded, sentence-aware chunks with overlap; isolates flagged sentences |
| `safety.py` | Prompt-injection patterns (AR/EN), PII redaction |
| `embeddings.py` | E5 (local CPU) and an offline hashing fallback |
| `index.py` | FAISS + BM25, weighted RRF, delete, save/load |
| `qa.py` | Abstention, extractive answers with citations, optional guarded LLM |
| `summarize.py` / `keywords.py` / `classify.py` | Extractive summary (centrality + MMR), keywords, topic classifier |
| `service.py` | `DocumentLibrary` facade used by the API, the app and scripts |
| `api.py` | FastAPI endpoints with OpenAPI docs and optional API key |

## Design choices

- **Extractive by default.** No paid API, no hallucinated facts: every answer sentence exists in the
  documents. The cost is less fluent answers; an LLM can be plugged in locally.
- **FAISS flat index** gives exact search; at personal-library scale (thousands of chunks) it is
  milliseconds. ChromaDB was not needed: persistence is three files (vectors, chunks, metadata).
- **Hybrid retrieval** helps English (BM25 catches rare names) but equal-weight fusion hurt Arabic,
  where BM25 is weaker; the dense weight is therefore tuned on ARCD train, not on the test sets.
- **Damaged Arabic PDF text layers** (reversed lam-alef ligatures, presentation forms) are common;
  they are detected and the page is OCR'd instead of indexing garbled text.
