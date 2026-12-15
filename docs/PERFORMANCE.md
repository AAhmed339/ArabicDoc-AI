# Performance

Measured on the development container (CPU, `ARABICDOC_THREADS=2`, Python 3.13). The resource table comes from
section 12 of [reports/evaluation.md](../reports/evaluation.md), run in a fresh process. The Streamlit
Community Cloud machine is different, so treat these as relative numbers.

## Memory and start-up

| Step | Time | Process memory (RSS) |
|---|---|---|
| Python with the package imported | | 15 MB |
| Load embedder (multilingual-e5-small, int8 ONNX) | 1.32 s | 483 MB |
| Load cross-encoder reranker (int8 ONNX) | 0.40 s | 614 MB |
| Ingest the 13 sample documents (incl. OCR of 2 scans) | 15.8 s | 783 MB |
| First question | 0.88 s | |
| Load one translation direction (opus-mt, int8) | 1.31 s | 957 MB |

v1 loaded the same embedder with PyTorch: 4.8 s and about 1,136 MB before any document. Removing PyTorch is
what makes room for the reranker and translation within the free tier.

## Answer latency

| Configuration | Median | p95 | Answer contains gold (ARCD / SQuAD) |
|---|---|---|---|
| v1: hybrid search, cosine sentence choice | 0.01 s / 0.13 s | 0.13 s / 0.21 s | 0.690 / 0.840 |
| v2: + cross-encoder rerank and sentence choice | 1.24 s / 1.11 s | 1.63 s / 1.49 s | 0.765 / 0.900 |

The extra second buys about 8 points on Arabic and 6 on English (run of 2026-12-15). The reranker can be switched off with
`ARABICDOC_RERANK=0` for faster, less accurate answers.

## Version 2.1 checks

The strict answer policy adds no model call: it reuses the cross-encoder score of the sentence already chosen.
Identifier questions skip sentence scoring and read validated values from the top three passages. Live on
Streamlit Cloud (2026-12-15, phone, 13 samples loaded), each chat question took about 5 s end to end in the
browser, including the page round trip.

## Batch size on CPU

Padding wastes work on CPU, so smaller batches were faster in these measurements:

| Model | Batch | Time |
|---|---|---|
| Reranker, 20 passages | 1 | 0.85 s |
| Reranker, 20 passages | 20 (one padded batch) | 2.65 s |
| Embedder, 120 paragraphs | 4 | 2.9 s |
| Embedder, 120 paragraphs | 32 | 10.8 s |

The defaults (`batch_size=1` for the reranker, `4` for the embedder) follow these numbers.

## Other measured costs

| Task | Cost |
|---|---|
| Translation | about 0.8–0.9 s per sentence (OPUS-100 test, greedy decoding) |
| OCR | 2.6 s for a one-page scanned PDF; 7.8 s for a three-page PDF re-read by OCR |
| Full evaluation (`scripts/evaluate.py`) | 39 minutes; `--quick` about 15 minutes |

## Limits that protect memory

| Setting | Default | Variable |
|---|---|---|
| File size | 20 MB | `ARABICDOC_MAX_FILE_MB` |
| Pages per file | 300 | `ARABICDOC_MAX_PAGES` |
| Documents per session | 15 | (app constant) |
| Rows per table | 200,000 | (ingest constant) |
| Translation models in memory | one direction | |
