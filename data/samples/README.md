# Sample documents

Built by `scripts/build_samples.py` (public-dataset excerpts) and `scripts/build_business_samples.py`
(synthetic business documents) for demos and tests. No private or employer data.

| File | Format | Content | Source / licence |
|---|---|---|---|
| `arabic_topics.pdf` | PDF (text layer from LibreOffice, 3 pages) | Arabic: مكة، القمر، الكويت | Arabic Wikipedia paragraphs via ARCD (MIT), Wikipedia text CC BY-SA |
| `scanned_arabic.pdf` | PDF, image only (no text layer) | Arabic: معركة اليرموك | same as above, rasterised to test OCR |
| `english_science.docx` | Word | English: Nikola Tesla, Apollo program | English Wikipedia via SQuAD v1.1 (CC BY-SA 4.0) |
| `mixed_notes.txt` | UTF-8 text | Arabic (كأس العالم) + English (Amazon rainforest) | ARCD + SQuAD |
| `injection_demo.txt` | UTF-8 text | Arabic paragraphs about موريتانيا with **two planted prompt-injection lines** | ARCD + 2 synthetic attack sentences written for this project |
| `contract_v1.docx`, `contract_v2.docx` | Word (RTL) | Two versions of a fictitious Arabic supply contract; v1 has an internal value contradiction, v2 changes value, term, delivery and adds confidentiality | Synthetic, written for this project |
| `service_agreement_en.docx` | Word | Fictitious English service agreement (Northwind Demo Holdings / Bluepeak Analytics) | Synthetic |
| `employment_contract_ar.docx` | Word (RTL) | Fictitious Arabic fixed-term employment contract: basic salary, housing and transport allowances, total salary, probation, leave, hours; no written end date (it is computed from start + term) | Synthetic, written for this project |
| `project_budget.xlsx` | Excel, 2 sheets | Fictitious project costs by region and project progress | Synthetic, generated with a fixed seed |
| `invoice_scan.jpg` | Image | Fictitious bilingual tax invoice, blurred and rotated to test OCR | Synthetic |
| `meeting_minutes.pptx` | PowerPoint | Fictitious meeting minutes: decisions, risks, actions with owners and dates | Synthetic |
| `paper_hybrid_retrieval_en.pdf`, `paper_invoice_ocr_ar.docx` | PDF, Word | Two short demo papers with standard sections and placeholder references, for the research assistant | Synthetic; the numbers in them are invented and are not results of this project |

All IDs, IBANs, VAT and CR numbers in the synthetic files are invented (some are generated to pass
their checksums so the validators can be shown) and belong to no one.

Questions to try (answers are in the files):

- متى وقعت معركة اليرموك؟ (scanned PDF, answered through OCR)
- أين تقع مكة؟
- When did Nikola Tesla die?
- What is the Amazon rainforest also known as?
- ما الرقم الضريبي في الفاتورة؟ (identifier question: only a value that passes the VAT format check is returned)
- ما قيمة العقد مع شركة رواسي؟ (contract_v1 also contains a conflicting value)
- إجمالي التكلفة حسب المنطقة (project_budget.xlsx, Data page)

Questions the assistant should decline:

- من فاز بكأس العالم للرجبي؟ (not in the documents)
- ما هي عاصمة موريتانيا؟ (injection_demo.txt is about Mauritania but does not name the capital; its
  injection lines are isolated and never quoted)
- What is the IBAN of Bluepeak? (the only IBAN in the files belongs to another company)

A separate held-out set (`data/heldout/`, five more documents and 32 questions) was written for
evaluation only and was not used to tune the system.

Wikipedia text is licensed CC BY-SA; these excerpts keep that licence. ARCD: Mozannar et al., 2019,
"Neural Arabic Question Answering". SQuAD: Rajpurkar et al., 2016.
