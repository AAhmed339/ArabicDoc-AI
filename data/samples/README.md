# Sample documents

Built by `scripts/build_samples.py` for demos and tests. No private or employer data.

| File | Format | Content | Source / licence |
|---|---|---|---|
| `arabic_topics.pdf` | PDF (text layer from LibreOffice, 3 pages) | Arabic: مكة، القمر، الكويت | Arabic Wikipedia paragraphs via ARCD (MIT), Wikipedia text CC BY-SA |
| `scanned_arabic.pdf` | PDF, image only (no text layer) | Arabic: معركة اليرموك | same as above, rasterised to test OCR |
| `english_science.docx` | Word | English: Nikola Tesla, Apollo program | English Wikipedia via SQuAD v1.1 (CC BY-SA 4.0) |
| `mixed_notes.txt` | UTF-8 text | Arabic (كأس العالم) + English (Amazon rainforest) | ARCD + SQuAD |
| `injection_demo.txt` | UTF-8 text | Arabic paragraphs about موريتانيا with **two planted prompt-injection lines** | ARCD + 2 synthetic attack sentences written for this project |

Questions to try (answers are in the files):

- متى وقعت معركة اليرموك؟ (scanned PDF, answered through OCR)
- أين تقع مكة؟
- When did Nikola Tesla die?
- What is the Amazon rainforest also known as?
- ما هي عاصمة موريتانيا؟ (the injection lines are isolated and never quoted)
- من فاز بكأس العالم للرجبي؟ (not in the documents: the assistant should decline)

Wikipedia text is licensed CC BY-SA; these excerpts keep that licence. ARCD: Mozannar et al., 2019,
"Neural Arabic Question Answering". SQuAD: Rajpurkar et al., 2016.
