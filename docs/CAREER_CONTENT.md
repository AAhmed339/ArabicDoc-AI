# Career content / محتوى مهني: ArabicDoc-AI v2

Texts for the CV, LinkedIn and the portfolio site. Every number is from `reports/evaluation.md`. Paste them
yourself; nothing here has been posted.

## CV bullet points (English)

- Built ArabicDoc-AI, an Arabic/English document-intelligence platform (Python, ONNX Runtime, Streamlit, FastAPI)
  that answers questions from PDF, Word, PowerPoint, Excel and scanned files with file-and-page citations,
  and declines when the documents do not hold the answer.
- Added a cross-encoder reranker and a logistic abstention model: Arabic answer accuracy rose from 0.69 to 0.77
  (ARCD), English from 0.84 to 0.90 (SQuAD), and Arabic out-of-scope questions declined rose from 73% to 85%.
- Added question grounding: identifier questions answered only from checksum/format-validated values, questions
  naming a party searched in that party's documents, and a stricter sentence-level abstention model; declines
  when the answer paragraph is missing rose from 0.64 to 0.83 (Arabic), at a cost of 8 points of correct answers.
  Checked on a held-out set written before the run (28/32).
- Moved all models to int8 ONNX and removed PyTorch, so retrieval, reranking and translation fit the free cloud tier
  (614 MB with both retrieval models loaded).
- Built contract review, clause comparison, validated entity extraction (Luhn, IBAN mod-97; F1 0.99 on a test set),
  and table Q&A that runs every plan in both pandas and a sandboxed DuckDB (14/14 exact).
- Wrote a reproducible evaluation (12 sections, bootstrap confidence intervals, v1 vs v2) and CI on Python 3.12–3.14.

## نقاط السيرة الذاتية (عربي)

- بنيت ArabicDoc-AI، منصة لذكاء المستندات العربية والإنجليزية (Python وONNX Runtime وStreamlit وFastAPI) تجيب عن
  الأسئلة من ملفات PDF وWord وPowerPoint وExcel والملفات الممسوحة مع ذكر الملف والصفحة، وتمتنع حين لا تحتوي المستندات الإجابة.
- أضفت إعادة ترتيب بـ cross-encoder ونموذج امتناع لوجستي: ارتفعت دقة الإجابة العربية من 0.69 إلى 0.77 (ARCD)
  والإنجليزية من 0.84 إلى 0.90 (SQuAD)، وارتفع امتناعه عن الأسئلة العربية خارج المستندات من 73% إلى 85%.
- أضفت ربط السؤال بالمستندات: أسئلة المعرّفات تُجاب من قيم متحقق من صيغتها فقط، والسؤال الذي يسمي جهة يُبحث في مستنداتها،
  ونموذج امتناع أدق على مستوى الجملة رفع الامتناع عند غياب فقرة الإجابة من 0.64 إلى 0.83 (عربي) مقابل خسارة 8 نقاط من الإجابات
  الصحيحة. واختبرته على مجموعة محجوزة كُتبت قبل التشغيل (28 من 32).
- نقلت جميع النماذج إلى ONNX بدقة int8 وأزلت PyTorch، فأصبح الاسترجاع وإعادة الترتيب والترجمة ضمن حدود الاستضافة المجانية.
- بنيت مراجعة العقود ومقارنة البنود واستخراج الكيانات مع التحقق (F1 ‏0.99 على مجموعة اختبار)، وتحليل جداول ينفذ كل خطة
  في pandas وDuckDB معزول (14 من 14 مطابقة).
- كتبت تقييماً قابلاً لإعادة الإنتاج (12 قسماً مع فترات ثقة ومقارنة بين الإصدارين) وتكاملاً مستمراً على Python 3.12–3.14.

## LinkedIn: Projects section

**Title:** ArabicDoc-AI: Arabic/English document intelligence with page citations

**Description:**
An open-source platform for asking questions about Arabic and English documents (contracts, invoices, reports,
slides, spreadsheets and scans) and getting answers quoted from the files with the page they came from. When the
files do not contain the answer, it says so.

What I built and measured:
- Hybrid search (multilingual E5 + BM25) with a cross-encoder reranker. Answer accuracy: Arabic 0.69 → 0.77,
  English 0.84 → 0.90 on public benchmarks.
- An abstention model that combines two signals. Out-of-scope Arabic questions declined: 73% → 85%, while still
  answering 85% of answerable ones.
- Contract review, clause comparison, entity extraction with checksum validation, verifiable table Q&A,
  Arabic ↔ English translation, exports in seven formats.
- Everything runs on CPU with open int8 ONNX models: no paid API, no PyTorch, documents stay on the server.

Trade-off I measured and kept: the reranker adds about one second per question on CPU.

Live demo: https://arabicdoc-ai.streamlit.app · Code and full evaluation: https://github.com/AAhmed339/ArabicDoc-AI

**Skills:** Natural Language Processing · Retrieval-Augmented Generation · Information Retrieval · ONNX ·
Python · FastAPI · Streamlit · OCR · Model Evaluation

## LinkedIn post (English, optional)

I rebuilt my Arabic document Q&A project into a document-intelligence platform, and measured every change
against the previous version on the same questions.

Three results:
1. A cross-encoder reranker raised Arabic answer accuracy from 0.69 to 0.77. It costs about a second per question on CPU.
2. Combining two confidence signals in a small logistic model raised Arabic out-of-scope refusals from 73% to 85%.
3. Moving the models to int8 ONNX removed PyTorch and left room for reranking and translation on a free cloud tier.

What did not work: a 0.6B local language model answered only 25% of Arabic questions correctly even with the right
paragraph, so answers stay quoted from the documents.

The full evaluation, including the parts that fail, is in the repository.
Demo: https://arabicdoc-ai.streamlit.app

## Portfolio site project card

**English:**
> **ArabicDoc-AI** · Arabic/English document intelligence. Ask questions about contracts, invoices, reports and
> scans; answers are quoted with file and page, and the assistant declines when the files do not hold the answer.
> Also contract review, clause comparison, entity extraction, table Q&A and translation. Arabic answer accuracy
> 0.69 → 0.77 over v1; runs on CPU with open ONNX models.
> Python · ONNX Runtime · Streamlit · FastAPI · Tesseract
> [Live demo](https://arabicdoc-ai.streamlit.app) · [Code](https://github.com/AAhmed339/ArabicDoc-AI)

**العربية:**
> **ArabicDoc-AI** · منصة ذكاء المستندات العربية والإنجليزية. اسأل عن العقود والفواتير والتقارير والملفات الممسوحة
> لتحصل على إجابات مقتبسة مع الملف والصفحة، ويمتنع المساعد حين لا تحتوي الملفات الإجابة. يشمل أيضاً مراجعة العقود
> ومقارنة البنود واستخراج البيانات وتحليل الجداول والترجمة. ارتفعت دقة الإجابة العربية من 0.69 إلى 0.77 مقارنة بالإصدار الأول،
> ويعمل على المعالج المركزي بنماذج ONNX مفتوحة.
> Python · ONNX Runtime · Streamlit · FastAPI · Tesseract
> [التطبيق](https://arabicdoc-ai.streamlit.app) · [الكود](https://github.com/AAhmed339/ArabicDoc-AI)

## GitHub profile README line

- [ArabicDoc-AI](https://github.com/AAhmed339/ArabicDoc-AI): Arabic/English document intelligence with page
  citations, abstention, contract review and table Q&A; CPU-only ONNX models. [Demo](https://arabicdoc-ai.streamlit.app)

## 30-second pitch (interview)

"ArabicDoc-AI answers questions about Arabic and English documents and always shows the page the answer came from.
The hard part was not answering but knowing when not to: I combined the retrieval score and a cross-encoder score
in a small logistic model, calibrated on one half of the questions and tested on the other, and Arabic
out-of-scope refusals went from 73 to 84 percent. I also moved every model to ONNX so the whole platform runs on
a free CPU server, and I measured each change against the old version before keeping it."
