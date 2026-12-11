# Career content / محتوى مهني: ArabicDoc-AI

Framing: a **personal portfolio project**. It is not work experience and not part of SDAIA training.
All numbers come from `reports/evaluation.md`.

---

## CV bullet points

**English (Projects section)**
- **ArabicDoc-AI: Arabic/English document Q&A (personal project).** Built a local RAG system (Python, FAISS,
  multilingual-E5, BM25, FastAPI, Streamlit) that answers questions over PDF, Word and text files with
  file-and-page citations. Results: Recall@5 0.93 on Arabic (ARCD) and 0.97 on English (SQuAD); declines 88% of
  out-of-scope Arabic questions using a threshold calibrated on held-out data.
- Added OCR fallback for scanned and damaged Arabic PDFs (0.7% character error rate after re-reading a damaged
  text layer), Arabic normalisation (+0.10 MRR for keyword search), prompt-injection isolation and PII redaction.
  Also trained a 7-class topic classifier with 0.92 macro-F1.

**العربية (قسم المشاريع)**
- **ArabicDoc-AI: نظام أسئلة وأجوبة للمستندات العربية والإنجليزية (مشروع شخصي).** بنيت نظام RAG محلياً
  (Python وFAISS وE5 وBM25 وFastAPI وStreamlit) يجيب من ملفات PDF وWord والنصوص مع ذكر الملف والصفحة.
  النتائج: Recall@5 بلغ 0.93 بالعربية و0.97 بالإنجليزية، ويمتنع عن 88% من الأسئلة العربية خارج المستندات
  بعتبة معايرة على بيانات منفصلة.
- أضفت تعرفاً ضوئياً للملفات الممسوحة وملفات PDF العربية التالفة (نسبة خطأ 0.7% على مستوى الحرف)،
  وتطبيعاً عربياً حسّن البحث بالكلمات بمقدار 0.10 MRR، وعزلاً لحقن التعليمات وإخفاءً للبيانات الشخصية،
  ومصنف مواضيع بسبع فئات بدقة Macro-F1 تبلغ 0.92.

---

## LinkedIn: Projects section

**Title:** ArabicDoc-AI: Arabic/English Document Q&A with Page Citations

**Description (EN):**
A personal project: a private assistant that reads Arabic and English PDF, Word and text files and
answers questions by quoting the documents, citing file and page. It runs fully locally with free models.
- Hybrid retrieval (multilingual-E5 + FAISS + BM25). Recall@5 is 0.93 on Arabic (ARCD) and 0.97 on English (SQuAD).
- Hallucination control: the assistant declines when the documents lack an answer. This covers 88% of
  out-of-scope Arabic questions and 98% of English ones, with the threshold calibrated on held-out data.
- OCR for scanned PDFs, plus automatic detection of damaged Arabic PDF text layers.
- Prompt-injection isolation, PII redaction and a documented FastAPI service.
- A bilingual RTL/LTR Streamlit app, 33 automated tests and CI.

Skills: Python · NLP · RAG · LLM · Sentence Transformers · Hugging Face · FAISS · FastAPI · Streamlit · OCR · PyMuPDF

**الوصف (AR):**
مشروع شخصي: مساعد خاص يقرأ ملفات PDF وWord والنصوص بالعربية والإنجليزية، ويجيب بالاقتباس من
المستندات مع ذكر الملف والصفحة. يعمل محلياً بالكامل بنماذج مجانية.
- استرجاع هجين (E5 وFAISS وBM25): بلغ Recall@5 نسبة 0.93 بالعربية و0.97 بالإنجليزية.
- الحد من الهلوسة: يمتنع النظام عن الإجابة إذا لم تحتوِ المستندات عليها، في 88% من الأسئلة العربية
  و98% من الإنجليزية الخارجة عن نطاقها.
- تعرف ضوئي OCR للملفات الممسوحة، وكشف آلي لطبقات النص العربية التالفة.
- حماية من حقن التعليمات، وإخفاء للبيانات الشخصية، وواجهة FastAPI موثقة.
- تطبيق ثنائي اللغة، و33 اختباراً آلياً، وتكامل مستمر CI.

## LinkedIn: Featured
- Link: the GitHub repository, with screenshot `assets/screenshots/01_chat_ar.png` as the thumbnail.
- Caption EN: "Ask your Arabic documents and get answers with page citations. Local, free and open-source."
- Caption AR: "اسأل مستنداتك العربية واحصل على إجابات بذكر الصفحة. محلي ومجاني ومفتوح المصدر."

## LinkedIn: Skills to add
Retrieval-Augmented Generation (RAG) · Natural Language Processing (NLP) · Arabic NLP · FAISS ·
Sentence Transformers · Hugging Face · FastAPI · Streamlit · Optical Character Recognition (OCR) · PyMuPDF · LLM Safety

## Website (aahmed339.github.io) project card
> **ArabicDoc-AI** · Local Arabic/English document Q&A that cites the file and page, declines when unsure,
> OCRs scanned pages and isolates prompt-injection text. Recall@5 is 0.93 on Arabic and 0.97 on English.
> *Python · RAG · FAISS · E5 · FastAPI · Streamlit · OCR*
>
> **ArabicDoc-AI** · نظام محلي للأسئلة والأجوبة على المستندات العربية والإنجليزية، يذكر الملف والصفحة،
> ويمتنع عند عدم التأكد، ويقرأ الصفحات الممسوحة ضوئياً، ويعزل محاولات حقن التعليمات.

(Text for you to paste yourself: the existing website was not modified.)

## GitHub profile README line
`📜 ArabicDoc-AI: Arabic/English document RAG with page citations, OCR and calibrated abstention (FAISS · E5 · FastAPI · Streamlit)`

## 30-second pitch (interview)
EN: "I built a private assistant for Arabic documents. The hard parts weren't the LLM; they were Arabic PDFs
with broken text layers, which I detect and OCR, and knowing when *not* to answer. I calibrated an abstention
threshold on held-out questions, so it declines 88% of out-of-scope Arabic questions while answering most
in-scope ones. Every answer cites file and page."

AR: "بنيت مساعداً خاصاً للمستندات العربية. التحدي الحقيقي لم يكن النموذج اللغوي، بل ملفات PDF العربية ذات
طبقات النص التالفة، فبنيت كاشفاً يحولها إلى OCR، ومعرفة متى **لا** يجيب النظام؛ عايرت عتبة امتناع على أسئلة
منفصلة فصار يمتنع عن 88% من الأسئلة العربية الخارجة عن المستندات، وكل إجابة تذكر الملف والصفحة."
