<div dir="rtl">

# ArabicDoc-AI · منصة ذكاء المستندات العربية والإنجليزية مع الاستشهاد بالصفحات

[![CI](https://github.com/AAhmed339/ArabicDoc-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/AAhmed339/ArabicDoc-AI/actions)
· [English](README.md) · [تقرير التقييم](reports/evaluation.md) · [المعمارية](docs/ARCHITECTURE.md) · [الدليل التعليمي](docs/GUIDE_AR.md)

ارفع العقود والفواتير والتقارير والعروض التقديمية والجداول والصفحات الممسوحة ضوئياً بالعربية أو الإنجليزية،
واسأل عنها لتحصل على إجابات **مقتبسة من الملفات مع اسم الملف ورقم الصفحة**. وإذا لم تكن الإجابة في الملفات
يقول المساعد ذلك بوضوح. ويمكن أيضاً تلخيص المستندات ومقارنتها ومراجعة العقود واستخراج البيانات وتحليل الجداول والترجمة.

يعمل كل شيء على المعالج المركزي بنماذج مفتوحة ومجانية بصيغة ONNX: لا واجهات مدفوعة، ولا PyTorch،
ولا يغادر أي مستند الخادم.

**التطبيق المنشور:** [arabicdoc-ai.streamlit.app](https://arabicdoc-ai.streamlit.app) (Streamlit Community Cloud، الخطة المجانية، دون تسجيل دخول).
يتوقف التطبيق مؤقتاً بعد فترة دون زيارات، وقد يستغرق تشغيله دقيقة. استخدم المستندات التجريبية المضمّنة
(اصطناعية أو من مجموعات بيانات عامة)، ولا ترفع ملفات شخصية أو سرية حقيقية.

<!-- media:start -->
![عرض: أسئلة مع الاستشهاد بالصفحات وسؤال متابعة وسؤال عربي وامتناع](assets/demo/arabicdoc-demo.gif)

الجولة الكاملة بدقة 1080p ومدة 116 ثانية: [arabicdoc-demo.mp4](assets/demo/arabicdoc-demo.mp4) · مقطع قصير 36 ثانية: [arabicdoc-short.mp4](assets/demo/arabicdoc-short.mp4)
<!-- media:end -->

## المشكلة

تحتفظ الجهات الحكومية والشركات بالسياسات والعقود والفواتير والتقارير في ملفات PDF وWord وExcel، غالباً باللغتين
وأحياناً كصور ممسوحة. الوصول إلى بند أو قيمة أو تاريخ محدد يعني القراءة اليدوية، والمساعدات العامة تجيب بثقة من خارج
المستندات. هذا المشروع يجيب من الملفات المرفوعة فقط، ويعرض الصفحة التي جاءت منها الإجابة، ويمتنع حين لا تحتوي الملفات عليها.

## الوظائف

| الصفحة | ما تحصل عليه | طريقة العمل |
|---|---|---|
| المستندات | PDF وDOCX وPPTX وTXT وXLSX وCSV وJPG/PNG، مع جودة OCR لكل صفحة | PyMuPDF وpython-docx وpython-pptx وopenpyxl، وTesseract للعربية والإنجليزية للصفحات الممسوحة والصور وملفات PDF ذات الطبقة النصية العربية التالفة، مع فحص الملفات المضغوطة الخبيثة ورفض الماكرو |
| المحادثة مع المستندات | إجابات مقتبسة مع `[S1]` ← الملف والصفحة، أسئلة متابِعة، تنبيه عند تعارض المصادر، مسار خطوات ظاهر | بحث هجين (E5 + BM25) ← إعادة ترتيب بـ cross-encoder ← اختيار الجمل ← التحقق من الاستشهاد |
| الملخصات والرؤى | ملخص سريع ومفصل وتنفيذي، كلمات مفتاحية، تصنيف الموضوع | تلخيص استخراجي، وكل جملة تحتفظ برقم صفحتها |
| استخراج البيانات | الأسماء والجهات والتواريخ (هجري وميلادي) والمبالغ والهويات والآيبان والأرقام الضريبية والبريد والهاتف | أنماط مع تحقق (Luhn للهوية، mod-97 للآيبان)، وجدول قابل للتعديل للمراجعة قبل التصدير |
| تحليل العقود | الأطراف والمدة والقيمة والالتزامات وتنبيهات المخاطر مع الجملة المسببة | قواعد لكشف البنود، مع تنبيه بأنها ليست استشارة قانونية |
| مقارنة المستندات | البنود المضافة والمحذوفة والمعدلة مع إبراز القيم المتغيرة | مواءمة البنود بـ RapidFuzz |
| تحليل الجداول | إجابات عن ملفات Excel/CSV مع عرض الخطة | السؤال ← خطة صريحة ← تنفيذ في pandas **وفي** DuckDB معزول، ويجب أن تتطابق النتيجتان |
| الترجمة | عربي ↔ إنجليزي | نماذج opus-mt بصيغة ONNX (اتجاه واحد في الذاكرة) |
| خريطة المعرفة | الكيانات المشتركة بين المستندات | رسم NetworkX للعلاقة بين المستندات والكيانات |
| مساعد البحث | أقسام الورقة والمراجع ومصفوفة مقارنة | كشف الأقسام وترتيب الجمل لكل جانب |
| التقارير والتصدير | PDF وWord وExcel وCSV وJSON وMarkdown وHTML، مع تشكيل العربية من اليمين لليسار | حماية من حقن الصيغ في كل تصدير جدولي |
| الخصوصية والأمان | ما يُحفظ وما لا يُحفظ وكيف تشغّله داخلياً | فاحص حقن التعليمات، خيار إخفاء البيانات الشخصية، جلسات في الذاكرة فقط |
| التقييم | الأرقام أدناه من `reports/metrics.json` | |

وتتوفر الوظائف نفسها عبر واجهة FastAPI (انظر [الواجهة البرمجية](#الواجهة-البرمجية)).

## النتائج

كل الأرقام من `scripts/evaluate.py` (بذرة 42، معالج مركزي، خيطان لـ ONNX) وموجودة في
[reports/evaluation.md](reports/evaluation.md). عمود الإصدار الأول هو إعدادات الإصدار الأول مشغّلة على الأسئلة نفسها في السكربت نفسه.

| المقياس | الإصدار 1 | الإصدار 2 | مجموعة الاختبار |
|---|---|---|---|
| الاسترجاع العربي MRR@10 مع إعادة الترتيب | 0.761 | **0.838** | ARCD، أول 300 سؤال |
| الاسترجاع الإنجليزي MRR@10 مع إعادة الترتيب | 0.864 | **0.949** | SQuAD v1.1، أول 300 سؤال |
| الإجابة العربية تحتوي الإجابة الصحيحة | 0.680 | **0.765** | ARCD، 200 سؤال |
| الإجابة الإنجليزية تحتوي الإجابة الصحيحة | 0.845 | **0.895** | SQuAD، 200 سؤال |
| الامتناع عن الأسئلة غير القابلة للإجابة (عربي / إنجليزي) | 0.733 / 0.973 | **0.840 / 1.000** | النصف المحجوز، 75 + 75 لكل لغة |
| الإجابة عن الأسئلة القابلة للإجابة (عربي / إنجليزي) | 0.827 / 0.893 | **0.853 / 0.907** | نفسها |
| الزمن الوسيط للإجابة (SQuAD) | 0.13 ث | 0.98 ث | معالج مركزي، الفهرس جاهز |
| تصنيف الموضوع Macro-F1 | 0.923 | 0.916 | SANAD، 7 فئات، 700 مقال |
| خطأ الحروف في OCR لملف PDF ممسوح | 0.142 | 0.116 | الأقل أفضل |

وظائف جديدة في الإصدار الثاني:

| الوظيفة | النتيجة | المجموعة |
|---|---|---|
| استخراج الكيانات | F1 = 0.989 | 108 نصوص من قوالب مع أرقام مضللة |
| مقارنة البنود | المضافة 0.975 · المحذوفة 0.925 · المعدلة 0.825 | 40 نسخة عقد بتعديلات مزروعة |
| الترجمة عربي←إنجليزي / إنجليزي←عربي | BLEU ‏48.9 / 28.2 · chrF ‏67.6 / 54.8 | اختبار OPUS-100، ‏200 زوج |
| أسئلة الجداول | 14 / 14 مطابقة، وpandas وDuckDB متفقان | أسئلة مكتوبة يدوياً، والإجابة الصحيحة من pandas |
| موجّه الأسئلة | 0.932 | 44 سؤالاً (10 صياغات أضيفت بعد كتابة القواعد دون ضبط) |
| أسئلة الأعمال من البداية للنهاية | 10 / 12 | 13 مستنداً تجريبياً |

ما لا تقوله الأرقام:
- إعادة الترتيب تكلّف نحو ثانية لكل سؤال على المعالج المركزي، بينما كان الإصدار الأول يجيب في 0.13 ث.
- وزن الدمج المضبوط يفيد العربية لكنه أقل من الدمج المتساوي في الإنجليزية (0.840 مقابل 0.866).
- مجموعات الكيانات والمقارنة والجداول والموجّه كتبتها وأنا أعرف القواعد؛ فهي تثبت أن القواعد تعمل ولا تقيس تنوع الواقع.
- سؤالان من أسئلة الأعمال يفشلان: يُرفض سؤال الرقم الضريبي في الفاتورة الممسوحة (احتمال 0.375 والعتبة 0.403)،
  ويُجاب عن سؤال عاصمة موريتانيا بوصف عام بدل الامتناع.
- انخفض التصنيف قليلاً (0.923 ← 0.916) بعد نقل نموذج التضمين إلى ONNX بدقة int8.
- الملخصات وتنبيهات العقود لا توجد لها بيانات مرجعية، لذلك لا تُقاس.

الذاكرة في عملية جديدة: 483 ميغابايت بعد تحميل نموذج التضمين، و614 مع نموذج إعادة الترتيب، و795 بعد إدخال 13 مستنداً،
و956 مع نموذج الترجمة. التفاصيل في [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

<!-- gallery:start -->
## لقطات الشاشة

لُقطت بـ Playwright من التطبيق بالكود المنشور نفسه (1440 بكسل بدقة 1.5×، والجوال 390 بكسل).

### الواجهة العربية

<table>
<tr><td width="50%"><a href="assets/screenshots/ar/02_chat.jpg"><img src="assets/screenshots/ar/02_chat.jpg" alt="إجابة مقتبسة مع الملف والصفحة، وسؤال متابعة"></a><br><sub>إجابة مقتبسة مع الملف والصفحة، وسؤال متابعة</sub></td><td width="50%"><a href="assets/screenshots/ar/03_chat_abstain.jpg"><img src="assets/screenshots/ar/03_chat_abstain.jpg" alt="امتناع حين لا تحتوي المستندات الإجابة"></a><br><sub>امتناع حين لا تحتوي المستندات الإجابة</sub></td></tr>
<tr><td width="50%"><a href="assets/screenshots/ar/04_contract.jpg"><img src="assets/screenshots/ar/04_contract.jpg" alt="تحليل العقد: المدة والقيمة وتنبيهات المخاطر مع البند"></a><br><sub>تحليل العقد: المدة والقيمة وتنبيهات المخاطر مع البند</sub></td><td width="50%"><a href="assets/screenshots/ar/05_compare.jpg"><img src="assets/screenshots/ar/05_compare.jpg" alt="مقارنة نسختين من العقد مع إبراز القيم المتغيرة"></a><br><sub>مقارنة نسختين من العقد مع إبراز القيم المتغيرة</sub></td></tr>
<tr><td width="50%"><a href="assets/screenshots/ar/06_extract.jpg"><img src="assets/screenshots/ar/06_extract.jpg" alt="استخراج الكيانات من فاتورة ممسوحة مع التحقق"></a><br><sub>استخراج الكيانات من فاتورة ممسوحة مع التحقق</sub></td><td width="50%"><a href="assets/screenshots/ar/07_tables.jpg"><img src="assets/screenshots/ar/07_tables.jpg" alt="سؤال عن جدول مع الخطة، والتحقق في pandas وDuckDB"></a><br><sub>سؤال عن جدول مع الخطة، والتحقق في pandas وDuckDB</sub></td></tr>
<tr><td width="50%"><a href="assets/screenshots/ar/08_translate.jpg"><img src="assets/screenshots/ar/08_translate.jpg" alt="الترجمة من العربية إلى الإنجليزية"></a><br><sub>الترجمة من العربية إلى الإنجليزية</sub></td><td width="50%"><a href="assets/screenshots/ar/09_graph.jpg"><img src="assets/screenshots/ar/09_graph.jpg" alt="خريطة الكيانات المشتركة بين المستندات"></a><br><sub>خريطة الكيانات المشتركة بين المستندات</sub></td></tr>
<tr><td width="50%"><a href="assets/screenshots/ar/10_evaluation.jpg"><img src="assets/screenshots/ar/10_evaluation.jpg" alt="صفحة التقييم: الإصدار الأول مقابل الثاني"></a><br><sub>صفحة التقييم: الإصدار الأول مقابل الثاني</sub></td><td width="50%"><a href="assets/screenshots/ar/01_home.jpg"><img src="assets/screenshots/ar/01_home.jpg" alt="الصفحة الرئيسية"></a><br><sub>الصفحة الرئيسية</sub></td></tr>
</table>

### الواجهة الإنجليزية

<table>
<tr><td width="50%"><a href="assets/screenshots/en/02_chat.jpg"><img src="assets/screenshots/en/02_chat.jpg" alt="إجابة مقتبسة مع الملف والصفحة، وسؤال متابعة"></a><br><sub>إجابة مقتبسة مع الملف والصفحة، وسؤال متابعة</sub></td><td width="50%"><a href="assets/screenshots/en/03_chat_abstain.jpg"><img src="assets/screenshots/en/03_chat_abstain.jpg" alt="امتناع حين لا تحتوي المستندات الإجابة"></a><br><sub>امتناع حين لا تحتوي المستندات الإجابة</sub></td></tr>
<tr><td width="50%"><a href="assets/screenshots/en/04_contract.jpg"><img src="assets/screenshots/en/04_contract.jpg" alt="تحليل العقد: المدة والقيمة وتنبيهات المخاطر مع البند"></a><br><sub>تحليل العقد: المدة والقيمة وتنبيهات المخاطر مع البند</sub></td><td width="50%"><a href="assets/screenshots/en/05_compare.jpg"><img src="assets/screenshots/en/05_compare.jpg" alt="مقارنة نسختين من العقد مع إبراز القيم المتغيرة"></a><br><sub>مقارنة نسختين من العقد مع إبراز القيم المتغيرة</sub></td></tr>
<tr><td width="50%"><a href="assets/screenshots/en/06_extract.jpg"><img src="assets/screenshots/en/06_extract.jpg" alt="استخراج الكيانات من فاتورة ممسوحة مع التحقق"></a><br><sub>استخراج الكيانات من فاتورة ممسوحة مع التحقق</sub></td><td width="50%"><a href="assets/screenshots/en/07_tables.jpg"><img src="assets/screenshots/en/07_tables.jpg" alt="سؤال عن جدول مع الخطة، والتحقق في pandas وDuckDB"></a><br><sub>سؤال عن جدول مع الخطة، والتحقق في pandas وDuckDB</sub></td></tr>
<tr><td width="50%"><a href="assets/screenshots/en/08_translate.jpg"><img src="assets/screenshots/en/08_translate.jpg" alt="الترجمة من العربية إلى الإنجليزية"></a><br><sub>الترجمة من العربية إلى الإنجليزية</sub></td><td width="50%"><a href="assets/screenshots/en/09_graph.jpg"><img src="assets/screenshots/en/09_graph.jpg" alt="خريطة الكيانات المشتركة بين المستندات"></a><br><sub>خريطة الكيانات المشتركة بين المستندات</sub></td></tr>
<tr><td width="50%"><a href="assets/screenshots/en/10_evaluation.jpg"><img src="assets/screenshots/en/10_evaluation.jpg" alt="صفحة التقييم: الإصدار الأول مقابل الثاني"></a><br><sub>صفحة التقييم: الإصدار الأول مقابل الثاني</sub></td><td width="50%"><a href="assets/screenshots/en/01_home.jpg"><img src="assets/screenshots/en/01_home.jpg" alt="الصفحة الرئيسية"></a><br><sub>الصفحة الرئيسية</sub></td></tr>
</table>

### الجوال (390 بكسل)

<p><img src="assets/screenshots/ar/mobile_home.jpg" width="200" alt="mobile home ar"> <img src="assets/screenshots/ar/mobile_chat.jpg" width="200" alt="mobile chat ar"> <img src="assets/screenshots/ar/mobile_contract.jpg" width="200" alt="mobile contract ar"> <img src="assets/screenshots/en/mobile_chat.jpg" width="200" alt="mobile chat en"></p>
<!-- gallery:end -->

## التشغيل

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
sudo apt-get install -y tesseract-ocr tesseract-ocr-ara   # OCR (اختياري)
cp .env.example .env                                     # إعدادات اختيارية

streamlit run app/streamlit_app.py                       # التطبيق ← "تحميل المستندات التجريبية"
uvicorn arabicdoc.api:app --app-dir src --port 8000      # الواجهة ← http://localhost:8000/docs
pytest                                                   # 66 اختباراً دون إنترنت
```

تُنزَّل النماذج مرة واحدة من Hugging Face عند أول استخدام: نموذج التضمين ونموذج إعادة الترتيب (نحو 113 ميغابايت لكل منهما)،
ونموذج الترجمة (نحو 110 ميغابايت لكل اتجاه) عند الترجمة فقط.

إعادة التقييم (نحو 40 دقيقة على خيطين):

```bash
python scripts/prepare_eval_data.py
python scripts/build_business_samples.py
python scripts/evaluate.py            # أو --quick لعينة أصغر (نحو 15 دقيقة)
```

## الواجهة البرمجية

| الطريقة | المسار | الغرض |
|---|---|---|
| POST | `/documents` | رفع الملفات، مع خيار `redact_pii=true` |
| GET | `/documents` | قائمة المستندات |
| DELETE | `/documents/{id}` | حذف مستند ومتجهاته |
| POST | `/query` | سؤال ← إجابة وثقة واستشهادات وتحذيرات |
| GET | `/documents/{id}/summary` · `/keywords` · `/classification` | تحليل المستند |
| GET | `/documents/{id}/brief?level=quick\|detailed\|executive` | ملخص بمستويات |
| GET | `/documents/{id}/entities` | الكيانات المستخرجة مع نتيجة التحقق |
| GET | `/documents/{id}/contract` | تحليل العقد |
| GET | `/compare?doc_a=…&doc_b=…` | مقارنة البنود |
| POST | `/translate` | `{"text": "...", "target": "ar" \| "en"}` |
| GET | `/health` | فحص التشغيل |

اضبط `ARABICDOC_API_KEY` لاشتراط الترويسة `X-API-Key`.

## النشر

على Streamlit Community Cloud المجانية: المستودع `AAhmed339/ArabicDoc-AI`، الفرع `main`، الملف `app/streamlit_app.py`.
يثبّت `packages.txt` برنامج Tesseract مع العربية، ولا يحتوي `requirements.txt` على PyTorch، وكل إصدار مثبّت له حزم جاهزة
لـ Python من 3.12 إلى 3.14 ويُتحقق من ذلك في `.github/workflows/cloud-install.yml`.

ولإبقاء المستندات داخل الجهة، شغّل التطبيق أو الواجهة على خادمك؛ لا يتصل النظام بأي خدمة خارجية سوى تنزيل النماذج أول مرة.
انظر [docs/PRIVACY.md](docs/PRIVACY.md).

## القيود

- الإجابات استخراجية: تقتبس الجمل ولا تعيد صياغتها. يمكن ربط نموذج لغوي محلي متوافق مع OpenAI (مثل Ollama) بشرط اجتياز
  التحقق من الاستناد، وقد جُرّب نموذج محلي بحجم 0.6 مليار معامل ورُفض (25% صحيحة على ARCD حتى مع الفقرة الصحيحة).
- الأسئلة التي تحتاج ربط معلومتين من بندين مختلفين قد تُرجع جملة خاطئة.
- أسماء الأشخاص والجهات تُستخرج بأنماط لا بنموذج مدرب، فراجعها قبل التصدير.
- تنبيهات العقود قواعد وليست استشارة قانونية.
- تنخفض جودة OCR مع الصور منخفضة الدقة (11.6% خطأ في الحروف عند 200 نقطة لكل بوصة).
- الجلسات في الذاكرة فقط، ولا توجد إدارة مستخدمين أو تخزين دائم.
- ذاكرة الخطة المجانية محدودة، لذلك الحد 20 ميغابايت و300 صفحة لكل ملف و15 مستنداً لكل جلسة.

## البيانات والتراخيص

بيانات التقييم: ARCD (MIT) وSQuAD v1.1 (CC BY-SA 4.0) وSANAD (CC BY 4.0) وOPUS-100 (انظر [data/README.md](data/README.md)).
مستندات الأعمال التجريبية اصطناعية بأسماء وأرقام وهمية ([data/samples/README.md](data/samples/README.md)).
النماذج: multilingual-e5-small (MIT) وmmarco-mMiniLMv2 (Apache-2.0) وopus-mt (Apache-2.0).
لا تُستخدم بيانات جهة عمل أو بيانات حكومية أو شخصية.

## المؤلف

**أحمد مسفر الجابري**، محلل بيانات · ذكاء أعمال · ذكاء اصطناعي. مشروع شخصي ضمن معرض الأعمال.
[الموقع الشخصي](https://aahmed339.github.io) · [GitHub](https://github.com/AAhmed339)

رخصة MIT.

</div>
