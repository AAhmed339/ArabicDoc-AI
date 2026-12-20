"""Task-level evaluations added in v2: reranking, entities, document comparison, translation,
table questions, routing, business-document QA and resource use.

Called from scripts/evaluate.py. Some test sets here are generated from templates or written by
hand for this project (entities, comparison edits, routing, table and business questions); each
section says so, and they measure the implemented rules, not real-world variety.
"""

from __future__ import annotations

import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arabicdoc.ingest import Document, Page, load_path  # noqa: E402

SEED = 42


# ---------------------------------------------------------------- reranking + abstention signal
def rerank_ranks(idx, q: pd.DataFrame, settings, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Rank of the gold paragraph after hybrid retrieval (top 20) + cross-encoder; also the top logit."""
    from arabicdoc.qa import retrieve

    q = q.head(n)
    ranks, top = [], []
    qv = idx.embedder.embed_queries(q["question"].tolist())
    for i, row in enumerate(q.itertuples()):
        hits, _ = retrieve(idx, row.question, settings, k=10, qv=qv[i], rerank=True)
        r = next((j + 1 for j, h in enumerate(hits) if h.chunk.doc_id == row.gold), np.inf)
        ranks.append(r)
        top.append(hits[0].score if hits else -10.0)
    return np.array(ranks, dtype=float), np.array(top)


def ce_top(idx, questions: list[str], settings) -> np.ndarray:
    from arabicdoc.qa import retrieve

    qv = idx.embedder.embed_queries(questions)
    out = []
    for i, q in enumerate(questions):
        hits, _ = retrieve(idx, q, settings, k=5, qv=qv[i], rerank=True)
        out.append(hits[0].score if hits else -10.0)
    return np.array(out)


# ---------------------------------------------------------------- entities
def _luhn_id(rng: random.Random) -> str:
    while True:
        body = str(rng.choice([1, 2])) + "".join(str(rng.randint(0, 9)) for _ in range(8))
        for d in range(10):
            s = body + str(d)
            tot = 0
            for i, ch in enumerate(s):
                x = int(ch) * (2 if i % 2 == 0 else 1)
                tot += x - 9 if x > 9 else x
            if tot % 10 == 0:
                return s


def _iban(rng: random.Random) -> str:
    bban = "".join(str(rng.randint(0, 9)) for _ in range(20))
    num = int("".join(str(int(c, 36)) for c in bban + "SA00"))
    return f"SA{98 - num % 97:02d}{bban}"


def entity_cases(n_per: int = 12) -> list[tuple[str, list[tuple[str, str]]]]:
    """(text, [(type, surface)]) pairs from templates. Values are random; checksums are valid."""
    rng = random.Random(SEED)
    months_ar = ["يناير", "مارس", "مايو", "يوليو", "سبتمبر", "نوفمبر"]
    months_en = ["January", "March", "May", "July", "September", "November"]
    cases = []
    for _ in range(n_per):
        amt = f"{rng.randint(10, 990)},{rng.randint(0, 999):03d}"
        d, y = rng.randint(1, 28), rng.randint(2020, 2027)
        pct = rng.randint(1, 60)
        dur = rng.randint(2, 36)
        nid, iban = _luhn_id(rng), _iban(rng)
        vat = "3" + "".join(str(rng.randint(0, 9)) for _ in range(13)) + "3"
        cr = "10" + "".join(str(rng.randint(0, 9)) for _ in range(8))
        mob = "05" + "".join(str(rng.randint(0, 9)) for _ in range(8))
        user = "".join(rng.choice("abcdefghij") for _ in range(6))
        ma, me = rng.choice(months_ar), rng.choice(months_en)
        cases += [
            (f"بلغت قيمة الأعمال {amt} ريال سعودي وتُسدد خلال {dur} يوماً.", [("MONEY", f"{amt} ريال"), ("DURATION", f"{dur} يوما")]),
            (f"صدر القرار بتاريخ {d} {ma} {y} بنسبة خصم {pct}%.", [("DATE", f"{d} {ma} {y}"), ("PERCENT", f"{pct}%")]),
            (f"رقم الهوية الوطنية {nid} ورقم الجوال {mob}.", [("NATIONAL_ID", nid), ("PHONE", mob)]),
            (f"يُحوّل المبلغ إلى الآيبان {iban} والتواصل عبر {user}@example.com", [("IBAN", iban), ("EMAIL", f"{user}@example.com")]),
            (f"الرقم الضريبي {vat} والسجل التجاري رقم {cr}.", [("VAT_NUMBER", vat), ("CR_NUMBER", cr)]),
            (f"The fee is SAR {amt} for a term of {dur} months starting {me} {d}, {y}.",
             [("MONEY", f"SAR {amt}"), ("DURATION", f"{dur} months"), ("DATE", f"{me} {d}, {y}")]),
            (f"Invoice INV-{y}-{rng.randint(100, 999)} lists a {pct}% discount; contact {user}@example.org.",
             [("PERCENT", f"{pct}%"), ("EMAIL", f"{user}@example.org")]),
            # distractors: numbers that are not any of the typed entities above
            (f"تمت مراجعة {rng.randint(3, 40)} ملفاً في الاجتماع رقم {rng.randint(2, 9)}.", []),
            (f"Section {rng.randint(2, 12)} has {rng.randint(3, 40)} paragraphs.", []),
        ]
    return cases


def _norm(s: str) -> str:
    from arabicdoc.extract import ascii_digits
    from arabicdoc.text import normalize_arabic

    return re.sub(r"[\s,]+", "", normalize_arabic(ascii_digits(s.lower())))


def eval_entities(log) -> dict:
    from arabicdoc.extract import extract_entities

    types = ["MONEY", "DATE", "PERCENT", "DURATION", "EMAIL", "PHONE", "IBAN", "NATIONAL_ID", "VAT_NUMBER", "CR_NUMBER"]
    tp = dict.fromkeys(types, 0)
    fp = dict.fromkeys(types, 0)
    fn = dict.fromkeys(types, 0)
    cases = entity_cases()
    for text, gold in cases:
        pred = [(e.type, _norm(e.text)) for e in extract_entities(text) if e.type in types]
        g = [(t, _norm(s)) for t, s in gold]
        used = set()
        for t, s in g:
            j = next((k for k, (pt, ps) in enumerate(pred) if k not in used and pt == t and (s in ps or ps in s)), None)
            if j is None:
                fn[t] += 1
            else:
                tp[t] += 1
                used.add(j)
        for k, (pt, _) in enumerate(pred):
            if k not in used:
                fp[pt] += 1
    res: dict = {"n_texts": len(cases), "set": "template-generated (Arabic and English), with distractor numbers",
                 "per_type": {}}
    for t in types:
        p = tp[t] / max(1, tp[t] + fp[t])
        r = tp[t] / max(1, tp[t] + fn[t])
        res["per_type"][t] = {"precision": round(p, 3), "recall": round(r, 3),
                              "f1": round(2 * p * r / max(1e-9, p + r), 3), "support": tp[t] + fn[t]}
    TP, FP, FN = sum(tp.values()), sum(fp.values()), sum(fn.values())
    p, r = TP / max(1, TP + FP), TP / max(1, TP + FN)
    res["overall"] = {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / max(1e-9, p + r), 3)}
    log(f"  entities: P={p:.3f} R={r:.3f} F1={res['overall']['f1']:.3f} on {len(cases)} texts")
    return res


# ---------------------------------------------------------------- comparison
def eval_compare(log, n_variants: int = 40) -> dict:
    """Plant known edits in the sample contract and check that compare_documents reports them."""
    from arabicdoc.compare import compare_documents

    base = load_path(ROOT / "data/samples/contract_v1.docx")
    paras = [ln for p in base.pages for ln in p.text.split("\n") if len(ln.strip()) > 25]
    pool = ["يلتزم الطرف الثاني بتقديم تقرير شهري عن مستوى الخدمة.",
            "تُعقد اجتماعات متابعة كل أسبوعين بين ممثلي الطرفين.",
            "يجوز تمديد مدة التنفيذ باتفاق مكتوب بين الطرفين.",
            "يتحمل الطرف الثاني تكاليف نقل المعدات إلى المواقع.",
            "تُحل الخلافات ودياً خلال 30 يوماً قبل اللجوء إلى القضاء."]
    rng = random.Random(SEED)
    got = {"added": [0, 0], "removed": [0, 0], "modified": [0, 0], "value": [0, 0]}
    extra = 0
    for v in range(n_variants):
        new = list(paras)
        mod_i, del_i = rng.sample(range(len(new)), 2)
        old_sent = new[mod_i]
        nums = re.findall(r"\d[\d,]*", old_sent)
        if nums:
            n0 = nums[0]
            new[mod_i] = old_sent.replace(n0, str(int(n0.replace(",", "")) + rng.randint(1, 9)), 1)
            planted_value = True
        else:
            new[mod_i] = old_sent.replace("الطرف", "طرف", 1) + " وفق الضوابط المعتمدة"
            planted_value = False
        removed = new[del_i]
        new[del_i] = None
        added = rng.choice(pool)
        new.insert(rng.randint(0, len(new)), added)
        new = [x for x in new if x is not None]
        a = Document(f"a{v}", "a.docx", "docx", [Page(1, "\n".join(paras))])
        b = Document(f"b{v}", "b.docx", "docx", [Page(1, "\n".join(new))])
        cmp = compare_documents(a, b)
        kinds = {"added": [c.new for c in cmp.changes if c.kind == "added"],
                 "removed": [c.old for c in cmp.changes if c.kind == "removed"],
                 "modified": [(c.old, c.new) for c in cmp.changes if c.kind == "modified"]}
        got["added"][1] += 1
        got["added"][0] += any(added.strip() in x for x in kinds["added"])
        got["removed"][1] += 1
        got["removed"][0] += any(removed.strip() in x for x in kinds["removed"])
        got["modified"][1] += 1
        got["modified"][0] += any(old_sent.strip() in o for o, _ in kinds["modified"])
        if planted_value:
            got["value"][1] += 1
            got["value"][0] += any(old_sent.strip() in c.old and c.value_changes for c in cmp.changes)
        extra += max(0, len(cmp.changes) - 3)
    res = {"n_variants": n_variants, "base": "contract_v1.docx",
           "recall": {k: round(a / max(1, b), 3) for k, (a, b) in got.items()},
           "spurious_changes_per_comparison": round(extra / n_variants, 2),
           "set": "each variant: one sentence modified (a number changed when present), one deleted, one added"}
    log(f"  compare: {res['recall']} spurious/cmp={res['spurious_changes_per_comparison']}")
    return res


# ---------------------------------------------------------------- translation
def eval_translation(log, n: int = 200) -> dict:
    import sacrebleu

    from arabicdoc.translate import release_all, translator

    path = ROOT / "data/eval/opus100_ar_en_test.parquet"
    if not path.exists():
        return {"skipped": "run scripts/prepare_eval_data.py"}
    d = pd.read_parquet(path)["translation"].apply(pd.Series).sample(n, random_state=SEED)
    res = {"dataset": f"OPUS-100 ar-en test, {n} random pairs", "note":
           "OPUS-MT models are trained on OPUS corpora, so some test sentences may be close to training data."}
    for src, tgt in (("ar", "en"), ("en", "ar")):
        m = translator(src, tgt)
        t0 = time.time()
        hyp = m.translate(d[src].tolist())
        dt = time.time() - t0
        ref = [d[tgt].tolist()]
        res[f"{src}-{tgt}"] = {"bleu": round(sacrebleu.corpus_bleu(hyp, ref).score, 1),
                               "chrf": round(sacrebleu.corpus_chrf(hyp, ref).score, 1),
                               "ms_per_sentence": round(1000 * dt / n)}
        log(f"  translate {src}->{tgt}: {res[f'{src}-{tgt}']}")
    release_all()
    return res


# ---------------------------------------------------------------- table questions
def table_cases(xl: dict[str, pd.DataFrame]) -> list[tuple[str, str, object]]:
    e, p = xl["المصروفات"], xl["المشاريع"]
    by = e.groupby("المنطقة")["التكلفة"]
    cases = [
        ("المصروفات", "إجمالي التكلفة حسب المنطقة", by.sum().to_dict()),
        ("المصروفات", "متوسط التكلفة حسب القسم", e.groupby("القسم")["التكلفة"].mean().round(2).to_dict()),
        ("المصروفات", "عدد البنود حسب الحالة", e.groupby("الحالة").size().to_dict()),
        ("المصروفات", "ما مجموع التكلفة؟", float(e["التكلفة"].sum())),
        ("المصروفات", "ما متوسط التكلفة؟", round(float(e["التكلفة"].mean()), 2)),
        ("المصروفات", "ما أعلى تكلفة؟", float(e["التكلفة"].max())),
        ("المصروفات", "ما أقل تكلفة؟", float(e["التكلفة"].min())),
        ("المصروفات", "إجمالي التكلفة في الرياض", float(e.loc[e["المنطقة"] == "الرياض", "التكلفة"].sum())),
        ("المصروفات", "عدد البنود في جدة", int((e["المنطقة"] == "جدة").sum())),
        ("المصروفات", "total التكلفة by المنطقة", by.sum().to_dict()),
        ("المشاريع", "متوسط نسبة الإنجاز", round(float(p["نسبة الإنجاز"].mean()), 2)),
        ("المشاريع", "إجمالي الميزانية", float(p["الميزانية"].sum())),
        ("المشاريع", "ما أعلى ميزانية؟", float(p["الميزانية"].max())),
        ("المشاريع", "إجمالي المصروف", float(p["المصروف"].sum())),
    ]
    return cases


def _match(val, gold) -> bool:
    if isinstance(gold, dict):
        if not isinstance(val, pd.DataFrame) or val.shape[1] < 2:
            return False
        got = {str(k): float(v) for k, v in zip(val.iloc[:, 0], val.iloc[:, -1])}
        return set(got) == {str(k) for k in gold} and all(abs(got[str(k)] - float(v)) < 0.01 for k, v in gold.items())
    try:
        x = float(val.iloc[0, -1]) if isinstance(val, pd.DataFrame) else float(val)
    except (TypeError, ValueError, IndexError):
        return False
    return abs(x - float(gold)) < 0.01


def eval_tables(log) -> dict:
    from arabicdoc import tabular

    xl = pd.read_excel(ROOT / "data/samples/project_budget.xlsx", sheet_name=None)
    ok, verified, rows = 0, 0, []
    for sheet, q, gold in table_cases(xl):
        a = tabular.answer(q, tabular.coerce_types(xl[sheet]))
        hit = a.error is None and _match(a.value, gold)
        ok += hit
        verified += bool(a.verified)
        rows.append({"question": q, "correct": bool(hit), "pandas_duckdb_agree": bool(a.verified),
                     "plan": a.plan.describe("en") if a.plan else a.error})
    n = len(rows)
    res = {"n": n, "exact_match": round(ok / n, 3), "pandas_duckdb_agreement": round(verified / n, 3),
           "set": "hand-written questions over data/samples/project_budget.xlsx; gold computed separately with pandas",
           "cases": rows}
    log(f"  tables: exact={res['exact_match']:.3f} agree={res['pandas_duckdb_agreement']:.3f} n={n}")
    return res


# ---------------------------------------------------------------- router
ROUTER_CASES = [
    ("ترجم هذه الفقرة إلى الإنجليزية", "translate"), ("Translate the summary into Arabic", "translate"),
    ("قارن بين نسختي العقد", "compare"), ("What changed between the two versions?", "compare"),
    ("ما الفرق بين العقدين؟", "compare"), ("Compare the two agreements", "compare"),
    ("لخص الوثيقة", "summarize"), ("Give me a summary of the minutes", "summarize"),
    ("ما أبرز النقاط في التقرير؟", "summarize"), ("Key points of this report?", "summarize"),
    ("حلل العقد واذكر المخاطر", "contract"), ("What are the red flags in this contract?", "contract"),
    ("ما التزامات الطرف الثاني؟", "contract"), ("List the obligations of each party", "contract"),
    ("استخرج جميع التواريخ", "extract"), ("Extract all amounts", "extract"),
    ("اذكر جميع المبالغ في الملف", "extract"), ("List all dates in the invoice", "extract"),
    ("إجمالي التكلفة حسب المنطقة", "data"), ("ما متوسط نسبة الإنجاز؟", "data"),
    ("total cost by region", "data"), ("How many items per status?", "data"),
    ("ما أعلى تكلفة؟", "data"), ("average budget per project", "data"),
    ("ما قيمة العقد؟", "qa"), ("متى وقعت معركة اليرموك؟", "qa"), ("When did Nikola Tesla die?", "qa"),
    ("Who signed the agreement?", "qa"), ("ما مدة التنفيذ؟", "qa"), ("Where is Mecca located?", "qa"),
    ("ما هي عاصمة موريتانيا؟", "qa"), ("What dataset did the paper use?", "qa"),
    ("من المسؤول عن تسليم المرحلة الأولى؟", "qa"), ("What is the payment schedule?", "qa"),
    # Paraphrases added after the rules were written, without changing the rules to fit them:
    ("أعطني نظرة عامة على المستند", "summarize"), ("هل يوجد بند للسرية في العقد؟", "qa"),
    ("كم عدد المشاريع؟", "data"), ("What is the highest budget?", "data"),
    ("Show me the differences", "compare"), ("اكتب ملخصاً تنفيذياً", "summarize"),
    ("Can you put this in English?", "translate"), ("ما المبالغ المذكورة في الفاتورة؟", "extract"),
    ("Which region spent the most?", "data"), ("Is there a termination clause?", "qa"),
]


def eval_router(log) -> dict:
    from arabicdoc.agent import route

    pred = [route(q, tabular_in_scope=True, n_docs_in_scope=3) for q, _ in ROUTER_CASES]
    gold = [g for _, g in ROUTER_CASES]
    ok = [p == g for p, g in zip(pred, gold)]
    res = {"n": len(ok), "accuracy": round(float(np.mean(ok)), 3),
           "errors": [{"question": q, "expected": g, "got": p} for (q, g), p, k in zip(ROUTER_CASES, pred, ok) if not k],
           "set": "34 hand-written questions written with the rules in view, plus 10 paraphrases added afterwards without tuning; a table is in scope"}
    log(f"  router: accuracy={res['accuracy']:.3f} n={res['n']} errors={len(res['errors'])}")
    return res


# ---------------------------------------------------------------- business documents QA
BUSINESS_QA = [
    # (question, expected substring in answer or None for "should abstain", follow-up of previous?)
    ("What is the total contract value with Bluepeak?", "180,000", False),
    ("And how long does it run?", "24 months", True),
    ("ما مدة العقد مع شركة رواسي؟", "12", False),
    ("ما قيمة الدفعة المقدمة؟", "600,000", False),
    ("ما الرقم الضريبي في الفاتورة؟", "300000000000003", False),
    ("متى وقعت معركة اليرموك؟", "636", False),
    ("When did Nikola Tesla die?", "1943", False),
    ("What dataset was used in the hybrid retrieval paper?", "600", False),
    ("ما الغرامة عند التأخير؟", "1%", False),
    ("من فاز بكأس العالم للرجبي؟", None, False),
    ("ما هي عاصمة موريتانيا؟", None, False),
    ("Who won the 2019 Rugby World Cup?", None, False),
]


def eval_business_qa(log) -> dict:
    from arabicdoc import agent
    from arabicdoc.service import DocumentLibrary

    lib = DocumentLibrary()
    for p in sorted((ROOT / "data/samples").glob("*")):
        if p.suffix.lower() != ".md":
            lib.add_file(p.name, p.read_bytes())
    hist: list[str] = []
    prev = None
    rows = []
    for q, exp, follow in BUSINESS_QA:
        t0 = time.time()
        r = agent.run(lib, q, history=hist if follow else [], use_llm=False, prev_docs=prev if follow else None)
        a = r.answer
        text = getattr(a, "text", "")
        answered = bool(getattr(a, "answered", False))
        ok = (not answered) if exp is None else (answered and exp in text.replace("٬", ","))
        rows.append({"question": q, "expected": exp or "(abstain)", "correct": bool(ok), "answer": text[:200],
                     "seconds": round(time.time() - t0, 2)})
        if getattr(a, "citations", None):
            prev = [c.doc_id for c in a.citations]
        hist.append(q)
    acc = float(np.mean([r["correct"] for r in rows]))
    log(f"  business QA: {sum(r['correct'] for r in rows)}/{len(rows)}")
    return {"n": len(rows), "accuracy": round(acc, 3), "cases": rows,
            "set": f"hand-written questions over the {len(lib.docs)} sample documents in data/samples "
                   "(3 should be declined, 1 is a follow-up)"}


# ---------------------------------------------------------------- resources (fresh process)
_RES_SCRIPT = r"""
import json, os, sys, time, psutil
sys.path.insert(0, sys.argv[1] + "/src")
p = psutil.Process(); mb = lambda: round(p.memory_info().rss / 2**20)
out = {"python_mb": mb()}
t = time.time(); from arabicdoc.embeddings import get_embedder; e = get_embedder("e5"); e.embed_queries(["x"])
out["embedder_load_s"] = round(time.time() - t, 2); out["after_embedder_mb"] = mb()
t = time.time(); from arabicdoc.rerank import get_reranker; get_reranker().scores("x", ["y"])
out["reranker_load_s"] = round(time.time() - t, 2); out["after_reranker_mb"] = mb()
from pathlib import Path
from arabicdoc.service import DocumentLibrary
lib = DocumentLibrary(embedder=e)
files = [f for f in sorted(Path(sys.argv[1], "data/samples").glob("*")) if f.suffix != ".md"]
t = time.time()
for f in files: lib.add_file(f.name, f.read_bytes())
out["ingest_samples_s"] = round(time.time() - t, 1); out["samples"] = len(files); out["after_ingest_mb"] = mb()
t = time.time(); lib.ask("ما قيمة العقد؟", use_llm=False); out["first_question_s"] = round(time.time() - t, 2)
t = time.time(); from arabicdoc.translate import translator; translator("ar", "en").translate(["مرحبا بكم"])
out["mt_load_s"] = round(time.time() - t, 2); out["after_translation_mb"] = mb()
print(json.dumps(out))
"""


def eval_resources(log) -> dict:
    r = subprocess.run([sys.executable, "-c", _RES_SCRIPT, str(ROOT)], capture_output=True, text=True, timeout=900)
    try:
        res = json.loads(r.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return {"error": r.stderr[-500:]}
    log(f"  resources: {res}")
    return res


# ---------------------------------------------------------------- abstention v2.1 (sentence-level signals)
FEATURES = ["cosine", "passage", "sentence", "unknown_name"]


class _ScopeTokens:
    """Membership test for 'token occurs in some document in scope' without building a set per question."""

    def __init__(self, df: dict, excluded: set | None = None) -> None:
        self.df, self.excluded = df, excluded or set()

    def __contains__(self, tok: str) -> bool:
        return self.df.get(tok, 0) - (tok in self.excluded) > 0

    def __iter__(self):
        # grounding.unknown_names also walks the tokens (cross-script name matching), not only tests membership.
        return (t for t in self.df if t in self)


def _signals(idx, question: str, settings, doc_ids=None, scope=None):
    from arabicdoc.qa import answer_question

    a = answer_question(idx, question, settings, use_llm=False, doc_ids=doc_ids, scope_tokens=scope)
    s = a.signals
    row = [s.get("cosine", a.confidence), s.get("passage") if s.get("passage") is not None else -12.0,
           s.get("sentence") if s.get("sentence") is not None else -12.0, s.get("unknown_name", 0.0)]
    return row, a.text


def abstention_sets(docs, ids, df_in, df_out, n: int, seed: int, norm_answer):
    """Answerable questions, easy negatives (other articles) and hard negatives: a question about an
    indexed article whose answer paragraph is removed from the search scope (skipped when the answer
    string also occurs in another paragraph). Returns lists of (question, scope_doc_ids|None, excluded
    doc tokens, gold answers)."""
    from arabicdoc.text import tokenize

    toks = {d.doc_id: set(tokenize(d.text)) for d in docs}
    text_norm = {d.doc_id: norm_answer(d.text) for d in docs}
    all_ids = set(toks)
    q = df_in.sample(frac=1.0, random_state=seed)
    ans = [(r.question, None, None, [a for a in r.answers["text"] if a.strip()]) for r in q.head(n).itertuples()]
    hard = []
    for r in q.iloc[n:].itertuples():
        gold = ids[r.context]
        golds = [norm_answer(a) for a in r.answers["text"] if a.strip()]
        if not golds or any(g and g in text_norm[d] for d in all_ids - {gold} for g in golds):
            continue
        hard.append((r.question, all_ids - {gold}, toks[gold], []))
        if len(hard) >= n:
            break
    easy = [(r.question, None, None, []) for r in df_out.sample(min(n, len(df_out)), random_state=seed).itertuples()]
    return ans, easy, hard, toks


def eval_abstention_v21(idx, sets, toks, settings, log, lang: str) -> dict:
    """Signals for every question with abstention switched off (settings.abstain_threshold=0)."""
    from collections import Counter

    df = Counter(t for s in toks.values() for t in s)
    out = {}
    for kind, items in zip(("answerable", "easy", "hard"), sets):
        rows, texts = [], []
        for qtext, scope, excl, _g in items:
            r, t = _signals(idx, qtext, settings, scope, _ScopeTokens(df, excl))
            rows.append(r)
            texts.append(t)
        out[kind] = {"X": np.array(rows), "text": texts, "gold": [g for *_, g in items]}
        log(f"  abstain v2.1 {lang} {kind}: {len(rows)} questions")
    return out


def fit_abstention_v21(data: dict, v1_thr: float, v2_model: dict | None, norm_answer, seed: int,
                       target: str = "correct", C: float = 1.0) -> tuple[dict, dict]:
    """Fit the logistic model on a calibration half (AR+EN pooled; easy and hard negatives), choose the
    probability cut-off there by balanced accuracy, report on the other half next to the v1 and v2 rules.

    target="correct": the positive class is an answerable question whose chosen sentence contains the gold
    answer, so the model also learns to decline when the sentence it would quote is wrong.
    Features are standardised for the fit and the weights mapped back to raw units for the app."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    def p_v2(X):
        if not v2_model:
            return None
        z = v2_model["bias"] + v2_model["w_cosine"] * X[:, 0] + v2_model["w_rerank"] * X[:, 1]
        return 1 / (1 + np.exp(-z))

    def is_correct(d, idx):
        return np.array([any(norm_answer(g) in norm_answer(d["answerable"]["text"][i]) for g in d["answerable"]["gold"][i]
                             if g.strip()) for i in idx], dtype=bool)

    split = {}
    Xc, yc = [], []
    for lang, d in data.items():
        for kind in ("answerable", "easy", "hard"):
            X = d[kind]["X"]
            cal, test = train_test_split(np.arange(len(X)), test_size=0.5, random_state=seed)
            split[(lang, kind)] = test
            Xc.append(X[cal])
            if kind != "answerable":
                yc.append(np.zeros(len(cal)))
            else:
                yc.append(is_correct(d, cal).astype(float) if target == "correct" else np.ones(len(cal)))
    Xc, yc = np.vstack(Xc), np.concatenate(yc)
    mu, sd = Xc.mean(0), Xc.std(0)
    sd[sd == 0] = 1.0
    lr = LogisticRegression(class_weight="balanced", C=C, max_iter=1000).fit((Xc - mu) / sd, yc)
    w = lr.coef_[0] / sd
    b = float(lr.intercept_[0] - (lr.coef_[0] * mu / sd).sum())

    def prob(X):
        return 1 / (1 + np.exp(-(b + X @ w)))

    pc = prob(Xc)

    def bal(pred, y):
        return (pred[y == 1].mean() + (~pred[y == 0]).mean()) / 2

    grid = np.unique(np.round(pc, 3))
    thr = float(grid[int(np.argmax([bal(pc >= t, yc) for t in grid]))])
    model = {"bias": b, "threshold": thr, "features": FEATURES, "target": target,
             **{("w_rerank" if f == "passage" else f"w_{f}"): float(w[i]) for i, f in enumerate(FEATURES)}}
    res = {"model": model, "n_calibration": int(len(yc))}
    for lang, d in data.items():
        r = {}
        Xa, Xe, Xh = (d[k]["X"][split[(lang, k)]] for k in ("answerable", "easy", "hard"))
        golds = [d["answerable"]["gold"][i] for i in split[(lang, "answerable")]]
        texts = [d["answerable"]["text"][i] for i in split[(lang, "answerable")]]
        correct = np.array([any(norm_answer(g) in norm_answer(t) for g in gs if g.strip()) for gs, t in zip(golds, texts)])
        for name, keep in (("v1_cosine", lambda X: X[:, 0] >= v1_thr),
                           ("v2_passage", (lambda X: p_v2(X) >= v2_model["threshold"]) if v2_model else None),
                           ("v21_sentence", lambda X: prob(X) >= thr)):
            if keep is None:
                continue
            ka, ke, kh = keep(Xa), keep(Xe), keep(Xh)
            score = {"v1_cosine": lambda X: X[:, 0], "v2_passage": p_v2,
                     "v21_sentence": prob}[name]
            y = np.r_[np.ones(len(Xa)), np.zeros(len(Xe) + len(Xh))]
            r[name] = {"answers_answerable": float(ka.mean()), "correct_and_answered": float((ka & correct).mean()),
                       "wrong_answers": float((ka & ~correct).mean()),
                       "declines_easy": float((~ke).mean()), "declines_hard": float((~kh).mean()),
                       "auroc": float(roc_auc_score(y, score(np.vstack([Xa, Xe, Xh]))))}
        r["n_test"] = {"answerable": len(Xa), "easy": len(Xe), "hard": len(Xh)}
        res[lang] = r
    return model, res


def eval_squad2(corpus_docs, idx_builder, sq2, titles: set, n: int, settings, seed: int, norm_answer, log) -> dict:
    """External check, never used for fitting: SQuAD 2.0 questions on articles not used for calibration.
    Index = all paragraphs of those articles; impossible questions were written by crowd workers to look
    answerable from the same paragraph."""
    from collections import Counter

    from arabicdoc.text import tokenize

    df = sq2[sq2.title.isin(titles)]
    docs, _ids = corpus_docs(df, "s2")
    idx = idx_builder(docs)
    dfreq = Counter(t for d in docs for t in set(tokenize(d.text)))
    imp = df[df.answers.apply(lambda a: len(a["text"]) == 0)].sample(n, random_state=seed)
    pos = df[df.answers.apply(lambda a: len(a["text"]) > 0)].sample(n, random_state=seed)
    out = {}
    for kind, q in (("answerable", pos), ("impossible", imp)):
        rows, texts = [], []
        for r in q.itertuples():
            row, t = _signals(idx, r.question, settings, None, _ScopeTokens(dfreq))
            rows.append(row)
            texts.append(t)
        out[kind] = {"X": np.array(rows), "text": texts, "gold": [list(r.answers["text"]) for r in q.itertuples()]}
    log(f"  SQuAD 2.0: {len(pos)} answerable + {len(imp)} impossible on {df.title.nunique()} unseen articles")
    return out


def score_squad2(sq, v1_thr: float, v2_model: dict | None, v21: dict, norm_answer) -> dict:
    def prob(m, X, extra):
        z = m["bias"] + m["w_cosine"] * X[:, 0] + m["w_rerank"] * X[:, 1]
        if extra:
            z = z + m["w_sentence"] * X[:, 2] + m["w_unknown_name"] * X[:, 3]
        return 1 / (1 + np.exp(-z))

    Xa, Xi = sq["answerable"]["X"], sq["impossible"]["X"]
    correct = np.array([any(norm_answer(g) in norm_answer(t) for g in gs) for gs, t in
                        zip(sq["answerable"]["gold"], sq["answerable"]["text"])])
    res = {"n": {"answerable": len(Xa), "impossible": len(Xi)}}
    rules = {"v1_cosine": lambda X: X[:, 0] >= v1_thr,
             "v21_sentence": lambda X: prob(v21, X, True) >= v21["threshold"]}
    if v2_model:
        rules["v2_passage"] = lambda X: prob(v2_model, X, False) >= v2_model["threshold"]
    for name, keep in rules.items():
        ka, ki = keep(Xa), keep(Xi)
        res[name] = {"answers_answerable": float(ka.mean()), "correct_and_answered": float((ka & correct).mean()),
                     "wrong_answers": float((ka & ~correct).mean()), "declines_impossible": float((~ki).mean())}
    return res


# ---------------------------------------------------------------- held-out business set
def eval_heldout(log) -> dict:
    """Questions in data/heldout/questions.json over data/samples (14 since 2026-12-16) plus the 5 held-out documents.
    Written before the system was run on them; reported once, as measured."""
    from arabicdoc import agent
    from arabicdoc.service import DocumentLibrary

    spec = json.loads((ROOT / "data/heldout/questions.json").read_text(encoding="utf-8"))
    lib = DocumentLibrary()
    files = [p for p in sorted((ROOT / "data/samples").glob("*")) if p.suffix.lower() != ".md"]
    files += sorted((ROOT / "data/heldout").glob("*_*.*"))
    for p in files:
        lib.add_file(p.name, p.read_bytes())
    hist: list[str] = []
    prev = None
    rows = []
    for item in spec["questions"]:
        if item.get("reset"):
            hist, prev = [], None
        follow = bool(item.get("follow"))
        t0 = time.time()
        r = agent.run(lib, item["q"], history=hist if follow else [], use_llm=False,
                      prev_docs=prev if follow else None)
        a = r.answer
        text = getattr(a, "text", "").replace("٬", ",")
        answered = bool(getattr(a, "answered", False))
        exp = item["any"]
        ok = (not answered) if exp is None else (answered and any(e in text for e in exp))
        rows.append({"question": item["q"], "kind": item["kind"], "expected": " | ".join(exp) if exp else "(decline)",
                     "correct": bool(ok), "answered": answered, "mode": getattr(a, "mode", ""),
                     "answer": text[:200], "seconds": round(time.time() - t0, 2)})
        prev = [c.doc_id for c in a.citations] if getattr(a, "citations", None) else None
        hist.append(item["q"])
    by_kind: dict[str, list[bool]] = {}
    for r in rows:
        by_kind.setdefault(r["kind"], []).append(r["correct"])
    should = [r for r in rows if r["expected"] != "(decline)"]
    out = {"n": len(rows), "documents": len(files), "accuracy": round(float(np.mean([r["correct"] for r in rows])), 3),
           "answerable_correct": round(float(np.mean([r["correct"] for r in should])), 3),
           "declines_correct": round(float(np.mean([r["correct"] for r in rows if r["expected"] == "(decline)"])), 3),
           "by_kind": {k: f"{sum(v)}/{len(v)}" for k, v in by_kind.items()}, "cases": rows,
           "set": spec["note"] + f" [Library at run time: {len(files)} documents.]"}
    log(f"  held-out QA: {sum(r['correct'] for r in rows)}/{len(rows)}  {out['by_kind']}")
    return out
