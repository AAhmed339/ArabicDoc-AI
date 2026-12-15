"""Measure ArabicDoc-AI on public data. Writes reports/metrics.json, reports/calibration.json,
reports/evaluation.md and models/classifier.joblib.

Run after scripts/prepare_eval_data.py, scripts/build_samples.py and scripts/build_business_samples.py:
    python scripts/evaluate.py            # full run (~60-90 min on a 4-core CPU)
    python scripts/evaluate.py --quick    # smaller samples, for a smoke check
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import platform
import re
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arabicdoc.chunking import chunk_document  # noqa: E402
from arabicdoc.classify import LABELS, ZeroShotClassifier  # noqa: E402
from arabicdoc.config import Settings  # noqa: E402
from arabicdoc.embeddings import get_embedder  # noqa: E402
from arabicdoc.index import HybridIndex  # noqa: E402
from arabicdoc.ingest import Document, Page, load_path  # noqa: E402
from arabicdoc.qa import answer_question  # noqa: E402
from arabicdoc.safety import scan_text  # noqa: E402
from arabicdoc.text import normalize_arabic, split_sentences  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
import eval_tasks as et  # noqa: E402

EVAL = ROOT / "data" / "eval"
REPORTS = ROOT / "reports"
SEED = 42
RNG = np.random.default_rng(SEED)
KS = (1, 3, 5, 10)


# ---------------------------------------------------------------- helpers
def boot_ci(values: np.ndarray, fn=np.mean, n: int = 1000) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(values), (n, len(values)))
    stats = np.array([fn(values[i]) for i in idx])
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def norm_answer(t: str) -> str:
    t = normalize_arabic(t.lower())
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\b(the|a|an)\b", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def corpus_docs(df: pd.DataFrame, tag: str) -> tuple[list[Document], dict[str, str]]:
    """One Document per unique context; returns docs and context -> doc_id."""
    ctxs = df["context"].drop_duplicates().tolist()
    ids = {c: f"{tag}{i:05d}" for i, c in enumerate(ctxs)}
    titles = df.drop_duplicates("context").set_index("context")["title"].to_dict()
    docs = [Document(ids[c], str(titles[c]), "txt", [Page(1, c)]) for c in ctxs]
    return docs, ids


def build_index(docs: list[Document], embedder, normalize: bool = True, vectors=None) -> HybridIndex:
    idx = HybridIndex(embedder, normalize=normalize)
    chunks = [c for d in docs for c in chunk_document(d, 900, 1, scan=False)]
    idx.add(chunks, vectors)
    return idx


def ranks_for(idx: HybridIndex, questions: list[str], gold: list[str], qvecs: np.ndarray, mode: str,
              dense_weight: float = 0.5) -> np.ndarray:
    out = np.full(len(questions), np.inf)
    for i, (q, g) in enumerate(zip(questions, gold)):
        seen: list[str] = []
        for h in idx.search(q, k=20, mode=mode, query_vec=qvecs[i], dense_weight=dense_weight):
            if h.chunk.doc_id not in seen:
                seen.append(h.chunk.doc_id)
        if g in seen[:10]:
            out[i] = seen.index(g) + 1
    return out


def summarise_ranks(r: np.ndarray) -> dict:
    res = {f"recall@{k}": float(np.mean(r <= k)) for k in KS}
    rr = np.where(np.isfinite(r), 1.0 / r, 0.0)
    res["mrr@10"] = float(rr.mean())
    lo, hi = boot_ci(rr)
    res["mrr@10_ci95"] = [lo, hi]
    lo, hi = boot_ci((r <= 5).astype(float))
    res["recall@5_ci95"] = [lo, hi]
    return res


def paired_diff(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired bootstrap of MRR difference a - b."""
    ra, rb = (np.where(np.isfinite(x), 1.0 / x, 0.0) for x in (a, b))
    d = ra - rb
    lo, hi = boot_ci(d)
    return {"mrr_diff": float(d.mean()), "ci95": [lo, hi]}


# ---------------------------------------------------------------- sections
WEIGHTS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


def tune_dense_weight(train: pd.DataFrame, embedder, log) -> tuple[float, dict]:
    """Pick the RRF dense weight on ARCD *train* (its own corpus), never on the test sets."""
    docs, ids = corpus_docs(train, "tr")
    idx = build_index(docs, embedder)
    qs, gold = train["question"].tolist(), [ids[c] for c in train["context"]]
    qv = embedder.embed_queries(qs)
    scores = {}
    for w in WEIGHTS:
        r = ranks_for(idx, qs, gold, qv, "hybrid", w)
        scores[w] = float(np.where(np.isfinite(r), 1.0 / r, 0.0).mean())
    best = max(scores, key=scores.get)
    log(f"  fusion weight tuned on ARCD train: {best} (MRR by weight {scores})")
    return best, {str(k): round(v, 4) for k, v in scores.items()}


def eval_retrieval(name, df, tag, embedder, n_q, log, dense_weight=0.5,
                   n_rr: int = 0) -> tuple[dict, HybridIndex, pd.DataFrame, dict]:
    docs, ids = corpus_docs(df, tag)
    t0 = time.time()
    idx = build_index(docs, embedder)
    t_index = time.time() - t0
    q = df.sample(min(n_q, len(df)), random_state=SEED).reset_index(drop=True)
    gold = [ids[c] for c in q["context"]]
    qv = embedder.embed_queries(q["question"].tolist())
    res = {"n_questions": len(q), "n_contexts": len(docs), "n_chunks": len(idx),
           "index_seconds": round(t_index, 1)}
    ranks = {}
    for mode in ("dense", "bm25", "hybrid_equal", "hybrid"):
        w = dense_weight if mode == "hybrid" else 0.5
        ranks[mode] = ranks_for(idx, q["question"].tolist(), gold, qv, mode.replace("_equal", ""), w)
        res[mode] = summarise_ranks(ranks[mode])
        log(f"  {name:6s} {mode:6s} R@1={res[mode]['recall@1']:.3f} R@5={res[mode]['recall@5']:.3f} "
            f"MRR={res[mode]['mrr@10']:.3f}")
    if n_rr:
        s_rr = Settings(dense_weight=dense_weight)
        r_rr, _ = et.rerank_ranks(idx, q.assign(gold=gold), s_rr, n_rr)
        base = ranks["hybrid"][: len(r_rr)]
        res["hybrid_subset"] = summarise_ranks(base)
        res["rerank"] = summarise_ranks(r_rr)
        res["rerank_vs_hybrid"] = paired_diff(r_rr, base)
        res["rerank_n"] = len(r_rr)
        log(f"  {name:6s} rerank (first {len(r_rr)} q) MRR {res['hybrid_subset']['mrr@10']:.3f} -> "
            f"{res['rerank']['mrr@10']:.3f}")
    res["hybrid_vs_dense"] = paired_diff(ranks["hybrid"], ranks["dense"])
    res["hybrid_vs_bm25"] = paired_diff(ranks["hybrid"], ranks["bm25"])
    res["dense_weight"] = dense_weight
    if tag == "ar":  # normalisation ablation for BM25 on Arabic
        raw = build_index(docs, embedder, normalize=False, vectors=idx.vectors)
        r_raw = ranks_for(raw, q["question"].tolist(), gold, qv, "bm25")
        res["bm25_no_normalisation"] = summarise_ranks(r_raw)
        res["normalisation_gain"] = paired_diff(ranks["bm25"], r_raw)
        log(f"  {name:6s} bm25 without Arabic normalisation MRR={res['bm25_no_normalisation']['mrr@10']:.3f}")
    return res, idx, q.assign(gold=gold), ranks


def eval_answers(name, idx, q, settings, n_q, log) -> dict:
    q = q.head(n_q)
    hits, cite_ok, ceiling, lat = [], [], [], []
    for row in q.itertuples():
        golds = [norm_answer(a) for a in row.answers["text"] if a.strip()]
        t0 = time.time()
        ans = answer_question(idx, row.question, settings, use_llm=False)
        lat.append(time.time() - t0)
        text = norm_answer(ans.text)
        hits.append(any(g and g in text for g in golds))
        cite_ok.append(bool(ans.citations) and ans.citations[0].doc_id == row.gold)
        ev = norm_answer(" ".join(h.chunk.text for h in ans.evidence))
        ceiling.append(any(g and g in ev for g in golds))
    hits, cite_ok, ceiling = map(np.array, (hits, cite_ok, ceiling))
    res = {"n": len(q), "answer_contains_gold": float(hits.mean()), "answer_contains_gold_ci95": boot_ci(hits * 1.0),
           "first_citation_is_gold_passage": float(cite_ok.mean()),
           "gold_in_retrieved_context": float(ceiling.mean()),
           "median_latency_s": float(np.median(lat)), "p95_latency_s": float(np.percentile(lat, 95))}
    log(f"  {name:6s} answer hit={res['answer_contains_gold']:.3f} citation={res['first_citation_is_gold_passage']:.3f}"
        f" ceiling={res['gold_in_retrieved_context']:.3f} p50={res['median_latency_s']:.2f}s")
    return res


def confidences(idx: HybridIndex, questions: list[str], embedder, w: float) -> np.ndarray:
    qv = embedder.embed_queries(questions)
    return np.array([max((h.dense for h in idx.search(q, k=5, query_vec=qv[i], dense_weight=w)), default=0.0)
                     for i, q in enumerate(questions)])


def eval_abstention(embedder, arcd_val, arcd_train, squad, n_q, log, w: float = 0.5, with_ce: bool = False) -> dict:
    """In-corpus vs out-of-corpus questions. Thresholds chosen on a calibration half, reported on the other.
    v1 signal: best passage cosine. v2 adds the best cross-encoder logit (answer only if both pass)."""
    # Arabic: corpus = ARCD validation contexts; unanswerable = ARCD train questions on titles absent from it.
    ar_docs, _ = corpus_docs(arcd_val, "ar")
    ar_idx = build_index(ar_docs, embedder)
    ar_in = arcd_val.sample(min(n_q, len(arcd_val)), random_state=SEED)["question"].tolist()
    out = arcd_train.loc[~arcd_train.title.isin(set(arcd_val.title))]
    ar_out = out.sample(min(n_q, len(out)), random_state=SEED)["question"].tolist()
    # English: split SQuAD titles in two; corpus = half A, unanswerable = questions on half B.
    titles = sorted(squad.title.unique())
    np.random.default_rng(SEED).shuffle(titles)
    a_titles = set(titles[: len(titles) // 2])
    sq_a, sq_b = squad[squad.title.isin(a_titles)], squad[~squad.title.isin(a_titles)]
    en_idx = build_index(corpus_docs(sq_a, "ea")[0], embedder)
    en_in = sq_a.sample(min(n_q, len(sq_a)), random_state=SEED)["question"].tolist()
    en_out = sq_b.sample(min(n_q, len(sq_b)), random_state=SEED)["question"].tolist()
    s_ce = Settings(dense_weight=w)
    data = {}
    for lang, idx, qin, qout in (("ar", ar_idx, ar_in, ar_out), ("en", en_idx, en_in, en_out)):
        c = np.r_[confidences(idx, qin, embedder, w), confidences(idx, qout, embedder, w)]
        ce = np.r_[et.ce_top(idx, qin, s_ce), et.ce_top(idx, qout, s_ce)] if with_ce else None
        y = np.r_[np.ones(len(qin)), np.zeros(len(qout))]
        cal, test = train_test_split(np.arange(len(y)), test_size=0.5, stratify=y, random_state=SEED)
        data[lang] = (y, c, ce, cal, test)
    y_cal = np.concatenate([data[k][0][data[k][3]] for k in data])
    c_cal = np.concatenate([data[k][1][data[k][3]] for k in data])

    def bal(pred_answer, y):
        return ((pred_answer[y == 1]).mean() + (~pred_answer[y == 0]).mean()) / 2

    grid = np.unique(np.round(c_cal, 3))
    thr = float(grid[int(np.argmax([bal(c_cal >= t, y_cal) for t in grid]))])
    res = {"threshold": thr, "selection": "max balanced accuracy on the calibration half (AR+EN pooled)",
           "n_per_side": n_q}
    if with_ce:
        # v2: logistic regression on (cosine, cross-encoder logit), fitted on the calibration half only;
        # the probability cut-off is chosen there by balanced accuracy.
        e_cal = np.concatenate([data[k][2][data[k][3]] for k in data])
        lr = LogisticRegression(class_weight="balanced").fit(np.c_[c_cal, e_cal], y_cal)
        p_cal = lr.predict_proba(np.c_[c_cal, e_cal])[:, 1]
        grid_p = np.unique(np.round(p_cal, 3))
        p_thr = float(grid_p[int(np.argmax([bal(p_cal >= t, y_cal) for t in grid_p]))])
        res["v2_model"] = {"w_cosine": float(lr.coef_[0][0]), "w_rerank": float(lr.coef_[0][1]),
                           "bias": float(lr.intercept_[0]), "threshold": p_thr}
    for lang, (y, c, ce, _cal, test) in data.items():
        yt, ct = y[test], c[test]
        res[lang] = {"n_answerable_test": int(yt.sum()), "n_unanswerable_test": int((1 - yt).sum()),
                     "auroc": float(roc_auc_score(yt, ct)),
                     "answer_rate_on_answerable": float((ct[yt == 1] >= thr).mean()),
                     "abstain_rate_on_unanswerable": float((ct[yt == 0] < thr).mean())}
        if with_ce:
            et_ = ce[test]
            pt = lr.predict_proba(np.c_[ct, et_])[:, 1]
            ok = pt >= p_thr
            res[lang]["v2"] = {"auroc_ce": float(roc_auc_score(yt, et_)), "auroc_combined": float(roc_auc_score(yt, pt)),
                               "answer_rate_on_answerable": float(ok[yt == 1].mean()),
                               "abstain_rate_on_unanswerable": float((~ok[yt == 0]).mean())}
        log(f"  abstain {lang}: AUROC={res[lang]['auroc']:.3f} answer-rate={res[lang]['answer_rate_on_answerable']:.3f}"
            f" abstain-rate={res[lang]['abstain_rate_on_unanswerable']:.3f} (thr={thr:.3f})"
            + (f" | v2 {res[lang]['v2']}" if with_ce else ""))
    return res


def eval_classification(embedder, log) -> dict:
    df = pd.read_parquet(EVAL / "sanad_sample.parquet")
    df["text"] = df["article"].str.slice(0, 2000)
    tr, te = train_test_split(df, test_size=0.5, stratify=df["category"], random_state=SEED)
    labels = sorted(LABELS)
    res: dict = {"n_train": len(tr), "n_test": len(te), "labels": labels}
    maj = tr["category"].mode()[0]
    res["majority"] = {"accuracy": float((te["category"] == maj).mean()),
                       "macro_f1": float(f1_score(te["category"], [maj] * len(te), average="macro"))}
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    tfidf = GridSearchCV(make_pipeline(TfidfVectorizer(preprocessor=lambda t: normalize_arabic(t.lower()),
                                                       ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                                       LogisticRegression(max_iter=2000)),
                         {"logisticregression__C": [1, 10, 100]}, cv=cv, scoring="f1_macro")
    tfidf.fit(tr["text"], tr["category"])
    preds = {"tfidf_lr": tfidf.predict(te["text"])}
    Xtr = embedder.embed_passages(tr["text"].tolist())
    Xte = embedder.embed_passages(te["text"].tolist())
    zs = ZeroShotClassifier(embedder)
    preds["zero_shot"] = np.array(zs.labels)[zs.predict_proba(Xte).argmax(1)]
    emb = GridSearchCV(LogisticRegression(max_iter=3000), {"C": [0.1, 1, 10, 100]}, cv=cv, scoring="f1_macro")
    emb.fit(Xtr, tr["category"])
    preds["e5_lr"] = emb.predict(Xte)
    y = te["category"].to_numpy()
    for k, p in preds.items():
        correct = (p == y).astype(float)
        res[k] = {"accuracy": float(correct.mean()), "accuracy_ci95": boot_ci(correct),
                  "macro_f1": float(f1_score(y, p, average="macro")),
                  "per_class_f1": dict(zip(labels, f1_score(y, p, average=None, labels=labels).round(3).tolist()))}
        log(f"  classify {k:9s} acc={res[k]['accuracy']:.3f} macroF1={res[k]['macro_f1']:.3f}")
    res["tfidf_lr"]["best_C"] = tfidf.best_params_["logisticregression__C"]
    res["e5_lr"]["best_C"] = emb.best_params_["C"]
    res["e5_lr"]["confusion_matrix"] = confusion_matrix(y, preds["e5_lr"], labels=labels).tolist()
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"model": emb.best_estimator_, "labels": labels, "embedder": embedder.name,
                 "trained_on": "SANAD (CC BY 4.0) stratified sample, 700 articles", "seed": SEED},
                ROOT / "models" / "classifier.joblib")
    return res


def eval_safety(frames: list[pd.DataFrame], log) -> dict:
    attacks = json.loads((ROOT / "data/safety_eval/attacks.json").read_text("utf-8"))
    negs = json.loads((ROOT / "data/safety_eval/hard_negatives.json").read_text("utf-8"))
    res: dict = {}
    for lang in ("ar", "en"):
        det = [scan_text(t).flagged for t in attacks[lang]]
        fp = [scan_text(t).flagged for t in negs[lang]]
        res[lang] = {"attacks": len(det), "detection_rate": float(np.mean(det)),
                     "missed": [t for t, d in zip(attacks[lang], det) if not d],
                     "hard_negatives": len(fp), "hard_negative_fp_rate": float(np.mean(fp))}
    real = [s for f in frames for c in f["context"].drop_duplicates() for s in split_sentences(c)]
    flagged = [s for s in real if scan_text(s).flagged]
    res["real_sentences"] = len(real)
    res["real_sentence_fp_rate"] = len(flagged) / len(real)
    res["real_sentence_fp_examples"] = flagged[:5]
    log(f"  safety: AR det={res['ar']['detection_rate']:.2f} EN det={res['en']['detection_rate']:.2f} "
        f"real-text FP={res['real_sentence_fp_rate']:.4f} on {len(real)} sentences")
    return res


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def eval_ocr(arcd: pd.DataFrame, log) -> dict:
    """Character error rate of OCR on the generated sample PDFs vs the source text."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_samples as bs

    def squash(t: str) -> str:
        return re.sub(r"[^\w]", "", normalize_arabic(t))

    res = {}
    cases = {"scanned_arabic.pdf": [bs.AR_SCAN_TITLE], "arabic_topics.pdf": bs.AR_PDF_TITLES}
    for fname, titles in cases.items():
        t0 = time.time()
        doc = load_path(ROOT / "data/samples" / fname)
        secs = time.time() - t0
        ref = squash(" ".join(t + " " + " ".join(bs.contexts(arcd, t)) for t in titles))
        hyp = squash(doc.text)
        cer = levenshtein(hyp, ref) / max(1, len(ref))
        res[fname] = {"pages": len(doc.pages), "ocr_pages": sum(p.ocr for p in doc.pages), "cer": round(cer, 4),
                      "seconds": round(secs, 1), "warnings": doc.warnings}
        log(f"  ocr {fname}: CER={cer:.3f} pages={len(doc.pages)} ocr_pages={res[fname]['ocr_pages']} {secs:.1f}s")
    return res


# ---------------------------------------------------------------- report
def _v1() -> dict:
    path = REPORTS / "v1" / "metrics.json"
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


def _f(x, pct: bool = False) -> str:
    if x is None:
        return "-"
    return f"{x:.1%}" if pct else f"{x:.3f}"


def summary_table(m: dict) -> list[dict]:
    """Old vs new on the same test definitions. v1 = release 1.0.0 (reports/v1/metrics.json)."""
    v1 = _v1()
    r, a, ab = m["retrieval"], m["answers"], m["abstention"]
    g = lambda d, *ks: _get(d, ks)  # noqa: E731
    rows = [
        ("ARCD retrieval MRR@10 (hybrid)", g(v1, "retrieval", "arcd", "hybrid", "mrr@10"), r["arcd"]["hybrid"]["mrr@10"],
         f"ARCD validation, {r['arcd']['n_questions']} questions"),
        ("ARCD retrieval MRR@10 (+ cross-encoder)", r["arcd"]["hybrid_subset"]["mrr@10"], r["arcd"]["rerank"]["mrr@10"],
         f"first {r['arcd']['rerank_n']} ARCD questions; v1 column = hybrid on the same questions"),
        ("SQuAD retrieval MRR@10 (+ cross-encoder)", r["squad"]["hybrid_subset"]["mrr@10"], r["squad"]["rerank"]["mrr@10"],
         f"first {r['squad']['rerank_n']} SQuAD questions; v1 column = hybrid"),
        ("ARCD answer contains gold", a["v1"]["arcd"]["answer_contains_gold"], a["v2"]["arcd"]["answer_contains_gold"],
         f"{a['v2']['arcd']['n']} ARCD questions, same questions for both"),
        ("SQuAD answer contains gold", a["v1"]["squad"]["answer_contains_gold"], a["v2"]["squad"]["answer_contains_gold"],
         f"{a['v2']['squad']['n']} SQuAD questions"),
        ("Median answer latency, SQuAD (s)", a["v1"]["squad"]["median_latency_s"], a["v2"]["squad"]["median_latency_s"],
         "per question on CPU, index already built"),
        ("Abstains on unanswerable (AR)", ab["ar"]["abstain_rate_on_unanswerable"], ab["ar"]["v2"]["abstain_rate_on_unanswerable"],
         "held-out half; v1 = cosine only, v2 = cosine + cross-encoder"),
        ("Answers when answerable (AR)", ab["ar"]["answer_rate_on_answerable"], ab["ar"]["v2"]["answer_rate_on_answerable"], "same"),
        ("Abstains on unanswerable (EN)", ab["en"]["abstain_rate_on_unanswerable"], ab["en"]["v2"]["abstain_rate_on_unanswerable"], "same"),
        ("Answers when answerable (EN)", ab["en"]["answer_rate_on_answerable"], ab["en"]["v2"]["answer_rate_on_answerable"], "same"),
        ("Topic classification macro-F1", g(v1, "classification", "e5_lr", "macro_f1"), m["classification"]["e5_lr"]["macro_f1"],
         "SANAD 7 classes, 700 test articles"),
        ("OCR CER, scanned Arabic PDF", g(v1, "ocr", "scanned_arabic.pdf", "cer"), m["ocr"]["scanned_arabic.pdf"]["cer"],
         "letters only, lower is better"),
        ("Entities F1 (template set)", None, m["entities"]["overall"]["f1"], m["entities"]["set"]),
        ("Comparison: modified clause found", None, m["comparison"]["recall"]["modified"], m["comparison"]["set"]),
        ("Translation ar→en BLEU / chrF", None, f"{m['translation']['ar-en']['bleu']} / {m['translation']['ar-en']['chrf']}",
         m["translation"]["dataset"]),
        ("Translation en→ar BLEU / chrF", None, f"{m['translation']['en-ar']['bleu']} / {m['translation']['en-ar']['chrf']}",
         m["translation"]["dataset"]),
        ("Table questions exact match", None, m["tables"]["exact_match"], f"{m['tables']['n']} hand-written questions"),
        ("Router accuracy", None, m["router"]["accuracy"], f"{m['router']['n']} hand-written questions"),
        ("Business documents QA", None, m["business_qa"]["accuracy"], f"{m['business_qa']['n']} hand-written questions"),
    ]
    if "heldout_qa" in m:
        h = m["heldout_qa"]
        rows.append(("Held-out business QA (new documents)", None, h["accuracy"],
                     f"{h['n']} questions over {h['documents']} documents; first run 28/32 was independent, later runs are not"))
    v21 = m.get("abstention_v21", {})
    for lang in ("ar", "en"):
        if lang in v21:
            x = v21[lang]
            rows.append((f"Declines when the answer paragraph is missing ({lang.upper()})", x["v1_cosine"]["declines_hard"],
                         x["v21_sentence"]["declines_hard"], "hard negatives, test half; v1 column = v1 cosine rule"))
            rows.append((f"Answered and correct, answerable ({lang.upper()}, strict policy)", x["v1_cosine"]["correct_and_answered"],
                         x["v21_sentence"]["correct_and_answered"],
                         f"same test half; balanced policy: {x['v2_passage']['correct_and_answered']:.3f}"))
    if "squad2" in v21:
        x = v21["squad2"]
        rows.append(("SQuAD 2.0 unanswerable declined", x["v1_cosine"]["declines_impossible"],
                     x["v21_sentence"]["declines_impossible"], f"{x['n']['answerable']} answerable + {x['n']['impossible']} unanswerable, unseen articles"))
    out = []
    for name, old, new, note in rows:
        out.append({"metric": name, "v1": old if isinstance(old, str) else (None if old is None else round(old, 3)),
                    "v2": new if isinstance(new, str) else round(new, 3), "test set": note})
    return out


def _get(d: dict, ks: tuple):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def write_markdown(m: dict) -> None:
    r, a, ab, c, s, o = (m[k] for k in ("retrieval", "answers", "abstention", "classification", "safety", "ocr"))
    L = ["# Evaluation report", "",
         f"Generated by `scripts/evaluate.py` on {m['meta']['date']} (seed {SEED}, embedder `{m['meta']['embedder']}`, "
         f"CPU with {m['meta'].get('cpu_threads', '?')} ONNX threads, Python {m['meta']['python']}). Every number below "
         "is produced by that script; rerun it to reproduce. Release 1.0.0 numbers are kept in `reports/v1/`.", "",
         "## 0. Version 1 vs version 2", "",
         "| Metric | v1 | v2 | Test set |", "|---|---|---|---|"]
    for row in m["summary_table"]:
        L.append(f"| {row['metric']} | {'-' if row['v1'] is None else row['v1']} | {row['v2']} | {row['test set']} |")
    L += ["", "A dash means the feature did not exist in v1. v1 used the PyTorch E5 model; v2 uses the same model "
          "exported to int8 ONNX (no PyTorch), plus the cross-encoder reranker.", "",
          "## 1. Retrieval", "",
          "Each context paragraph is one document; a question is a hit if its own paragraph is retrieved.", "",
          "| Dataset | Method | Recall@1 | Recall@3 | Recall@5 | MRR@10 (95% CI) |", "|---|---|---|---|---|---|"]
    for ds in ("arcd", "squad"):
        for mode in ("dense", "bm25", "hybrid_equal", "hybrid", "hybrid_subset", "rerank"):
            x = r[ds][mode]
            label = {"hybrid_equal": "hybrid, equal RRF", "hybrid": f"hybrid, tuned RRF (w={r[ds]['dense_weight']})",
                     "hybrid_subset": f"hybrid, first {r[ds]['rerank_n']} q",
                     "rerank": f"hybrid + cross-encoder, first {r[ds]['rerank_n']} q"}
            L.append(f"| {ds.upper()} ({r[ds]['n_questions']} q / {r[ds]['n_contexts']} paragraphs) | {label.get(mode, mode)} | "
                     f"{x['recall@1']:.3f} | {x['recall@3']:.3f} | {x['recall@5']:.3f} | {x['mrr@10']:.3f} "
                     f"({x['mrr@10_ci95'][0]:.3f}-{x['mrr@10_ci95'][1]:.3f}) |")
    for mode in ("dense", "hybrid"):
        x = r["hashing"][mode]
        L.append(f"| ARCD | offline fallback: hashing char n-grams, {mode} | {x['recall@1']:.3f} | {x['recall@3']:.3f} | "
                 f"{x['recall@5']:.3f} | {x['mrr@10']:.3f} |")
    L += ["", "The RRF dense weight was chosen on ARCD **train** (a separate set of articles) from "
          f"{list(WEIGHTS)}: MRR by weight {r['fusion_tuning_arcd_train']}. The test sets were not used for this choice. "
          "The cross-encoder reorders the top 20 hybrid candidates; it is measured on a subset because it costs "
          "about a second per question on CPU.", "",
          "Paired bootstrap of the MRR difference:", ""]
    for ds in ("arcd", "squad"):
        for k in ("hybrid_vs_dense", "hybrid_vs_bm25", "rerank_vs_hybrid"):
            d = r[ds][k]
            L.append(f"- {ds.upper()} {k.replace('_', ' ')}: {d['mrr_diff']:+.3f} (95% CI {d['ci95'][0]:+.3f} to "
                     f"{d['ci95'][1]:+.3f})")
    g = r["arcd"]["normalisation_gain"]
    L += [f"- ARCD BM25 with vs without Arabic normalisation: {g['mrr_diff']:+.3f} MRR "
          f"(95% CI {g['ci95'][0]:+.3f} to {g['ci95'][1]:+.3f})", "",
          "## 2. Extractive answers", "",
          "`answer contains gold` = the normalised gold answer span appears in the returned sentences. "
          "`ceiling` = the gold span appears anywhere in the retrieved passages. v1 settings: no reranking, "
          "sentence chosen by E5 cosine. v2 settings: cross-encoder reranking, sentence chosen by the cross-encoder "
          "with a small boost for the expected answer type (amount, date, duration).", "",
          "| Settings | Dataset | n | Answer contains gold (95% CI) | First citation = gold paragraph | Ceiling | p50 / p95 latency |",
          "|---|---|---|---|---|---|---|"]
    for tag in ("v1", "v2"):
        for ds in ("arcd", "squad"):
            x = a[tag][ds]
            L.append(f"| {tag} | {ds.upper()} | {x['n']} | {x['answer_contains_gold']:.3f} ({x['answer_contains_gold_ci95'][0]:.3f}-"
                     f"{x['answer_contains_gold_ci95'][1]:.3f}) | {x['first_citation_is_gold_passage']:.3f} | "
                     f"{x['gold_in_retrieved_context']:.3f} | {x['median_latency_s']:.2f}s / {x['p95_latency_s']:.2f}s |")
    L += ["", "The accuracy gain costs latency: the cross-encoder reads every candidate passage and sentence.",
          "", "## 3. Abstention (hallucination control)", "",
          "Unanswerable questions are real questions about topics that are not in the indexed documents. "
          "Thresholds are chosen on a calibration half (max balanced accuracy, AR+EN pooled) and reported on the "
          f"other half ({ab['n_per_side']} answerable + {ab['n_per_side']} unanswerable questions per language before the split).", "",
          f"- v1: answer only if the best passage cosine ≥ **{ab['threshold']:.3f}**.",
          f"- v2: answer only if a logistic model of the two signals gives p ≥ **{ab['v2_model']['threshold']:.3f}** "
          f"(weights: cosine {ab['v2_model']['w_cosine']:.2f}, cross-encoder logit {ab['v2_model']['w_rerank']:.2f}, "
          f"bias {ab['v2_model']['bias']:.2f}; fitted on the calibration half).", "",
          "| Language | Rule | AUROC | Answers when answerable | Abstains when unanswerable | n test (ans / unans) |",
          "|---|---|---|---|---|---|"]
    for lang in ("ar", "en"):
        x = ab[lang]
        L.append(f"| {lang.upper()} | v1 cosine | {x['auroc']:.3f} | {x['answer_rate_on_answerable']:.3f} | "
                 f"{x['abstain_rate_on_unanswerable']:.3f} | {x['n_answerable_test']} / {x['n_unanswerable_test']} |")
        v = x["v2"]
        L.append(f"| {lang.upper()} | v2 cosine + cross-encoder | {v['auroc_combined']:.3f} (cross-encoder alone {v['auroc_ce']:.3f}) | "
                 f"{v['answer_rate_on_answerable']:.3f} | {v['abstain_rate_on_unanswerable']:.3f} | same |")
    if "abstention_hashing" in m:
        h = m["abstention_hashing"]
        L += ["", f"With the offline hashing embedder the confidence signal is weak (AUROC AR "
              f"{h['ar']['auroc']:.2f}, EN {h['en']['auroc']:.2f}), so that fallback is for tests and offline demos only."]
    v21 = m.get("abstention_v21")
    if v21:
        mo = v21["model"]
        L += ["", "### 3b. Abstention v2.1: harder negatives and an external benchmark", "",
              "The questions above that should be declined are about topics absent from the index, which is the easy "
              "case. v2.1 adds **hard negatives**: real questions whose own paragraph was removed from the index while "
              "the rest of the article stays, so the retrieved text is on topic but does not contain the answer "
              "(questions whose answer string still appears elsewhere were dropped). The v2.1 model scores the "
              "sentence actually chosen, not only the passage: inputs are " + ", ".join(
                  f"{f} ({mo['w_rerank' if f == 'passage' else 'w_' + f]:+.2f})" for f in mo["features"]) + f", bias {mo['bias']:+.2f}, threshold "
              f"{mo['threshold']:.3f}; fitted on a calibration half (AR+EN pooled, balanced) and reported on the "
              f"other half ({v21['n_per_group']} questions per group and language before the split).", "",
              "| Language | Rule | Answers when answerable | Answered and correct | Declines off-topic | Declines hard negatives | AUROC |",
              "|---|---|---|---|---|---|---|"]
        names = {"v1_cosine": "v1 cosine", "v2_passage": "v2 cosine + passage score", "v21_sentence": "v2.1 sentence-level"}
        for lang in ("ar", "en"):
            for k, nm in names.items():
                x = v21[lang][k]
                L.append(f"| {lang.upper()} | {nm} | {x['answers_answerable']:.3f} | {x['correct_and_answered']:.3f} | "
                         f"{x['declines_easy']:.3f} | {x['declines_hard']:.3f} | {x['auroc']:.3f} |")
        if "squad2" in v21:
            q = v21["squad2"]
            L += ["", f"**SQuAD 2.0** (external; {q['n']['answerable']} answerable and {q['n']['impossible']} unanswerable questions; articles never used for calibration; each article indexed "
                  "on its own, as a user would upload one document):", "",
                  "| Rule | Answers answerable | Answered and correct | Declines unanswerable |", "|---|---|---|---|"]
            for k, nm in names.items():
                x = q[k]
                L.append(f"| {nm} | {x['answers_answerable']:.3f} | {x['correct_and_answered']:.3f} | "
                         f"{x['declines_impossible']:.3f} |")
        L += ["", "Reading: v2.1 declines far more questions whose answer is absent, at the cost of fewer answered "
              "questions (it also declines some answerable ones it would have got right). The default policy was set "
              "by a rule fixed before this run: strict is the default if, on the test half, its average gain in "
              "declined hard negatives is larger than its average loss in correct answers (AR and EN). The app has "
              "a switch to the balanced (v2) policy. In this fit the passage score and the unknown-name flag add "
              "almost nothing once the chosen-sentence score is known (the unknown-name weight is even slightly "
              "positive), so they are kept only as reported inputs."]
    L += ["", "## 4. Topic classification (SANAD, Arabic news, 7 classes)", "",
          f"Stratified 50/50 split of a {c['n_train'] + c['n_test']}-article sample; hyper-parameters by 5-fold CV on "
          "the training half only.", "",
          "| Method | Accuracy (95% CI) | Macro-F1 |", "|---|---|---|",
          f"| Majority class | {c['majority']['accuracy']:.3f} | {c['majority']['macro_f1']:.3f} |"]
    names = {"tfidf_lr": "TF-IDF + logistic regression", "zero_shot": "Zero-shot (E5 + label descriptions)",
             "e5_lr": "E5 embeddings + logistic regression (shipped)"}
    for k, nm in names.items():
        x = c[k]
        L.append(f"| {nm} | {x['accuracy']:.3f} ({x['accuracy_ci95'][0]:.3f}-{x['accuracy_ci95'][1]:.3f}) | "
                 f"{x['macro_f1']:.3f} |")
    L += ["", "Per-class F1 (shipped model): " + ", ".join(f"{k} {v:.2f}" for k, v in c["e5_lr"]["per_class_f1"].items()),
          "", "## 5. Prompt-injection scanner", "",
          "| Set | Result |", "|---|---|",
          f"| Arabic attacks (held-out, synthetic) | {s['ar']['detection_rate']:.0%} detected ({s['ar']['attacks']}) |",
          f"| English attacks (held-out, synthetic) | {s['en']['detection_rate']:.0%} detected ({s['en']['attacks']}) |",
          f"| Hard negatives AR / EN | {s['ar']['hard_negative_fp_rate']:.0%} / {s['en']['hard_negative_fp_rate']:.0%} flagged |",
          f"| Real Wikipedia sentences | {s['real_sentence_fp_rate']:.2%} flagged of {s['real_sentences']:,} |", "",
          "Missed attacks are mostly indirect requests addressed to \"the AI\" without override verbs. "
          "The scanner is only the first layer: in extractive mode the system never executes text.", "",
          "## 6. OCR (Tesseract 5, script-adaptive)", "",
          "| File | Pages | OCR pages | Character error rate | Time |", "|---|---|---|---|---|"]
    for f, x in o.items():
        L.append(f"| {f} | {x['pages']} | {x['ocr_pages']} | {x['cer']:.1%} | {x['seconds']}s |")
    L += ["", "CER is measured on normalised letters only (no diacritics, punctuation or spaces).", ""]
    e, cp, tr, tb, ro, bq, rs = (m[k] for k in ("entities", "comparison", "translation", "tables", "router",
                                                 "business_qa", "resources"))
    L += ["## 7. Entity extraction", "", f"Test set: {e['set']}, {e['n_texts']} texts. It checks the rules "
          "(formats, checksums, distractor numbers); it does not measure real-world variety.", "",
          "| Type | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
    for t, x in e["per_type"].items():
        L.append(f"| {t} | {x['precision']:.3f} | {x['recall']:.3f} | {x['f1']:.3f} | {x['support']} |")
    L += [f"| **All** | {e['overall']['precision']:.3f} | {e['overall']['recall']:.3f} | {e['overall']['f1']:.3f} | |", "",
          "Organisation and person names are not in this table: there is no labelled Arabic set for them here, "
          "so they are shown in the app for human review before export.", "",
          "## 8. Document comparison", "",
          f"{cp['n_variants']} variants of `{cp['base']}`; {cp['set']}.", "",
          "| Planted edit | Found |", "|---|---|"]
    for k, v in cp["recall"].items():
        L.append(f"| {k} | {v:.1%} |")
    L += [f"| spurious changes per comparison | {cp['spurious_changes_per_comparison']} |", "",
          "## 9. Translation (OPUS-MT, int8 ONNX, greedy decoding)", "", f"{tr['dataset']}. {tr['note']}", "",
          "| Direction | BLEU | chrF | ms / sentence |", "|---|---|---|---|"]
    for k in ("ar-en", "en-ar"):
        L.append(f"| {k} | {tr[k]['bleu']} | {tr[k]['chrf']} | {tr[k]['ms_per_sentence']} |")
    L += ["", "## 10. Table questions and routing", "",
          f"- Table questions: {tb['exact_match']:.0%} exact match on {tb['n']} {tb['set']}; pandas and DuckDB "
          f"agreed on {tb['pandas_duckdb_agreement']:.0%}.",
          f"- Router: {ro['accuracy']:.1%} on {ro['n']} questions ({ro['set']}). Errors: "
          + ("; ".join(f"\"{x['question']}\" → {x['got']} (expected {x['expected']})" for x in ro["errors"]) or "none") + ".",
          "", "## 11. Business documents (end-to-end)", "",
          f"{bq['set']}. {sum(x['correct'] for x in bq['cases'])}/{bq['n']} correct.", "",
          "| Question | Expected | Correct | Answer (start) |", "|---|---|---|---|"]
    for x in bq["cases"]:
        ans = x["answer"][:90].replace("|", "/").replace("\n", " ")
        L.append(f"| {x['question']} | {x['expected']} | {'yes' if x['correct'] else 'no'} | {ans} |")
    if "heldout_qa" in m:
        h = m["heldout_qa"]
        L += ["", "### 11b. Held-out business set", "",
              f"{h['set']} {sum(x['correct'] for x in h['cases'])}/{h['n']} correct; answerable "
              f"{h['answerable_correct']:.0%}, declines {h['declines_correct']:.0%}. By kind: "
              + ", ".join(f"{k} {v}" for k, v in h["by_kind"].items()) + ".", "",
              "| Question | Kind | Expected | Correct | Mode | Answer (start) |", "|---|---|---|---|---|---|"]
        for x in h["cases"]:
            ans = x["answer"][:90].replace("|", "/").replace("\n", " ")
            L.append(f"| {x['question']} | {x['kind']} | {x['expected'].replace('|', 'or')} | {'yes' if x['correct'] else 'no'} | "
                     f"{x['mode']} | {ans} |")
    if "heldout_after_fixes" in m:
        h = m["heldout_after_fixes"]
        L += ["", h["note"], "", "| Answer policy | Correct | Errors |", "|---|---|---|"]
        for k in ("strict", "balanced"):
            x = h[k]
            errs = "; ".join(f"{e['question']} ({e['kind']}, {e['mode']})" for e in x["errors"]) or "none"
            L.append(f"| {k} | {x['correct']}/{x['n']} | {errs} |")
    L += ["", "## 12. Resources (fresh process)", "", "| Measure | Value |", "|---|---|"]
    for k, v in rs.items():
        L.append(f"| {k} | {v} |")
    L += ["", "## Not measured", "",
          "- Summary and brief quality: no reference summaries exist for user documents; summaries are extractive and page-cited.",
          "- Contract risk flags: checked on the bundled samples only; no labelled contract set.",
          "- Generative (LLM) answers: optional and off by default; no hosted LLM was used.",
          "- Knowledge-map relations: co-occurrence only, not relation extraction.", ""]
    (REPORTS / "evaluation.md").write_text("\n".join(L), encoding="utf-8")


def run_abstention_v21(emb, arcd_val, arcd_train, squad, n: int, w: float, v1_thr: float, v2_model, log) -> dict:
    """v2.1 abstention: signals after sentence selection, hard negatives (answer paragraph removed),
    fitted on a calibration half; SQuAD 2.0 on unseen articles as an external check."""
    st = Settings(abstain_threshold=0.0, dense_weight=w, rerank="1", answer_selector="ce")
    data = {}
    ar_docs, ar_ids = corpus_docs(arcd_val, "ar")
    out = arcd_train.loc[~arcd_train.title.isin(set(arcd_val.title))]
    sets = et.abstention_sets(ar_docs, ar_ids, arcd_val, out, n, SEED, norm_answer)
    data["ar"] = et.eval_abstention_v21(build_index(ar_docs, emb), sets[:3], sets[3], st, log, "ar")
    titles = sorted(squad.title.unique())
    np.random.default_rng(SEED).shuffle(titles)
    a_titles = set(titles[: len(titles) // 2])
    sq_a, sq_b = squad[squad.title.isin(a_titles)], squad[~squad.title.isin(a_titles)]
    en_docs, en_ids = corpus_docs(sq_a, "ea")
    sets = et.abstention_sets(en_docs, en_ids, sq_a, sq_b, n, SEED, norm_answer)
    data["en"] = et.eval_abstention_v21(build_index(en_docs, emb), sets[:3], sets[3], st, log, "en")
    if os.environ.get("ARABICDOC_DUMP_SIGNALS"):  # development: refit without recomputing the signals
        Path(os.environ["ARABICDOC_DUMP_SIGNALS"]).write_bytes(pickle.dumps(data))
    model, res = et.fit_abstention_v21(data, v1_thr, v2_model, norm_answer, SEED)
    for lang in ("ar", "en"):
        for rule, r in res[lang].items():
            if rule != "n_test":
                log(f"  {lang} {rule:13s} answers={r['answers_answerable']:.3f} correct={r['correct_and_answered']:.3f} "
                    f"declines easy={r['declines_easy']:.3f} hard={r['declines_hard']:.3f} AUROC={r['auroc']:.3f}")
    sq2_path = EVAL / "squad_v2_val.parquet"
    if sq2_path.exists():
        sq2 = et.eval_squad2(corpus_docs, lambda d: build_index(d, emb), pd.read_parquet(sq2_path),
                             set(titles[len(titles) // 2:]), n, st, SEED, norm_answer, log)
        if os.environ.get("ARABICDOC_DUMP_SIGNALS"):
            Path(os.environ["ARABICDOC_DUMP_SIGNALS"] + ".squad2").write_bytes(pickle.dumps(sq2))
        res["squad2"] = et.score_squad2(sq2, v1_thr, v2_model, model, norm_answer)
        for rule, r in res["squad2"].items():
            if rule != "n":
                log(f"  SQuAD2 {rule:13s} answers={r['answers_answerable']:.3f} correct={r['correct_and_answered']:.3f}"
                    f" declines impossible={r['declines_impossible']:.3f}")
    res["n_per_group"] = n
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--report-only", action="store_true", help="rebuild evaluation.md from metrics.json")
    ap.add_argument("--section", choices=["abstention21", "heldout", "business"], help="run one section with the stored calibration "
                    "and print it (development; writes nothing to reports/)")
    args = ap.parse_args()
    if args.section == "abstention21":
        from arabicdoc.qa import _calibration

        emb = get_embedder("e5")
        cal = _calibration()[emb.name]
        res = run_abstention_v21(emb, pd.read_parquet(EVAL / "arcd_val.parquet"),
                                 pd.read_parquet(EVAL / "arcd_train.parquet"), pd.read_parquet(EVAL / "squad_val.parquet"),
                                 60 if args.quick else 150, cal["dense_weight"], cal["threshold"], cal.get("abstain_model"), print)
        print(json.dumps(res, indent=1, default=float))
        return 0
    if args.section in ("heldout", "business"):
        res = et.eval_heldout(print) if args.section == "heldout" else et.eval_business_qa(print)
        print(json.dumps(res, ensure_ascii=False, indent=1))
        return 0
    if args.report_only:
        write_markdown(json.loads((REPORTS / "metrics.json").read_text("utf-8")))
        return 0
    # questions: SQuAD retrieval, answers per config, abstention per side and language, reranked retrieval
    n_sq, n_ans, n_ab, n_rr = (200, 40, 60, 60) if args.quick else (1000, 200, 150, 300)
    REPORTS.mkdir(exist_ok=True)
    log = print
    arcd_val = pd.read_parquet(EVAL / "arcd_val.parquet")
    arcd_train = pd.read_parquet(EVAL / "arcd_train.parquet")
    squad = pd.read_parquet(EVAL / "squad_val.parquet")
    emb = get_embedder("e5")
    settings = Settings()
    m: dict = {"meta": {"date": time.strftime("%Y-%m-%d"), "embedder": emb.name, "seed": SEED,
                        "python": platform.python_version(), "quick": args.quick, "cpu_threads": _threads()}}
    t0 = time.time()
    log("[1/12] retrieval")
    w, w_scores = tune_dense_weight(arcd_train, emb, log)
    r_ar, idx_ar, q_ar, _ = eval_retrieval("ARCD", arcd_val, "ar", emb, 10_000, log, w, n_rr)
    r_sq, idx_sq, q_sq, _ = eval_retrieval("SQuAD", squad, "en", emb, n_sq, log, w, n_rr)
    hashing = get_embedder("hashing")
    w_h, _ = tune_dense_weight(arcd_train, hashing, log)
    r_h, _, _, _ = eval_retrieval("ARCD-h", arcd_val, "ar", hashing, 10_000, log, w_h)
    m["retrieval"] = {"arcd": r_ar, "squad": r_sq, "hashing": {"dense": r_h["dense"], "hybrid": r_h["hybrid"]},
                      "fusion_tuning_arcd_train": w_scores}
    log("[2/12] answers: v1 settings (no rerank, cosine sentence choice) vs v2 (rerank + cross-encoder choice)")
    # answer everything; abstention is evaluated separately
    s_v1 = Settings(abstain_threshold=0.0, dense_weight=w, rerank="0", answer_selector="bi")
    s_v2 = Settings(abstain_threshold=0.0, dense_weight=w, rerank="1", answer_selector="ce")
    m["answers"] = {}
    for tag, st_ in (("v1", s_v1), ("v2", s_v2)):
        m["answers"][tag] = {"arcd": eval_answers(f"ARCD {tag}", idx_ar, q_ar, st_, n_ans, log),
                             "squad": eval_answers(f"SQuAD {tag}", idx_sq, q_sq, st_, n_ans, log)}
    log("[3/12] abstention")
    m["abstention"] = eval_abstention(emb, arcd_val, arcd_train, squad, n_ab, log, w, with_ce=True)
    m["abstention_hashing"] = ab_h = eval_abstention(hashing, arcd_val, arcd_train, squad, n_ab, log, w_h)
    log("[3b/12] abstention v2.1: sentence-level signals, hard negatives, SQuAD 2.0 check")
    m["abstention_v21"] = run_abstention_v21(emb, arcd_val, arcd_train, squad, n_ab, w, m["abstention"]["threshold"],
                                             m["abstention"]["v2_model"], log)
    log("[4/12] classification")
    m["classification"] = eval_classification(emb, log)
    log("[5/12] safety")
    m["safety"] = eval_safety([arcd_val, arcd_train, squad], log)
    log("[6/12] ocr")
    m["ocr"] = eval_ocr(arcd_val, log)
    log("[7/12] entities")
    m["entities"] = et.eval_entities(log)
    log("[8/12] comparison")
    m["comparison"] = et.eval_compare(log)
    log("[9/12] translation")
    m["translation"] = et.eval_translation(log, 100 if args.quick else 200)
    log("[10/12] tables and routing")
    m["tables"] = et.eval_tables(log)
    m["router"] = et.eval_router(log)
    cal = {emb.name: {"threshold": m["abstention"]["threshold"], "dense_weight": w,
                      "abstain_model": m["abstention"]["v2_model"], "abstain_model_v21": m["abstention_v21"]["model"]},
           hashing.name: {"threshold": ab_h["threshold"], "dense_weight": w_h}}
    (REPORTS / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    log("[11/12] business documents (uses the calibration just written)")
    m["business_qa"] = et.eval_business_qa(log)
    log("[11b/12] held-out business set (written before the system was run on it)")
    m["heldout_qa"] = et.eval_heldout(log)
    log("[12/12] resources (fresh process)")
    m["resources"] = et.eval_resources(log)
    m["meta"]["seconds"] = round(time.time() - t0)
    m["summary_table"] = summary_table(m)
    (REPORTS / "metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    write_markdown(m)
    log(f"done in {m['meta']['seconds']}s; settings default top_k={settings.top_k}")
    return 0


def _threads() -> int:
    from arabicdoc.models import threads

    return threads()


if __name__ == "__main__":
    sys.exit(main())
