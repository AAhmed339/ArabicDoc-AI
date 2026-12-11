"""Measure ArabicDoc-AI on public data. Writes reports/metrics.json, reports/calibration.json,
reports/evaluation.md and models/classifier.joblib.

Run after scripts/prepare_eval_data.py and scripts/build_samples.py:
    python scripts/evaluate.py            # full run with multilingual-e5-small (~15-25 min on CPU)
    python scripts/evaluate.py --quick    # smaller samples, for a smoke check
"""

from __future__ import annotations

import argparse
import json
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


def eval_retrieval(name, df, tag, embedder, n_q, log, dense_weight=0.5) -> tuple[dict, HybridIndex, pd.DataFrame, dict]:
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


def eval_abstention(embedder, arcd_val, arcd_train, squad, n_en, log, w: float = 0.5) -> dict:
    """In-corpus vs out-of-corpus questions. Threshold chosen on a calibration half, reported on the other half."""
    # Arabic: corpus = ARCD validation contexts; unanswerable = ARCD train questions on titles absent from it.
    ar_docs, _ = corpus_docs(arcd_val, "ar")
    ar_idx = build_index(ar_docs, embedder)
    ar_in = arcd_val["question"].tolist()
    ar_out = arcd_train.loc[~arcd_train.title.isin(set(arcd_val.title)), "question"].tolist()
    # English: split SQuAD titles in two; corpus = half A, unanswerable = questions on half B.
    titles = sorted(squad.title.unique())
    RNG.shuffle(titles)
    a_titles = set(titles[: len(titles) // 2])
    sq_a, sq_b = squad[squad.title.isin(a_titles)], squad[~squad.title.isin(a_titles)]
    en_idx = build_index(corpus_docs(sq_a, "ea")[0], embedder)
    en_in = sq_a.sample(min(n_en, len(sq_a)), random_state=SEED)["question"].tolist()
    en_out = sq_b.sample(min(n_en, len(sq_b)), random_state=SEED)["question"].tolist()
    data = {}
    for lang, idx, qin, qout in (("ar", ar_idx, ar_in, ar_out), ("en", en_idx, en_in, en_out)):
        c_in, c_out = confidences(idx, qin, embedder, w), confidences(idx, qout, embedder, w)
        y = np.r_[np.ones(len(c_in)), np.zeros(len(c_out))]
        c = np.r_[c_in, c_out]
        cal, test = train_test_split(np.arange(len(y)), test_size=0.5, stratify=y, random_state=SEED)
        data[lang] = (y, c, cal, test)
    y_cal = np.concatenate([data[k][0][data[k][2]] for k in data])
    c_cal = np.concatenate([data[k][1][data[k][2]] for k in data])
    grid = np.unique(np.round(c_cal, 3))
    bal = [((c_cal[y_cal == 1] >= t).mean() + (c_cal[y_cal == 0] < t).mean()) / 2 for t in grid]
    thr = float(grid[int(np.argmax(bal))])
    res = {"threshold": thr, "selection": "max balanced accuracy on the calibration half (AR+EN pooled)"}
    for lang, (y, c, _cal, test) in data.items():
        yt, ct = y[test], c[test]
        res[lang] = {"n_answerable_test": int(yt.sum()), "n_unanswerable_test": int((1 - yt).sum()),
                     "auroc": float(roc_auc_score(yt, ct)),
                     "answer_rate_on_answerable": float((ct[yt == 1] >= thr).mean()),
                     "abstain_rate_on_unanswerable": float((ct[yt == 0] < thr).mean())}
        log(f"  abstain {lang}: AUROC={res[lang]['auroc']:.3f} answer-rate={res[lang]['answer_rate_on_answerable']:.3f}"
            f" abstain-rate={res[lang]['abstain_rate_on_unanswerable']:.3f} (thr={thr:.3f})")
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
def write_markdown(m: dict) -> None:
    r, a, ab, c, s, o = (m[k] for k in ("retrieval", "answers", "abstention", "classification", "safety", "ocr"))
    L = ["# Evaluation report", "",
         f"Generated by `scripts/evaluate.py` on {m['meta']['date']} (seed {SEED}, embedder `{m['meta']['embedder']}`, "
         f"CPU, Python {m['meta']['python']}). Every number below is produced by that script; rerun it to reproduce.", "",
         "## 1. Retrieval", "",
         "Each context paragraph is one document; a question is a hit if its own paragraph is retrieved.", "",
         "| Dataset | Method | Recall@1 | Recall@3 | Recall@5 | MRR@10 (95% CI) |", "|---|---|---|---|---|---|"]
    for ds in ("arcd", "squad"):
        for mode in ("dense", "bm25", "hybrid_equal", "hybrid"):
            x = r[ds][mode]
            label = {"hybrid_equal": "hybrid, equal RRF", "hybrid": f"hybrid, tuned RRF (w={r[ds]['dense_weight']})"}
            L.append(f"| {ds.upper()} ({r[ds]['n_questions']} q / {r[ds]['n_contexts']} paragraphs) | {label.get(mode, mode)} | "
                     f"{x['recall@1']:.3f} | {x['recall@3']:.3f} | {x['recall@5']:.3f} | {x['mrr@10']:.3f} "
                     f"({x['mrr@10_ci95'][0]:.3f}-{x['mrr@10_ci95'][1]:.3f}) |")
    for mode in ("dense", "hybrid"):
        x = r["hashing"][mode]
        L.append(f"| ARCD | offline fallback: hashing char n-grams, {mode} | {x['recall@1']:.3f} | {x['recall@3']:.3f} | "
                 f"{x['recall@5']:.3f} | {x['mrr@10']:.3f} |")
    L += ["", "The RRF dense weight was chosen on ARCD **train** (a separate set of articles) from "
          f"{list(WEIGHTS)}: MRR by weight {r['fusion_tuning_arcd_train']}. The test sets were not used for this choice.", "",
          "Paired bootstrap of the MRR difference (tuned hybrid minus single retriever):", ""]
    for ds in ("arcd", "squad"):
        for k in ("hybrid_vs_dense", "hybrid_vs_bm25"):
            d = r[ds][k]
            L.append(f"- {ds.upper()} {k.replace('_', ' ')}: {d['mrr_diff']:+.3f} (95% CI {d['ci95'][0]:+.3f} to "
                     f"{d['ci95'][1]:+.3f})")
    g = r["arcd"]["normalisation_gain"]
    L += [f"- ARCD BM25 with vs without Arabic normalisation: {g['mrr_diff']:+.3f} MRR "
          f"(95% CI {g['ci95'][0]:+.3f} to {g['ci95'][1]:+.3f})", "",
          "## 2. Extractive answers", "",
          "`answer contains gold` = the normalised gold answer span appears in the returned sentences. "
          "`ceiling` = the gold span appears anywhere in the retrieved passages (the best an extractive "
          "answer could do with this retrieval).", "",
          "| Dataset | n | Answer contains gold (95% CI) | First citation = gold paragraph | Ceiling | p50 / p95 latency |",
          "|---|---|---|---|---|---|"]
    for ds in ("arcd", "squad"):
        x = a[ds]
        L.append(f"| {ds.upper()} | {x['n']} | {x['answer_contains_gold']:.3f} ({x['answer_contains_gold_ci95'][0]:.3f}-"
                 f"{x['answer_contains_gold_ci95'][1]:.3f}) | {x['first_citation_is_gold_passage']:.3f} | "
                 f"{x['gold_in_retrieved_context']:.3f} | {x['median_latency_s']:.2f}s / {x['p95_latency_s']:.2f}s |")
    L += ["", "Latency is per question on CPU after the index is built. ARCD has only 234 paragraphs, so most "
          "candidate sentences are already in the embedding cache after the first questions (p50 near zero); the "
          "SQuAD figures (2,067 paragraphs) are closer to a cold start.",
          "", "## 3. Abstention (hallucination control)", "",
          f"Threshold on the best passage cosine: **{ab['threshold']:.3f}** ({ab['selection']}). "
          "Reported on the held-out half. Unanswerable questions are real questions about topics that are "
          "not in the indexed documents.", "",
          "| Language | AUROC | Answers when answerable | Abstains when unanswerable | n test (ans / unans) |",
          "|---|---|---|---|---|"]
    for lang in ("ar", "en"):
        x = ab[lang]
        L.append(f"| {lang.upper()} | {x['auroc']:.3f} | {x['answer_rate_on_answerable']:.3f} | "
                 f"{x['abstain_rate_on_unanswerable']:.3f} | {x['n_answerable_test']} / {x['n_unanswerable_test']} |")
    if "abstention_hashing" in m:
        h = m["abstention_hashing"]
        L += ["", f"With the offline hashing embedder the confidence signal is close to chance (AUROC AR "
              f"{h['ar']['auroc']:.2f}, EN {h['en']['auroc']:.2f}), so that fallback is for tests and offline demos only."]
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
          "They are the reason the scanner is only the first layer: in extractive mode the system never "
          "executes text, and generated answers must pass a grounding check.", "",
          "## 6. OCR (Tesseract 5, script-adaptive)", "",
          "| File | Pages | OCR pages | Character error rate | Time |", "|---|---|---|---|---|"]
    for f, x in o.items():
        L.append(f"| {f} | {x['pages']} | {x['ocr_pages']} | {x['cer']:.1%} | {x['seconds']}s |")
    L += ["", "CER is measured after removing diacritics, punctuation and spaces (normalised letters only). "
          "`arabic_topics.pdf` has a text layer, but LibreOffice wrote its lam-alef ligatures in reverse, "
          "so the damaged-layer detector sends those pages to OCR.", "",
          "## Not measured", "",
          "- Summary quality: no reference summaries exist for user documents; summaries are extractive and page-cited.",
          "- Generative (LLM) answers: optional and off by default; no free hosted LLM was used for evaluation.",
          "- Keyword quality: no labelled keyword set for these documents.", ""]
    (REPORTS / "evaluation.md").write_text("\n".join(L), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--report-only", action="store_true", help="rebuild evaluation.md from metrics.json")
    args = ap.parse_args()
    if args.report_only:
        write_markdown(json.loads((REPORTS / "metrics.json").read_text("utf-8")))
        return 0
    n_sq, n_ans, n_ab = (200, 60, 150) if args.quick else (1000, 400, 500)
    REPORTS.mkdir(exist_ok=True)
    log = print
    arcd_val = pd.read_parquet(EVAL / "arcd_val.parquet")
    arcd_train = pd.read_parquet(EVAL / "arcd_train.parquet")
    squad = pd.read_parquet(EVAL / "squad_val.parquet")
    emb = get_embedder("e5")
    settings = Settings()
    m: dict = {"meta": {"date": time.strftime("%Y-%m-%d"), "embedder": emb.name, "seed": SEED,
                        "python": platform.python_version(), "quick": args.quick}}
    t0 = time.time()
    log("[1/6] retrieval")
    w, w_scores = tune_dense_weight(arcd_train, emb, log)
    r_ar, idx_ar, q_ar, _ = eval_retrieval("ARCD", arcd_val, "ar", emb, 10_000, log, w)
    r_sq, idx_sq, q_sq, _ = eval_retrieval("SQuAD", squad, "en", emb, n_sq, log, w)
    hashing = get_embedder("hashing")
    w_h, _ = tune_dense_weight(arcd_train, hashing, log)
    r_h, _, _, _ = eval_retrieval("ARCD-h", arcd_val, "ar", hashing, 10_000, log, w_h)
    m["retrieval"] = {"arcd": r_ar, "squad": r_sq, "hashing": {"dense": r_h["dense"], "hybrid": r_h["hybrid"]},
                      "fusion_tuning_arcd_train": w_scores}
    log("[2/6] answers")
    s0 = Settings(abstain_threshold=0.0, dense_weight=w)  # answer everything; abstention is evaluated separately
    m["answers"] = {"arcd": eval_answers("ARCD", idx_ar, q_ar, s0, n_ans if args.quick else 10_000, log),
                    "squad": eval_answers("SQuAD", idx_sq, q_sq, s0, n_ans, log)}
    log("[3/6] abstention")
    m["abstention"] = eval_abstention(emb, arcd_val, arcd_train, squad, n_ab, log, w)
    ab_h = eval_abstention(hashing, arcd_val, arcd_train, squad, n_ab, log, w_h)
    m["abstention_hashing"] = ab_h
    log("[4/6] classification")
    m["classification"] = eval_classification(emb, log)
    log("[5/6] safety")
    m["safety"] = eval_safety([arcd_val, arcd_train, squad], log)
    log("[6/6] ocr")
    m["ocr"] = eval_ocr(arcd_val, log)
    m["meta"]["seconds"] = round(time.time() - t0)
    (REPORTS / "metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    cal = {emb.name: {"threshold": m["abstention"]["threshold"], "dense_weight": w},
           hashing.name: {"threshold": ab_h["threshold"], "dense_weight": w_h}}
    (REPORTS / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    write_markdown(m)
    log(f"done in {m['meta']['seconds']}s; settings default top_k={settings.top_k}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
