"""Document classification into news-style topics.

Two methods share the label set of the SANAD corpus (Culture, Finance, Medical, Politics,
Religion, Sports, Tech):
- zero-shot: cosine between the document embedding and an embedded bilingual description of each label;
- supervised: logistic regression on E5 embeddings, trained on a labelled SANAD sample
  (scripts/evaluate.py saves it to models/classifier.joblib).
Both are evaluated on held-out SANAD articles in reports/evaluation.md.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from .config import MODELS_DIR

LABELS = {
    "Culture": ("ثقافة وفنون وأدب ومسرح وسينما وكتب ومهرجانات", "culture, arts, literature, cinema, books, festivals"),
    "Finance": ("اقتصاد ومال وأسواق وأسهم وبنوك ونفط وتجارة", "economy, finance, markets, stocks, banks, oil, trade"),
    "Medical": ("صحة وطب وأمراض وعلاج ومستشفيات وأدوية", "health, medicine, disease, treatment, hospitals, drugs"),
    "Politics": ("سياسة وحكومة وانتخابات وصراعات ودبلوماسية وأمن", "politics, government, elections, conflict, diplomacy"),
    "Religion": ("دين وإسلام وفقه وعبادات ومساجد وفتاوى", "religion, Islam, faith, worship, mosques, fatwas"),
    "Sports": ("رياضة وكرة قدم ومباريات وبطولات ولاعبين وأندية", "sports, football, matches, championships, players, clubs"),
    "Tech": ("تقنية وتكنولوجيا وهواتف وإنترنت وبرمجيات وذكاء اصطناعي", "technology, phones, internet, software, AI"),
}
LABELS_AR = {"Culture": "ثقافة", "Finance": "اقتصاد", "Medical": "صحة", "Politics": "سياسة", "Religion": "دين",
             "Sports": "رياضة", "Tech": "تقنية"}
CLASSIFIER_PATH = MODELS_DIR / "classifier.joblib"


class ZeroShotClassifier:
    def __init__(self, embedder) -> None:
        self.embedder = embedder
        self.labels = list(LABELS)
        texts = [f"{ar} - {en}" for ar, en in LABELS.values()]
        self.protos = embedder.embed_queries(texts)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        sims = X @ self.protos.T
        e = np.exp((sims - sims.max(axis=1, keepdims=True)) / 0.02)  # temperature-scaled softmax
        return e / e.sum(axis=1, keepdims=True)


def doc_vector(text: str, embedder, max_chars: int = 2000) -> np.ndarray:
    return embedder.embed_passages([text[:max_chars]])[0]


def load_supervised(path: Path = CLASSIFIER_PATH):
    if path.exists():
        bundle = joblib.load(path)
        return bundle  # {"model": LogisticRegression, "labels": [...], "embedder": name}
    return None


def classify_text(text: str, embedder) -> dict:
    v = doc_vector(text, embedder)[None, :]
    sup = load_supervised()
    if sup is not None and sup.get("embedder") == embedder.name:
        proba = sup["model"].predict_proba(v)[0]
        labels, method = list(sup["model"].classes_), "supervised (LR on E5 embeddings)"
    else:
        zs = ZeroShotClassifier(embedder)
        proba = zs.predict_proba(v)[0]
        labels, method = zs.labels, "zero-shot (label descriptions)"
    order = np.argsort(-proba)
    return {
        "method": method,
        "label": labels[order[0]],
        "label_ar": LABELS_AR.get(labels[order[0]], labels[order[0]]),
        "scores": {labels[i]: round(float(proba[i]), 3) for i in order},
    }
