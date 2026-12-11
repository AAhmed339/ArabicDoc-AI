"""Embedding backends.

E5Embedder: intfloat/multilingual-e5-small (MIT licence, 384-d, ~100 languages incl. Arabic),
run locally on CPU through sentence-transformers. E5 expects "query: " / "passage: " prefixes.
HashingEmbedder: dependency-light character n-gram hashing; used in tests/CI and as an
offline fallback. It is much weaker and is reported as such in the evaluation.
"""

from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np

from .text import normalize_arabic

log = logging.getLogger(__name__)


class HashingEmbedder:
    name = "hashing-char-ngrams"
    dim = 1024

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import HashingVectorizer

        self._vec = HashingVectorizer(
            analyzer="char_wb", ngram_range=(2, 4), n_features=self.dim, alternate_sign=False, norm="l2"
        )

    def _enc(self, texts: list[str]) -> np.ndarray:
        X = self._vec.transform([normalize_arabic(t.lower()) for t in texts]).toarray().astype("float32")
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        return X / np.maximum(norms, 1e-12)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._enc(texts)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._enc(texts)


class E5Embedder:
    def __init__(self, model_name: str = "intfloat/multilingual-e5-small", batch_size: int = 32) -> None:
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self._model = SentenceTransformer(model_name, device="cpu")
        self._model.max_seq_length = 512
        self.dim = self._model.get_sentence_embedding_dimension()
        self.batch_size = batch_size
        # Small in-process cache: answering re-embeds the same sentences for related questions.
        self._cache: dict[str, np.ndarray] = {}
        self._cache_max = 50_000

    def _enc(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        missing = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if missing:
            vecs = self._model.encode(
                missing, batch_size=self.batch_size, normalize_embeddings=True, convert_to_numpy=True,
                show_progress_bar=False,
            ).astype("float32")
            if len(self._cache) + len(missing) > self._cache_max:
                self._cache.clear()
            self._cache.update(zip(missing, vecs))
        return np.stack([self._cache[t] for t in texts])

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._enc([f"passage: {t}" for t in texts])

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._enc([f"query: {t}" for t in texts])


@lru_cache(maxsize=4)
def get_embedder(kind: str = "e5", model_name: str = "intfloat/multilingual-e5-small"):
    if kind == "hashing":
        return HashingEmbedder()
    if kind == "e5":
        return E5Embedder(model_name)
    raise ValueError(f"Unknown embedder '{kind}'")
