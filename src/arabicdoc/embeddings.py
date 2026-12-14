"""Embedding backends.

OnnxE5Embedder (default, "e5"): intfloat/multilingual-e5-small exported to ONNX with int8 weights
(Xenova/multilingual-e5-small, MIT licence), run with ONNX Runtime on CPU. No PyTorch.
Measured against the original PyTorch model on the same benchmark (reports/evaluation.md):
ARCD MRR@10 0.780 vs 0.778, SQuAD 0.863 vs 0.867, about half the memory and 4x faster loading.

TorchE5Embedder ("e5-torch"): the original sentence-transformers model, only used to reproduce
the v1 results; it needs the optional torch + sentence-transformers install.

HashingEmbedder ("hashing"): dependency-light character n-gram hashing for tests, CI and
offline use. Much weaker and reported as such.
"""

from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np

from .text import normalize_arabic

log = logging.getLogger(__name__)


class _CachedEncoder:
    """Small in-process vector cache: answering re-embeds the same sentences for related questions."""

    dim: int = 384
    _cache_max = 50_000

    def __init__(self) -> None:
        self._cache: dict[str, np.ndarray] = {}

    def _raw(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - implemented by subclasses
        raise NotImplementedError

    def _enc(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        missing = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if missing:
            vecs = self._raw(missing)
            if len(self._cache) + len(missing) > self._cache_max:
                self._cache.clear()
            self._cache.update(zip(missing, vecs))
        return np.stack([self._cache[t] for t in texts])

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._enc([f"passage: {t}" for t in texts])

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._enc([f"query: {t}" for t in texts])


class OnnxE5Embedder(_CachedEncoder):
    name = "multilingual-e5-small-int8"

    # batch_size 4: on CPU, smaller length-sorted batches waste less on padding. Measured on 120 ARCD
    # contexts at 2 threads: 10.8 s with batches of 32, 2.9 s with batches of 4.
    def __init__(self, batch_size: int = 4, max_tokens: int = 512) -> None:
        super().__init__()
        from . import models

        self._models = models
        self.max_tokens = max_tokens
        self._sess = models.session("embedder", "onnx/model_quantized.onnx")
        self._inputs = {i.name for i in self._sess.get_inputs()}
        self.batch_size = batch_size

    def _raw(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype="float32")
        order = np.argsort([len(t) for t in texts])  # similar lengths per batch = less padding
        for s in range(0, len(texts), self.batch_size):
            idx = order[s:s + self.batch_size]
            enc = self._models.encode_batch("embedder", [texts[i] for i in idx], self.max_tokens)
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self._inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            hidden = self._sess.run(None, feed)[0]
            vec = (hidden * mask[..., None]).sum(1) / np.maximum(mask.sum(1, keepdims=True), 1)
            out[idx] = vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-12)
        return out


class TorchE5Embedder(_CachedEncoder):
    name = "intfloat/multilingual-e5-small"

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small", batch_size: int = 32) -> None:
        super().__init__()
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.name = model_name
        self._model = SentenceTransformer(model_name, device="cpu")
        self._model.max_seq_length = 512
        self.dim = self._model.get_sentence_embedding_dimension()
        self.batch_size = batch_size

    def _raw(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                  convert_to_numpy=True, show_progress_bar=False).astype("float32")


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


@lru_cache(maxsize=4)
def get_embedder(kind: str = "e5", model_name: str = "intfloat/multilingual-e5-small"):
    if kind == "hashing":
        return HashingEmbedder()
    if kind == "e5":
        return OnnxE5Embedder()
    if kind == "e5-torch":
        return TorchE5Embedder(model_name)
    raise ValueError(f"Unknown embedder '{kind}'")
