"""Second-stage reranking with a multilingual cross-encoder (mMiniLMv2-L12, trained on mMARCO,
Apache-2.0), int8 ONNX. The hybrid retriever (E5 + BM25) proposes candidates; the cross-encoder
reads question and passage together and re-orders them.

Measured gain (reports/evaluation.md): ARCD MRR@10 0.771 -> 0.836 and SQuAD 0.877 -> 0.935 when
reranking the top-20 hybrid candidates of 300 questions each.
"""

from __future__ import annotations

import numpy as np

from . import models

KEY = "reranker"
FILE = "onnx/model_quint8_avx2.onnx"


class CrossEncoder:
    name = "mmarco-mMiniLMv2-L12-H384-int8"

    def __init__(self, max_tokens: int = 320) -> None:
        self.max_tokens = max_tokens
        self.sess = models.session(KEY, FILE)
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def scores(self, query: str, passages: list[str], batch_size: int = 1) -> np.ndarray:
        # batch_size 1: no padding, and attention cost grows with length. Measured on 20 ARCD passages
        # at 2 threads: 0.85 s with batch 1 vs 2.65 s with one padded batch of 20.
        out = []
        for s in range(0, len(passages), batch_size):
            enc = models.encode_batch(KEY, [(query, p) for p in passages[s:s + batch_size]], self.max_tokens)
            feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                    "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
            out.append(self.sess.run(None, feed)[0][:, 0])
        return np.concatenate(out) if out else np.zeros(0, dtype="float32")


_ce: CrossEncoder | None = None


def get_reranker() -> CrossEncoder:
    global _ce
    if _ce is None:
        _ce = CrossEncoder()
    return _ce


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))
