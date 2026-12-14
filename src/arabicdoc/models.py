"""Model registry: which ONNX files the platform uses, where they come from, and how they are loaded.

All models run on CPU through ONNX Runtime with int8 weights. Nothing is loaded at import time:
each model is downloaded from Hugging Face on first use and cached (``HF_HOME``), then kept in a
small in-process cache so several Streamlit sessions share one copy.

| key        | repository                                    | file(s)                              | licence     |
|------------|-----------------------------------------------|--------------------------------------|-------------|
| embedder   | Xenova/multilingual-e5-small                  | onnx/model_quantized.onnx (113 MB)   | MIT         |
| reranker   | cross-encoder/mmarco-mMiniLMv2-L12-H384-v1    | onnx/model_quint8_avx2.onnx (113 MB) | Apache-2.0  |
| mt-ar-en   | Xenova/opus-mt-ar-en                          | encoder + decoder, int8 (~110 MB)    | Apache-2.0  |
| mt-en-ar   | Xenova/opus-mt-en-ar                          | encoder + decoder, int8 (~110 MB)    | Apache-2.0  |
"""

from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    repo: str
    files: tuple[str, ...]
    licence: str
    purpose: str


REGISTRY: dict[str, ModelSpec] = {
    "embedder": ModelSpec("embedder", "Xenova/multilingual-e5-small",
                          ("onnx/model_quantized.onnx", "tokenizer.json"), "MIT",
                          "multilingual-e5-small sentence embeddings (int8)"),
    "reranker": ModelSpec("reranker", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
                          ("onnx/model_quint8_avx2.onnx", "tokenizer.json"), "Apache-2.0",
                          "multilingual cross-encoder trained on mMARCO (int8)"),
    "mt-ar-en": ModelSpec("mt-ar-en", "Xenova/opus-mt-ar-en",
                          ("onnx/encoder_model_quantized.onnx", "onnx/decoder_model_quantized.onnx",
                           "tokenizer.json", "config.json"), "Apache-2.0", "Arabic to English MarianMT (int8)"),
    "mt-en-ar": ModelSpec("mt-en-ar", "Xenova/opus-mt-en-ar",
                          ("onnx/encoder_model_quantized.onnx", "onnx/decoder_model_quantized.onnx",
                           "tokenizer.json", "config.json"), "Apache-2.0", "English to Arabic MarianMT (int8)"),
}

_lock = threading.Lock()


def model_file(key: str, filename: str) -> Path:
    """Local path of one model file, downloading it on first use."""
    spec = REGISTRY[key]
    if filename not in spec.files:
        raise KeyError(f"{filename} is not part of model '{key}'")
    from huggingface_hub import hf_hub_download

    with _lock:  # avoid two sessions downloading the same file at once
        return Path(hf_hub_download(spec.repo, filename))


def is_cached(key: str) -> bool:
    """True if every file of the model is already in the local Hugging Face cache (no network)."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:  # pragma: no cover
        return False
    spec = REGISTRY[key]
    return all(isinstance(try_to_load_from_cache(spec.repo, f), str) for f in spec.files)


def threads() -> int:
    """ONNX Runtime intra-op threads: small by default (shared CPUs on free hosting)."""
    return max(1, int(os.environ.get("ARABICDOC_THREADS", "2")))


_sessions: dict[tuple[str, str], object] = {}
_tokenizers: dict[str, object] = {}


def session(key: str, filename: str):
    if (key, filename) in _sessions:
        return _sessions[(key, filename)]
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads()
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = False  # the arena keeps peak buffers allocated; off saves hundreds of MB
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(model_file(key, filename)), so, providers=["CPUExecutionProvider"])
    _sessions[(key, filename)] = sess
    return sess


def _fix_normalizer(n: dict | None) -> dict | None:
    # Some tokenizer.json exports store an empty SentencePiece char map, which the Python
    # tokenizers library refuses. NFKC is the normalisation that char map encodes.
    if n is None:
        return None
    if n.get("type") == "Precompiled" and not n.get("precompiled_charsmap"):
        return {"type": "NFKC"}
    if n.get("type") == "Sequence":
        n["normalizers"] = [_fix_normalizer(x) for x in n["normalizers"]]
    return n


# The reranker uses the same XLM-R SentencePiece vocabulary as E5 (identical 250,002-entry vocab,
# checked by hash). One shared tokenizer saves ~290 MB of RAM; the only difference is that E5's
# normalizer also collapses repeated spaces.
TOKENIZER_ALIAS = {"reranker": "embedder"}
_tok_lock = threading.Lock()


def encode_batch(key: str, inputs: list, max_len: int, pad_id: int = 1, pad_token: str = "<pad>"):  # noqa: S107
    """Thread-safe batch encoding with per-call truncation/padding (the tokenizer object is shared)."""
    tok = tokenizer(key)
    with _tok_lock:
        tok.enable_truncation(max_len)
        tok.enable_padding(pad_id=pad_id, pad_token=pad_token)
        return tok.encode_batch(inputs)


def tokenizer(key: str):
    key = TOKENIZER_ALIAS.get(key, key)
    if key in _tokenizers:
        return _tokenizers[key]
    from tokenizers import Tokenizer

    path = model_file(key, "tokenizer.json")
    if not key.startswith("mt-"):  # fast path: the Rust loader, no Python copy of the vocabulary
        tok = Tokenizer.from_file(str(path))
    else:  # Marian exports need the normalizer fix (see _fix_normalizer)
        j = json.loads(path.read_text(encoding="utf-8"))
        j["normalizer"] = _fix_normalizer(j.get("normalizer"))
        tok = Tokenizer.from_str(json.dumps(j))
        del j
        trim()
    _tokenizers[key] = tok
    return tok


def trim() -> None:
    """Return freed heap pages to the OS (glibc keeps them otherwise; matters on 1 GB hosts)."""
    import gc

    gc.collect()
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):  # not glibc (macOS/Windows/musl): nothing to do
        pass


def loaded() -> list[str]:
    return sorted({k for k, _ in _sessions})


def release(key: str) -> None:
    """Drop one model's sessions so its memory can be reclaimed (e.g. after a translation job)."""
    for k in [k for k in _sessions if k[0] == key]:
        del _sessions[k]
    _tokenizers.pop(key, None)
    trim()
    log.info("released model %s", key)
