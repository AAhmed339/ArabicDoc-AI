"""Settings read from environment variables (see .env.example). No secrets live in code."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = ROOT / "reports"
MODELS_DIR = ROOT / "models"
SAMPLES_DIR = ROOT / "data" / "samples"
EVAL_DIR = ROOT / "data" / "eval"


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


@dataclass(frozen=True)
class Settings:
    embedder: str = field(default_factory=lambda: _env("ARABICDOC_EMBEDDER", "e5"))
    embed_model: str = field(default_factory=lambda: _env("ARABICDOC_EMBED_MODEL", "intfloat/multilingual-e5-small"))
    # Cross-encoder reranking of the hybrid candidates: "auto" = on with the E5 embedder, off with hashing.
    rerank: str = field(default_factory=lambda: _env("ARABICDOC_RERANK", "auto"))
    rerank_candidates: int = 20
    # Answer sentences come only from passages within this many logits of the best reranked passage.
    rerank_keep_margin: float = 4.0
    # Sentence picked as the answer: "ce" = cross-encoder, "bi" = E5 cosine (v1), "auto" = ce when reranking.
    answer_selector: str = field(default_factory=lambda: _env("ARABICDOC_ANSWER_SELECTOR", "auto"))
    store_dir: str = field(default_factory=lambda: _env("ARABICDOC_STORE_DIR"))
    max_file_mb: int = field(default_factory=lambda: int(_env("ARABICDOC_MAX_FILE_MB", "20")))
    # Translate quoted sentences whose language differs from the question's (local MarianMT, no API).
    translate_quotes: bool = field(
        default_factory=lambda: _env("ARABICDOC_TRANSLATE_QUOTES", "1") not in ("0", "off", "false"))
    max_pages: int = field(default_factory=lambda: int(_env("ARABICDOC_MAX_PAGES", "300")))
    ocr_langs: str = field(default_factory=lambda: _env("ARABICDOC_OCR_LANGS", "ara+eng"))
    llm_base_url: str = field(default_factory=lambda: _env("ARABICDOC_LLM_BASE_URL"))
    llm_model: str = field(default_factory=lambda: _env("ARABICDOC_LLM_MODEL"))
    llm_api_key: str = field(default_factory=lambda: _env("ARABICDOC_LLM_API_KEY"))
    api_key: str = field(default_factory=lambda: _env("ARABICDOC_API_KEY"))
    # Retrieval / answering knobs. The abstention threshold is calibrated in scripts/evaluate.py.
    chunk_chars: int = 900
    chunk_overlap_sentences: int = 1
    top_k: int = 5
    # None = use the value calibrated for the active embedder (reports/calibration.json, see qa.threshold_for).
    abstain_threshold: float | None = field(
        default_factory=lambda: float(v) if (v := _env("ARABICDOC_ABSTAIN_THRESHOLD")) else None
    )
    # None = use the fusion weight tuned on ARCD train (reports/calibration.json).
    dense_weight: float | None = field(
        default_factory=lambda: float(v) if (v := _env("ARABICDOC_DENSE_WEIGHT")) else None
    )
    ocr_min_chars: int = 20
    # When to answer. "strict": the v2.1 model that also judges the sentence that would be quoted, so it
    # declines more often when the topic is there but the answer is not (fewer wrong answers, fewer answers).
    # "balanced": the v2 passage-level model. Both are fitted in scripts/evaluate.py.
    answer_policy: str = field(default_factory=lambda: _env("ARABICDOC_ANSWER_POLICY", "strict"))


def get_settings() -> Settings:
    return Settings()
