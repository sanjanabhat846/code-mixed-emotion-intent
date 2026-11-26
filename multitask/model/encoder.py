"""
multitask/model/encoder.py
━━━━━━━━━━━━━━━━━━━━━━━━━
Encoder registry for Phase 5 multi-task model.

Supports three encoders under a unified API:
  • MuRIL-base          (google/muril-base-cased)         — PRIMARY
  • IndicBERT v2        (ai4bharat/IndicBERTv2-MLM-only)
  • XLM-RoBERTa-base   (xlm-roberta-base)                 — Phase 4 baseline

Usage
-----
    from multitask.model.encoder import EncoderRegistry, load_encoder
    model, tokenizer = load_encoder("muril")
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ─── Encoder registry ─────────────────────────────────────────────────────────

@dataclass(frozen=True)
class EncoderSpec:
    name: str
    hf_name: str
    hidden_size: int
    max_seq_length: int


ENCODER_REGISTRY: dict[str, EncoderSpec] = {
    "muril": EncoderSpec(
        name="muril",
        hf_name="google/muril-base-cased",
        hidden_size=768,
        max_seq_length=128,
    ),
    "indicbert_v2": EncoderSpec(
        name="indicbert_v2",
        hf_name="ai4bharat/IndicBERTv2-MLM-only",
        hidden_size=768,
        max_seq_length=128,
    ),
    "xlm-roberta-base": EncoderSpec(
        name="xlm-roberta-base",
        hf_name="xlm-roberta-base",
        hidden_size=768,
        max_seq_length=128,
    ),
}


def _load_config() -> dict[str, Any]:
    path = _PROJECT_ROOT / "configs" / "multitask_config.yaml"
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_encoder_spec(name: str) -> EncoderSpec:
    """Return the EncoderSpec for a given encoder name."""
    if name not in ENCODER_REGISTRY:
        raise ValueError(
            f"Unknown encoder {name!r}. "
            f"Available: {list(ENCODER_REGISTRY.keys())}"
        )
    return ENCODER_REGISTRY[name]


def load_encoder(
    name: str,
    local_files_only: bool = False,
) -> tuple:
    """
    Load a HuggingFace encoder (AutoModel) and its tokenizer.

    Parameters
    ----------
    name : str
        One of ``"muril"``, ``"indicbert_v2"``, ``"xlm-roberta-base"``.
    local_files_only : bool
        If True, do not download from HuggingFace Hub (offline mode).

    Returns
    -------
    (model, tokenizer)
        Both set to eval mode / not fine-tuned yet.
    """
    try:
        from transformers import AutoModel, AutoTokenizer, AutoConfig
    except ImportError:
        raise ImportError(
            "transformers is required. pip install transformers>=4.40.0"
        )

    spec = get_encoder_spec(name)
    logger.info("Loading encoder: %s (%s)", spec.name, spec.hf_name)

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        spec.hf_name,
        use_fast=True,
        local_files_only=local_files_only,
    )

    # Encoder — load base model (no classification head)
    config = AutoConfig.from_pretrained(
        spec.hf_name,
        output_hidden_states=False,
        local_files_only=local_files_only,
    )
    # Verify hidden size matches registry
    actual_hidden = getattr(config, "hidden_size", None)
    if actual_hidden is not None and actual_hidden != spec.hidden_size:
        logger.warning(
            "Encoder %s hidden_size mismatch: registry=%d, config=%d. "
            "Using config value.",
            spec.name, spec.hidden_size, actual_hidden,
        )

    model = AutoModel.from_pretrained(
        spec.hf_name,
        config=config,
        local_files_only=local_files_only,
    )
    logger.info(
        "Encoder loaded. Parameters: %d M",
        sum(p.numel() for p in model.parameters()) // 1_000_000,
    )
    return model, tokenizer


def list_encoders() -> list[str]:
    """Return all registered encoder names."""
    return list(ENCODER_REGISTRY.keys())
