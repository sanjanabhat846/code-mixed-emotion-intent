#!/usr/bin/env python3
"""
scripts/download_model_weights.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Pre-download HuggingFace model weights and tokenizers for offline training.

Downloads:
  • google/muril-base-cased
  • ai4bharat/IndicBERTv2-MLM-only
  • xlm-roberta-base
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from transformers import AutoModel, AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("download_weights")

MODELS = [
    "google/muril-base-cased",
    "ai4bharat/IndicBERTv2-MLM-only",
    "xlm-roberta-base",
]


def main() -> int:
    logger.info("Starting model weights pre-download...")
    for model_id in MODELS:
        logger.info("Downloading tokenizer and weights for %s...", model_id)
        try:
            AutoTokenizer.from_pretrained(model_id)
            AutoModel.from_pretrained(model_id)
            logger.info("✓ %s ready.", model_id)
        except Exception as e:
            logger.error("Failed to download %s: %s", model_id, e)

    logger.info("Download step complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
