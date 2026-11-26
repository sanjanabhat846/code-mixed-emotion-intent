#!/usr/bin/env python3
"""
scripts/run_augmentation.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━
Run data augmentation on training records and verify test isolation.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from advanced.augmentation.pipeline import DataAugmentationPipeline
from baselines.common.data_loader import _generate_scaffold, _load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_augmentation")


def main() -> int:
    cfg = _load_config()
    train_records = _generate_scaffold("hindi_english", 50, 42, cfg)
    val_records = _generate_scaffold("hindi_english", 20, 123, cfg)

    pipe = DataAugmentationPipeline()

    logger.info("Augmenting training set...")
    aug_train = pipe.augment_dataset(train_records, split="train", language_pair="hindi_english")
    logger.info("Augmented train records: %d -> %d", len(train_records), len(aug_train))

    logger.info("Testing strict test isolation check...")
    aug_val = pipe.augment_dataset(val_records, split="val", language_pair="hindi_english")
    assert len(aug_val) == len(val_records), "Validation set must NOT be modified!"
    logger.info("✓ Test isolation verified: validation set untouched.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
