#!/usr/bin/env python3
"""
scripts/evaluate_multitask.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Evaluate a saved MultiTaskModel checkpoint on test data.

Usage
─────
    python scripts/evaluate_multitask.py --checkpoint multitask/checkpoints/muril_seed42/best
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from multitask.data.collator import MultiTaskDataCollator
from multitask.data.dataset import MultiTaskDataset, build_scaffold_dataset
from multitask.model.loss import WeightedMultiTaskLoss
from multitask.model.multitask_model import MultiTaskModel
from multitask.training.trainer import MultiTaskTrainer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("evaluate_multitask")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate MultiTaskModel checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint directory.")
    parser.add_argument("--language-pair", type=str, default="hindi_english", choices=["hindi_english", "kannada_english", "both"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        logger.error("Checkpoint path not found: %s", ckpt_path)
        return 1

    model = MultiTaskModel.from_pretrained(ckpt_path)
    loss_fn = WeightedMultiTaskLoss()
    trainer = MultiTaskTrainer(
        model=model,
        loss_fn=loss_fn,
        config={"training": {}},
        device=args.device,
        output_dir="multitask/eval",
    )

    collator = MultiTaskDataCollator(tokenizer=model.tokenizer)

    pairs = ["hindi_english", "kannada_english"] if args.language_pair == "both" else [args.language_pair]
    for pair in pairs:
        ds = build_scaffold_dataset(model.tokenizer, pair, n_samples=100)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collator)
        res = trainer.evaluate(loader)
        logger.info("Evaluation results on %s:", pair)
        logger.info("  Mean Macro-F1: %.4f", res["mean_macro_f1"])
        logger.info("  Emotion Macro-F1: %.4f", res["emotion"]["macro_f1"])
        logger.info("  Intent Macro-F1:  %.4f", res["intent"]["macro_f1"])
        logger.info("  LID Macro-F1:     %.4f", res["lid"]["macro_f1"])

    return 0


if __name__ == "__main__":
    sys.exit(main())
