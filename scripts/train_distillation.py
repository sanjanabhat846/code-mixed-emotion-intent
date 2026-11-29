#!/usr/bin/env python3
"""
scripts/train_distillation.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Distill fine-tuned MultiTaskModel teacher into compact 4-layer student model.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from advanced.distillation.distiller import DistillationTrainer
from advanced.distillation.student_model import CompactMuRILStudent
from multitask.data.collator import MultiTaskDataCollator
from multitask.data.dataset import build_scaffold_dataset
from multitask.model.multitask_model import MultiTaskModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_distillation")


def main() -> int:
    parser = argparse.ArgumentParser(description="Distill MultiTaskModel into student.")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output-dir", type=str, default="multitask/checkpoints/distilled_student")
    args = parser.parse_args()

    logger.info("Initializing teacher and 4-layer student...")
    teacher = MultiTaskModel.from_config(encoder_name="muril")
    student = CompactMuRILStudent(base_encoder_name="google/muril-base-cased", num_layers=4)
    student.init_from_teacher(teacher.encoder)

    ds = build_scaffold_dataset(teacher.tokenizer, "hindi_english", n_samples=30)
    collator = MultiTaskDataCollator(tokenizer=teacher.tokenizer)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collator)

    distiller = DistillationTrainer(
        teacher_model=teacher,
        student_model=student,
        device=args.device,
        output_dir=_ROOT / args.output_dir,
    )
    for ep in range(1, args.epochs + 1):
        res = distiller.train_epoch(loader)
        logger.info("Distillation Epoch %d/%d — Loss: %.4f (KD: %.4f, Hard: %.4f)", ep, args.epochs, res["loss"], res["kd_loss"], res["hard_loss"])

    student.save_pretrained(_ROOT / args.output_dir)
    logger.info("Distillation completed. Student checkpoint saved in %s", args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
