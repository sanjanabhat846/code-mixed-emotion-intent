#!/usr/bin/env python3
"""
scripts/run_dapt.py
━━━━━━━━━━━━━━━━━━━
Run Domain-Adaptive Pre-Training (MLM) on unlabelled code-mixed corpus.

Usage
─────
    python3 scripts/run_dapt.py --epochs 1 --batch-size 8 --device cpu
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from advanced.dapt.pretrain_mlm import DomainAdaptiveTrainer
from baselines.common.data_loader import _generate_scaffold, _load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_dapt")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run DAPT Masked Language Model training.")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output-dir", type=str, default="multitask/checkpoints/dapt_muril")
    args = parser.parse_args()

    # Load raw text from processed or generate unlabelled text
    processed_dir = _ROOT / "data" / "processed"
    all_texts: list[str] = []
    for p in sorted(processed_dir.glob("*/*preprocessed*.jsonl")):
        import json
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    txt = rec.get("normalized_text") or rec.get("original_text", "")
                    if txt:
                        all_texts.append(txt)

    if not all_texts:
        cfg = _load_config()
        scaffold_kn = _generate_scaffold("kannada_english", 50, 42, cfg)
        scaffold_hi = _generate_scaffold("hindi_english", 50, 42, cfg)
        all_texts = [r["normalized_text"] for r in (scaffold_kn + scaffold_hi)]

    trainer = DomainAdaptiveTrainer(
        base_encoder="google/muril-base-cased",
        device=args.device,
        output_dir=_ROOT / args.output_dir,
    )
    res = trainer.train(all_texts, epochs=args.epochs, batch_size=args.batch_size)
    logger.info("DAPT complete. Results: %s", res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
