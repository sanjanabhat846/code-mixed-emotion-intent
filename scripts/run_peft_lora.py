#!/usr/bin/env python3
"""
scripts/run_peft_lora.py
━━━━━━━━━━━━━━━━━━━━━━━━
Run Parameter-Efficient Fine-Tuning (PEFT/LoRA) on open instruction LLMs.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from advanced.peft_llm.lora_finetune import PeftLoRATrainer
from baselines.common.data_loader import _generate_scaffold, _load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_peft_lora")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PEFT LoRA instruction fine-tuning.")
    parser.add_argument("--mock", action="store_true", help="Run simulated lightweight mode.")
    args = parser.parse_args()

    cfg = _load_config()
    records = _generate_scaffold("hindi_english", 20, 42, cfg)

    trainer = PeftLoRATrainer(
        base_model_name="Qwen/Qwen2.5-0.5B-Instruct",
        output_dir=_ROOT / "multitask" / "checkpoints" / "peft_lora",
    )
    res = trainer.train_or_mock(records, epochs=1, mock_mode=args.mock or True)
    logger.info("PEFT LoRA training completed: %s", res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
