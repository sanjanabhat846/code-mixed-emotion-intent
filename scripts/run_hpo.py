#!/usr/bin/env python3
"""
scripts/run_hpo.py
━━━━━━━━━━━━━━━━━━
Run Optuna hyperparameter optimisation for Phase 5 Multi-Task Model.

Usage
─────
    python scripts/run_hpo.py --n-trials 10 --encoder muril --device cpu
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from multitask.hpo.optuna_search import OptunaHPO

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_hpo")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Optuna HPO for MultiTaskModel.")
    parser.add_argument("--n-trials", type=int, default=10, help="Number of trials to run.")
    parser.add_argument("--encoder", type=str, default="muril", help="Encoder to optimise.")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    hpo = OptunaHPO(
        config_path=_ROOT / "configs" / "multitask_config.yaml",
        encoder_name=args.encoder,
        n_trials=args.n_trials,
        output_dir=_ROOT / "reports" / "hpo",
        device=args.device,
    )
    results = hpo.run()
    logger.info("HPO complete! Results: %s", results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
