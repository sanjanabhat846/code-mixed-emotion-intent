"""
multitask/training/callbacks.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Callbacks for the MultiTaskTrainer.

Includes:
  • EarlyStoppingByMacroF1: early stopping tracking val mean_macro_f1
  • WandbFreeLogger: local JSON-based structured logger for training/eval metrics
  • ModelCheckpointCallback: manages saving the best checkpoint state
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class EarlyStoppingByMacroF1:
    """Early stopping on validation macro-F1 (or any configured metric)."""

    def __init__(self, patience: int = 3, min_delta: float = 1e-4, mode: str = "max") -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_score: float | None = None
        self.counter: int = 0
        self.early_stop: bool = False

    def step(self, score: float) -> bool:
        """
        Update score and return True if this is a new best score.
        Sets self.early_stop = True if patience exceeded.
        """
        if self.best_score is None:
            self.best_score = score
            self.counter = 0
            return True

        if self.mode == "max":
            improved = score > (self.best_score + self.min_delta)
        else:
            improved = score < (self.best_score - self.min_delta)

        if improved:
            self.best_score = score
            self.counter = 0
            return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return False


class WandbFreeLogger:
    """Logs epoch metrics and loss history to local JSON files (no external SaaS required)."""

    def __init__(self, log_dir: str | Path, run_name: str = "run") -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.run_name = run_name
        self.log_file = self.log_dir / f"{run_name}_metrics.jsonl"
        self.history: list[dict[str, Any]] = []

    def log(self, step_or_epoch: int, metrics: dict[str, Any], prefix: str = "eval") -> None:
        payload = {
            "epoch": step_or_epoch,
            "prefix": prefix,
            **metrics,
        }
        self.history.append(payload)
        with self.log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, default=str) + "\n")

    def save_summary(self, summary: dict[str, Any]) -> None:
        summary_path = self.log_dir / f"{self.run_name}_summary.json"
        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, default=str)
