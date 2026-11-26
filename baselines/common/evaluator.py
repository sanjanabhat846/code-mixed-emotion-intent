"""
baselines/common/evaluator.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Evaluation utilities for Phase 4 baselines.

Computes, for every model × task × language-pair × seed combination:
  • macro-F1
  • weighted-F1
  • accuracy
  • per-class F1

Then aggregates over seeds: mean ± std.

Usage
-----
    from baselines.common.evaluator import Evaluator
    ev = Evaluator()

    # Single-seed evaluation
    result = ev.evaluate(
        y_true=y_test,
        y_pred=y_pred,
        task="intent",
        label_names=INTENT_LABELS,
        language_pair="kannada_english",
        model_name="tfidf_lr",
        seed=42,
    )

    # Aggregate across seeds after collecting individual results
    summary = ev.aggregate(results_list)
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
)

logger = logging.getLogger(__name__)


# ─── Single-seed evaluation ───────────────────────────────────────────────────

class Evaluator:
    """Compute and aggregate classification metrics for baseline models."""

    # ── Single evaluation ─────────────────────────────────────────────────────

    def evaluate(
        self,
        y_true: Any,
        y_pred: Any,
        task: str,
        label_names: list[str],
        language_pair: str,
        model_name: str,
        seed: int,
        split: str = "test",
    ) -> dict[str, Any]:
        """
        Evaluate predictions for a single seed.

        Parameters
        ----------
        y_true : array-like
            Ground-truth labels. For *emotion* (multi-label): 2-D binary array.
            For *intent* (single-label): 1-D list/array of class strings or ints.
        y_pred : array-like
            Model predictions in the same format as y_true.
        task : str
            ``"emotion"`` or ``"intent"``.
        label_names : list[str]
            Ordered label names (matches columns of y_true/y_pred).
        language_pair : str
            ``"kannada_english"`` or ``"hindi_english"``.
        model_name : str
            Descriptive model identifier (e.g. ``"tfidf_lr"``).
        seed : int
            Random seed used for this run (for aggregation).
        split : str
            Which split was evaluated (``"test"`` / ``"val"``).

        Returns
        -------
        dict with all metrics.
        """
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        if task == "emotion":
            result = self._eval_multilabel(y_true, y_pred, label_names)
        else:
            result = self._eval_multiclass(y_true, y_pred, label_names)

        result.update(
            {
                "model": model_name,
                "task": task,
                "language_pair": language_pair,
                "seed": seed,
                "split": split,
                "n_samples": int(len(y_true)),
            }
        )
        logger.info(
            "[%s | %s | %s | seed=%d] macro_f1=%.4f  weighted_f1=%.4f  acc=%.4f",
            model_name, task, language_pair, seed,
            result["macro_f1"], result["weighted_f1"], result["accuracy"],
        )
        return result

    # ── Seed aggregation ──────────────────────────────────────────────────────

    def aggregate(
        self,
        results: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """
        Aggregate a list of single-seed result dicts into mean ± std.

        All results in the list must share the same (model, task, language_pair).

        Returns
        -------
        dict with ``mean_*`` and ``std_*`` variants of every numeric metric,
        plus the original ``results`` list under ``"seed_results"``.
        """
        if not results:
            raise ValueError("Empty results list passed to aggregate().")

        # Validate homogeneity
        model  = results[0]["model"]
        task   = results[0]["task"]
        lp     = results[0]["language_pair"]

        scalar_keys = ["macro_f1", "weighted_f1", "accuracy"]
        per_class_key = "per_class_f1"

        aggregated: dict[str, Any] = {
            "model":         model,
            "task":          task,
            "language_pair": lp,
            "n_seeds":       len(results),
            "seed_results":  results,
        }

        # Scalar metrics
        for k in scalar_keys:
            vals = [r[k] for r in results if k in r]
            if vals:
                aggregated[f"mean_{k}"] = float(np.mean(vals))
                aggregated[f"std_{k}"]  = float(np.std(vals, ddof=1 if len(vals) > 1 else 0))

        # Per-class F1 — aggregate label-by-label
        if results and per_class_key in results[0]:
            label_names = list(results[0][per_class_key].keys())
            aggregated["per_class_f1"] = {}
            for lbl in label_names:
                vals = [r[per_class_key][lbl] for r in results if lbl in r.get(per_class_key, {})]
                if vals:
                    aggregated["per_class_f1"][lbl] = {
                        "mean": float(np.mean(vals)),
                        "std":  float(np.std(vals, ddof=1 if len(vals) > 1 else 0)),
                    }

        return aggregated

    # ── Internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _eval_multilabel(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        label_names: list[str],
    ) -> dict[str, Any]:
        """Metrics for multi-label classification (emotion task)."""
        macro_f1    = float(f1_score(y_true, y_pred, average="macro",    zero_division=0))
        weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
        # Accuracy = exact-match (all labels must match)
        accuracy    = float(accuracy_score(y_true, y_pred))

        per_label_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
        per_class = {
            label: float(per_label_f1[i])
            for i, label in enumerate(label_names)
            if i < len(per_label_f1)
        }
        return {
            "macro_f1":    macro_f1,
            "weighted_f1": weighted_f1,
            "accuracy":    accuracy,
            "per_class_f1": per_class,
        }

    @staticmethod
    def _eval_multiclass(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        label_names: list[str],
    ) -> dict[str, Any]:
        """Metrics for single-label classification (intent task)."""
        macro_f1    = float(f1_score(y_true, y_pred, average="macro",    zero_division=0, labels=label_names))
        weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0, labels=label_names))
        accuracy    = float(accuracy_score(y_true, y_pred))

        per_class_f1_arr = f1_score(
            y_true, y_pred, average=None, zero_division=0, labels=label_names
        )
        per_class = {
            label: float(per_class_f1_arr[i])
            for i, label in enumerate(label_names)
        }
        return {
            "macro_f1":    macro_f1,
            "weighted_f1": weighted_f1,
            "accuracy":    accuracy,
            "per_class_f1": per_class,
        }

    # ── Pretty printing helpers ───────────────────────────────────────────────

    @staticmethod
    def format_summary_row(agg: dict[str, Any]) -> str:
        """Return a compact one-line summary of an aggregated result."""
        return (
            f"{agg['model']:30s} | {agg['task']:7s} | {agg['language_pair']:18s} | "
            f"macro_F1={agg.get('mean_macro_f1', 0):.4f}±{agg.get('std_macro_f1', 0):.4f}  "
            f"wF1={agg.get('mean_weighted_f1', 0):.4f}±{agg.get('std_weighted_f1', 0):.4f}  "
            f"acc={agg.get('mean_accuracy', 0):.4f}±{agg.get('std_accuracy', 0):.4f}"
        )

    @staticmethod
    def build_markdown_table(aggregated_results: list[dict[str, Any]]) -> str:
        """
        Render a Markdown results table from a list of aggregated result dicts.
        Columns: Model | Task | Language Pair | Macro-F1 (mean±std) | wF1 | Acc
        """
        header = (
            "| Model | Task | Language Pair | Macro-F1 (↑) | Weighted-F1 (↑) | Accuracy (↑) |\n"
            "|---|---|---|---|---|---|\n"
        )
        rows = []
        for r in aggregated_results:
            mf1 = f"{r.get('mean_macro_f1', 0):.4f} ± {r.get('std_macro_f1', 0):.4f}"
            wf1 = f"{r.get('mean_weighted_f1', 0):.4f} ± {r.get('std_weighted_f1', 0):.4f}"
            acc = f"{r.get('mean_accuracy', 0):.4f} ± {r.get('std_accuracy', 0):.4f}"
            rows.append(
                f"| {r['model']} | {r['task']} | {r['language_pair']} "
                f"| {mf1} | {wf1} | {acc} |"
            )
        return header + "\n".join(rows)
