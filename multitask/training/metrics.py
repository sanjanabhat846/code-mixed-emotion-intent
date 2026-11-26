"""
multitask/training/metrics.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Metrics computation for Phase 5 Multi-Task Model.

Evaluates all three heads simultaneously:
  • Emotion (multi-label): macro-F1, weighted-F1, exact-match accuracy, per-class F1
  • Intent  (single-label): macro-F1, weighted-F1, accuracy, per-class F1
  • LID     (token-level): macro-F1, weighted-F1, accuracy, per-class F1 (masked)

Primary early-stopping criterion:
  mean_macro_f1 = (emotion_macro_f1 + intent_macro_f1) / 2.0
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from multitask.model.multitask_model import EMOTION_LABELS, INTENT_LABELS, LID_LABELS

logger = logging.getLogger(__name__)


class MultiTaskMetrics:
    """Computes evaluation metrics across Emotion, Intent, and LID tasks."""

    def __init__(
        self,
        emotion_labels: list[str] | None = None,
        intent_labels: list[str] | None = None,
        lid_labels: list[str] | None = None,
        emotion_threshold: float = 0.5,
    ) -> None:
        self.emotion_labels = emotion_labels or EMOTION_LABELS
        self.intent_labels = intent_labels or INTENT_LABELS
        self.lid_labels = lid_labels or LID_LABELS
        self.emotion_threshold = emotion_threshold

    def compute_emotion_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> dict[str, Any]:
        """
        Evaluate multi-label emotion predictions.

        Parameters
        ----------
        y_true : np.ndarray shape [N, 6], binary (0 or 1)
        y_pred : np.ndarray shape [N, 6], binary (0 or 1)
        """
        if len(y_true) == 0:
            return {"macro_f1": 0.0, "weighted_f1": 0.0, "accuracy": 0.0, "per_class_f1": {}}

        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
        # Exact-match accuracy for multi-label
        exact_match = float(np.all(y_true == y_pred, axis=1).mean())

        per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
        per_class_dict = {
            self.emotion_labels[i]: float(per_class[i])
            for i in range(min(len(self.emotion_labels), len(per_class)))
        }

        return {
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "accuracy": exact_match,
            "per_class_f1": per_class_dict,
        }

    def compute_intent_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> dict[str, Any]:
        """
        Evaluate single-label intent predictions.

        Parameters
        ----------
        y_true : np.ndarray shape [N], integer class indices
        y_pred : np.ndarray shape [N], integer class indices
        """
        if len(y_true) == 0:
            return {"macro_f1": 0.0, "weighted_f1": 0.0, "accuracy": 0.0, "per_class_f1": {}}

        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
        acc = float(accuracy_score(y_true, y_pred))

        n_classes = len(self.intent_labels)
        all_labels = list(range(n_classes))
        per_class = f1_score(y_true, y_pred, labels=all_labels, average=None, zero_division=0)
        per_class_dict = {
            self.intent_labels[i]: float(per_class[i])
            for i in range(min(n_classes, len(per_class)))
        }

        return {
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "accuracy": acc,
            "per_class_f1": per_class_dict,
        }

    def compute_lid_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        loss_mask: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """
        Evaluate token-level LID predictions.

        Parameters
        ----------
        y_true    : np.ndarray shape [N, T], integer tags (-100 for pad/ignore)
        y_pred    : np.ndarray shape [N, T], predicted integer tags
        loss_mask : np.ndarray shape [N, T], optional binary mask (1 keep, 0 ignore)
        """
        flat_true = y_true.flatten()
        flat_pred = y_pred.flatten()

        valid_mask = flat_true != -100
        if loss_mask is not None:
            valid_mask = valid_mask & (loss_mask.flatten() > 0.5)

        valid_true = flat_true[valid_mask]
        valid_pred = flat_pred[valid_mask]

        if len(valid_true) == 0:
            return {
                "macro_f1": 0.0,
                "weighted_f1": 0.0,
                "accuracy": 0.0,
                "per_class_f1": {},
                "n_tokens": 0,
            }

        macro_f1 = float(f1_score(valid_true, valid_pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(valid_true, valid_pred, average="weighted", zero_division=0))
        acc = float(accuracy_score(valid_true, valid_pred))

        n_classes = len(self.lid_labels)
        all_labels = list(range(n_classes))
        per_class = f1_score(valid_true, valid_pred, labels=all_labels, average=None, zero_division=0)
        per_class_dict = {
            self.lid_labels[i]: float(per_class[i])
            for i in range(min(n_classes, len(per_class)))
        }

        return {
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "accuracy": acc,
            "per_class_f1": per_class_dict,
            "n_tokens": int(len(valid_true)),
        }

    def compute_all(
        self,
        emotion_true: np.ndarray,
        emotion_pred: np.ndarray,
        intent_true: np.ndarray,
        intent_pred: np.ndarray,
        lid_true: np.ndarray,
        lid_pred: np.ndarray,
        lid_mask: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """
        Compute joint metrics dictionary.
        """
        em_res = self.compute_emotion_metrics(emotion_true, emotion_pred)
        int_res = self.compute_intent_metrics(intent_true, intent_pred)
        lid_res = self.compute_lid_metrics(lid_true, lid_pred, lid_mask)

        mean_macro_f1 = float((em_res["macro_f1"] + int_res["macro_f1"]) / 2.0)

        return {
            "mean_macro_f1": mean_macro_f1,
            "emotion": em_res,
            "intent": int_res,
            "lid": lid_res,
        }
