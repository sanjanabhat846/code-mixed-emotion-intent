"""
advanced/calibration/selective_predictor.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Selective prediction: Rejection and "UNCERTAIN" fallback for low-confidence inputs.
"""

from __future__ import annotations

from typing import Any
import numpy as np


class SelectivePredictor:
    """Wraps model predictions and returns 'UNCERTAIN' when confidence < threshold."""

    def __init__(self, threshold: float = 0.45, fallback_label: str = "UNCERTAIN") -> None:
        self.threshold = threshold
        self.fallback_label = fallback_label

    def predict_single(self, probabilities: np.ndarray, class_labels: list[str]) -> dict[str, Any]:
        max_prob = float(np.max(probabilities))
        best_idx = int(np.argmax(probabilities))

        if max_prob < self.threshold:
            return {
                "label": self.fallback_label,
                "confidence": max_prob,
                "is_uncertain": True,
            }

        return {
            "label": class_labels[best_idx],
            "confidence": max_prob,
            "is_uncertain": False,
        }

    def evaluate_coverage(
        self,
        probabilities: np.ndarray,
        true_labels: np.ndarray,
        class_labels: list[str],
    ) -> dict[str, float]:
        """Compute coverage and accuracy on the accepted (confident) subset."""
        confidences = np.max(probabilities, axis=1)
        predictions = np.argmax(probabilities, axis=1)

        accepted_mask = confidences >= self.threshold
        coverage = float(np.mean(accepted_mask))

        if np.sum(accepted_mask) > 0:
            accepted_acc = float(np.mean(predictions[accepted_mask] == true_labels[accepted_mask]))
        else:
            accepted_acc = 0.0

        all_acc = float(np.mean(predictions == true_labels))

        return {
            "coverage": coverage,
            "accepted_accuracy": accepted_acc,
            "overall_accuracy": all_acc,
            "rejection_rate": 1.0 - coverage,
        }
