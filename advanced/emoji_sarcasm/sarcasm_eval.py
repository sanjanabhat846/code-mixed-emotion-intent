"""
advanced/emoji_sarcasm/sarcasm_eval.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Sarcasm slice detection and error rate evaluation.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

from advanced.emoji_sarcasm.emoji_encoder import compute_emoji_valence, extract_emojis

logger = logging.getLogger(__name__)

# Markers often indicating irony / sarcasm in Indian code-mixed context
SARCASM_LEXICAL_MARKERS = [
    "waah", "bohot accha", "bohot badhiya", "kya baat hai", "great job yaar",
    "claps", "genius", "super guru", "tumba chennagide", "koti namaskara",
    "shabash", "slow claps", "proud of you yaar",
]


def is_sarcastic_candidate(text: str, emotion_labels: list[str] | None = None) -> bool:
    """
    Detect if utterance is a sarcasm candidate based on:
      1. Presence of sarcastic lexical markers.
      2. Incongruence between positive emojis/words and negative emotions (ANGER, SADNESS, STRESS).
    """
    text_lower = text.lower()
    has_marker = any(m in text_lower for m in SARCASM_LEXICAL_MARKERS)

    emojis = extract_emojis(text)
    emoji_val = compute_emoji_valence(emojis)

    # Incongruence: positive emoji with negative ground truth emotion
    negative_emotions = {"ANGER", "SADNESS", "STRESS_FRUSTRATION"}
    has_incongruence = False
    if emotion_labels:
        is_neg = any(e in negative_emotions for e in emotion_labels)
        if emoji_val > 0.4 and is_neg:
            has_incongruence = True

    return has_marker or has_incongruence


class SarcasmEvaluator:
    """Evaluates error rates specifically on sarcastic code-mixed slices."""

    def filter_sarcasm_slice(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        slice_records = []
        for r in records:
            txt = r.get("normalized_text") or r.get("original_text", "")
            ems = r.get("emotion_labels", [])
            if is_sarcastic_candidate(txt, ems):
                slice_records.append(r)
        return slice_records

    def evaluate_slice(
        self,
        y_true_em: np.ndarray,
        y_pred_em: np.ndarray,
        y_true_int: np.ndarray,
        y_pred_int: np.ndarray,
        sarcasm_indices: list[int],
    ) -> dict[str, Any]:
        """Compute metrics specifically on the sarcasm subset."""
        if not sarcasm_indices:
            return {"slice_size": 0, "emotion_macro_f1": 0.0, "intent_macro_f1": 0.0}

        idx = np.array(sarcasm_indices)
        sub_true_em = y_true_em[idx]
        sub_pred_em = y_pred_em[idx]
        sub_true_int = y_true_int[idx]
        sub_pred_int = y_pred_int[idx]

        em_f1 = float(f1_score(sub_true_em, sub_pred_em, average="macro", zero_division=0))
        int_f1 = float(f1_score(sub_true_int, sub_pred_int, average="macro", zero_division=0))

        # Error rates
        em_err = float(np.mean(np.any(sub_true_em != sub_pred_em, axis=1)))
        int_err = float(np.mean(sub_true_int != sub_pred_int))

        return {
            "slice_size": len(idx),
            "emotion_macro_f1": em_f1,
            "intent_macro_f1": int_f1,
            "emotion_error_rate": em_err,
            "intent_error_rate": int_err,
        }
