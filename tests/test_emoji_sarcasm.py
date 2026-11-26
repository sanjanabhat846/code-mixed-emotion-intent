"""
tests/test_emoji_sarcasm.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━
Unit tests for Emoji feature extraction and Sarcasm slice evaluation.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from advanced.emoji_sarcasm.emoji_encoder import (
    EmojiEmbeddingProjection,
    compute_emoji_valence,
    extract_emojis,
)
from advanced.emoji_sarcasm.sarcasm_eval import SarcasmEvaluator, is_sarcastic_candidate


def test_emoji_extraction_and_valence():
    text = "Bohot badiya kaam kiya 😂🔥 super!"
    emojis = extract_emojis(text)
    assert "😂" in emojis
    assert "🔥" in emojis
    valence = compute_emoji_valence(emojis)
    assert valence > 0.5


def test_emoji_embedding_projection():
    proj = EmojiEmbeddingProjection(out_dim=32)
    texts = ["Great job! 😂", "Very bad 😡😭", "Normal message without emojis"]
    emb = proj(texts, device=torch.device("cpu"))
    assert emb.shape == (3, 32)
    assert emb.requires_grad


def test_sarcasm_slice_evaluator():
    records = [
        {"normalized_text": "waah kya baat hai bohot badhiya kaam kiya", "emotion_labels": ["ANGER"]},
        {"normalized_text": "great job yaar 🤣", "emotion_labels": ["STRESS_FRUSTRATION"]},
        {"normalized_text": "namaste mujhe help chahiye", "emotion_labels": ["NEUTRAL"]},
    ]

    evaluator = SarcasmEvaluator()
    sarcasm_slice = evaluator.filter_sarcasm_slice(records)
    assert len(sarcasm_slice) == 2

    # Test slice evaluation metrics
    y_true_em = np.array([[1, 0], [0, 1]])
    y_pred_em = np.array([[1, 0], [1, 0]])
    y_true_int = np.array([0, 1])
    y_pred_int = np.array([0, 0])

    res = evaluator.evaluate_slice(y_true_em, y_pred_em, y_true_int, y_pred_int, sarcasm_indices=[0, 1])
    assert "emotion_error_rate" in res
    assert "intent_error_rate" in res
    assert res["slice_size"] == 2
