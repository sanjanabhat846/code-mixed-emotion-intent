"""
tests/test_multitask_model.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Unit tests for MultiTaskModel, task heads, and loss functions.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from multitask.model.heads import EmotionHead, IntentHead, LIDHead
from multitask.model.loss import (
    FocalLoss,
    UncertaintyWeighting,
    WeightedMultiTaskLoss,
    compute_class_weights,
)
from multitask.model.multitask_model import (
    EMOTION_LABELS,
    INTENT_LABELS,
    LID_LABELS,
    MultiTaskModel,
    MultiTaskOutput,
)


class DummyEncoder(nn.Module):
    """Toy encoder for fast testing without downloading weights."""
    def __init__(self, hidden_size: int = 64) -> None:
        super().__init__()
        self.embedding = nn.Embedding(100, hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **kwargs):
        seq_out = self.embedding(input_ids)
        class Output:
            pass
        out = Output()
        out.last_hidden_state = seq_out
        out.pooler_output = seq_out[:, 0, :]
        return out


def test_emotion_head():
    head = EmotionHead(hidden_size=64, num_labels=6)
    x = torch.randn(4, 64)
    logits = head(x)
    assert logits.shape == (4, 6)
    preds = head.predict(x, threshold=0.5)
    assert preds.shape == (4, 6)
    assert set(preds.unique().tolist()).issubset({0, 1})


def test_intent_head():
    head = IntentHead(hidden_size=64, num_labels=6)
    x = torch.randn(4, 64)
    logits = head(x)
    assert logits.shape == (4, 6)
    preds = head.predict(x)
    assert preds.shape == (4,)
    assert all(0 <= p < 6 for p in preds.tolist())


def test_lid_head():
    head = LIDHead(hidden_size=64, num_labels=5)
    x = torch.randn(4, 16, 64)
    logits = head(x)
    assert logits.shape == (4, 16, 5)
    preds = head.predict(x)
    assert preds.shape == (4, 16)
    assert all(0 <= p < 5 for p in preds.flatten().tolist())


def test_focal_loss_binary():
    fl = FocalLoss(gamma=2.0, mode="binary")
    logits = torch.randn(4, 6, requires_grad=True)
    targets = torch.randint(0, 2, (4, 6)).float()
    loss = fl(logits, targets)
    assert loss.dim() == 0
    assert loss.item() >= 0
    loss.backward()
    assert logits.grad is not None


def test_focal_loss_multiclass():
    fl = FocalLoss(gamma=2.0, mode="multiclass")
    logits = torch.randn(4, 6, requires_grad=True)
    targets = torch.randint(0, 6, (4,))
    loss = fl(logits, targets)
    assert loss.dim() == 0
    assert loss.item() >= 0
    loss.backward()
    assert logits.grad is not None


def test_uncertainty_weighting():
    uw = UncertaintyWeighting(n_tasks=3)
    losses = [
        torch.tensor(1.5, requires_grad=True),
        torch.tensor(0.8, requires_grad=True),
        torch.tensor(0.4, requires_grad=True),
    ]
    comb_loss, weights = uw(losses)
    assert comb_loss.dim() == 0
    assert len(weights) == 3
    comb_loss.backward()
    assert uw.log_vars.grad is not None


def test_weighted_multitask_loss():
    wml = WeightedMultiTaskLoss(strategy="uncertainty")
    B, T = 2, 8
    em_logits = torch.randn(B, 6, requires_grad=True)
    int_logits = torch.randn(B, 6, requires_grad=True)
    lid_logits = torch.randn(B, T, 5, requires_grad=True)

    em_labels = torch.randint(0, 2, (B, 6)).float()
    int_labels = torch.randint(0, 6, (B,))
    lid_labels = torch.randint(0, 5, (B, T))
    lid_labels[:, 5:] = -100  # padding
    lid_loss_mask = torch.ones(B, T)

    res = wml(
        emotion_logits=em_logits,
        intent_logits=int_logits,
        lid_logits=lid_logits,
        emotion_labels=em_labels,
        intent_labels=int_labels,
        lid_labels=lid_labels,
        lid_loss_mask=lid_loss_mask,
    )

    assert "loss" in res
    assert "loss_emotion" in res
    assert "loss_intent" in res
    assert "loss_lid" in res
    res["loss"].backward()
    assert em_logits.grad is not None


def test_compute_class_weights():
    labels = [0, 0, 0, 1, 1, 2]
    weights = compute_class_weights(labels, num_classes=3)
    assert weights.shape == (3,)
    assert weights[2] > weights[0]  # class 2 is rarest
