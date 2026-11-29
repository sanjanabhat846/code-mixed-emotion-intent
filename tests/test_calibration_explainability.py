"""
tests/test_calibration_explainability.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Unit tests for Temperature Scaling, Selective Prediction, and Token Attributions.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from advanced.calibration.selective_predictor import SelectivePredictor
from advanced.calibration.temperature_scaling import ModelCalibrator, compute_ece
from advanced.explainability.visualizer import ExplanationVisualizer


def test_compute_ece():
    probs = np.array([
        [0.9, 0.1],
        [0.8, 0.2],
        [0.4, 0.6],
    ])
    labels = np.array([0, 0, 1])
    ece = compute_ece(probs, labels, n_bins=5)
    assert 0.0 <= ece <= 1.0


def test_temperature_scaling_calibrator():
    calibrator = ModelCalibrator(init_temperature=1.0)
    logits = torch.randn(10, 6)
    labels = torch.randint(0, 6, (10,))
    opt_t = calibrator.fit(logits, labels, max_iter=5)
    assert opt_t > 0.0
    scaled = calibrator(logits)
    assert scaled.shape == logits.shape


def test_selective_predictor():
    predictor = SelectivePredictor(threshold=0.5, fallback_label="UNCERTAIN")

    # High confidence
    res1 = predictor.predict_single(np.array([0.9, 0.1]), ["Joy", "Sadness"])
    assert res1["label"] == "Joy"
    assert res1["is_uncertain"] is False

    # Low confidence
    res2 = predictor.predict_single(np.array([0.45, 0.40]), ["Joy", "Sadness"])
    assert res2["label"] == "UNCERTAIN"
    assert res2["is_uncertain"] is True


def test_explanation_visualizer():
    tokens = ["kya", "baat", "hai"]
    attributions = [0.1, 0.8, 0.3]
    term_out = ExplanationVisualizer.render_terminal(tokens, attributions)
    html_out = ExplanationVisualizer.render_html(tokens, attributions)
    assert "baat" in term_out
    assert "<span" in html_out


def test_integrated_gradients_explainer_non_uniform():
    from advanced.explainability.attribution import IntegratedGradientsExplainer

    class ToyEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(50, 16)
        def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None):
            x = inputs_embeds if inputs_embeds is not None else self.embedding(input_ids)
            class Out:
                pass
            o = Out()
            o.last_hidden_state = torch.tanh(x)
            return o

    class ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = ToyEncoder()
            self.emotion_head = torch.nn.Linear(16, 6)
            self.intent_head = torch.nn.Linear(16, 6)

    torch.manual_seed(0)
    explainer = IntegratedGradientsExplainer(ToyModel(), num_steps=5)
    scores = explainer.explain_tokens(
        torch.tensor([[1, 2, 3, 4]]),
        torch.ones((1, 4), dtype=torch.long),
        task="intent",
    )
    assert len(scores) == 4
    assert all(s >= 0.0 for s in scores)
    assert sum(scores) == pytest.approx(1.0, abs=1e-4) or sum(scores) == 0.0
