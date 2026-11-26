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
