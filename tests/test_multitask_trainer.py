"""
tests/test_multitask_trainer.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Unit tests for MultiTaskMetrics, Callbacks, Curriculum, and Predictor.
"""

from __future__ import annotations

import numpy as np
import pytest

from multitask.training.callbacks import EarlyStoppingByMacroF1, WandbFreeLogger
from multitask.training.curriculum import CrossLingualCurriculum
from multitask.training.metrics import MultiTaskMetrics


def test_multitask_metrics_computation():
    metrics = MultiTaskMetrics()

    # Emotion
    y_em_true = np.array([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]])
    y_em_pred = np.array([[1, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0]])
    em_res = metrics.compute_emotion_metrics(y_em_true, y_em_pred)
    assert "macro_f1" in em_res
    assert "per_class_f1" in em_res
    assert em_res["accuracy"] == 0.5

    # Intent
    y_int_true = np.array([0, 1, 2])
    y_int_pred = np.array([0, 1, 0])
    int_res = metrics.compute_intent_metrics(y_int_true, y_int_pred)
    assert "macro_f1" in int_res
    assert int_res["accuracy"] == pytest.approx(2.0 / 3.0)

    # LID
    y_lid_true = np.array([[0, 1, -100]])
    y_lid_pred = np.array([[0, 1, 2]])
    lid_res = metrics.compute_lid_metrics(y_lid_true, y_lid_pred)
    assert lid_res["accuracy"] == 1.0
    assert lid_res["n_tokens"] == 2

    # Joint
    all_res = metrics.compute_all(
        y_em_true, y_em_pred,
        y_int_true, y_int_pred,
        y_lid_true, y_lid_pred,
    )
    assert "mean_macro_f1" in all_res


def test_early_stopping():
    stopper = EarlyStoppingByMacroF1(patience=2, min_delta=1e-3)
    assert stopper.step(0.50) is True
    assert stopper.step(0.55) is True
    assert stopper.step(0.54) is False
    assert stopper.early_stop is False
    assert stopper.step(0.53) is False
    assert stopper.early_stop is True


def test_wandb_free_logger(tmp_path):
    logger = WandbFreeLogger(log_dir=tmp_path, run_name="test_run")
    logger.log(1, {"loss": 0.5, "macro_f1": 0.6})
    logger.save_summary({"best_score": 0.6})

    assert (tmp_path / "test_run_metrics.jsonl").exists()
    assert (tmp_path / "test_run_summary.json").exists()


def test_curriculum_stages():
    curric = CrossLingualCurriculum()
    assert len(curric.stages) == 2
    assert curric.stages[0].language_pairs == ["hindi_english"]
    assert "kannada_english" in curric.stages[1].language_pairs
