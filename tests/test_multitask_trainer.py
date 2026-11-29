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


def test_weighted_loss_with_intent_weights():
    import torch
    from multitask.model.loss import WeightedMultiTaskLoss

    w_int = torch.tensor([1.0, 2.0, 1.0, 1.5, 1.0, 1.0])
    loss_fn = WeightedMultiTaskLoss(strategy="fixed", intent_weight=w_int)
    res = loss_fn(
        emotion_logits=torch.randn(2, 6, requires_grad=True),
        intent_logits=torch.randn(2, 6, requires_grad=True),
        lid_logits=torch.randn(2, 4, 5, requires_grad=True),
        emotion_labels=torch.randint(0, 2, (2, 6)).float(),
        intent_labels=torch.randint(0, 6, (2,)),
        lid_labels=torch.randint(0, 5, (2, 4)),
        lid_loss_mask=torch.ones(2, 4),
    )
    assert res["loss"].dim() == 0
    res["loss"].backward()


def test_predictor_handles_preprocessed_message():
    from types import SimpleNamespace
    import torch
    from multitask.inference.predictor import MultiTaskPredictor

    predictor = object.__new__(MultiTaskPredictor)
    predictor.device = torch.device("cpu")
    predictor.emotion_threshold = 0.5
    predictor.preprocessor = SimpleNamespace(
        process=lambda text, language_pair="hindi_english": SimpleNamespace(normalized_text="normalized hello yaar")
    )

    class DummyTok:
        def __call__(self, text, max_length=128, padding="max_length", truncation=True, return_tensors="pt", return_offsets_mapping=True):
            words = text.split()
            offs = []
            pos = 0
            for w in words:
                offs.append((pos, pos + len(w)))
                pos += len(w) + 1
            return {
                "input_ids": torch.ones((1, len(words)), dtype=torch.long),
                "attention_mask": torch.ones((1, len(words)), dtype=torch.long),
                "offset_mapping": torch.tensor([offs], dtype=torch.long),
            }

    class DummyModel:
        max_seq_length = 128
        def __call__(self, input_ids, attention_mask):
            b, t = input_ids.shape
            return SimpleNamespace(
                emotion_logits=torch.zeros((b, 6)),
                intent_logits=torch.zeros((b, 6)),
                lid_logits=torch.zeros((b, t, 5)),
            )

    predictor.tokenizer = DummyTok()
    predictor.model = DummyModel()
    out = predictor.predict("RAW HELLO YAAR!!", language_pair="hindi_english")
    assert out["normalized_text"] == "normalized hello yaar"
    assert len(out["token_lids"]) == 3


def test_bilstm_config_override_preserves_nested_training_keys():
    from baselines.neural.bilstm_fasttext import BiLSTMBaseline

    b = BiLSTMBaseline(
        task="intent",
        language_pair="kannada_english",
        config_override={"training": {"epochs": 1}},
        device="cpu",
    )
    assert b.cfg["training"]["epochs"] == 1
    assert "batch_size" in b.cfg["training"]
    assert "learning_rate" in b.cfg["training"]
