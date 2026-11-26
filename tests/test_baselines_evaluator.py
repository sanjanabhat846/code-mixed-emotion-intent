"""
tests/test_baselines_evaluator.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Unit tests for baselines.common.evaluator.Evaluator.

Tests metric computation (perfect predictor, random predictor, degenerate cases),
seed aggregation (mean/std), and Markdown table rendering.
"""

from __future__ import annotations

import numpy as np
import pytest

from baselines.common.evaluator import Evaluator
from baselines.common.data_loader import EMOTION_LABELS, INTENT_LABELS

EVL = Evaluator()

# ─── Helpers ─────────────────────────────────────────────────────────────────

def _perfect_emotion(n: int = 50):
    """Perfect multi-label emotion prediction."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=(n, len(EMOTION_LABELS)))
    return y, y.copy()


def _random_emotion(n: int = 50):
    rng = np.random.default_rng(1)
    y_true = rng.integers(0, 2, size=(n, len(EMOTION_LABELS)))
    y_pred = rng.integers(0, 2, size=(n, len(EMOTION_LABELS)))
    return y_true, y_pred


def _perfect_intent(n: int = 50):
    labels = [INTENT_LABELS[i % len(INTENT_LABELS)] for i in range(n)]
    return labels, labels[:]


def _random_intent(n: int = 50):
    rng = np.random.default_rng(2)
    true  = [INTENT_LABELS[i] for i in rng.integers(0, len(INTENT_LABELS), n)]
    pred  = [INTENT_LABELS[i] for i in rng.integers(0, len(INTENT_LABELS), n)]
    return true, pred


# ─── Perfect predictor tests ──────────────────────────────────────────────────

class TestPerfectPredictor:
    def test_emotion_perfect_macro_f1(self):
        y_true, y_pred = _perfect_emotion()
        res = EVL.evaluate(y_true, y_pred, "emotion", EMOTION_LABELS, "kannada_english", "test", 42)
        assert res["macro_f1"] == pytest.approx(1.0, abs=1e-6)

    def test_emotion_perfect_accuracy(self):
        y_true, y_pred = _perfect_emotion()
        res = EVL.evaluate(y_true, y_pred, "emotion", EMOTION_LABELS, "kannada_english", "test", 42)
        assert res["accuracy"] == pytest.approx(1.0, abs=1e-6)

    def test_intent_perfect_macro_f1(self):
        y_true, y_pred = _perfect_intent()
        res = EVL.evaluate(y_true, y_pred, "intent", INTENT_LABELS, "hindi_english", "test", 42)
        assert res["macro_f1"] == pytest.approx(1.0, abs=1e-6)

    def test_intent_perfect_accuracy(self):
        y_true, y_pred = _perfect_intent()
        res = EVL.evaluate(y_true, y_pred, "intent", INTENT_LABELS, "hindi_english", "test", 42)
        assert res["accuracy"] == pytest.approx(1.0, abs=1e-6)

    def test_per_class_f1_all_ones_emotion(self):
        y_true, y_pred = _perfect_emotion()
        # Ensure all classes present in y_true
        y_true[:len(EMOTION_LABELS), :] = np.eye(len(EMOTION_LABELS))
        y_pred = y_true.copy()
        res = EVL.evaluate(y_true, y_pred, "emotion", EMOTION_LABELS, "kannada_english", "test", 42)
        for lbl, f1 in res["per_class_f1"].items():
            assert f1 == pytest.approx(1.0, abs=1e-6), f"Expected 1.0 for {lbl}, got {f1}"


# ─── Random predictor tests ───────────────────────────────────────────────────

class TestRandomPredictor:
    def test_emotion_macro_f1_in_range(self):
        y_true, y_pred = _random_emotion()
        res = EVL.evaluate(y_true, y_pred, "emotion", EMOTION_LABELS, "kannada_english", "test", 42)
        assert 0.0 <= res["macro_f1"] <= 1.0

    def test_intent_macro_f1_in_range(self):
        y_true, y_pred = _random_intent()
        res = EVL.evaluate(y_true, y_pred, "intent", INTENT_LABELS, "hindi_english", "test", 42)
        assert 0.0 <= res["macro_f1"] <= 1.0

    def test_per_class_f1_has_all_labels_emotion(self):
        y_true, y_pred = _random_emotion(100)
        res = EVL.evaluate(y_true, y_pred, "emotion", EMOTION_LABELS, "kannada_english", "test", 42)
        assert set(res["per_class_f1"].keys()) == set(EMOTION_LABELS)

    def test_per_class_f1_has_all_labels_intent(self):
        y_true, y_pred = _random_intent(100)
        res = EVL.evaluate(y_true, y_pred, "intent", INTENT_LABELS, "hindi_english", "test", 42)
        assert set(res["per_class_f1"].keys()) == set(INTENT_LABELS)


# ─── Result metadata tests ────────────────────────────────────────────────────

class TestResultMetadata:
    def test_result_has_model_key(self):
        y_true, y_pred = _perfect_intent()
        res = EVL.evaluate(y_true, y_pred, "intent", INTENT_LABELS, "kannada_english", "mymodel", 42)
        assert res["model"] == "mymodel"

    def test_result_has_n_samples(self):
        y_true, y_pred = _perfect_intent(30)
        res = EVL.evaluate(y_true, y_pred, "intent", INTENT_LABELS, "kannada_english", "m", 1)
        assert res["n_samples"] == 30

    def test_result_has_seed(self):
        y_true, y_pred = _perfect_intent()
        res = EVL.evaluate(y_true, y_pred, "intent", INTENT_LABELS, "kannada_english", "m", 99)
        assert res["seed"] == 99


# ─── Seed aggregation tests ───────────────────────────────────────────────────

class TestAggregation:
    def _make_seed_results(self, macro_f1_values: list[float]):
        return [
            {
                "macro_f1":    v,
                "weighted_f1": v * 0.9,
                "accuracy":    v * 0.95,
                "per_class_f1": {l: v for l in INTENT_LABELS},
                "model":        "test_model",
                "task":         "intent",
                "language_pair": "kannada_english",
                "seed":         i,
                "n_samples":    50,
                "split":        "test",
            }
            for i, v in enumerate(macro_f1_values)
        ]

    def test_aggregate_mean_macro_f1(self):
        vals = [0.6, 0.7, 0.8]
        results = self._make_seed_results(vals)
        agg = EVL.aggregate(results)
        assert agg["mean_macro_f1"] == pytest.approx(np.mean(vals), abs=1e-6)

    def test_aggregate_std_macro_f1(self):
        vals = [0.6, 0.7, 0.8]
        results = self._make_seed_results(vals)
        agg = EVL.aggregate(results)
        assert agg["std_macro_f1"] == pytest.approx(np.std(vals, ddof=1), abs=1e-6)

    def test_aggregate_zero_std_single_seed(self):
        results = self._make_seed_results([0.75])
        agg = EVL.aggregate(results)
        assert agg["std_macro_f1"] == pytest.approx(0.0, abs=1e-6)

    def test_aggregate_n_seeds(self):
        results = self._make_seed_results([0.5, 0.6, 0.7])
        agg = EVL.aggregate(results)
        assert agg["n_seeds"] == 3

    def test_aggregate_per_class_mean(self):
        vals = [0.4, 0.6, 0.8]
        results = self._make_seed_results(vals)
        agg = EVL.aggregate(results)
        for lbl in INTENT_LABELS:
            assert agg["per_class_f1"][lbl]["mean"] == pytest.approx(np.mean(vals), abs=1e-6)

    def test_aggregate_empty_raises(self):
        with pytest.raises(ValueError, match="Empty results"):
            EVL.aggregate([])

    def test_aggregate_preserves_model_name(self):
        results = self._make_seed_results([0.7])
        agg = EVL.aggregate(results)
        assert agg["model"] == "test_model"


# ─── Markdown table tests ─────────────────────────────────────────────────────

class TestMarkdownTable:
    def _make_agg(self, model: str, task: str, lp: str):
        return {
            "model": model, "task": task, "language_pair": lp,
            "mean_macro_f1": 0.72, "std_macro_f1": 0.01,
            "mean_weighted_f1": 0.75, "std_weighted_f1": 0.01,
            "mean_accuracy": 0.78, "std_accuracy": 0.01,
        }

    def test_table_has_header(self):
        agg = [self._make_agg("tfidf_lr", "intent", "kannada_english")]
        table = EVL.build_markdown_table(agg)
        assert "| Model |" in table
        assert "Macro-F1" in table

    def test_table_has_model_name(self):
        agg = [self._make_agg("tfidf_lr", "intent", "kannada_english")]
        table = EVL.build_markdown_table(agg)
        assert "tfidf_lr" in table

    def test_table_multiple_rows(self):
        agg = [
            self._make_agg("tfidf_lr",   "emotion", "kannada_english"),
            self._make_agg("tfidf_svc",  "intent",  "hindi_english"),
        ]
        table = EVL.build_markdown_table(agg)
        assert "tfidf_lr" in table
        assert "tfidf_svc" in table
