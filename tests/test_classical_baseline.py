"""
tests/test_classical_baseline.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Smoke tests for baselines.classical.tfidf_classifier.TFIDFBaseline.

Uses ~60 synthetic records (no real data required). Verifies:
  • The classifier fits without errors on both tasks
  • Predictions have the correct shape/type
  • Macro-F1 is non-negative (not NaN, not negative)
  • Saving/loading pickled checkpoints works
  • Config overrides apply correctly
"""

from __future__ import annotations

import numpy as np
import pytest
import tempfile
from pathlib import Path
from sklearn.preprocessing import MultiLabelBinarizer

from baselines.classical.tfidf_classifier import TFIDFBaseline
from baselines.common.data_loader import (
    EMOTION_LABELS,
    INTENT_LABELS,
    _generate_scaffold,
    _load_config,
    get_emotion_binarizer,
)
from baselines.common.evaluator import Evaluator


# ─── Shared fixtures ──────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def scaffold_data():
    """Return (texts, emotion_bin_labels, intent_labels) for 90 scaffold records."""
    cfg    = _load_config()
    recs   = _generate_scaffold("kannada_english", 90, 42, cfg)
    texts  = [r["normalized_text"] for r in recs]
    mlb    = get_emotion_binarizer()
    em_raw = [r["emotion_labels"] for r in recs]
    em_bin = mlb.transform(em_raw)
    intent = [r["intent_label"] for r in recs]
    return texts, em_bin, intent


@pytest.fixture(scope="module")
def splits(scaffold_data):
    texts, em_bin, intent = scaffold_data
    n = len(texts)
    cut_train = int(n * 0.7)
    cut_val   = int(n * 0.85)
    return {
        "X_train":  texts[:cut_train],
        "X_val":    texts[cut_train:cut_val],
        "X_test":   texts[cut_val:],
        "y_em_train": em_bin[:cut_train],
        "y_em_test":  em_bin[cut_val:],
        "y_int_train": intent[:cut_train],
        "y_int_test":  intent[cut_val:],
    }


# ─── Fit / predict tests ──────────────────────────────────────────────────────

class TestTFIDFBaselineFitPredict:
    @pytest.mark.parametrize("clf_name", ["logistic_regression", "linear_svc"])
    def test_intent_fits_and_predicts(self, splits, clf_name):
        b = TFIDFBaseline(clf_name=clf_name)
        b.fit(splits["X_train"], splits["y_int_train"], task="intent",
              label_names=INTENT_LABELS)
        preds = b.predict(splits["X_test"])
        assert len(preds) == len(splits["X_test"])
        for p in preds:
            assert isinstance(p, str), f"Intent prediction must be str, got {type(p)}"
            assert p in INTENT_LABELS, f"Unknown intent label: {p}"

    @pytest.mark.parametrize("clf_name", ["logistic_regression", "linear_svc"])
    def test_emotion_fits_and_predicts(self, splits, clf_name):
        b = TFIDFBaseline(clf_name=clf_name)
        b.fit(splits["X_train"], splits["y_em_train"], task="emotion",
              label_names=EMOTION_LABELS)
        preds = b.predict(splits["X_test"])
        assert isinstance(preds, np.ndarray), "Emotion predictions must be ndarray"
        assert preds.ndim == 2
        assert preds.shape[1] == len(EMOTION_LABELS)
        assert set(np.unique(preds)).issubset({0, 1})

    def test_intent_macro_f1_nonnegative(self, splits):
        b = TFIDFBaseline(clf_name="logistic_regression")
        b.fit(splits["X_train"], splits["y_int_train"], task="intent",
              label_names=INTENT_LABELS)
        preds = b.predict(splits["X_test"])
        ev = Evaluator()
        res = ev.evaluate(
            splits["y_int_test"], preds, "intent", INTENT_LABELS,
            "kannada_english", "tfidf_lr", 42
        )
        assert res["macro_f1"] >= 0.0
        assert not np.isnan(res["macro_f1"])

    def test_emotion_macro_f1_nonnegative(self, splits):
        b = TFIDFBaseline(clf_name="logistic_regression")
        b.fit(splits["X_train"], splits["y_em_train"], task="emotion",
              label_names=EMOTION_LABELS)
        preds = b.predict(splits["X_test"])
        ev = Evaluator()
        res = ev.evaluate(
            splits["y_em_test"], preds, "emotion", EMOTION_LABELS,
            "kannada_english", "tfidf_lr", 42
        )
        assert res["macro_f1"] >= 0.0
        assert not np.isnan(res["macro_f1"])

    def test_predict_before_fit_raises(self):
        b = TFIDFBaseline()
        with pytest.raises(RuntimeError, match="Call .fit()"):
            b.predict(["some text"])

    def test_invalid_clf_name_raises(self):
        with pytest.raises(ValueError, match="clf_name must be one of"):
            TFIDFBaseline(clf_name="random_forest")


# ─── Save / load checkpoint tests ─────────────────────────────────────────────

class TestTFIDFCheckpoint:
    def test_save_and_load_intent(self, splits, tmp_path):
        b = TFIDFBaseline(clf_name="logistic_regression")
        b.fit(splits["X_train"], splits["y_int_train"], task="intent")
        saved_path = b.save(tmp_path)
        assert saved_path.exists()

        b2 = TFIDFBaseline.load(saved_path)
        preds = b2.predict(splits["X_test"])
        assert len(preds) == len(splits["X_test"])

    def test_save_and_load_emotion(self, splits, tmp_path):
        b = TFIDFBaseline(clf_name="logistic_regression")
        b.fit(splits["X_train"], splits["y_em_train"], task="emotion")
        saved_path = b.save(tmp_path)
        b2 = TFIDFBaseline.load(saved_path)
        preds = b2.predict(splits["X_test"])
        assert preds.shape == (len(splits["X_test"]), len(EMOTION_LABELS))

    def test_loaded_predictions_match_original(self, splits, tmp_path):
        b = TFIDFBaseline(clf_name="logistic_regression")
        b.fit(splits["X_train"], splits["y_int_train"], task="intent")
        preds_before = b.predict(splits["X_test"])
        saved = b.save(tmp_path)

        b2 = TFIDFBaseline.load(saved)
        preds_after = b2.predict(splits["X_test"])
        # Both are lists of intent label strings — compare element-wise
        assert list(preds_before) == list(preds_after)


# ─── Config override tests ────────────────────────────────────────────────────

class TestTFIDFConfigOverride:
    def test_override_max_features(self, splits):
        override = {"vectorizer": {"max_features": 500, "min_df": 1}}
        b = TFIDFBaseline(clf_name="logistic_regression", config_override=override)
        b.fit(splits["X_train"], splits["y_int_train"], task="intent")
        # Pipeline should have been built with max_features=500
        vec = b.pipeline.named_steps["tfidf"]
        assert vec.max_features == 500

    def test_override_ngram_range(self, splits):
        override = {"vectorizer": {"ngram_range": [2, 3], "min_df": 1}}
        b = TFIDFBaseline(clf_name="logistic_regression", config_override=override)
        b.fit(splits["X_train"], splits["y_int_train"], task="intent")
        vec = b.pipeline.named_steps["tfidf"]
        assert vec.ngram_range == (2, 3)


# ─── Vocabulary coverage test ─────────────────────────────────────────────────

class TestUnicodeHandling:
    def test_unicode_texts_do_not_crash(self):
        """Code-mixed texts with Devanagari, Kannada, emojis should not crash."""
        texts = [
            "nanu college ge hogthini 😊",
            "mujhe bahut tension hai yaar 😢",
            "please help madi na bari",
            "ನಾನು ಹೋಗುತ್ತೇನೆ today",
            "कल exam है I am scared",
        ]
        labels = ["SEEKING_HELP", "VENTING", "SEEKING_HELP", "ASKING_INFORMATION", "FEAR"]
        # Only 5 samples — min_df must be 1 to work
        b = TFIDFBaseline(
            clf_name="logistic_regression",
            config_override={"vectorizer": {"min_df": 1, "max_features": 1000}},
        )
        b.fit(texts, labels, task="intent", label_names=INTENT_LABELS)
        preds = b.predict(texts)
        assert len(preds) == len(texts)
