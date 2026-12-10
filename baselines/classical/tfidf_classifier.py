"""
baselines/classical/tfidf_classifier.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Classical baseline: TF-IDF character n-grams (2–5) with
  • Logistic Regression (OvR for multi-label emotion, direct for intent)
  • Linear SVC (via CalibratedClassifierCV for probability estimates)

Both classifiers are run per seed (data shuffle), and results are aggregated
by the calling script.

Usage
-----
    from baselines.classical.tfidf_classifier import TFIDFBaseline
    baseline = TFIDFBaseline(clf_name="logistic_regression")
    baseline.fit(X_train, y_train, task="intent")
    y_pred = baseline.predict(X_test)
    baseline.save("baselines/checkpoints/classical")
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_config() -> dict[str, Any]:
    path = _PROJECT_ROOT / "configs" / "baselines_config.yaml"
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ─── TF-IDF Baseline ─────────────────────────────────────────────────────────

class TFIDFBaseline:
    """
    TF-IDF character n-gram baseline classifier.

    Supports two classifiers (``logistic_regression``, ``linear_svc``) and
    two tasks (``emotion`` multi-label, ``intent`` single-label).

    Parameters
    ----------
    clf_name : str
        ``"logistic_regression"`` or ``"linear_svc"``.
    config_override : dict | None
        Override config values (useful for hyperparameter sweeps / tests).
    """

    SUPPORTED_CLASSIFIERS = ("logistic_regression", "linear_svc")

    def __init__(
        self,
        clf_name: str = "logistic_regression",
        config_override: dict | None = None,
    ) -> None:
        if clf_name not in self.SUPPORTED_CLASSIFIERS:
            raise ValueError(
                f"clf_name must be one of {self.SUPPORTED_CLASSIFIERS}, got {clf_name!r}"
            )
        self.clf_name = clf_name
        cfg = _load_config()
        self.cfg = cfg["classical"]
        if config_override:
            self._deep_update(self.cfg, config_override)

        self.task: str | None = None
        self.pipeline: Pipeline | None = None
        self.label_names: list[str] = []

    # ── Public interface ──────────────────────────────────────────────────────

    def fit(
        self,
        X_train: list[str],
        y_train: Any,
        task: str,
        label_names: list[str] | None = None,
    ) -> "TFIDFBaseline":
        """
        Fit the TF-IDF vectorizer and classifier.

        Parameters
        ----------
        X_train : list[str]  — training texts (normalized_text)
        y_train  : for emotion (multi-label) → 2-D binary np.ndarray
                   for intent (single-label) → list[str]
        task     : ``"emotion"`` or ``"intent"``
        label_names : optional label ordering (used for SVC calibration output)
        """
        self.task = task
        if label_names:
            self.label_names = label_names
        logger.info(
            "Fitting TFIDFBaseline(clf=%s, task=%s) on %d samples",
            self.clf_name, task, len(X_train),
        )

        vectorizer = self._build_vectorizer()
        classifier = self._build_classifier(task)

        self.pipeline = Pipeline(
            [("tfidf", vectorizer), ("clf", classifier)],
            verbose=False,
        )
        self.pipeline.fit(X_train, y_train)
        logger.info("Training complete.")
        return self

    def predict(self, X: list[str]) -> Any:
        """Return predicted labels (binary 2-D array for emotion, 1-D for intent)."""
        if self.pipeline is None:
            raise RuntimeError("Call .fit() before .predict().")
        return self.pipeline.predict(X)

    def predict_proba(self, X: list[str]) -> np.ndarray:
        """Return class probabilities (available for LR; approximate for SVC via calibration)."""
        if self.pipeline is None:
            raise RuntimeError("Call .fit() before .predict_proba().")
        if hasattr(self.pipeline.named_steps["clf"], "predict_proba"):
            return self.pipeline.predict_proba(X)
        raise AttributeError(
            f"predict_proba not available for {self.clf_name} without calibration."
        )

    def save(self, output_dir: str | Path) -> Path:
        """Pickle the fitted pipeline to disk."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        fname = out / f"tfidf_{self.clf_name}_{self.task}.pkl"
        with fname.open("wb") as f:
            pickle.dump(self, f)
        logger.info("Saved checkpoint to %s", fname)
        return fname

    @classmethod
    def load(cls, path: str | Path) -> "TFIDFBaseline":
        """Load a pickled baseline from disk."""
        with Path(path).open("rb") as f:
            obj = pickle.load(f)
        logger.info("Loaded checkpoint from %s", path)
        return obj

    # ── Internal builders ─────────────────────────────────────────────────────

    def _build_vectorizer(self) -> TfidfVectorizer:
        vcfg = self.cfg["vectorizer"]
        ngram_range = tuple(vcfg["ngram_range"])
        return TfidfVectorizer(
            analyzer=vcfg.get("analyzer", "char_wb"),
            ngram_range=ngram_range,
            sublinear_tf=vcfg.get("sublinear_tf", True),
            max_features=vcfg.get("max_features", 200_000),
            min_df=vcfg.get("min_df", 2),
            strip_accents=vcfg.get("strip_accents", None),
        )

    def _build_classifier(self, task: str) -> Any:
        """Build the classifier (possibly wrapped in OvR for multi-label emotion)."""
        base_clf = self._build_base_clf()

        if task == "emotion":
            # Multi-label: binary-relevance via OneVsRestClassifier
            # For LinearSVC, wrap in CalibratedClassifierCV first so OvR can call predict_proba
            if self.clf_name == "linear_svc":
                calibrated = CalibratedClassifierCV(base_clf, cv=3)
                return OneVsRestClassifier(calibrated, n_jobs=1)
            else:
                return OneVsRestClassifier(base_clf, n_jobs=1)
        else:
            # Single-label intent: direct multiclass
            if self.clf_name == "linear_svc":
                # LinearSVC is natively multiclass; wrap for probabilities
                return CalibratedClassifierCV(base_clf, cv=3)
            return base_clf

    def _build_base_clf(self) -> Any:
        """Build the raw (uncalibrated, non-OvR) classifier from config."""
        clf_cfgs = {c["name"]: c["params"] for c in self.cfg["classifiers"]}
        if self.clf_name == "logistic_regression":
            params = clf_cfgs.get("logistic_regression", {})
            return LogisticRegression(
                C=params.get("C", 1.0),
                max_iter=params.get("max_iter", 1000),
                solver=params.get("solver", "lbfgs"),
                class_weight=params.get("class_weight", None),
            )
        else:  # linear_svc
            params = clf_cfgs.get("linear_svc", {})
            return LinearSVC(
                C=params.get("C", 1.0),
                max_iter=params.get("max_iter", 2000),
                class_weight=params.get("class_weight", None),
            )

    @staticmethod
    def _deep_update(d: dict, u: dict) -> dict:
        for k, v in u.items():
            if isinstance(v, dict) and isinstance(d.get(k), dict):
                TFIDFBaseline._deep_update(d[k], v)
            else:
                d[k] = v
        return d
