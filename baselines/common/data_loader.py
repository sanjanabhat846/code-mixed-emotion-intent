"""
baselines/common/data_loader.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Loads preprocessed JSONL datasets, generates synthetic scaffold data when
the processed corpus is absent, and returns stratified train/val/test splits
suitable for all baseline families.

Usage
-----
    from baselines.common.data_loader import BaselineDataLoader
    loader = BaselineDataLoader()
    splits = loader.load(language_pair="kannada_english", task="emotion", seed=42)
    X_train, y_train = splits["train"]
    X_val,   y_val   = splits["val"]
    X_test,  y_test  = splits["test"]
"""

from __future__ import annotations

import json
import logging
import random
import string
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer

logger = logging.getLogger(__name__)

# ─── Label constants ─────────────────────────────────────────────────────────
EMOTION_LABELS = [
    "ANGER", "FEAR", "JOY", "NEUTRAL", "SADNESS", "STRESS_FRUSTRATION"
]
INTENT_LABELS = [
    "ASKING_INFORMATION", "GRATITUDE", "MAKING_REQUEST",
    "SEEKING_HELP", "SEEKING_MOTIVATION", "VENTING",
]
LANGUAGE_PAIRS = ["kannada_english", "hindi_english"]


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _load_config() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[2]
    cfg_path = root / "configs" / "baselines_config.yaml"
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _random_codemixed_text(
    language_pair: str,
    rng: random.Random,
) -> str:
    """Generate a plausible-looking code-mixed utterance for scaffold data."""
    kn_words = ["nanu", "bari", "olu", "madi", "hogona", "heli", "nimge", "yenu"]
    hi_words = ["mujhe", "kya", "acha", "yaar", "bata", "jana", "nahi", "kuch"]
    en_words = ["help", "please", "work", "today", "so", "much", "really", "need"]
    emojis   = ["😊", "😢", "😡", "🙏", "💪", "😭", "🎉", ""]

    if language_pair == "kannada_english":
        pool = kn_words + en_words
    else:
        pool = hi_words + en_words

    n_words = rng.randint(4, 12)
    words = [rng.choice(pool) for _ in range(n_words)]
    words.append(rng.choice(emojis))
    return " ".join(w for w in words if w)


def _generate_scaffold(
    language_pair: str,
    n_samples: int,
    seed: int,
    cfg: dict[str, Any],
) -> list[dict]:
    """
    Produce synthetic records that conform to the full preprocessed schema.
    Used when data/processed/ is empty so scripts can run end-to-end.
    """
    rng = random.Random(seed)
    emotion_combos: list[list[str]] = cfg["scaffold"]["emotion_labels"]
    intent_labels: list[str] = cfg["scaffold"]["intent_labels"]

    records: list[dict] = []
    for i in range(n_samples):
        text = _random_codemixed_text(language_pair, rng)
        records.append(
            {
                "message_id": f"scaffold_{language_pair}_{i:05d}",
                "original_text": text,
                "normalized_text": text.lower(),
                "language_pair": language_pair,
                "source": "scaffold",
                "source_dataset": "synthetic_scaffold",
                "is_synthetic": True,
                "annotation_status": "SCAFFOLD",
                "emotion_labels": rng.choice(emotion_combos),
                "intent_label": rng.choice(intent_labels),
                "quality_flags": ["SCAFFOLD_DATA"],
            }
        )
    logger.info(
        "Generated %d scaffold records for %s (seed=%d)",
        n_samples,
        language_pair,
        seed,
    )
    return records


# ─── Multi-label binarizer (shared, fitted once per session) ─────────────────

_MLB_CACHE: dict[str, MultiLabelBinarizer] = {}


def get_emotion_binarizer() -> MultiLabelBinarizer:
    """Return a pre-fitted MultiLabelBinarizer for the canonical emotion label set."""
    key = "emotion"
    if key not in _MLB_CACHE:
        mlb = MultiLabelBinarizer(classes=EMOTION_LABELS)
        mlb.fit([EMOTION_LABELS])          # fit on all classes so order is stable
        _MLB_CACHE[key] = mlb
    return _MLB_CACHE[key]


# ─── Main loader ─────────────────────────────────────────────────────────────

class BaselineDataLoader:
    """
    Loads the preprocessed JSONL corpus for a given language pair and task,
    falling back to synthetic scaffold data if the processed directory is empty.

    Parameters
    ----------
    project_root : Path | None
        Root of the project. Defaults to two levels above this file.
    """

    def __init__(self, project_root: Path | None = None) -> None:
        self.root = project_root or Path(__file__).resolve().parents[2]
        self.cfg = _load_config()
        self.processed_root = self.root / self.cfg["paths"]["processed_data_root"]
        self.split_cfg = self.cfg["splits"]

    # ── Public API ────────────────────────────────────────────────────────────

    def load(
        self,
        language_pair: str,
        task: str,
        seed: int = 42,
    ) -> dict[str, tuple[list[str], Any]]:
        """
        Load data for a single language pair and task, returning stratified splits.

        Parameters
        ----------
        language_pair : str
            One of ``kannada_english`` or ``hindi_english``.
        task : str
            ``emotion`` (multi-label) or ``intent`` (single-label).
        seed : int
            Random seed for reproducible splits.

        Returns
        -------
        dict with keys ``"train"``, ``"val"``, ``"test"``, each a tuple
        ``(texts: list[str], labels)``.  For *emotion*, labels is a 2-D
        numpy array (binary-relevance); for *intent*, it is a list[str].
        Also includes ``"meta"`` key with provenance information.
        """
        if language_pair not in LANGUAGE_PAIRS:
            raise ValueError(
                f"Unknown language_pair={language_pair!r}. "
                f"Choose from {LANGUAGE_PAIRS}."
            )
        if task not in ("emotion", "intent"):
            raise ValueError(f"task must be 'emotion' or 'intent', got {task!r}.")

        records = self._load_records(language_pair, seed)
        texts, labels, source = self._extract(records, task)
        splits = self._split(texts, labels, task, seed)
        splits["meta"] = {
            "language_pair": language_pair,
            "task": task,
            "seed": seed,
            "total_records": len(records),
            "data_source": source,
            "label_names": EMOTION_LABELS if task == "emotion" else INTENT_LABELS,
        }
        return splits

    def load_all(
        self,
        seeds: list[int] | None = None,
    ) -> dict[str, dict[str, dict]]:
        """
        Convenience wrapper — loads every language_pair × task combination
        for every seed.

        Returns
        -------
        dict keyed ``{language_pair: {task: {seed: splits_dict}}}``
        """
        seeds = seeds or self.cfg["seeds"]
        result: dict = {}
        for lp in self.cfg["language_pairs"]:
            result[lp] = {}
            for task in self.cfg["tasks"]:
                result[lp][task] = {}
                for seed in seeds:
                    result[lp][task][seed] = self.load(lp, task, seed)
        return result

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _load_records(
        self,
        language_pair: str,
        seed: int,
    ) -> list[dict]:
        """Load from processed JSONL; fall back to scaffold if file absent."""
        candidates = list(
            self.processed_root.glob(f"{language_pair}/*preprocessed*.jsonl")
        )
        if not candidates:
            # Also try flat structure
            candidates = list(
                self.processed_root.glob(f"*{language_pair}*preprocessed*.jsonl")
            )

        if candidates:
            records: list[dict] = []
            for p in candidates:
                records.extend(_load_jsonl(p))
            logger.info(
                "Loaded %d records from processed data for %s",
                len(records),
                language_pair,
            )
            return records

        # Processed data not yet available — generate scaffold
        logger.warning(
            "No processed data found for %s — using synthetic scaffold data. "
            "This is ONLY for pipeline testing; replace with real data before "
            "reporting results.",
            language_pair,
        )
        n = self.cfg["scaffold"]["n_samples_per_language_pair"]
        return _generate_scaffold(language_pair, n, seed, self.cfg)

    def _extract(
        self,
        records: list[dict],
        task: str,
    ) -> tuple[list[str], Any, str]:
        """
        Extract text and labels from records.

        Returns
        -------
        (texts, labels, data_source_description)
        """
        texts: list[str] = []
        raw_labels: list = []
        source_counts: dict[str, int] = {}

        for rec in records:
            text = rec.get("normalized_text") or rec.get("original_text", "")
            if not text:
                continue

            if task == "emotion":
                raw = rec.get("emotion_labels", ["NEUTRAL"])
                # Normalise to list
                if isinstance(raw, str):
                    raw = [raw]
                raw_labels.append([lbl for lbl in raw if lbl in EMOTION_LABELS]
                                   or ["NEUTRAL"])
            else:  # intent
                lbl = rec.get("intent_label", "VENTING")
                # Skip ambiguous labels
                if lbl == "UNRESOLVED_AMBIGUOUS":
                    continue
                if lbl not in INTENT_LABELS:
                    lbl = "VENTING"
                raw_labels.append(lbl)

            texts.append(text)
            src = rec.get("source_dataset", "unknown")
            source_counts[src] = source_counts.get(src, 0) + 1

        # Binarize emotion labels
        if task == "emotion":
            mlb = get_emotion_binarizer()
            labels = mlb.transform(raw_labels)
        else:
            labels = raw_labels

        source_desc = ", ".join(f"{k}:{v}" for k, v in source_counts.items())
        return texts, labels, source_desc

    def _split(
        self,
        texts: list[str],
        labels: Any,
        task: str,
        seed: int,
    ) -> dict[str, tuple]:
        """Stratified train/val/test split."""
        train_ratio = self.split_cfg["train_ratio"]
        val_ratio   = self.split_cfg["val_ratio"]
        # test_ratio derived from remainder

        # For multi-label stratification use the first (most common) label as
        # the stratify key — it's the best approximation without mlStratify
        if task == "emotion":
            stratify_key = [row.argmax() for row in labels]
        else:
            stratify_key = labels

        # First split: train vs (val + test)
        indices = list(range(len(texts)))
        idx_train, idx_temp = train_test_split(
            indices,
            test_size=(1.0 - train_ratio),
            random_state=seed,
            stratify=stratify_key,
        )

        # Second split: val vs test from temp
        strat_temp = [stratify_key[i] for i in idx_temp]
        relative_test = self.split_cfg["test_ratio"] / (val_ratio + self.split_cfg["test_ratio"])
        idx_val, idx_test = train_test_split(
            idx_temp,
            test_size=relative_test,
            random_state=seed,
            stratify=strat_temp,
        )

        def _select(idxs: list[int]) -> tuple:
            X = [texts[i] for i in idxs]
            if task == "emotion":
                y = labels[idxs]
            else:
                y = [labels[i] for i in idxs]
            return X, y

        return {
            "train": _select(idx_train),
            "val":   _select(idx_val),
            "test":  _select(idx_test),
        }
