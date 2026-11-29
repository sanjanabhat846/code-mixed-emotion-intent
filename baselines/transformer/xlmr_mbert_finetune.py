"""
baselines/transformer/xlmr_mbert_finetune.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Transformer baselines: separate fine-tuning of XLM-RoBERTa-base and
mBERT (bert-base-multilingual-cased) for emotion and intent tasks.

Each model is fine-tuned independently per task (not multi-task).
Uses the HuggingFace Trainer API for a clean, reproducible training loop.

Dependencies: transformers, datasets, accelerate, sentencepiece

Usage
-----
    from baselines.transformer.xlmr_mbert_finetune import TransformerBaseline
    baseline = TransformerBaseline(
        model_name="xlm-roberta-base",
        task="intent",
        language_pair="hindi_english",
    )
    baseline.fit(X_train, y_train, X_val, y_val, seed=42)
    y_pred = baseline.predict(X_test)
    baseline.save("baselines/checkpoints/transformer")
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import yaml

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

EMOTION_LABELS = ["ANGER", "FEAR", "JOY", "NEUTRAL", "SADNESS", "STRESS_FRUSTRATION"]
INTENT_LABELS  = ["ASKING_INFORMATION", "GRATITUDE", "MAKING_REQUEST",
                  "SEEKING_HELP", "SEEKING_MOTIVATION", "VENTING"]

HF_MODEL_MAP = {
    "xlm-roberta-base": "xlm-roberta-base",
    "mbert":            "bert-base-multilingual-cased",
}


def _load_config() -> dict[str, Any]:
    path = _PROJECT_ROOT / "configs" / "baselines_config.yaml"
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _require_transformers():
    try:
        import transformers
        return transformers
    except ImportError:
        raise ImportError(
            "HuggingFace Transformers is required for the transformer baseline.\n"
            "Install: pip install transformers datasets accelerate sentencepiece"
        )


# ─── Custom compute_metrics for Trainer ──────────────────────────────────────

def _make_compute_metrics(task: str, label_names: list[str]):
    from sklearn.metrics import f1_score, accuracy_score

    def _compute(eval_pred):
        logits, labels = eval_pred
        if task == "emotion":
            preds = (logits > 0).astype(int)
            macro_f1    = f1_score(labels, preds, average="macro",    zero_division=0)
            weighted_f1 = f1_score(labels, preds, average="weighted", zero_division=0)
            acc         = accuracy_score(labels, preds)
        else:
            preds       = logits.argmax(axis=-1)
            macro_f1    = f1_score(labels, preds, average="macro",    zero_division=0, labels=list(range(len(label_names))))
            weighted_f1 = f1_score(labels, preds, average="weighted", zero_division=0, labels=list(range(len(label_names))))
            acc         = accuracy_score(labels, preds)
        return {
            "macro_f1":    float(macro_f1),
            "weighted_f1": float(weighted_f1),
            "accuracy":    float(acc),
        }
    return _compute


# ─── Main Transformer Baseline ────────────────────────────────────────────────

class TransformerBaseline:
    """
    Fine-tune XLM-RoBERTa-base or mBERT on emotion/intent classification.

    Parameters
    ----------
    model_name : str
        ``"xlm-roberta-base"`` or ``"mbert"``.
    task : str
        ``"emotion"`` or ``"intent"``.
    language_pair : str
    device : str | None
        ``"cpu"``, ``"cuda"``, ``"mps"``, or ``None`` (auto).
    config_override : dict | None
    """

    def __init__(
        self,
        model_name: str = "xlm-roberta-base",
        task: str = "intent",
        language_pair: str = "kannada_english",
        device: str | None = None,
        config_override: dict | None = None,
    ) -> None:
        if model_name not in HF_MODEL_MAP:
            raise ValueError(
                f"model_name must be one of {list(HF_MODEL_MAP)}, got {model_name!r}"
            )
        self.model_name   = model_name
        self.hf_model_id  = HF_MODEL_MAP[model_name]
        self.task         = task
        self.language_pair = language_pair
        self.device       = device

        cfg = _load_config()
        self.cfg = cfg["transformer"]
        if config_override:
            self.cfg["training"].update(config_override)

        self.label_names = EMOTION_LABELS if task == "emotion" else INTENT_LABELS
        self.label2idx   = {l: i for i, l in enumerate(self.label_names)}
        self.tokenizer   = None
        self.model       = None
        self.trainer     = None

    # ── Public interface ──────────────────────────────────────────────────────

    def fit(
        self,
        X_train: list[str],
        y_train: Any,
        X_val: list[str],
        y_val: Any,
        seed: int = 42,
        max_train_samples: int | None = None,
    ) -> "TransformerBaseline":
        """Fine-tune the model. Returns self for chaining."""
        tf = _require_transformers()
        from datasets import Dataset
        import torch

        logger.info(
            "Fine-tuning %s | task=%s | lang=%s | seed=%d",
            self.model_name, self.task, self.language_pair, seed,
        )

        # Optionally subsample for quick smoke tests
        if max_train_samples and max_train_samples < len(X_train):
            X_train = X_train[:max_train_samples]
            y_train = y_train[:max_train_samples] if hasattr(y_train, "__len__") else y_train

        # Load tokenizer
        self.tokenizer = tf.AutoTokenizer.from_pretrained(
            self.hf_model_id, use_fast=True
        )

        # Build HF datasets
        train_ds = self._build_dataset(X_train, y_train)
        val_ds   = self._build_dataset(X_val,   y_val)

        # Load model
        num_labels = len(self.label_names)
        problem_type = (
            "multi_label_classification" if self.task == "emotion"
            else "single_label_classification"
        )
        self.model = tf.AutoModelForSequenceClassification.from_pretrained(
            self.hf_model_id,
            num_labels=num_labels,
            problem_type=problem_type,
            id2label={i: l for i, l in enumerate(self.label_names)},
            label2id=self.label2idx,
            ignore_mismatched_sizes=True,
        )

        # Training arguments
        tcfg      = self.cfg["training"]
        ckpt_dir  = (
            _PROJECT_ROOT / self.cfg["output_dir"]
            / self.model_name / self.task / self.language_pair / f"seed_{seed}"
        )
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        import inspect
        ta_params = inspect.signature(tf.TrainingArguments.__init__).parameters
        ta_kwargs: dict[str, Any] = {
            "output_dir": str(ckpt_dir),
            "num_train_epochs": tcfg["epochs"],
            "per_device_train_batch_size": tcfg["batch_size"],
            "per_device_eval_batch_size": tcfg["eval_batch_size"],
            "learning_rate": tcfg["learning_rate"],
            "weight_decay": tcfg["weight_decay"],
            "fp16": tcfg.get("fp16", False) and torch.cuda.is_available(),
            "save_strategy": "epoch",
            "load_best_model_at_end": tcfg.get("load_best_model_at_end", True),
            "metric_for_best_model": tcfg.get("metric_for_best_model", "macro_f1"),
            "greater_is_better": True,
            "seed": seed,
            "logging_steps": 50,
            "report_to": "none",           # disable wandb/mlflow for baselines
            "use_cpu": (self.device == "cpu"),
        }
        if "eval_strategy" in ta_params:
            ta_kwargs["eval_strategy"] = "epoch"
        elif "evaluation_strategy" in ta_params:
            ta_kwargs["evaluation_strategy"] = "epoch"

        warmup_ratio = tcfg.get("warmup_ratio", 0.0)
        if "warmup_ratio" in ta_params:
            ta_kwargs["warmup_ratio"] = warmup_ratio
        elif "warmup_steps" in ta_params and warmup_ratio:
            ta_kwargs["warmup_steps"] = warmup_ratio

        if "logging_dir" in ta_params:
            ta_kwargs["logging_dir"] = str(ckpt_dir / "logs")

        training_args = tf.TrainingArguments(**ta_kwargs)

        compute_metrics = _make_compute_metrics(self.task, self.label_names)

        self.trainer = tf.Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            compute_metrics=compute_metrics,
        )
        self.trainer.train()
        logger.info("Fine-tuning complete.")
        return self

    def predict(self, X: list[str]) -> Any:
        """Return predictions matching y_train format."""
        import torch
        _require_transformers()

        self.model.eval()
        tcfg   = self.cfg["training"]
        max_len = tcfg.get("max_seq_length", 128)
        bs      = tcfg.get("eval_batch_size", 32)
        dev     = self._get_device()

        all_preds = []
        for i in range(0, len(X), bs):
            batch = X[i:i + bs]
            enc   = self.tokenizer(
                batch,
                max_length=max_len,
                truncation=True,
                padding=True,
                return_tensors="pt",
            ).to(dev)
            with torch.no_grad():
                logits = self.model(**enc).logits.cpu().numpy()
            if self.task == "emotion":
                all_preds.append((logits > 0).astype(int))
            else:
                all_preds.append(logits.argmax(axis=-1))

        result = np.concatenate(all_preds, axis=0)
        if self.task == "intent":
            return [self.label_names[i] for i in result]
        return result

    def save(self, output_dir: str | Path) -> Path:
        out = Path(output_dir) / self.model_name / self.task / self.language_pair
        out.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(out))
        self.tokenizer.save_pretrained(str(out))
        logger.info("Transformer checkpoint saved to %s", out)
        return out

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _build_dataset(self, X: list[str], y: Any):
        from datasets import Dataset
        tcfg    = self.cfg["training"]
        max_len = tcfg.get("max_seq_length", 128)
        enc     = self.tokenizer(
            X,
            max_length=max_len,
            truncation=True,
            padding="max_length",
        )
        if self.task == "emotion":
            labels = [row.tolist() for row in np.asarray(y, dtype=np.float32)]
        else:
            labels = [self.label2idx.get(l, 0) for l in y]
        enc["labels"] = labels
        return Dataset.from_dict(enc)

    def _get_device(self) -> str:
        import torch
        if self.device:
            return self.device
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
