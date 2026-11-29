"""
baselines/neural/bilstm_fasttext.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Neural baseline: fastText word embeddings + 2-layer BiLSTM classifier.

Supports both tasks:
  • emotion  — multi-label sigmoid head + BCEWithLogitsLoss
  • intent   — single-label softmax head + CrossEntropyLoss

fastText embeddings are loaded from a pre-trained binary (gensim),
or trained from scratch on the corpus if no binary is available.

Dependencies: torch, gensim (optional but strongly recommended for pre-trained)

Usage
-----
    from baselines.neural.bilstm_fasttext import BiLSTMBaseline
    baseline = BiLSTMBaseline(task="intent", language_pair="kannada_english")
    history  = baseline.fit(X_train, y_train, X_val, y_val)
    y_pred   = baseline.predict(X_test)
    baseline.save("baselines/checkpoints/bilstm")
"""

from __future__ import annotations

import logging
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

EMOTION_LABELS = ["ANGER", "FEAR", "JOY", "NEUTRAL", "SADNESS", "STRESS_FRUSTRATION"]
INTENT_LABELS  = ["ASKING_INFORMATION", "GRATITUDE", "MAKING_REQUEST",
                  "SEEKING_HELP", "SEEKING_MOTIVATION", "VENTING"]


def _load_config() -> dict[str, Any]:
    path = _PROJECT_ROOT / "configs" / "baselines_config.yaml"
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ─── PyTorch model definition ─────────────────────────────────────────────────

def _require_torch():
    try:
        import torch
        return torch
    except ImportError:
        raise ImportError(
            "PyTorch is required for the BiLSTM baseline.\n"
            "Install it with: pip install torch"
        )


class _BiLSTMModel:
    """Thin wrapper holding the nn.Module and training utilities."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        num_labels: int,
        task: str,
        pretrained_weights: "np.ndarray | None" = None,
        freeze_embeddings: bool = False,
        device: str | None = None,
    ) -> None:
        torch = _require_torch()
        import torch.nn as nn

        self.task = task
        self.device = torch.device(device) if device else self._select_device()

        class _Net(nn.Module):
            def __init__(self_):
                super().__init__()
                self_.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
                if pretrained_weights is not None:
                    w = torch.tensor(pretrained_weights, dtype=torch.float32)
                    self_.embedding.weight = nn.Parameter(w)
                if freeze_embeddings:
                    self_.embedding.weight.requires_grad_(False)

                self_.bilstm = nn.LSTM(
                    embed_dim, hidden_dim,
                    num_layers=num_layers,
                    bidirectional=True,
                    batch_first=True,
                    dropout=dropout if num_layers > 1 else 0.0,
                )
                self_.dropout  = nn.Dropout(dropout)
                self_.fc       = nn.Linear(hidden_dim * 2, num_labels)

            def forward(self_, x):
                emb = self_.dropout(self_.embedding(x))
                out, (hn, _) = self_.bilstm(emb)
                # Concat final hidden states from both directions
                cat = torch.cat([hn[-2], hn[-1]], dim=1)
                return self_.fc(self_.dropout(cat))

        self.net = _Net().to(self.device)
        self.num_labels = num_labels

    @staticmethod
    def _select_device():
        torch = _require_torch()
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")


# ─── Vocabulary builder ───────────────────────────────────────────────────────

class Vocabulary:
    PAD = "<pad>"
    UNK = "<unk>"

    def __init__(self) -> None:
        self._w2i: dict[str, int] = {self.PAD: 0, self.UNK: 1}
        self._i2w: list[str] = [self.PAD, self.UNK]

    def build(self, texts: list[str], min_freq: int = 1) -> "Vocabulary":
        from collections import Counter
        counts: Counter = Counter()
        for t in texts:
            counts.update(t.lower().split())
        for w, c in counts.items():
            if c >= min_freq and w not in self._w2i:
                self._w2i[w] = len(self._i2w)
                self._i2w.append(w)
        return self

    def encode(self, text: str, max_len: int = 128) -> list[int]:
        ids = [self._w2i.get(w, 1) for w in text.lower().split()]
        ids = ids[:max_len]
        ids += [0] * (max_len - len(ids))
        return ids

    def __len__(self) -> int:
        return len(self._i2w)


# ─── Main BiLSTM baseline ─────────────────────────────────────────────────────

class BiLSTMBaseline:
    """
    fastText + BiLSTM baseline classifier.

    Parameters
    ----------
    task : str         ``"emotion"`` or ``"intent"``
    language_pair : str
    config_override : dict | None
    """

    def __init__(
        self,
        task: str = "intent",
        language_pair: str = "kannada_english",
        config_override: dict | None = None,
        device: str | None = None,
    ) -> None:
        self.task = task
        self.language_pair = language_pair
        self.device = device
        cfg = _load_config()
        self.cfg = cfg["bilstm"]
        if config_override:
            self._deep_update(self.cfg, config_override)

        self.vocab: Vocabulary | None = None
        self._model: _BiLSTMModel | None = None
        self.label_names = EMOTION_LABELS if task == "emotion" else INTENT_LABELS
        self.label2idx = {l: i for i, l in enumerate(self.label_names)}
        self.history: list[dict] = []

    # ── Public interface ──────────────────────────────────────────────────────

    def fit(
        self,
        X_train: list[str],
        y_train: Any,
        X_val: list[str],
        y_val: Any,
        epochs: int | None = None,
        seed: int = 42,
    ) -> list[dict]:
        """
        Train the BiLSTM. Returns per-epoch history list.
        """
        torch = _require_torch()
        torch.manual_seed(seed)
        np.random.seed(seed)

        epochs = epochs or self.cfg["training"]["epochs"]

        # Build vocabulary
        self.vocab = Vocabulary().build(X_train + X_val)
        logger.info("Vocabulary size: %d", len(self.vocab))

        # Load or train fastText embeddings
        embed_weights = self._load_embeddings()

        # Build model
        embed_dim   = self.cfg["embeddings"]["embedding_dim"]
        hidden_dim  = self.cfg["model"]["hidden_dim"]
        num_layers  = self.cfg["model"]["num_layers"]
        dropout     = self.cfg["model"]["dropout"]
        num_labels  = len(self.label_names)

        self._model = _BiLSTMModel(
            vocab_size=len(self.vocab),
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            num_labels=num_labels,
            task=self.task,
            pretrained_weights=embed_weights,
            freeze_embeddings=self.cfg["embeddings"].get("freeze", False),
            device=self.device,
        )

        # Encode data
        max_len = 128
        X_tr_enc = torch.tensor([self.vocab.encode(x, max_len) for x in X_train], dtype=torch.long)
        X_vl_enc = torch.tensor([self.vocab.encode(x, max_len) for x in X_val],   dtype=torch.long)

        y_tr_t, y_vl_t = self._encode_labels(y_train, y_val)

        # Training loop
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import TensorDataset, DataLoader

        bs = self.cfg["training"]["batch_size"]
        lr = self.cfg["training"]["learning_rate"]
        wd = self.cfg["training"]["weight_decay"]
        gc = self.cfg["training"]["grad_clip"]
        patience = self.cfg["training"]["patience"]

        train_ds = TensorDataset(X_tr_enc, y_tr_t)
        train_dl = DataLoader(train_ds, batch_size=bs, shuffle=True)

        optimizer = optim.AdamW(
            self._model.net.parameters(), lr=lr, weight_decay=wd
        )
        criterion = (
            nn.BCEWithLogitsLoss() if self.task == "emotion"
            else nn.CrossEntropyLoss()
        )

        best_val_f1  = -1.0
        patience_ctr = 0
        best_state   = None
        self.history = []

        dev = self._model.device

        for epoch in range(1, epochs + 1):
            # Train
            self._model.net.train()
            epoch_loss = 0.0
            for X_b, y_b in train_dl:
                X_b, y_b = X_b.to(dev), y_b.to(dev)
                optimizer.zero_grad()
                logits = self._model.net(X_b)
                loss   = criterion(logits, y_b)
                loss.backward()
                nn.utils.clip_grad_norm_(self._model.net.parameters(), gc)
                optimizer.step()
                epoch_loss += loss.item() * len(X_b)
            avg_loss = epoch_loss / len(X_tr_enc)

            # Validate
            val_f1 = self._evaluate_f1(X_vl_enc, y_vl_t)
            self.history.append({"epoch": epoch, "loss": avg_loss, "val_macro_f1": val_f1})
            logger.info(
                "Epoch %d/%d  loss=%.4f  val_macro_f1=%.4f",
                epoch, epochs, avg_loss, val_f1,
            )

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_state  = {k: v.clone() for k, v in self._model.net.state_dict().items()}
                patience_ctr = 0
            else:
                patience_ctr += 1
                if patience_ctr >= patience:
                    logger.info("Early stopping at epoch %d.", epoch)
                    break

        # Restore best
        if best_state:
            self._model.net.load_state_dict(best_state)
        return self.history

    def predict(self, X: list[str]) -> Any:
        """Return predictions in the same format as y_train."""
        torch = _require_torch()
        self._model.net.eval()
        max_len = 128
        X_enc = torch.tensor([self.vocab.encode(x, max_len) for x in X], dtype=torch.long)
        dev   = self._model.device

        with torch.no_grad():
            logits = self._model.net(X_enc.to(dev)).cpu().numpy()

        if self.task == "emotion":
            return (logits > 0.0).astype(int)      # threshold at 0.5 (logit > 0)
        else:
            pred_indices = logits.argmax(axis=1)
            return [self.label_names[i] for i in pred_indices]

    def save(self, output_dir: str | Path) -> Path:
        out = Path(output_dir) / self.language_pair / self.task
        out.mkdir(parents=True, exist_ok=True)
        path = out / "bilstm_baseline.pkl"
        with path.open("wb") as f:
            pickle.dump(self, f)
        logger.info("BiLSTM checkpoint saved to %s", path)
        return path

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _load_embeddings(self) -> "np.ndarray | None":
        """Load pre-trained fastText vectors aligned to self.vocab, or return None."""
        embed_path_str = self.cfg["embeddings"].get("pretrained_path")
        if not embed_path_str:
            logger.info("No pretrained embedding path; using random initialisation.")
            return None

        embed_path = _PROJECT_ROOT / embed_path_str
        if not embed_path.exists():
            logger.warning(
                "fastText binary not found at %s — using random initialisation. "
                "Download cc.mul.300.bin from https://fasttext.cc/docs/en/crawl-vectors.html",
                embed_path,
            )
            return None

        try:
            from gensim.models.fasttext import load_facebook_vectors
            logger.info("Loading fastText vectors from %s ...", embed_path)
            ft = load_facebook_vectors(str(embed_path))
            dim = self.cfg["embeddings"]["embedding_dim"]
            vocab_size = len(self.vocab)
            weights = np.zeros((vocab_size, dim), dtype=np.float32)
            oov_strategy = self.cfg["embeddings"].get("oov_strategy", "mean")
            mean_vec = np.mean([ft[w] for w in list(ft.key_to_index)[:10000]], axis=0)

            for word, idx in self.vocab._w2i.items():
                if word in ft:
                    weights[idx] = ft[word]
                elif oov_strategy == "mean":
                    weights[idx] = mean_vec
            logger.info("Loaded fastText embeddings (%d tokens).", vocab_size)
            return weights
        except Exception as exc:
            logger.warning("Failed to load fastText vectors (%s) — using random init.", exc)
            return None

    def _encode_labels(self, y_train: Any, y_val: Any):
        torch = _require_torch()
        if self.task == "emotion":
            y_tr = torch.tensor(np.asarray(y_train), dtype=torch.float32)
            y_vl = torch.tensor(np.asarray(y_val),   dtype=torch.float32)
        else:
            y_tr = torch.tensor([self.label2idx[l] for l in y_train], dtype=torch.long)
            y_vl = torch.tensor([self.label2idx[l] for l in y_val],   dtype=torch.long)
        return y_tr, y_vl

    @staticmethod
    def _deep_update(d: dict, u: dict) -> dict:
        for k, v in u.items():
            if isinstance(v, dict) and isinstance(d.get(k), dict):
                BiLSTMBaseline._deep_update(d[k], v)
            else:
                d[k] = v
        return d

    def _evaluate_f1(self, X_enc, y_t) -> float:
        from sklearn.metrics import f1_score
        torch = _require_torch()
        self._model.net.eval()
        dev = self._model.device
        with torch.no_grad():
            logits = self._model.net(X_enc.to(dev)).cpu().numpy()
        y_true = y_t.numpy()
        if self.task == "emotion":
            y_pred = (logits > 0.0).astype(int)
            return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        else:
            y_pred = logits.argmax(axis=1)
            return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
