"""
multitask/model/multitask_model.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Multi-task model: shared encoder + three task heads.

Architecture
────────────
    text → Tokenizer → Encoder (MuRIL / IndicBERT v2 / XLM-R)
                           │
              ┌────────────┼────────────┐
              │            │            │
         [CLS] pool   [CLS] pool   all tokens
              │            │            │
         EmotionHead  IntentHead    LIDHead
              │            │            │
         6 logits     6 logits    [T, 5] logits

Usage
-----
    from multitask.model.multitask_model import MultiTaskModel
    model = MultiTaskModel.from_config("muril")
    out   = model(input_ids=ids, attention_mask=mask)
    # out.emotion_logits: [B, 6]
    # out.intent_logits:  [B, 6]
    # out.lid_logits:     [B, T, 5]
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml

from multitask.model.encoder import load_encoder, get_encoder_spec, ENCODER_REGISTRY
from multitask.model.heads import EmotionHead, IntentHead, LIDHead

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ── Label constants (single source of truth) ──────────────────────────────────
EMOTION_LABELS = ["ANGER", "FEAR", "JOY", "NEUTRAL", "SADNESS", "STRESS_FRUSTRATION"]
INTENT_LABELS  = ["ASKING_INFORMATION", "GRATITUDE", "MAKING_REQUEST",
                  "SEEKING_HELP", "SEEKING_MOTIVATION", "VENTING"]
LID_LABELS     = ["KN", "HI", "EN", "EMOJI", "OTHER"]


# ── Output dataclass ──────────────────────────────────────────────────────────

@dataclass
class MultiTaskOutput:
    """Container for the multi-task model's forward pass outputs."""
    emotion_logits: torch.Tensor        # [B, 6]
    intent_logits:  torch.Tensor        # [B, 6]
    lid_logits:     torch.Tensor        # [B, T, 5]
    pooled_output:  torch.Tensor        # [B, H]  — CLS representation
    sequence_output: torch.Tensor       # [B, T, H] — all token hidden states


# ── Multi-task model ──────────────────────────────────────────────────────────

class MultiTaskModel(nn.Module):
    """
    Shared transformer encoder with three task-specific heads.

    Parameters
    ----------
    encoder_name : str
        One of ``"muril"``, ``"indicbert_v2"``, ``"xlm-roberta-base"``.
    emotion_num_labels : int   default 6
    intent_num_labels  : int   default 6
    lid_num_labels     : int   default 5
    dropout            : float applied before each classification head
    """

    def __init__(
        self,
        encoder_name: str = "muril",
        emotion_num_labels: int = 6,
        intent_num_labels:  int = 6,
        lid_num_labels:     int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder_name = encoder_name
        spec = get_encoder_spec(encoder_name)
        self.hidden_size   = spec.hidden_size
        self.max_seq_length = spec.max_seq_length

        # Shared encoder (loaded separately via from_config / from_pretrained)
        self.encoder: nn.Module | None = None
        self.tokenizer = None

        # Task heads
        self.emotion_head = EmotionHead(spec.hidden_size, emotion_num_labels, dropout)
        self.intent_head  = IntentHead(spec.hidden_size, intent_num_labels,  dropout)
        self.lid_head     = LIDHead(spec.hidden_size,    lid_num_labels,     dropout)

        # Label metadata
        self.emotion_labels = EMOTION_LABELS[:emotion_num_labels]
        self.intent_labels  = INTENT_LABELS[:intent_num_labels]
        self.lid_labels     = LID_LABELS[:lid_num_labels]

    # ── Constructors ──────────────────────────────────────────────────────────

    @classmethod
    def from_config(
        cls,
        encoder_name: str = "muril",
        local_files_only: bool = False,
    ) -> "MultiTaskModel":
        """Create a fresh model and download the encoder weights."""
        cfg = cls._load_multitask_cfg()
        task_cfg = cfg.get("tasks", {})

        model = cls(
            encoder_name=encoder_name,
            emotion_num_labels=task_cfg.get("emotion", {}).get("num_labels", 6),
            intent_num_labels=task_cfg.get("intent", {}).get("num_labels", 6),
            lid_num_labels=task_cfg.get("lid", {}).get("num_labels", 5),
            dropout=cfg.get("training", {}).get("dropout", 0.1),
        )
        encoder, tokenizer = load_encoder(encoder_name, local_files_only=local_files_only)
        model.encoder   = encoder
        model.tokenizer = tokenizer
        return model

    @classmethod
    def from_pretrained(cls, checkpoint_dir: str | Path) -> "MultiTaskModel":
        """Load a saved multi-task checkpoint."""
        ckpt_dir = Path(checkpoint_dir)
        # Load config sidecar
        cfg_path = ckpt_dir / "multitask_model_config.json"
        with cfg_path.open("r") as f:
            meta = json.load(f)

        model = cls(
            encoder_name=meta["encoder_name"],
            emotion_num_labels=meta["emotion_num_labels"],
            intent_num_labels=meta["intent_num_labels"],
            lid_num_labels=meta["lid_num_labels"],
            dropout=meta.get("dropout", 0.1),
        )
        # Load encoder from saved HF checkpoint
        from transformers import AutoModel, AutoTokenizer
        model.encoder   = AutoModel.from_pretrained(str(ckpt_dir / "encoder"))
        model.tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir / "encoder"))
        # Load head weights
        heads_path = ckpt_dir / "heads.pt"
        heads_state = torch.load(heads_path, map_location="cpu", weights_only=True)
        model.emotion_head.load_state_dict(heads_state["emotion_head"])
        model.intent_head.load_state_dict(heads_state["intent_head"])
        model.lid_head.load_state_dict(heads_state["lid_head"])
        logger.info("Loaded MultiTaskModel from %s", ckpt_dir)
        return model

    def save_pretrained(self, output_dir: str | Path) -> Path:
        """Save encoder, heads, and config sidecar."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        # Encoder (HuggingFace convention)
        enc_dir = out / "encoder"
        self.encoder.save_pretrained(str(enc_dir))
        self.tokenizer.save_pretrained(str(enc_dir))

        # Heads
        torch.save(
            {
                "emotion_head": self.emotion_head.state_dict(),
                "intent_head":  self.intent_head.state_dict(),
                "lid_head":     self.lid_head.state_dict(),
            },
            out / "heads.pt",
        )

        # Config sidecar
        meta = {
            "encoder_name":        self.encoder_name,
            "emotion_num_labels":  self.emotion_head.num_labels,
            "intent_num_labels":   self.intent_head.num_labels,
            "lid_num_labels":      self.lid_head.num_labels,
            "dropout":             self.emotion_head.dropout.p,
            "emotion_labels":      self.emotion_labels,
            "intent_labels":       self.intent_labels,
            "lid_labels":          self.lid_labels,
        }
        with (out / "multitask_model_config.json").open("w") as f:
            json.dump(meta, f, indent=2)

        logger.info("MultiTaskModel saved to %s", out)
        return out

    # ── Forward pass ──────────────────────────────────────────────────────────

    def forward(
        self,
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> MultiTaskOutput:
        """
        Parameters
        ----------
        input_ids      : [B, T]
        attention_mask : [B, T]
        token_type_ids : [B, T] optional (not all encoders use them)

        Returns
        -------
        MultiTaskOutput
        """
        kwargs = dict(input_ids=input_ids, attention_mask=attention_mask)
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids

        enc_out = self.encoder(**kwargs)

        # sequence_output: [B, T, H]
        sequence_output = enc_out.last_hidden_state

        # pooled_output: [B, H] — use CLS token (position 0)
        # Some encoders expose enc_out.pooler_output; CLS is always safe
        pooled_output = sequence_output[:, 0, :]

        emotion_logits = self.emotion_head(pooled_output)
        intent_logits  = self.intent_head(pooled_output)
        lid_logits     = self.lid_head(sequence_output)

        return MultiTaskOutput(
            emotion_logits=emotion_logits,
            intent_logits=intent_logits,
            lid_logits=lid_logits,
            pooled_output=pooled_output,
            sequence_output=sequence_output,
        )

    # ── Convenience prediction ────────────────────────────────────────────────

    @torch.no_grad()
    def predict(
        self,
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor,
        emotion_threshold: float = 0.5,
    ) -> dict[str, torch.Tensor]:
        """
        Return decoded predictions for all three tasks.

        Returns
        -------
        dict:
            "emotion_pred"      [B, 6]  binary int
            "intent_pred"       [B]     class index int
            "lid_pred"          [B, T]  class index int per token
            "emotion_proba"     [B, 6]  float sigmoid probabilities
            "intent_proba"      [B, 6]  float softmax probabilities
        """
        out = self.forward(input_ids, attention_mask)
        return {
            "emotion_pred":  (torch.sigmoid(out.emotion_logits) >= emotion_threshold).long(),
            "intent_pred":   out.intent_logits.argmax(dim=-1),
            "lid_pred":      out.lid_logits.argmax(dim=-1),
            "emotion_proba": torch.sigmoid(out.emotion_logits),
            "intent_proba":  torch.softmax(out.intent_logits, dim=-1),
        }

    # ── Parameter groups ──────────────────────────────────────────────────────

    def get_parameter_groups(
        self,
        encoder_lr: float,
        head_lr: float,
        weight_decay: float = 0.01,
    ) -> list[dict]:
        """
        Return parameter groups with separate LRs for encoder and heads.
        Useful for layer-wise learning rate decay patterns.
        """
        no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]

        encoder_params_decay   = []
        encoder_params_no_decay = []
        head_params = []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("encoder"):
                if any(nd in name for nd in no_decay):
                    encoder_params_no_decay.append(param)
                else:
                    encoder_params_decay.append(param)
            else:
                head_params.append(param)

        return [
            {"params": encoder_params_decay,    "lr": encoder_lr, "weight_decay": weight_decay},
            {"params": encoder_params_no_decay, "lr": encoder_lr, "weight_decay": 0.0},
            {"params": head_params,              "lr": head_lr,    "weight_decay": weight_decay},
        ]

    # ── Utilities ─────────────────────────────────────────────────────────────

    def num_parameters(self, trainable_only: bool = False) -> int:
        """Return total (or trainable) parameter count."""
        return sum(
            p.numel() for p in self.parameters()
            if (not trainable_only or p.requires_grad)
        )

    @staticmethod
    def _load_multitask_cfg() -> dict[str, Any]:
        path = _PROJECT_ROOT / "configs" / "multitask_config.yaml"
        with path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f)
