"""
multitask/model/heads.py
━━━━━━━━━━━━━━━━━━━━━━━
Three classification heads for the multi-task model.

  EmotionHead — multi-label sigmoid head (6 emotion classes)
  IntentHead  — single-label softmax head (6 intent classes)
  LIDHead     — per-token softmax head (5 LID tags, applied to full sequence)

All heads receive their input from the shared encoder:
  • EmotionHead and IntentHead receive the [CLS] pooled representation [B, H]
  • LIDHead receives the full token sequence [B, T, H]
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class EmotionHead(nn.Module):
    """
    Multi-label emotion classification head.

    Architecture: Dropout → Linear(H → num_labels) → (sigmoid at inference)
    Training loss: BCEWithLogitsLoss / FocalLoss (applied externally in loss.py)

    Parameters
    ----------
    hidden_size : int   Input dimension from encoder [CLS] token.
    num_labels  : int   Number of emotion classes (default 6).
    dropout     : float Dropout probability on the [CLS] embedding.
    """

    def __init__(
        self,
        hidden_size: int = 768,
        num_labels: int = 6,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)
        self.num_labels = num_labels

    def forward(self, pooled_output: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        pooled_output : [B, H]  CLS-token hidden state from the encoder.

        Returns
        -------
        logits : [B, num_labels]  Raw logits (apply sigmoid for probabilities).
        """
        x = self.dropout(pooled_output)
        return self.classifier(x)

    def predict(self, pooled_output: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """Return binary predictions [B, num_labels]."""
        logits = self.forward(pooled_output)
        return (torch.sigmoid(logits) >= threshold).long()


class IntentHead(nn.Module):
    """
    Single-label intent classification head.

    Architecture: Dropout → Linear(H → num_labels) → (softmax at inference)
    Training loss: CrossEntropyLoss / FocalLoss (applied externally).

    Parameters
    ----------
    hidden_size : int
    num_labels  : int   Number of intent classes (default 6).
    dropout     : float
    """

    def __init__(
        self,
        hidden_size: int = 768,
        num_labels: int = 6,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)
        self.num_labels = num_labels

    def forward(self, pooled_output: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        pooled_output : [B, H]

        Returns
        -------
        logits : [B, num_labels]
        """
        x = self.dropout(pooled_output)
        return self.classifier(x)

    def predict(self, pooled_output: torch.Tensor) -> torch.Tensor:
        """Return predicted class indices [B]."""
        logits = self.forward(pooled_output)
        return logits.argmax(dim=-1)


class LIDHead(nn.Module):
    """
    Token-level language identification head.

    Architecture: Linear(H → num_labels) applied at every token position.
    Training loss: CrossEntropyLoss with loss_mask for unverified tokens.

    Parameters
    ----------
    hidden_size : int
    num_labels  : int   Number of LID tags (default 5: KN, HI, EN, EMOJI, OTHER).
    dropout     : float
    """

    def __init__(
        self,
        hidden_size: int = 768,
        num_labels: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)
        self.num_labels = num_labels

    def forward(self, sequence_output: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        sequence_output : [B, T, H]  Full token hidden states from encoder.

        Returns
        -------
        logits : [B, T, num_labels]
        """
        x = self.dropout(sequence_output)
        return self.classifier(x)

    def predict(self, sequence_output: torch.Tensor) -> torch.Tensor:
        """Return per-token predicted class indices [B, T]."""
        logits = self.forward(sequence_output)
        return logits.argmax(dim=-1)
