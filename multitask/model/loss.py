"""
multitask/model/loss.py
━━━━━━━━━━━━━━━━━━━━━━
Loss functions for the multi-task model.

  FocalLoss            — focal loss for binary (emotion BCE) and multi-class (intent CE)
  WeightedMultiTaskLoss — combines the three task losses with one of three strategies:
      • "fixed"       — fixed scalar weights L = w1·L_em + w2·L_int + w3·L_lid
      • "uncertainty" — Kendall et al. (2018) learnable log-variance weighting
      • "gradnorm"    — gradient-norm balancing (stateless, no extra parameters)
"""

from __future__ import annotations

import logging
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ─── Focal Loss ───────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Focal loss — down-weights well-classified examples to focus on hard cases.

    Supports:
      • Binary multi-label (emotion): ``mode="binary"``, sigmoid + BCE
      • Multi-class single-label (intent/LID): ``mode="multiclass"``, softmax + CE

    Parameters
    ----------
    gamma : float   Focusing parameter (0 = standard BCE/CE). Default 2.0.
    alpha : Tensor | None
        Per-class weight tensor. Shape [num_labels]. If None, equal weights.
    reduction : str  ``"mean"`` | ``"sum"`` | ``"none"``.
    mode : str       ``"binary"`` | ``"multiclass"``.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: torch.Tensor | None = None,
        reduction: str = "mean",
        mode: str = "binary",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.mode = mode
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        logits  : [B, C] raw logits (before sigmoid/softmax)
        targets : [B, C] binary float for binary mode; [B] int for multiclass
        weight  : optional per-sample weight [B]

        Returns
        -------
        Scalar loss.
        """
        if self.mode == "binary":
            return self._focal_binary(logits, targets, weight)
        else:
            return self._focal_multiclass(logits, targets, weight)

    def _focal_binary(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        weight: torch.Tensor | None,
    ) -> torch.Tensor:
        """Focal loss for multi-label binary classification."""
        # Standard BCE loss per element
        bce = F.binary_cross_entropy_with_logits(
            logits, targets.float(), reduction="none"
        )
        # p_t = sigmoid output at the true class
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1 - probs) * (1 - targets)
        focal_weight = (1 - p_t) ** self.gamma

        loss = focal_weight * bce

        if self.alpha is not None:
            # alpha_t = alpha for positive, (1-alpha) for negative
            alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
            loss = alpha_t * loss

        # Per-sample weight (e.g. oversampling weights)
        if weight is not None:
            loss = loss * weight.unsqueeze(1)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss

    def _focal_multiclass(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        weight: torch.Tensor | None,
    ) -> torch.Tensor:
        """Focal loss for single-label multi-class classification."""
        log_probs = F.log_softmax(logits, dim=-1)
        probs     = torch.exp(log_probs)

        # Gather log_prob at the true class [B]
        # targets may be 1-D (class indices) or 2-D (token-level [B, T])
        flat_logits  = logits.view(-1, logits.size(-1))
        flat_targets = targets.view(-1)

        # Mask padding (-100)
        valid_mask = flat_targets != -100
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

        flat_logits  = flat_logits[valid_mask]
        flat_targets = flat_targets[valid_mask]

        log_p = F.log_softmax(flat_logits, dim=-1)
        p     = torch.exp(log_p)

        log_pt = log_p.gather(1, flat_targets.unsqueeze(1)).squeeze(1)
        pt     = p.gather(1, flat_targets.unsqueeze(1)).squeeze(1)

        focal_weight = (1 - pt) ** self.gamma
        loss = -focal_weight * log_pt

        if self.alpha is not None and self.alpha.shape[0] == flat_logits.size(-1):
            at   = self.alpha[flat_targets]
            loss = at * loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


# ─── Uncertainty-based multi-task weighting ───────────────────────────────────

class UncertaintyWeighting(nn.Module):
    """
    Kendall et al. (2018) multi-task uncertainty weighting.

    For each task i, learns log(σᵢ²) as a trainable scalar. The combined loss is:
        L = Σᵢ [Lᵢ / (2σᵢ²) + log(σᵢ)]
          = Σᵢ [Lᵢ · exp(-log_var_i) / 2 + log_var_i / 2]

    This automatically balances losses without manual weight tuning.

    Parameters
    ----------
    n_tasks : int   Number of tasks (3 for emotion + intent + LID).
    """

    def __init__(self, n_tasks: int = 3) -> None:
        super().__init__()
        # Initialise log(σ²) = 0 → σ = 1 → weight = 0.5 for each task
        self.log_vars = nn.Parameter(torch.zeros(n_tasks))

    def forward(self, losses: list[torch.Tensor]) -> tuple[torch.Tensor, list[float]]:
        """
        Parameters
        ----------
        losses : list of scalar tensors [L_emotion, L_intent, L_lid]

        Returns
        -------
        (combined_loss, per_task_weights)
        """
        total = torch.tensor(0.0, device=losses[0].device)
        weights: list[float] = []
        for i, loss in enumerate(losses):
            precision = torch.exp(-self.log_vars[i])
            total = total + 0.5 * precision * loss + 0.5 * self.log_vars[i]
            weights.append(float(precision.item()))
        return total, weights

    def extra_repr(self) -> str:
        return f"n_tasks={len(self.log_vars)}"


# ─── Weighted multi-task loss (all three strategies) ─────────────────────────

class WeightedMultiTaskLoss(nn.Module):
    """
    Combined loss for the three-head multi-task model.

    Supports three weighting strategies:
      "uncertainty" — Kendall et al. (2018) learnable weighting (DEFAULT)
      "fixed"       — fixed scalar weights from config
      "gradnorm"    — gradient-norm balancing (stateless; fixed approximation here)

    Parameters
    ----------
    strategy : str
    fixed_weights : dict  {"emotion": float, "intent": float, "lid": float}
    emotion_alpha : Tensor | None  Per-class alpha for FocalLoss (emotion head).
    intent_weight : Tensor | None  Per-class weight for CE loss (intent head).
    lid_weight    : Tensor | None  Per-class weight for CE loss (LID head).
    focal_gamma   : float
    label_smoothing_intent : float
    """

    def __init__(
        self,
        strategy: str = "uncertainty",
        fixed_weights: dict[str, float] | None = None,
        emotion_alpha: torch.Tensor | None = None,
        intent_weight: torch.Tensor | None = None,
        lid_weight:    torch.Tensor | None = None,
        focal_gamma:   float = 2.0,
        label_smoothing_intent: float = 0.05,
    ) -> None:
        super().__init__()
        self.strategy = strategy

        # Emotion: Focal loss (binary mode)
        self.emotion_loss = FocalLoss(
            gamma=focal_gamma,
            alpha=emotion_alpha,
            mode="binary",
        )

        # Intent: Focal loss (multiclass mode) or weighted CrossEntropyLoss
        self.intent_loss_fn = FocalLoss(
            gamma=focal_gamma,
            mode="multiclass",
        )
        if intent_weight is not None:
            self.register_buffer("intent_weight", intent_weight.float())
            self.intent_ce_fn = nn.CrossEntropyLoss(
                weight=self.intent_weight,
                label_smoothing=label_smoothing_intent,
            )
        else:
            self.intent_weight = None
            self.intent_ce_fn = None
        self.label_smoothing_intent = label_smoothing_intent

        # LID: standard CE with class weights and ignore_index=-100
        self.lid_loss_fn = nn.CrossEntropyLoss(
            weight=lid_weight,
            ignore_index=-100,
            reduction="none",
        )

        # Weighting mechanism
        if strategy == "uncertainty":
            self.uncertainty = UncertaintyWeighting(n_tasks=3)
        else:
            self.uncertainty = None

        fixed_weights = fixed_weights or {"emotion": 1.0, "intent": 1.0, "lid": 0.5}
        self.register_buffer(
            "fixed_w",
            torch.tensor(
                [fixed_weights["emotion"], fixed_weights["intent"], fixed_weights["lid"]],
                dtype=torch.float32,
            ),
        )

    def forward(
        self,
        emotion_logits: torch.Tensor,       # [B, 6]
        intent_logits:  torch.Tensor,       # [B, 6]
        lid_logits:     torch.Tensor,       # [B, T, 5]
        emotion_labels: torch.Tensor,       # [B, 6] binary float
        intent_labels:  torch.Tensor,       # [B] int
        lid_labels:     torch.Tensor,       # [B, T] int (-100 = ignore)
        lid_loss_mask:  torch.Tensor | None = None,  # [B, T] float (0 = mask)
    ) -> dict[str, torch.Tensor]:
        """
        Compute per-task losses and the combined weighted loss.

        Returns
        -------
        dict with keys:
            "loss"         — combined scalar (backpropagate this)
            "loss_emotion" — scalar
            "loss_intent"  — scalar
            "loss_lid"     — scalar
            "task_weights" — list of 3 floats (for logging)
        """
        # ── Emotion loss ──────────────────────────────────────────────────────
        l_em = self.emotion_loss(emotion_logits, emotion_labels.float())

        # ── Intent loss ───────────────────────────────────────────────────────
        # Apply class weights if provided
        if self.intent_ce_fn is not None:
            l_int = self.intent_ce_fn(intent_logits, intent_labels)
        else:
            l_int = self.intent_loss_fn(intent_logits, intent_labels)

        # ── LID loss ──────────────────────────────────────────────────────────
        # lid_logits: [B, T, 5] → reshape to [B*T, 5]
        B, T, C = lid_logits.shape
        lid_logits_flat  = lid_logits.view(B * T, C)
        lid_labels_flat  = lid_labels.view(B * T)

        lid_loss_per_token = self.lid_loss_fn(lid_logits_flat, lid_labels_flat)  # [B*T]

        # Apply optional loss mask (zeros out automatically-labelled KN-EN tokens)
        if lid_loss_mask is not None:
            mask_flat = lid_loss_mask.view(B * T).float()
            lid_loss_per_token = lid_loss_per_token * mask_flat
            n_active = mask_flat.sum().clamp(min=1)
            l_lid = lid_loss_per_token.sum() / n_active
        else:
            valid = (lid_labels_flat != -100).float()
            l_lid = (lid_loss_per_token * valid).sum() / valid.sum().clamp(min=1)

        # ── Combine losses ────────────────────────────────────────────────────
        losses = [l_em, l_int, l_lid]
        task_weights: list[float]

        if self.strategy == "uncertainty" and self.uncertainty is not None:
            combined, task_weights = self.uncertainty(losses)
        elif self.strategy == "fixed":
            w = self.fixed_w.to(l_em.device)
            combined = w[0] * l_em + w[1] * l_int + w[2] * l_lid
            task_weights = w.tolist()
        else:
            # gradnorm approximation — equal weights (true GradNorm requires
            # per-task gradient norms computed at each step; full implementation
            # requires a custom training loop hook in trainer.py)
            combined = l_em + l_int + 0.5 * l_lid
            task_weights = [1.0, 1.0, 0.5]

        return {
            "loss":         combined,
            "loss_emotion": l_em.detach(),
            "loss_intent":  l_int.detach(),
            "loss_lid":     l_lid.detach(),
            "task_weights": task_weights,
        }


# ─── Class-weight computation helper ─────────────────────────────────────────

def compute_class_weights(
    labels: list,
    num_classes: int,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """
    Compute inverse-frequency class weights from a list of integer labels.

    Parameters
    ----------
    labels      : list[int]   Flat list of integer class indices.
    num_classes : int
    device      : str | device

    Returns
    -------
    weights : Tensor [num_classes]  Normalised so the minimum weight = 1.0.
    """
    import numpy as np
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    counts = np.where(counts == 0, 1.0, counts)  # avoid division by zero
    weights = 1.0 / counts
    weights = weights / weights.min()             # normalise so min = 1.0
    return torch.tensor(weights, dtype=torch.float32, device=device)
