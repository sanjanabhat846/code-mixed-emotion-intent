"""
advanced/explainability/attribution.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Token-level attribution using Integrated Gradients / Gradient × Input.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class IntegratedGradientsExplainer:
    """Computes token attribution scores for multi-task predictions."""

    def __init__(self, model: torch.nn.Module, num_steps: int = 20) -> None:
        self.model = model
        self.num_steps = num_steps

    def explain_tokens(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        task: str = "intent",
        target_idx: int | None = None,
    ) -> list[float]:
        """
        Compute token-level attribution values.

        Returns attribution score for each token in input_ids.
        """
        self.model.eval()
        device = input_ids.device

        # Obtain embedding layer
        embedding_layer = None
        if hasattr(self.model, "encoder"):
            if hasattr(self.model.encoder, "embeddings") and hasattr(self.model.encoder.embeddings, "word_embeddings"):
                embedding_layer = self.model.encoder.embeddings.word_embeddings
            elif hasattr(self.model.encoder, "embedding"):
                embedding_layer = self.model.encoder.embedding

        if embedding_layer is None:
            # Fallback simple uniform distribution if model has custom embeddings
            return [1.0 / input_ids.shape[1]] * input_ids.shape[1]

        inputs_embeds = embedding_layer(input_ids)
        baseline_embeds = torch.zeros_like(inputs_embeds)

        # Determine target class from the actual input (not the zero baseline)
        if target_idx is None:
            with torch.no_grad():
                actual_out = self.model.encoder(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
                actual_pooled = actual_out.last_hidden_state[:, 0, :]
                actual_logits = (
                    self.model.emotion_head(actual_pooled)
                    if task == "emotion"
                    else self.model.intent_head(actual_pooled)
                )
                target_idx = int(actual_logits.argmax(dim=-1)[0].item())

        # Scale inputs along linear path
        scaled_embeds = [
            baseline_embeds + (float(i) / self.num_steps) * (inputs_embeds - baseline_embeds)
            for i in range(self.num_steps + 1)
        ]

        grads = []
        for step_embed in scaled_embeds:
            step_embed = step_embed.clone().detach().requires_grad_(True)
            # Pass custom embeddings into encoder
            enc_out = self.model.encoder(inputs_embeds=step_embed, attention_mask=attention_mask)
            pooled = enc_out.last_hidden_state[:, 0, :]

            if task == "emotion":
                logits = self.model.emotion_head(pooled)
            else:
                logits = self.model.intent_head(pooled)

            score = logits[0, target_idx]
            self.model.zero_grad()
            score.backward(retain_graph=False)

            if step_embed.grad is not None:
                grads.append(step_embed.grad.detach().cpu())

        if not grads:
            return [0.0] * input_ids.shape[1]

        avg_grads = torch.stack(grads).mean(dim=0)
        delta = (inputs_embeds - baseline_embeds).detach().cpu()
        attributions = (avg_grads * delta).sum(dim=-1)[0]
        attributions_np = F.relu(attributions).numpy()  # positive attributions

        norm = np.linalg.norm(attributions_np, ord=1) or 1.0
        return (attributions_np / norm).tolist()
