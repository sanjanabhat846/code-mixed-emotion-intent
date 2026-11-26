"""
advanced/distillation/distiller.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Knowledge Distillation trainer (Soft KL divergence + Hard task losses).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from multitask.model.loss import WeightedMultiTaskLoss
from multitask.training.metrics import MultiTaskMetrics

logger = logging.getLogger(__name__)


def distillation_loss_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 3.0,
) -> torch.Tensor:
    """KL divergence loss between temperature-softened student and teacher probabilities."""
    p_teacher = F.softmax(teacher_logits / temperature, dim=-1)
    log_p_student = F.log_softmax(student_logits / temperature, dim=-1)
    return F.kl_div(log_p_student, p_teacher, reduction="batchmean") * (temperature ** 2)


class DistillationTrainer:
    """Trains compact student model guided by full multi-task teacher outputs."""

    def __init__(
        self,
        teacher_model: nn.Module,
        student_model: nn.Module,
        device: str | torch.device = "cpu",
        temperature: float = 3.0,
        alpha_kd: float = 0.7,
        alpha_task: float = 0.3,
        learning_rate: float = 5e-5,
        output_dir: str | Path = "multitask/checkpoints/distilled_student",
    ) -> None:
        self.device = torch.device(device)
        self.teacher = teacher_model.to(self.device).eval()
        self.student = student_model.to(self.device)
        self.temperature = temperature
        self.alpha_kd = alpha_kd
        self.alpha_task = alpha_task
        self.learning_rate = learning_rate
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.hard_loss_fn = WeightedMultiTaskLoss().to(self.device)
        self.optimizer = torch.optim.AdamW(self.student.parameters(), lr=learning_rate)
        self.metrics_calc = MultiTaskMetrics()

    def train_epoch(self, train_loader: DataLoader) -> dict[str, float]:
        self.student.train()
        total_loss, total_kd, total_hard = 0.0, 0.0, 0.0
        steps = 0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(self.device)
            mask = batch["attention_mask"].to(self.device)

            with torch.no_grad():
                teacher_out = self.teacher(input_ids=input_ids, attention_mask=mask)

            student_out = self.student(input_ids=input_ids, attention_mask=mask)

            # Soft KD loss
            loss_kd_int = distillation_loss_kl(student_out.intent_logits, teacher_out.intent_logits, self.temperature)
            loss_kd_em = F.binary_cross_entropy_with_logits(
                student_out.emotion_logits / self.temperature,
                torch.sigmoid(teacher_out.emotion_logits / self.temperature),
            ) * (self.temperature ** 2)
            loss_kd = loss_kd_int + loss_kd_em

            # Hard task loss
            hard_res = self.hard_loss_fn(
                student_out.emotion_logits,
                student_out.intent_logits,
                student_out.lid_logits,
                batch["emotion_labels"].to(self.device),
                batch["intent_label"].to(self.device),
                batch["lid_labels"].to(self.device),
                batch["lid_loss_mask"].to(self.device),
            )
            loss_hard = hard_res["loss"]

            combined_loss = self.alpha_kd * loss_kd + self.alpha_task * loss_hard

            self.optimizer.zero_grad()
            combined_loss.backward()
            self.optimizer.step()

            total_loss += float(combined_loss.item())
            total_kd += float(loss_kd.item())
            total_hard += float(loss_hard.item())
            steps += 1

        n = max(steps, 1)
        return {"loss": total_loss / n, "kd_loss": total_kd / n, "hard_loss": total_hard / n}
