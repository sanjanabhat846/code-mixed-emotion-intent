"""
multitask/training/trainer.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MultiTaskTrainer: native PyTorch training and evaluation loop.

Features:
  • MultiTaskModel forward + WeightedMultiTaskLoss
  • Kendall et al. (2018) uncertainty weighting / fixed weights / focal loss
  • Linear warmup schedule with weight decay (AdamW)
  • Gradient clipping & accumulation
  • Mixed precision (fp16 / bf16 / fp32 auto-detection or CLI override)
  • Validation on all three tasks simultaneously (MultiTaskMetrics)
  • Early stopping on mean_macro_f1
  • Cross-lingual curriculum execution
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from multitask.model.loss import WeightedMultiTaskLoss
from multitask.model.multitask_model import MultiTaskModel
from multitask.training.callbacks import EarlyStoppingByMacroF1, WandbFreeLogger
from multitask.training.curriculum import CrossLingualCurriculum
from multitask.training.metrics import MultiTaskMetrics

logger = logging.getLogger(__name__)


class MultiTaskTrainer:
    """Trainer for MultiTaskModel across Emotion, Intent, and LID tasks."""

    def __init__(
        self,
        model: MultiTaskModel,
        loss_fn: WeightedMultiTaskLoss,
        config: dict[str, Any],
        device: torch.device | str = "cpu",
        output_dir: str | Path = "multitask/checkpoints",
        run_name: str = "multitask_run",
    ) -> None:
        self.model = model
        self.loss_fn = loss_fn
        self.config = config
        self.device = torch.device(device)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.run_name = run_name

        self.model.to(self.device)
        self.loss_fn.to(self.device)

        # Training hyperparams
        tr_cfg = config.get("training", {})
        self.learning_rate = float(tr_cfg.get("learning_rate", 3e-5))
        self.weight_decay = float(tr_cfg.get("weight_decay", 0.01))
        self.warmup_ratio = float(tr_cfg.get("warmup_ratio", 0.1))
        self.grad_clip = float(tr_cfg.get("grad_clip", 1.0))
        self.patience = int(tr_cfg.get("patience", 3))
        self.grad_accum_steps = int(tr_cfg.get("gradient_accumulation_steps", 1))

        # Precision
        self.use_amp = bool(tr_cfg.get("fp16", False) or tr_cfg.get("bf16", False))
        self.amp_dtype = torch.bfloat16 if tr_cfg.get("bf16", False) else torch.float16

        self.metrics_calculator = MultiTaskMetrics()
        self.logger = WandbFreeLogger(
            log_dir=config.get("paths", {}).get("logs_root", "logs/multitask"),
            run_name=run_name,
        )

    def _create_optimizer_and_scheduler(
        self,
        total_steps: int,
        lr: float | None = None,
    ) -> tuple[torch.optim.Optimizer, Any]:
        actual_lr = lr or self.learning_rate
        # Include loss_fn parameters if uncertainty weighting has trainable log_vars
        params = list(self.model.parameters()) + list(self.loss_fn.parameters())
        optimizer = torch.optim.AdamW(params, lr=actual_lr, weight_decay=self.weight_decay)
        warmup_steps = int(total_steps * self.warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=max(total_steps, 1),
        )
        return optimizer, scheduler

    def train_epoch(
        self,
        train_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
    ) -> dict[str, float]:
        self.model.train()
        self.loss_fn.train()

        total_loss = 0.0
        total_em_loss = 0.0
        total_int_loss = 0.0
        total_lid_loss = 0.0
        steps = 0

        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            emotion_labels = batch["emotion_labels"].to(self.device)
            intent_label = batch["intent_label"].to(self.device)
            lid_labels = batch["lid_labels"].to(self.device)
            lid_loss_mask = batch["lid_loss_mask"].to(self.device)

            if self.use_amp and self.device.type in ("cuda", "mps"):
                with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype):
                    output = self.model(input_ids=input_ids, attention_mask=attention_mask)
                    loss_dict = self.loss_fn(
                        emotion_logits=output.emotion_logits,
                        intent_logits=output.intent_logits,
                        lid_logits=output.lid_logits,
                        emotion_labels=emotion_labels,
                        intent_labels=intent_label,
                        lid_labels=lid_labels,
                        lid_loss_mask=lid_loss_mask,
                    )
                    loss = loss_dict["loss"] / self.grad_accum_steps
            else:
                output = self.model(input_ids=input_ids, attention_mask=attention_mask)
                loss_dict = self.loss_fn(
                    emotion_logits=output.emotion_logits,
                    intent_logits=output.intent_logits,
                    lid_logits=output.lid_logits,
                    emotion_labels=emotion_labels,
                    intent_labels=intent_label,
                    lid_labels=lid_labels,
                    lid_loss_mask=lid_loss_mask,
                )
                loss = loss_dict["loss"] / self.grad_accum_steps

            loss.backward()

            total_loss += float(loss_dict["loss"].item())
            total_em_loss += float(loss_dict["loss_emotion"].item())
            total_int_loss += float(loss_dict["loss_intent"].item())
            total_lid_loss += float(loss_dict["loss_lid"].item())
            steps += 1

            if (step + 1) % self.grad_accum_steps == 0 or (step + 1) == len(train_loader):
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        n = max(steps, 1)
        return {
            "loss": total_loss / n,
            "loss_emotion": total_em_loss / n,
            "loss_intent": total_int_loss / n,
            "loss_lid": total_lid_loss / n,
        }

    @torch.no_grad()
    def evaluate(self, val_loader: DataLoader) -> dict[str, Any]:
        self.model.eval()
        self.loss_fn.eval()

        all_em_true, all_em_pred = [], []
        all_int_true, all_int_pred = [], []
        all_lid_true, all_lid_pred, all_lid_mask = [], [], []

        total_loss = 0.0
        steps = 0

        for batch in val_loader:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            emotion_labels = batch["emotion_labels"].to(self.device)
            intent_label = batch["intent_label"].to(self.device)
            lid_labels = batch["lid_labels"].to(self.device)
            lid_loss_mask = batch["lid_loss_mask"].to(self.device)

            output = self.model(input_ids=input_ids, attention_mask=attention_mask)
            loss_dict = self.loss_fn(
                emotion_logits=output.emotion_logits,
                intent_logits=output.intent_logits,
                lid_logits=output.lid_logits,
                emotion_labels=emotion_labels,
                intent_labels=intent_label,
                lid_labels=lid_labels,
                lid_loss_mask=lid_loss_mask,
            )
            total_loss += float(loss_dict["loss"].item())
            steps += 1

            # Emotion preds: sigmoid > 0.5
            em_pred = (torch.sigmoid(output.emotion_logits) >= 0.5).long().cpu().numpy()
            all_em_pred.append(em_pred)
            all_em_true.append(emotion_labels.cpu().numpy())

            # Intent preds: argmax
            int_pred = output.intent_logits.argmax(dim=-1).cpu().numpy()
            all_int_pred.append(int_pred)
            all_int_true.append(intent_label.cpu().numpy())

            # LID preds: argmax
            lid_pred = output.lid_logits.argmax(dim=-1).cpu().numpy()
            all_lid_pred.append(lid_pred)
            all_lid_true.append(lid_labels.cpu().numpy())
            all_lid_mask.append(lid_loss_mask.cpu().numpy())

        em_true_np = np.concatenate(all_em_true, axis=0) if all_em_true else np.zeros((0, 6))
        em_pred_np = np.concatenate(all_em_pred, axis=0) if all_em_pred else np.zeros((0, 6))
        int_true_np = np.concatenate(all_int_true, axis=0) if all_int_true else np.zeros((0,))
        int_pred_np = np.concatenate(all_int_pred, axis=0) if all_int_pred else np.zeros((0,))
        lid_true_np = np.concatenate(all_lid_true, axis=0) if all_lid_true else np.zeros((0, 0))
        lid_pred_np = np.concatenate(all_lid_pred, axis=0) if all_lid_pred else np.zeros((0, 0))
        lid_mask_np = np.concatenate(all_lid_mask, axis=0) if all_lid_mask else np.zeros((0, 0))

        metrics = self.metrics_calculator.compute_all(
            emotion_true=em_true_np,
            emotion_pred=em_pred_np,
            intent_true=int_true_np,
            intent_pred=int_pred_np,
            lid_true=lid_true_np,
            lid_pred=lid_pred_np,
            lid_mask=lid_mask_np,
        )
        metrics["val_loss"] = total_loss / max(steps, 1)
        return metrics

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 8,
        lr: float | None = None,
        save_best: bool = True,
    ) -> dict[str, Any]:
        """Standard single-stage training."""
        total_steps = len(train_loader) * epochs // self.grad_accum_steps
        optimizer, scheduler = self._create_optimizer_and_scheduler(total_steps, lr=lr)
        early_stopper = EarlyStoppingByMacroF1(patience=self.patience)

        best_metrics: dict[str, Any] = {}
        best_epoch = -1

        for epoch in range(1, epochs + 1):
            train_metrics = self.train_epoch(train_loader, optimizer, scheduler)
            val_metrics = self.evaluate(val_loader)

            self.logger.log(epoch, train_metrics, prefix="train")
            self.logger.log(epoch, val_metrics, prefix="val")

            macro_f1 = val_metrics["mean_macro_f1"]
            logger.info(
                "Epoch %d/%d — Train Loss: %.4f, Val Loss: %.4f, Val Mean Macro-F1: %.4f (Em: %.4f, Int: %.4f, LID: %.4f)",
                epoch,
                epochs,
                train_metrics["loss"],
                val_metrics["val_loss"],
                macro_f1,
                val_metrics["emotion"]["macro_f1"],
                val_metrics["intent"]["macro_f1"],
                val_metrics["lid"]["macro_f1"],
            )

            is_best = early_stopper.step(macro_f1)
            if is_best:
                best_metrics = val_metrics
                best_epoch = epoch
                if save_best:
                    ckpt_path = self.output_dir / "best"
                    self.model.save_pretrained(ckpt_path)

            if early_stopper.early_stop:
                logger.info("Early stopping triggered at epoch %d", epoch)
                break

        summary = {
            "best_epoch": best_epoch,
            "best_mean_macro_f1": early_stopper.best_score,
            "best_metrics": best_metrics,
        }
        self.logger.save_summary(summary)
        return summary
