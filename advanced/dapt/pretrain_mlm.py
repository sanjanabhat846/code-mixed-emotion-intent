"""
advanced/dapt/pretrain_mlm.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Continued Masked Language Model training loop for MuRIL adaptation.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
try:
    from transformers import AutoModelForMaskedLM, AutoTokenizer, get_linear_schedule_with_warmup
except ImportError:
    AutoModelForMaskedLM = AutoTokenizer = get_linear_schedule_with_warmup = None

from advanced.dapt.mlm_dataset import DynamicMLMCollator, UnlabelledTextDataset

logger = logging.getLogger(__name__)


class DomainAdaptiveTrainer:
    """Trains Masked Language Model on unlabelled in-domain code-mixed text."""

    def __init__(
        self,
        base_encoder: str = "google/muril-base-cased",
        device: str | torch.device = "cpu",
        output_dir: str | Path = "multitask/checkpoints/dapt_muril",
        learning_rate: float = 5e-5,
        mlm_probability: float = 0.15,
        max_seq_length: int = 128,
    ) -> None:
        self.device = torch.device(device)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.base_encoder = base_encoder
        self.learning_rate = learning_rate

        self.tokenizer = AutoTokenizer.from_pretrained(base_encoder)
        self.model = AutoModelForMaskedLM.from_pretrained(base_encoder)
        self.model.to(self.device)

        self.collator = DynamicMLMCollator(
            tokenizer=self.tokenizer,
            mlm_probability=mlm_probability,
            max_seq_length=max_seq_length,
        )

    def train(
        self,
        raw_texts: list[str],
        epochs: int = 3,
        batch_size: int = 16,
    ) -> dict[str, Any]:
        """Run MLM training across unlabelled texts."""
        dataset = UnlabelledTextDataset(raw_texts)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=self.collator,
        )

        total_steps = len(loader) * epochs
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate, weight_decay=0.01)
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * 0.05), num_training_steps=max(total_steps, 1))

        self.model.train()
        epoch_losses: list[float] = []

        for ep in range(1, epochs + 1):
            total_loss = 0.0
            steps = 0
            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                optimizer.zero_grad()
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss
                loss.backward()

                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                total_loss += float(loss.item())
                steps += 1

            avg_loss = total_loss / max(steps, 1)
            epoch_losses.append(avg_loss)
            logger.info("DAPT Epoch %d/%d — MLM Loss: %.4f", ep, epochs, avg_loss)

        # Save adapted weights
        self.model.save_pretrained(str(self.output_dir))
        self.tokenizer.save_pretrained(str(self.output_dir))
        logger.info("Saved DAPT model and tokenizer to %s", self.output_dir)

        return {
            "epoch_losses": epoch_losses,
            "final_loss": epoch_losses[-1] if epoch_losses else 0.0,
            "output_dir": str(self.output_dir),
        }
