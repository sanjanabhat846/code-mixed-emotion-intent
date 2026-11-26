"""
advanced/dapt/mlm_dataset.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Dataset and dynamic masking collator for Domain-Adaptive Pre-Training (MLM).
"""

from __future__ import annotations

import logging
from typing import Any

import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class UnlabelledTextDataset(Dataset):
    """Dataset for raw unlabelled code-mixed text lines."""

    def __init__(self, texts: list[str]) -> None:
        self.texts = [t.strip() for t in texts if t.strip()]

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> str:
        return self.texts[idx]


class DynamicMLMCollator:
    """
    Collator that tokenizes text and dynamically applies 15% masking:
      • 80% of masked tokens replaced with tokenizer.mask_token
      • 10% replaced with random token
      • 10% kept unchanged
    Target labels set to -100 for unmasked positions.
    """

    def __init__(
        self,
        tokenizer: Any,
        mlm_probability: float = 0.15,
        max_seq_length: int = 128,
    ) -> None:
        self.tokenizer = tokenizer
        self.mlm_probability = mlm_probability
        self.max_seq_length = max_seq_length

    def __call__(self, texts: list[str]) -> dict[str, torch.Tensor]:
        enc = self.tokenizer(
            texts,
            max_length=self.max_seq_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]
        labels = input_ids.clone()

        # Identify special tokens to avoid masking them (CLS, SEP, PAD)
        special_tokens_mask = torch.tensor(
            [
                self.tokenizer.get_special_tokens_mask(val, already_has_special_tokens=True)
                for val in labels.tolist()
            ],
            dtype=torch.bool,
        )

        # Probability matrix for masking
        prob_matrix = torch.full(labels.shape, self.mlm_probability)
        prob_matrix.masked_fill_(special_tokens_mask, value=0.0)
        # Also do not mask padding tokens
        prob_matrix.masked_fill_(attention_mask == 0, value=0.0)

        masked_indices = torch.bernoulli(prob_matrix).bool()
        labels[~masked_indices] = -100  # only compute loss on masked tokens

        # 80% replace with [MASK]
        indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
        mask_token_id = getattr(self.tokenizer, "mask_token_id", None) or 103
        input_ids[indices_replaced] = mask_token_id

        # 10% replace with random token (from remaining 20%)
        indices_random = (
            torch.bernoulli(torch.full(labels.shape, 0.5)).bool()
            & masked_indices
            & ~indices_replaced
        )
        vocab_size = getattr(self.tokenizer, "vocab_size", 1000)
        random_words = torch.randint(vocab_size, labels.shape, dtype=torch.long)
        input_ids[indices_random] = random_words[indices_random]

        # 10% keep unchanged (the rest of masked_indices)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
