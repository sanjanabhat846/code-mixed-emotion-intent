"""
multitask/data/collator.py
━━━━━━━━━━━━━━━━━━━━━━━━━
Data collator for the multi-task model.

Pads variable-length sequences within each batch to the longest sequence,
rather than the global ``max_seq_length``, for training efficiency.

Pads:
  input_ids      → tokenizer.pad_token_id
  attention_mask → 0
  emotion_labels → no padding needed (always [6])
  intent_label   → no padding needed (scalar)
  lid_labels     → -100  (HuggingFace convention — ignored by CrossEntropyLoss)
  lid_loss_mask  → 0.0

Usage
-----
    from multitask.data.collator import MultiTaskDataCollator
    collator = MultiTaskDataCollator(tokenizer=tokenizer)
    loader   = DataLoader(dataset, batch_size=16, collate_fn=collator)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import torch

logger = logging.getLogger(__name__)


@dataclass
class MultiTaskDataCollator:
    """
    Dynamic-padding collator compatible with MultiTaskDataset output.

    Parameters
    ----------
    tokenizer         : HuggingFace tokenizer — provides ``pad_token_id``.
    max_seq_length    : int | None
        Hard upper limit. If None, pads to longest-in-batch only.
    padding_side      : str  ``"right"`` (default) or ``"left"``.
    """

    tokenizer: Any
    max_seq_length: int | None = None
    padding_side: str = "right"

    def __call__(self, features: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        """
        Collate a list of items (from MultiTaskDataset.__getitem__) into a batch.

        Returns
        -------
        dict[str, Tensor]:
            input_ids      [B, L]
            attention_mask [B, L]
            emotion_labels [B, 6]
            intent_label   [B]
            lid_labels     [B, L]
            lid_loss_mask  [B, L]
        """
        pad_id = getattr(self.tokenizer, "pad_token_id", 0) or 0

        # Find max sequence length in this batch
        seq_lens = [f["input_ids"].shape[0] for f in features]
        max_len  = min(max(seq_lens), self.max_seq_length or max(seq_lens))

        input_ids_list      = []
        attention_mask_list = []
        emotion_list        = []
        intent_list         = []
        lid_labels_list     = []
        lid_mask_list       = []

        for feat in features:
            ids  = feat["input_ids"]
            mask = feat["attention_mask"]
            lid  = feat["lid_labels"]
            lmsk = feat["lid_loss_mask"]
            cur_len = ids.shape[0]

            if cur_len < max_len:
                pad_len = max_len - cur_len
                if self.padding_side == "right":
                    ids  = torch.cat([ids,  torch.full((pad_len,), pad_id, dtype=torch.long)])
                    mask = torch.cat([mask, torch.zeros(pad_len, dtype=torch.long)])
                    lid  = torch.cat([lid,  torch.full((pad_len,), -100, dtype=torch.long)])
                    lmsk = torch.cat([lmsk, torch.zeros(pad_len, dtype=torch.float32)])
                else:  # left-pad
                    ids  = torch.cat([torch.full((pad_len,), pad_id, dtype=torch.long), ids])
                    mask = torch.cat([torch.zeros(pad_len, dtype=torch.long), mask])
                    lid  = torch.cat([torch.full((pad_len,), -100, dtype=torch.long), lid])
                    lmsk = torch.cat([torch.zeros(pad_len, dtype=torch.float32), lmsk])
            elif cur_len > max_len:
                # Truncate (should rarely happen if tokeniser max_length was set)
                ids  = ids[:max_len]
                mask = mask[:max_len]
                lid  = lid[:max_len]
                lmsk = lmsk[:max_len]

            input_ids_list.append(ids)
            attention_mask_list.append(mask)
            emotion_list.append(feat["emotion_labels"])
            intent_list.append(feat["intent_label"])
            lid_labels_list.append(lid)
            lid_mask_list.append(lmsk)

        return {
            "input_ids":      torch.stack(input_ids_list),
            "attention_mask": torch.stack(attention_mask_list),
            "emotion_labels": torch.stack(emotion_list),
            "intent_label":   torch.stack(intent_list),
            "lid_labels":     torch.stack(lid_labels_list),
            "lid_loss_mask":  torch.stack(lid_mask_list),
        }
