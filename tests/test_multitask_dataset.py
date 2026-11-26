"""
tests/test_multitask_dataset.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Unit tests for MultiTaskDataset, MultiTaskDataCollator, and ContextWindow.
"""

from __future__ import annotations

import pytest
import torch

from multitask.data.collator import MultiTaskDataCollator
from multitask.data.context_window import ConversationContextBuilder
from multitask.data.dataset import MultiTaskDataset, build_scaffold_dataset


class MockTokenizer:
    """Mock tokenizer returning token_ids, attention_mask, and offset_mappings."""
    pad_token_id = 0
    sep_token = "[SEP]"

    def __call__(self, text, max_length=16, padding="max_length", truncation=True, return_tensors="pt", return_offsets_mapping=True):
        words = text.split()
        n = min(len(words), max_length)
        ids = list(range(1, n + 1))
        mask = [1] * n
        if len(ids) < max_length:
            pad_n = max_length - len(ids)
            ids.extend([0] * pad_n)
            mask.extend([0] * pad_n)

        offsets = []
        char_idx = 0
        for w in words[:n]:
            offsets.append((char_idx, char_idx + len(w)))
            char_idx += len(w) + 1
        while len(offsets) < max_length:
            offsets.append((0, 0))

        return {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.tensor([mask], dtype=torch.long),
            "offset_mapping": torch.tensor([offsets], dtype=torch.long),
        }


def test_scaffold_dataset_creation():
    tok = MockTokenizer()
    ds = build_scaffold_dataset(tok, language_pair="hindi_english", n_samples=10, max_seq_length=16)
    assert len(ds) == 10
    item = ds[0]
    assert item["input_ids"].shape == (16,)
    assert item["attention_mask"].shape == (16,)
    assert item["emotion_labels"].shape == (6,)
    assert item["intent_label"].dim() == 0
    assert item["lid_labels"].shape == (16,)
    assert item["lid_loss_mask"].shape == (16,)


def test_collator_dynamic_padding():
    tok = MockTokenizer()
    collator = MultiTaskDataCollator(tokenizer=tok)
    batch_features = [
        {
            "input_ids": torch.tensor([1, 2, 3]),
            "attention_mask": torch.tensor([1, 1, 1]),
            "emotion_labels": torch.zeros(6),
            "intent_label": torch.tensor(1),
            "lid_labels": torch.tensor([0, 1, 2]),
            "lid_loss_mask": torch.tensor([1.0, 1.0, 1.0]),
        },
        {
            "input_ids": torch.tensor([4, 5]),
            "attention_mask": torch.tensor([1, 1]),
            "emotion_labels": torch.zeros(6),
            "intent_label": torch.tensor(0),
            "lid_labels": torch.tensor([1, 2]),
            "lid_loss_mask": torch.tensor([1.0, 1.0]),
        },
    ]
    batch = collator(batch_features)
    assert batch["input_ids"].shape == (2, 3)
    assert batch["attention_mask"].shape == (2, 3)
    assert batch["lid_labels"].shape == (2, 3)
    # Check padding of second element
    assert batch["input_ids"][1, 2].item() == 0
    assert batch["lid_labels"][1, 2].item() == -100
    assert batch["lid_loss_mask"][1, 2].item() == 0.0


def test_context_window_builder():
    builder = ConversationContextBuilder(max_prev_turns=2, enabled=True)
    records = [
        {"message_id": "m1", "conversation_id": "c1", "turn_index": 0, "normalized_text": "Hello"},
        {"message_id": "m2", "conversation_id": "c1", "turn_index": 1, "normalized_text": "How are you?"},
        {"message_id": "m3", "conversation_id": "c1", "turn_index": 2, "normalized_text": "I am fine"},
    ]
    augmented = builder.build(records)
    assert len(augmented) == 3
    assert "[SEP]" in augmented[1]["context_text"]
    assert "Hello [SEP] How are you?" == augmented[1]["context_text"]
    assert "Hello [SEP] How are you? [SEP] I am fine" == augmented[2]["context_text"]
