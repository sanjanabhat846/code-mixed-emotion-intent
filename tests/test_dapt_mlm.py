"""
tests/test_dapt_mlm.py
━━━━━━━━━━━━━━━━━━━━━━
Unit tests for Domain-Adaptive Pre-Training (DAPT) MLM components.
"""

from __future__ import annotations

import pytest
import torch

from advanced.dapt.mlm_dataset import DynamicMLMCollator, UnlabelledTextDataset


class DummyTokenizer:
    mask_token_id = 103
    pad_token_id = 0
    vocab_size = 500

    def __call__(self, texts, max_length=16, padding="max_length", truncation=True, return_tensors="pt"):
        ids = []
        masks = []
        for t in texts:
            words = t.split()[:max_length]
            token_ids = [hash(w) % 400 + 10 for w in words]
            pad_len = max_length - len(token_ids)
            mask = [1] * len(token_ids) + [0] * pad_len
            token_ids += [0] * pad_len
            ids.append(token_ids)
            masks.append(mask)

        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }

    def get_special_tokens_mask(self, val, already_has_special_tokens=True):
        # 0 is pad
        return [1 if v == 0 else 0 for v in val]


def test_unlabelled_dataset():
    lines = ["kya baat hai yaar", "namaskara hegiddira", "   ", ""]
    ds = UnlabelledTextDataset(lines)
    assert len(ds) == 2
    assert ds[0] == "kya baat hai yaar"


def test_dynamic_mlm_collator():
    tok = DummyTokenizer()
    collator = DynamicMLMCollator(tokenizer=tok, mlm_probability=0.5, max_seq_length=16)

    batch = ["kya baat hai yaar bahut badiya", "namaskara hegiddira tumba chennagide"]
    res = collator(batch)

    assert "input_ids" in res
    assert "attention_mask" in res
    assert "labels" in res
    assert res["input_ids"].shape == (2, 16)
    assert res["labels"].shape == (2, 16)

    # Verify that unmasked tokens have label -100
    unmasked = res["labels"] == -100
    assert torch.any(unmasked)
