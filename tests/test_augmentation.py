"""
tests/test_augmentation.py
━━━━━━━━━━━━━━━━━━━━━━━━━━
Unit tests for Data Augmentation techniques and Test Isolation.
"""

from __future__ import annotations

import pytest

from advanced.augmentation.lexicon_switch import LexiconCodeSwitchAugmenter
from advanced.augmentation.pipeline import DataAugmentationPipeline
from advanced.augmentation.synonym_replace import SynonymAugmenter
from advanced.augmentation.transliteration import TransliterationAugmenter


def test_transliteration_augmenter():
    aug = TransliterationAugmenter(prob=1.0)
    text = "namaste dost kya haal hai"
    res = aug.augment(text, language_pair="hindi_english")
    assert "नमस्ते" in res or "दोस्त" in res


def test_lexicon_switch_augmenter():
    aug = LexiconCodeSwitchAugmenter(prob=1.0, max_swaps=2)
    text = "thanks for your help friend"
    res = aug.augment(text)
    assert any(w in res for w in ["dhanyavad", "shukriya", "madad", "sahaya", "dost", "yaar"])


def test_synonym_augmenter():
    from advanced.augmentation.synonym_replace import EMOTION_INTENT_SYNONYMS

    aug = SynonymAugmenter(prob=1.0, max_replacements=2)
    text = "I am very angry and sad today"
    res = aug.augment(text)
    expected_syns = EMOTION_INTENT_SYNONYMS["angry"] + EMOTION_INTENT_SYNONYMS["sad"]
    assert any(s in res for s in expected_syns)


def test_pipeline_test_isolation_guarantee():
    pipe = DataAugmentationPipeline(max_aug_factor=2.0)
    records = [
        {"message_id": "m1", "normalized_text": "thanks for your help"},
        {"message_id": "m2", "normalized_text": "namaste friend"},
    ]

    # Training split should be augmented
    aug_train = pipe.augment_dataset(records, split="train")
    assert len(aug_train) > len(records)
    assert aug_train[-1].get("is_augmented") is True

    # Validation and test splits MUST be untouched
    aug_val = pipe.augment_dataset(records, split="val")
    assert len(aug_val) == len(records)
    assert aug_val[0]["normalized_text"] == records[0]["normalized_text"]

    aug_test = pipe.augment_dataset(records, split="test")
    assert len(aug_test) == len(records)
