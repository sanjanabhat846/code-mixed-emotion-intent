"""
advanced/augmentation/pipeline.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DataAugmentationPipeline: composes all augmentation techniques and
STRICTLY enforces training test isolation.
"""

from __future__ import annotations

import copy
import logging
from typing import Any

from advanced.augmentation.lexicon_switch import LexiconCodeSwitchAugmenter
from advanced.augmentation.synonym_replace import SynonymAugmenter
from advanced.augmentation.transliteration import TransliterationAugmenter

logger = logging.getLogger(__name__)


class DataAugmentationPipeline:
    """
    Applies data augmentations (transliteration, code-switching, synonyms)
    to training records while strictly protecting validation and test sets.
    """

    def __init__(
        self,
        transliteration_prob: float = 0.30,
        code_switch_prob: float = 0.25,
        synonym_prob: float = 0.20,
        max_aug_factor: float = 2.0,
    ) -> None:
        self.trans_aug = TransliterationAugmenter(prob=transliteration_prob)
        self.switch_aug = LexiconCodeSwitchAugmenter(prob=code_switch_prob)
        self.syn_aug = SynonymAugmenter(prob=synonym_prob)
        self.max_aug_factor = max_aug_factor

    def augment_text(self, text: str, language_pair: str = "hindi_english") -> str:
        """Chain transliteration, code-switching, and synonym replacement."""
        t1 = self.trans_aug.augment(text, language_pair=language_pair)
        t2 = self.switch_aug.augment(t1)
        t3 = self.syn_aug.augment(t2)
        return t3

    def augment_dataset(
        self,
        records: list[dict[str, Any]],
        split: str = "train",
        language_pair: str = "hindi_english",
    ) -> list[dict[str, Any]]:
        """
        Augment a list of preprocessed records.

        CRITICAL: If split is 'val' or 'test', records are returned untouched!
        """
        if split.lower() in ("val", "validation", "test"):
            logger.warning("Attempted augmentation on %s split! Preserving untouched for test isolation.", split)
            return records

        augmented_records: list[dict[str, Any]] = list(records)
        target_extra = int(len(records) * (self.max_aug_factor - 1.0))

        for i in range(target_extra):
            base_rec = records[i % len(records)]
            new_rec = copy.deepcopy(base_rec)

            text_field = "normalized_text" if "normalized_text" in new_rec else "original_text"
            orig_text = new_rec.get(text_field, "")
            aug_text = self.augment_text(orig_text, language_pair=language_pair)

            new_rec[text_field] = aug_text
            new_rec["message_id"] = f"{base_rec.get('message_id', 'msg')}_aug_{i}"
            new_rec["is_augmented"] = True

            augmented_records.append(new_rec)

        logger.info(
            "Augmented training set from %d to %d records (+%d augmented).",
            len(records), len(augmented_records), len(augmented_records) - len(records),
        )
        return augmented_records
