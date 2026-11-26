"""
multitask/training/curriculum.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Cross-lingual transfer curriculum scheduler.

Stage 1: Hindi-English pre-training (largest corpus, human-verified SemEval LID)
Stage 2: Joint fine-tuning on Hindi-English + Kannada-English (or sequential Kn-En)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


@dataclass
class CurriculumStage:
    name: str
    language_pairs: list[str]
    epochs: int
    learning_rate: float
    description: str


class CrossLingualCurriculum:
    """Manages multi-stage cross-lingual training schedule."""

    def __init__(self, stages: list[CurriculumStage] | None = None, enabled: bool = True) -> None:
        self.enabled = enabled
        if stages:
            self.stages = stages
        else:
            self.stages = [
                CurriculumStage(
                    name="hi_en_pretrain",
                    language_pairs=["hindi_english"],
                    epochs=4,
                    learning_rate=3e-5,
                    description="Stage 1: Pre-train on Hindi-English",
                ),
                CurriculumStage(
                    name="joint_finetune",
                    language_pairs=["hindi_english", "kannada_english"],
                    epochs=4,
                    learning_rate=1e-5,
                    description="Stage 2: Joint fine-tuning on all pairs",
                ),
            ]

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "CrossLingualCurriculum":
        curric_cfg = cfg.get("cross_lingual_curriculum", {})
        enabled = curric_cfg.get("enabled", True)
        stages_data = curric_cfg.get("stages", [])

        if not stages_data:
            return cls(enabled=enabled)

        stages = [
            CurriculumStage(
                name=s.get("name", f"stage_{i}"),
                language_pairs=s.get("language_pairs", ["hindi_english"]),
                epochs=s.get("epochs", 4),
                learning_rate=float(s.get("learning_rate", 3e-5)),
                description=s.get("description", ""),
            )
            for i, s in enumerate(stages_data)
        ]
        return cls(stages=stages, enabled=enabled)
