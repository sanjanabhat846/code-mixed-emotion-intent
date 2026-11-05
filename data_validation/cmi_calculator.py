"""Code-Mixing Index (CMI) and Linguistic Script Distribution Calculator.

Implements the standard Gambäck & Das (2014) Code-Mixing Index formulation
alongside script distribution profiling for multilingual Indian utterances.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class CMIMetrics:
    """Quantitative code-mixing and script distribution metrics for an utterance."""

    cmi_score: float
    total_tokens: int
    language_dependent_tokens: int
    language_independent_tokens: int
    lang1_token_count: int
    lang2_token_count: int
    dominant_language: str
    script_distribution: Dict[str, float]
    is_code_mixed: bool


class CodeMixingIndexCalculator:
    """Calculates Code-Mixing Index (CMI) and script distribution across token sequences.

    Reference:
        Gambäck, B., & Das, A. (2014). Comparing the Level of Code-Switching in Corpora.
        Proceedings of the 9th International Conference on Language Resources and Evaluation (LREC).
    """

    KANNADA_SCRIPT_REGEX = re.compile(r"[\u0C80-\u0CFF]")
    DEVANAGARI_SCRIPT_REGEX = re.compile(r"[\u0900-\u097F]")
    TAMIL_SCRIPT_REGEX = re.compile(r"[\u0B80-\u0BFF]")
    TELUGU_SCRIPT_REGEX = re.compile(r"[\u0C00-\u0C7F]")
    LATIN_SCRIPT_REGEX = re.compile(r"[a-zA-Z]")

    LANGUAGE_INDEPENDENT_TAGS = {"OTHER", "EMOJI", "PUNCT", "NUM", "SYM"}

    def __init__(self, cmi_threshold: float = 10.0) -> None:
        """Args:

        cmi_threshold: Minimum CMI score required to classify an utterance as
        code-mixed.
        """
        self.cmi_threshold = cmi_threshold

    def calculate_cmi(
        self,
        token_tags: List[Dict[str, Any]],
        lang1_tag: str = "KN",
        lang2_tag: str = "EN",
    ) -> CMIMetrics:
        """Calculate Gambäck & Das Code-Mixing Index (CMI) for a tagged token sequence.

        Formula:
            CMI = 100 * (1 - (max(w_{L1}, w_{L2}) / (n - u))) if (n - u) > 0 else 0
        """
        total_tokens = len(token_tags)
        if total_tokens == 0:
            return CMIMetrics(
                cmi_score=0.0,
                total_tokens=0,
                language_dependent_tokens=0,
                language_independent_tokens=0,
                lang1_token_count=0,
                lang2_token_count=0,
                dominant_language="NONE",
                script_distribution={"Latin": 0.0, "Native": 0.0, "Other": 0.0},
                is_code_mixed=False,
            )

        tag_counts: Counter[str] = Counter()
        script_counts: Counter[str] = Counter()

        for item in token_tags:
            tag = str(item.get("tag", "OTHER")).upper()
            token_str = str(item.get("token", ""))
            tag_counts[tag] += 1

            # Script profiling
            if self.KANNADA_SCRIPT_REGEX.search(token_str):
                script_counts["Kannada"] += 1
            elif self.DEVANAGARI_SCRIPT_REGEX.search(token_str):
                script_counts["Devanagari"] += 1
            elif self.TAMIL_SCRIPT_REGEX.search(token_str):
                script_counts["Tamil"] += 1
            elif self.TELUGU_SCRIPT_REGEX.search(token_str):
                script_counts["Telugu"] += 1
            elif self.LATIN_SCRIPT_REGEX.search(token_str):
                script_counts["Latin"] += 1
            else:
                script_counts["Other"] += 1

        # Count language-independent tokens (u)
        u_count = sum(tag_counts[t] for t in self.LANGUAGE_INDEPENDENT_TAGS if t in tag_counts)
        # Add any other tag not matching language 1 or 2
        lang_dep_tokens = total_tokens - u_count

        w_l1 = tag_counts.get(lang1_tag.upper(), 0)
        w_l2 = tag_counts.get(lang2_tag.upper(), 0)

        # Dominant language identification
        if w_l1 > w_l2:
            dominant = lang1_tag.upper()
        elif w_l2 > w_l1:
            dominant = lang2_tag.upper()
        else:
            dominant = "BALANCED" if w_l1 > 0 else "NONE"

        # Standard Gambäck & Das CMI formulation
        if lang_dep_tokens > 0:
            max_w = max(w_l1, w_l2)
            cmi = 100.0 * (1.0 - (max_w / lang_dep_tokens))
            cmi = max(0.0, min(100.0, cmi))
        else:
            cmi = 0.0

        # Script ratios
        script_dist = {
            k: round(v / total_tokens, 4) for k, v in script_counts.items()
        }

        is_mixed = cmi >= self.cmi_threshold and w_l1 > 0 and w_l2 > 0

        return CMIMetrics(
            cmi_score=round(cmi, 2),
            total_tokens=total_tokens,
            language_dependent_tokens=lang_dep_tokens,
            language_independent_tokens=u_count,
            lang1_token_count=w_l1,
            lang2_token_count=w_l2,
            dominant_language=dominant,
            script_distribution=script_dist,
            is_code_mixed=is_mixed,
        )

    def calculate_record_cmi(self, record: Dict[str, Any]) -> Tuple[Dict[str, Any], CMIMetrics]:
        """Compute CMI for a canonical record and append diagnostic quality flags."""
        token_tags = record.get("token_language_tags", [])
        lang_pair = record.get("language_pair", "kannada_english")

        if "kannada" in lang_pair:
            l1, l2 = "KN", "EN"
        elif "hindi" in lang_pair:
            l1, l2 = "HI", "EN"
        elif "tamil" in lang_pair:
            l1, l2 = "TA", "EN"
        elif "telugu" in lang_pair:
            l1, l2 = "TE", "EN"
        else:
            l1, l2 = "KN", "EN"

        metrics = self.calculate_cmi(token_tags, lang1_tag=l1, lang2_tag=l2)

        annotated_record = dict(record)
        flags = list(annotated_record.get("quality_flags", []))

        flags.append(f"CMI_SCORE:{metrics.cmi_score}")
        if metrics.is_code_mixed:
            flags.append("VERIFIED_CODE_MIXED")
        elif metrics.language_dependent_tokens > 0:
            flags.append(f"MONOLINGUAL_DOMINANT:{metrics.dominant_language}")

        annotated_record["quality_flags"] = list(set(flags))
        return annotated_record, metrics
