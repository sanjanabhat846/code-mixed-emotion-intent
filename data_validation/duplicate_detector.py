"""Duplicate and Near-Duplicate Detector Module.

Identifies exact duplicates and near-duplicate variations using n-gram
Jaccard similarity and character-level finger-printing.
"""

from __future__ import annotations

from collections import defaultdict
import logging
from typing import Any, Dict, List, Set, Tuple

logger = logging.getLogger(__name__)


class DuplicateDetector:
    """Detects exact duplicates and near-duplicate records across dataset partitions."""

    def __init__(self, near_duplicate_threshold: float = 0.85, ngram_size: int = 3) -> None:
        self.near_duplicate_threshold = near_duplicate_threshold
        self.ngram_size = ngram_size

    def _get_char_ngrams(self, text: str) -> Set[str]:
        """Generate character n-grams from text."""
        clean = "".join(text.lower().split())
        if len(clean) < self.ngram_size:
            return {clean}
        return {clean[i : i + self.ngram_size] for i in range(len(clean) - self.ngram_size + 1)}

    def jaccard_similarity(self, text1: str, text2: str) -> float:
        """Compute Jaccard similarity between character n-gram sets of two texts."""
        set1 = self._get_char_ngrams(text1)
        set2 = self._get_char_ngrams(text2)
        if not set1 or not set2:
            return 0.0
        intersection = len(set1.intersection(set2))
        union = len(set1.union(set2))
        return intersection / union if union > 0 else 0.0

    def find_exact_duplicates(
        self, records: List[Dict[str, Any]], field_to_check: str = "original_text"
    ) -> Dict[str, List[int]]:
        """Find clusters of records with identical text."""
        seen: Dict[str, List[int]] = defaultdict(list)
        for idx, rec in enumerate(records):
            val = str(rec.get(field_to_check, "")).strip().lower()
            if val:
                seen[val].append(idx)
        return {text: indices for text, indices in seen.items() if len(indices) > 1}

    def find_near_duplicates(
        self, records: List[Dict[str, Any]], field_to_check: str = "original_text"
    ) -> List[Tuple[int, int, float]]:
        """Identify pairs of records whose similarity exceeds the near-duplicate threshold."""
        near_dups: List[Tuple[int, int, float]] = []
        n = len(records)

        # For performance on larger batches, compare pairwise using character n-gram index
        ngram_cache = [
            self._get_char_ngrams(str(r.get(field_to_check, "")).strip()) for r in records
        ]
        ngram_lens = [len(s) for s in ngram_cache]

        threshold = self.near_duplicate_threshold
        for i in range(n):
            set1 = ngram_cache[i]
            len1 = ngram_lens[i]
            if len1 == 0:
                continue
            for j in range(i + 1, n):
                len2 = ngram_lens[j]
                if len2 == 0:
                    continue
                min_len = len1 if len1 < len2 else len2
                max_len = len2 if len1 < len2 else len1
                if (min_len / max_len) < threshold:
                    continue
                set2 = ngram_cache[j]
                intersection = len(set1.intersection(set2))
                union = len(set1.union(set2))
                sim = intersection / union if union > 0 else 0.0
                if threshold <= sim < 1.0:
                    near_dups.append((i, j, round(sim, 4)))

        return near_dups

    def flag_duplicates(
        self, records: List[Dict[str, Any]], field_to_check: str = "original_text"
    ) -> List[Dict[str, Any]]:
        """Tag records with duplicate and near-duplicate quality flags without deleting records."""
        annotated_records = [dict(r) for r in records]

        # 1. Exact duplicates
        exact_clusters = self.find_exact_duplicates(records, field_to_check=field_to_check)
        for text, indices in exact_clusters.items():
            # First occurrence is marked as primary; subsequent are flagged as duplicate
            for pos, idx in enumerate(indices):
                flags = list(annotated_records[idx].get("quality_flags", []))
                if pos > 0:
                    flags.append(f"EXACT_DUPLICATE_OF_RECORD_{indices[0]}")
                else:
                    flags.append("HAS_EXACT_DUPLICATES")
                annotated_records[idx]["quality_flags"] = list(set(flags))

        # 2. Near duplicates
        near_pairs = self.find_near_duplicates(records, field_to_check=field_to_check)
        for i, j, sim in near_pairs:
            flags_i = list(annotated_records[i].get("quality_flags", []))
            flags_j = list(annotated_records[j].get("quality_flags", []))
            flags_i.append(f"NEAR_DUPLICATE_OF_{j}_SIM_{sim}")
            flags_j.append(f"NEAR_DUPLICATE_OF_{i}_SIM_{sim}")
            annotated_records[i]["quality_flags"] = list(set(flags_i))
            annotated_records[j]["quality_flags"] = list(set(flags_j))

        logger.info(
            "Duplicate analysis: found %d exact duplicate clusters, %d near-duplicate pairs",
            len(exact_clusters),
            len(near_pairs),
        )
        return annotated_records
