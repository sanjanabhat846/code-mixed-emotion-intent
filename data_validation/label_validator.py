"""Label Validator Module.

Validates multi-label emotion tags, single-label intent tags, unresolved states,
and token-level language identification sequences against canonical taxonomies.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Set, Tuple

logger = logging.getLogger(__name__)


class LabelValidator:
    """Enforces taxonomy constraints across multi-task annotations."""

    VALID_EMOTIONS: Set[str] = {
        "JOY",
        "SADNESS",
        "ANGER",
        "FEAR",
        "STRESS_FRUSTRATION",
        "NEUTRAL",
    }

    VALID_INTENTS: Set[str] = {
        "SEEKING_HELP",
        "SEEKING_MOTIVATION",
        "VENTING",
        "ASKING_INFORMATION",
        "MAKING_REQUEST",
        "GRATITUDE",
        "UNRESOLVED_AMBIGUOUS",
        "UNANNOTATED",
    }

    VALID_LANGUAGE_TAGS: Set[str] = {
        "KN",
        "HI",
        "EN",
        "EMOJI",
        "OTHER",
        "TA",
        "TE",
    }

    def validate_emotions(self, emotions: List[str]) -> Tuple[bool, List[str]]:
        """Validate multi-label emotion list."""
        issues: List[str] = []
        if not isinstance(emotions, list):
            return False, ["Emotion labels must be provided as a list."]

        invalid = [e for e in emotions if e not in self.VALID_EMOTIONS]
        if invalid:
            issues.append(f"Invalid emotion label(s): {invalid}. Allowed: {sorted(list(self.VALID_EMOTIONS))}")

        if "NEUTRAL" in emotions and len(emotions) > 1:
            issues.append("Contradictory annotation: 'NEUTRAL' cannot be combined with emotional classes.")

        return len(issues) == 0, issues

    def validate_intent(self, intent: str) -> Tuple[bool, List[str]]:
        """Validate single-label intent tag."""
        issues: List[str] = []
        if not isinstance(intent, str):
            return False, ["Intent label must be a string."]

        if intent not in self.VALID_INTENTS:
            issues.append(
                f"Invalid intent label '{intent}'. Allowed: {sorted(list(self.VALID_INTENTS))}"
            )

        return len(issues) == 0, issues

    def validate_token_tags(self, token_tags: List[Dict[str, Any]]) -> Tuple[bool, List[str]]:
        """Validate token-level language tags."""
        issues: List[str] = []
        if not isinstance(token_tags, list):
            return False, ["Token language tags must be a list."]

        for idx, item in enumerate(token_tags):
            if not isinstance(item, dict):
                issues.append(f"Token tag item at index {idx} is not a dictionary.")
                continue

            tag = item.get("tag")
            if not tag:
                issues.append(f"Token tag item at index {idx} has missing 'tag' field.")
            elif tag not in self.VALID_LANGUAGE_TAGS:
                issues.append(
                    f"Invalid token language tag '{tag}' at index {idx}. Allowed: {sorted(list(self.VALID_LANGUAGE_TAGS))}"
                )

        return len(issues) == 0, issues

    def validate_record_labels(self, record: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Validate all multi-task labels associated with a dataset record."""
        all_issues: List[str] = []

        status = record.get("annotation_status", "UNANNOTATED")

        # Emotions
        emotions = record.get("emotion_labels", [])
        em_valid, em_issues = self.validate_emotions(emotions)
        all_issues.extend(em_issues)

        # Intent
        intent = record.get("intent_label", "UNANNOTATED")
        int_valid, int_issues = self.validate_intent(intent)
        all_issues.extend(int_issues)

        # Token tags
        token_tags = record.get("token_language_tags", [])
        tok_valid, tok_issues = self.validate_token_tags(token_tags)
        all_issues.extend(tok_issues)

        # Annotation completeness check for annotated/verified records
        if status in {"ANNOTATED", "VERIFIED"}:
            if not emotions:
                all_issues.append(
                    f"Record marked as '{status}' but has empty 'emotion_labels'."
                )
            if intent == "UNANNOTATED":
                all_issues.append(
                    f"Record marked as '{status}' but has 'intent_label' set to 'UNANNOTATED'."
                )

        return len(all_issues) == 0, all_issues
