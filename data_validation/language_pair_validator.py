"""Language Pair Validator Module.

Validates consistency between the declared language pair and detected
scripts / token tags (e.g., ensuring Kannada characters do not appear in Hindi-English records).
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)


class LanguagePairValidator:
    """Verifies that records align with their declared language pair."""

    KANNADA_UNICODE = re.compile(r"[\u0C80-\u0CFF]")
    DEVANAGARI_UNICODE = re.compile(r"[\u0900-\u097F]")
    TAMIL_UNICODE = re.compile(r"[\u0B80-\u0BFF]")
    TELUGU_UNICODE = re.compile(r"[\u0C00-\u0C7F]")

    VALID_PAIRS = {
        "kannada_english",
        "hindi_english",
        "tamil_english",
        "telugu_english",
    }

    def validate_script_consistency(self, text: str, language_pair: str) -> List[str]:
        """Detect any native script mismatch with declared language pair."""
        anomalies: List[str] = []

        has_kannada_char = bool(self.KANNADA_UNICODE.search(text))
        has_devanagari_char = bool(self.DEVANAGARI_UNICODE.search(text))
        has_tamil_char = bool(self.TAMIL_UNICODE.search(text))
        has_telugu_char = bool(self.TELUGU_UNICODE.search(text))

        if language_pair == "kannada_english":
            if has_devanagari_char:
                anomalies.append("Devanagari script character detected in kannada_english record.")
            if has_tamil_char:
                anomalies.append("Tamil script character detected in kannada_english record.")
            if has_telugu_char:
                anomalies.append("Telugu script character detected in kannada_english record.")

        elif language_pair == "hindi_english":
            if has_kannada_char:
                anomalies.append("Kannada script character detected in hindi_english record.")
            if has_tamil_char:
                anomalies.append("Tamil script character detected in hindi_english record.")
            if has_telugu_char:
                anomalies.append("Telugu script character detected in hindi_english record.")

        return anomalies

    def validate_token_tag_consistency(
        self, token_tags: List[Dict[str, Any]], language_pair: str
    ) -> List[str]:
        """Verify token tags match the declared language pair."""
        anomalies: List[str] = []
        if not token_tags:
            return anomalies

        tags = [t.get("tag") for t in token_tags if isinstance(t, dict)]

        if language_pair == "kannada_english":
            if "HI" in tags:
                anomalies.append("Hindi token tag 'HI' found in kannada_english record.")
            if "TA" in tags:
                anomalies.append("Tamil token tag 'TA' found in kannada_english record.")
        elif language_pair == "hindi_english":
            if "KN" in tags:
                anomalies.append("Kannada token tag 'KN' found in hindi_english record.")
            if "TA" in tags:
                anomalies.append("Tamil token tag 'TA' found in hindi_english record.")

        return anomalies

    def validate_record(self, record: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Validate language pair conformity for an individual record."""
        issues: List[str] = []
        lang_pair = record.get("language_pair")

        if lang_pair not in self.VALID_PAIRS:
            issues.append(
                f"Unknown language pair '{lang_pair}'. Expected one of {sorted(list(self.VALID_PAIRS))}"
            )
            return False, issues

        text = record.get("original_text", "")
        script_issues = self.validate_script_consistency(text, lang_pair)
        issues.extend(script_issues)

        token_tags = record.get("token_language_tags", [])
        token_issues = self.validate_token_tag_consistency(token_tags, lang_pair)
        issues.extend(token_issues)

        return len(issues) == 0, issues
