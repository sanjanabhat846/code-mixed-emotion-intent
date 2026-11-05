"""Text Normalization Module for Code-Mixed Indian Languages.

Handles Unicode normalization (NFC default), selective casing, controlled repeated-character reduction,
punctuation canonicalization, and whitespace hygiene without erasing affective cues or Indic combining marks.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import re
import unicodedata
from typing import Dict, Optional

logger = logging.getLogger(__name__)


@dataclass
class NormalizationConfig:
    """Configuration governing text normalization rules."""

    unicode_form: str = "NFC"
    lowercase_latin: bool = True
    max_repeated_chars: int = 2
    normalize_punctuation: bool = True
    collapse_whitespace: bool = True
    preserve_urls_and_mentions: bool = True


class TextNormalizer:
    """Configurable text normalizer designed specifically for code-mixed Indian social text."""

    # Punctuation standardization maps
    PUNCT_MAP: Dict[str, str] = {
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "—": "-",
        "–": "-",
        "…": "...",
        "«": '"',
        "»": '"',
    }

    # Repeated punctuation pattern (3 or more reduced to 2 to preserve emotional intensity)
    REPEATED_EXCLAMATION = re.compile(r"!{3,}")
    REPEATED_QUESTION = re.compile(r"\?{3,}")
    REPEATED_PERIOD = re.compile(r"\.{4,}")

    # Regex for URL, social mentions, and hashtags preservation
    URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
    MENTION_PATTERN = re.compile(r"@[\w_]+")
    HASHTAG_PATTERN = re.compile(r"#[\w_]+")
    EMAIL_PATTERN = re.compile(r"[\w\.-]+@[\w\.-]+\.\w+")

    def __init__(self, config: Optional[NormalizationConfig] = None) -> None:
        self.config = config or NormalizationConfig()
        repeat_len = max(1, self.config.max_repeated_chars)
        # Target Latin alphabetic repeats (e.g. 'sooo' -> 'soo', 'plzzzzz' -> 'plzz')
        # Crucially avoids corrupting numbers ('1000' -> '1000') or Indic combining marks
        self.repeat_pattern = re.compile(r"([a-zA-Z])\1{" + str(repeat_len) + r",}")
        self.repeat_replacement = r"\1" * repeat_len

    def sanitize_unicode(self, text: str) -> str:
        """Sanitize malformed Unicode and normalize to target form (NFC default)."""
        if not text:
            return ""
        # Handle surrogate code points safely if any
        try:
            sanitized = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
        except Exception:
            sanitized = text.encode("utf-8", "replace").decode("utf-8")

        # Normalize Unicode canonical composition (NFC preserves Indic combining marks & matras)
        return unicodedata.normalize(self.config.unicode_form, sanitized)

    def normalize(self, text: str) -> str:
        """Execute full normalization sequence on input string."""
        if not text or not isinstance(text, str):
            return ""

        # 1. Unicode normalization (NFC) & sanitization
        normalized = self.sanitize_unicode(text)

        # 2. Punctuation standardization
        if self.config.normalize_punctuation:
            for source_char, target_char in self.PUNCT_MAP.items():
                normalized = normalized.replace(source_char, target_char)

            # Reduce runaway punctuation (preserve up to 2 for emotional intensity)
            normalized = self.REPEATED_EXCLAMATION.sub("!!", normalized)
            normalized = self.REPEATED_QUESTION.sub("??", normalized)
            normalized = self.REPEATED_PERIOD.sub("...", normalized)

        # 3. Repeated character reduction (applies to Latin alphabetic sequences)
        if self.config.max_repeated_chars > 0:
            normalized = self.repeat_pattern.sub(self.repeat_replacement, normalized)

        # 4. Latin casing (leaves Devanagari, Kannada, and other scripts unaffected)
        if self.config.lowercase_latin:
            # Lowercase Latin while preserving Indic scripts and emojis
            normalized = normalized.lower()

        # 5. Whitespace collapsing and trimming
        if self.config.collapse_whitespace:
            # .split() handles all Unicode whitespace including non-breaking spaces (\u00A0)
            normalized = " ".join(normalized.split())

        return normalized.strip()
