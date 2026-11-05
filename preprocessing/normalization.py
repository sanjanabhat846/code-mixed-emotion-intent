"""Text Normalization Module for Code-Mixed Indian Languages.

Handles Unicode normalization, selective casing, controlled repeated-character reduction,
punctuation canonicalization, and whitespace hygiene without erasing affective cues.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import re
import unicodedata

logger = logging.getLogger(__name__)


@dataclass
class NormalizationConfig:
    """Configuration governing text normalization rules."""

    unicode_form: str = "NFKC"
    lowercase_latin: bool = True
    max_repeated_chars: int = 2
    normalize_punctuation: bool = True
    collapse_whitespace: bool = True


class TextNormalizer:
    """Configurable text normalizer designed specifically for code-mixed Indian social text."""

    # Punctuation standardization maps
    PUNCT_MAP = {
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "—": "-",
        "–": "-",
        "…": "...",
    }

    # Repeated punctuation pattern (3 or more reduced to 2 to preserve emotional intensity)
    REPEATED_EXCLAMATION = re.compile(r"!{3,}")
    REPEATED_QUESTION = re.compile(r"\?{3,}")
    REPEATED_PERIOD = re.compile(r"\.{4,}")

    def __init__(self, config: NormalizationConfig | None = None) -> None:
        self.config = config or NormalizationConfig()
        # Regex to reduce 3+ repeated characters down to max_repeated_chars
        # e.g., 'sooo' -> 'soo' (max_repeated=2)
        repeat_len = max(1, self.config.max_repeated_chars)
        self.repeat_pattern = re.compile(r"(.)\1{" + str(repeat_len) + r",}")
        self.repeat_replacement = r"\1" * repeat_len

    def normalize(self, text: str) -> str:
        """Execute full normalization sequence on input string."""
        if not text or not isinstance(text, str):
            return ""

        # 1. Unicode normalization (NFKC)
        normalized = unicodedata.normalize(self.config.unicode_form, text)

        # 2. Punctuation standardization
        if self.config.normalize_punctuation:
            for source_char, target_char in self.PUNCT_MAP.items():
                normalized = normalized.replace(source_char, target_char)

            # Reduce runaway punctuation (preserve up to 2 for emotional intensity)
            normalized = self.REPEATED_EXCLAMATION.sub("!!", normalized)
            normalized = self.REPEATED_QUESTION.sub("??", normalized)
            normalized = self.REPEATED_PERIOD.sub("...", normalized)

        # 3. Repeated character reduction (e.g., 'plzzzzz' -> 'plz', 'sooooo' -> 'soo')
        if self.config.max_repeated_chars > 0:
            normalized = self.repeat_pattern.sub(self.repeat_replacement, normalized)

        # 4. Latin casing (leaves Devanagari, Kannada, and other scripts unaffected)
        if self.config.lowercase_latin:
            normalized = normalized.lower()

        # 5. Whitespace collapsing and trimming
        if self.config.collapse_whitespace:
            normalized = " ".join(normalized.split())

        return normalized.strip()
