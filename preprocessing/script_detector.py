"""Script Detection Module for Code-Mixed Indian Multilingual Text.

Identifies Unicode scripts (Kannada, Devanagari, Latin, Tamil, Telugu, etc.)
strictly separating orthographic script detection from language identification.
"""

from __future__ import annotations

from enum import Enum
import logging
import re
from typing import Dict, List, Optional
import unicodedata

from .emoji_handler import EmojiHandler

logger = logging.getLogger(__name__)


class Script(str, Enum):
    """Standardized script labels."""

    KANNADA = "KANNADA"
    DEVANAGARI = "DEVANAGARI"
    LATIN = "LATIN"
    TAMIL = "TAMIL"
    TELUGU = "TELUGU"
    MALAYALAM = "MALAYALAM"
    BENGALI = "BENGALI"
    GUJARATI = "GUJARATI"
    GURMUKHI = "GURMUKHI"
    EMOJI = "EMOJI"
    COMMON = "COMMON"      # Punctuation, numbers, general symbols
    MIXED = "MIXED"        # Tokens with multiple alphabetic scripts
    UNKNOWN = "UNKNOWN"


class ScriptDetector:
    """Robust, Unicode-standardized script detector for Indian multilingual code-mixed text."""

    # Unicode codepoint ranges
    SCRIPT_RANGES = [
        (0x0C80, 0x0CFF, Script.KANNADA),
        (0x0900, 0x097F, Script.DEVANAGARI),
        (0x0B80, 0x0BFF, Script.TAMIL),
        (0x0C00, 0x0C7F, Script.TELUGU),
        (0x0D00, 0x0D7F, Script.MALAYALAM),
        (0x0980, 0x09FF, Script.BENGALI),
        (0x0A80, 0x0AFF, Script.GUJARATI),
        (0x0A00, 0x0A7F, Script.GURMUKHI),
    ]

    def __init__(self) -> None:
        self.emoji_handler = EmojiHandler()

    def detect_char_script(self, char: str) -> Script:
        """Identify the script of an individual Unicode character."""
        if not char:
            return Script.UNKNOWN

        code = ord(char)

        # Check Indic scripts
        for start, end, script in self.SCRIPT_RANGES:
            if start <= code <= end:
                return script

        # Check Latin (Basic, Latin-1 Supplement, Latin Extended)
        if (0x0041 <= code <= 0x005A) or (0x0061 <= code <= 0x007A) or (0x00C0 <= code <= 0x024F):
            return Script.LATIN

        # Check Emoji
        if self.emoji_handler.is_emoji(char):
            return Script.EMOJI

        # Check common punctuation, digits, symbols
        category = unicodedata.category(char)
        if category.startswith("P") or category.startswith("N") or category.startswith("S") or category.startswith("Z"):
            return Script.COMMON

        return Script.UNKNOWN

    def detect_token_script(self, token: str) -> Script:
        """Identify the script of a token span.

        Returns specific script, COMMON for punctuation/numbers, EMOJI for emojis,
        or MIXED if combining multiple alphabetic scripts.
        """
        if not token:
            return Script.UNKNOWN

        stripped = token.strip()
        if not stripped:
            return Script.COMMON

        # Check if entire token is emoji
        if self.emoji_handler.is_emoji(stripped) or self.emoji_handler.is_emoticon(stripped):
            return Script.EMOJI

        scripts_seen = set()
        has_alphabetic = False

        for char in stripped:
            s = self.detect_char_script(char)
            if s in {
                Script.KANNADA,
                Script.DEVANAGARI,
                Script.LATIN,
                Script.TAMIL,
                Script.TELUGU,
                Script.MALAYALAM,
                Script.BENGALI,
                Script.GUJARATI,
                Script.GURMUKHI,
            }:
                scripts_seen.add(s)
                has_alphabetic = True

        if len(scripts_seen) == 1:
            return next(iter(scripts_seen))
        elif len(scripts_seen) > 1:
            return Script.MIXED
        elif not has_alphabetic:
            # Only punctuation, digits, or symbols
            return Script.COMMON

        return Script.UNKNOWN

    def detect_text_distribution(self, text: str) -> Dict[str, float]:
        """Compute the character-level proportional distribution of scripts across a text."""
        if not text:
            return {}

        counts: Dict[str, int] = {}
        total = 0

        for char in text:
            if char.isspace():
                continue
            s = self.detect_char_script(char).value
            counts[s] = counts.get(s, 0) + 1
            total += 1

        if total == 0:
            return {}

        return {script: round(count / total, 4) for script, count in counts.items()}
