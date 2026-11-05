"""Token-Level Language Identification Module.

Provides rule-based, character n-gram statistical, and extensible sequence-tagging
interfaces for identifying token-level language (KN, HI, EN, EMOJI, OTHER).
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Set
from collections import Counter
import math

from .tokenization import TokenSpan

logger = logging.getLogger(__name__)


class LanguageIdentifier:
    """Multi-strategy token language identification engine."""

    # Script Unicode matchers
    KANNADA_SCRIPT = re.compile(r"^[\u0C80-\u0CFF]+$")
    DEVANAGARI_SCRIPT = re.compile(r"^[\u0900-\u097F]+$")
    TAMIL_SCRIPT = re.compile(r"^[\u0B80-\u0BFF]+$")
    TELUGU_SCRIPT = re.compile(r"^[\u0C00-\u0C7F]+$")

    # High-frequency Romanized vocabulary lexicons
    KANNADA_ROMAN_LEXICON: Set[str] = {
        "madi", "maadi", "madbeku", "maadbeku", "aaytu", "aithu", "aythu", "tumba", "thumba",
        "swalpa", "svalpa", "beku", "beda", "illa", "gottilla", "gothilla", "gottilla",
        "ivattu", "naale", "yaavaga", "yelli", "enu", "en", "hege", "hegidira", "hegidiya",
        "guru", "maga", "nanna", "nimma", "avaru", "ivaru", "nodi", "kodi", "banni",
        "hogona", "baratte", "agatte", "aagide", "kano", "kanri", "chennagide", "dayavittu",
        "dhanyavada", "kelsa", "mane", "oolle", "ondhu", "eradu", "moor", "naalku",
    }

    HINDI_ROMAN_LEXICON: Set[str] = {
        "hai", "hain", "kya", "kyun", "nahin", "nahi", "nhi", "bahut", "bohot", "karo", "kro",
        "bhai", "yaar", "yrr", "shukriya", "achha", "acha", "accha", "kuch", "sab", "mera",
        "meri", "mere", "tera", "teri", "tere", "uska", "iski", "unka", "inhe", "hoga", "hogi",
        "raha", "rahi", "rahe", "gaya", "gayi", "gaye", "kaise", "kab", "kahan", "kitna",
        "thoda", "zara", "baat", "dekh", "sun", "aaj", "kal", "chalo", "bilkul", "batameez",
        "dost", "dosti", "pata", "lag", "raha", "kar", "diya",
    }

    ENGLISH_COMMON_LEXICON: Set[str] = {
        "the", "be", "to", "of", "and", "a", "in", "that", "have", "i", "it", "for", "not",
        "on", "with", "he", "as", "you", "do", "at", "this", "but", "his", "by", "from",
        "they", "we", "say", "her", "she", "or", "an", "will", "my", "one", "all", "would",
        "there", "their", "what", "so", "up", "out", "if", "about", "who", "get", "which",
        "go", "me", "when", "make", "can", "like", "time", "no", "just", "him", "know",
        "take", "people", "into", "year", "your", "good", "some", "could", "them", "see",
        "other", "than", "then", "now", "look", "only", "come", "its", "over", "think",
        "also", "back", "after", "use", "two", "how", "our", "work", "first", "well",
        "way", "even", "new", "want", "because", "any", "these", "give", "day", "most",
        "us", "please", "help", "project", "problem", "solve", "meeting", "error", "code",
        "urgent", "thanks", "thank", "feeling", "today", "tomorrow", "deadline", "access",
        "repo", "pull", "request", "merge", "notes", "admission", "form", "exam", "result",
    }

    def __init__(self, method: str = "hybrid") -> None:
        self.method = method
        self._init_ngram_profiles()

    def _init_ngram_profiles(self) -> None:
        """Initialize character trigram frequency distributions for Romanized languages."""
        self.kn_char_trigrams = self._build_ngram_profile(self.KANNADA_ROMAN_LEXICON)
        self.hi_char_trigrams = self._build_ngram_profile(self.HINDI_ROMAN_LEXICON)
        self.en_char_trigrams = self._build_ngram_profile(self.ENGLISH_COMMON_LEXICON)

    @staticmethod
    def _build_ngram_profile(words: Set[str], n: int = 3) -> Counter[str]:
        counter: Counter[str] = Counter()
        for w in words:
            padded = f"_{w.lower()}_"
            for i in range(len(padded) - n + 1):
                counter[padded[i : i + n]] += 1
        return counter

    def _score_ngrams(self, word: str, profile: Counter[str], n: int = 3) -> float:
        padded = f"_{word.lower()}_"
        total = sum(profile.values())
        if total == 0:
            return 0.0
        score = 0.0
        for i in range(len(padded) - n + 1):
            ngram = padded[i : i + n]
            count = profile.get(ngram, 0)
            score += math.log((count + 1) / (total + len(profile)))
        return score

    def identify_token(
        self, token: str, language_pair_hint: Optional[str] = None
    ) -> str:
        """Identify language tag for an individual token."""
        tok = token.strip()
        if not tok:
            return "OTHER"

        # 1. Native script Unicode checks
        if self.KANNADA_SCRIPT.match(tok):
            return "KN"
        if self.DEVANAGARI_SCRIPT.match(tok):
            return "HI"
        if self.TAMIL_SCRIPT.match(tok):
            return "TA"
        if self.TELUGU_SCRIPT.match(tok):
            return "TE"

        # 2. Punctuation / Numerals / URLs / Mentions
        if not tok.isalnum() and not re.search(r"[a-zA-Z]", tok):
            return "OTHER"
        if tok.isdigit() or tok.startswith("http") or tok.startswith("@"):
            return "OTHER"

        tok_lower = tok.lower()

        # 3. Exact Lexicon Matching
        if language_pair_hint == "kannada_english":
            if tok_lower in self.KANNADA_ROMAN_LEXICON:
                return "KN"
            if tok_lower in self.ENGLISH_COMMON_LEXICON:
                return "EN"
        elif language_pair_hint == "hindi_english":
            if tok_lower in self.HINDI_ROMAN_LEXICON:
                return "HI"
            if tok_lower in self.ENGLISH_COMMON_LEXICON:
                return "EN"

        # Global lexicon check
        if tok_lower in self.KANNADA_ROMAN_LEXICON:
            return "KN"
        if tok_lower in self.HINDI_ROMAN_LEXICON:
            return "HI"
        if tok_lower in self.ENGLISH_COMMON_LEXICON:
            return "EN"

        # 4. Character N-gram Statistical Fallback for Romanized text
        if re.match(r"^[a-zA-Z]+$", tok) and len(tok) >= 3:
            en_score = self._score_ngrams(tok_lower, self.en_char_trigrams)
            if language_pair_hint == "kannada_english":
                kn_score = self._score_ngrams(tok_lower, self.kn_char_trigrams)
                return "KN" if kn_score > en_score else "EN"
            elif language_pair_hint == "hindi_english":
                hi_score = self._score_ngrams(tok_lower, self.hi_char_trigrams)
                return "HI" if hi_score > en_score else "EN"

        return "EN" if re.match(r"^[a-zA-Z]+$", tok) else "OTHER"

    def tag_tokens(
        self, tokens: List[TokenSpan], language_pair_hint: Optional[str] = None
    ) -> List[TokenSpan]:
        """Assign language tags across a sequence of token spans."""
        for span in tokens:
            if span.is_emoji:
                span.language_tag = "EMOJI"
            elif span.is_punctuation:
                span.language_tag = "OTHER"
            else:
                span.language_tag = self.identify_token(
                    span.normalized_token, language_pair_hint=language_pair_hint
                )
        return tokens
