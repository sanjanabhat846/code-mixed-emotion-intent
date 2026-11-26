"""
advanced/augmentation/lexicon_switch.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Bilingual lexicon-based code-switching data augmentation.
"""

from __future__ import annotations

import random
import re

# Bilingual lexical substitutions (English ↔ Code-mixed counterpart)
BILINGUAL_LEXICON = {
    "thanks": ["dhanyavad", "shukriya", "dhanyavada", "thanks yaar"],
    "thank you": ["dhanyavad", "shukriya", "dhanyavada"],
    "help": ["madad", "sahaya", "help karo"],
    "friend": ["dost", "yaar", "bhai", "geleyaru", "macha"],
    "good": ["accha", "badhiya", "chennagide", "super"],
    "bad": ["bura", "kharab", "bekaar"],
    "please": ["kripya", "dayavittu", "please yaar"],
    "why": ["kyun", "yake", "kya re"],
    "happy": ["khush", "santosha", "khushi"],
    "sad": ["dukhi", "udas", "tensed"],
    "angry": ["gussa", "kopista", "angry aagi"],
    "work": ["kaam", "kelasa"],
    "problem": ["dikkat", "samasye", "tension"],
}


class LexiconCodeSwitchAugmenter:
    """Randomly swaps English or Indic words with their code-mixed equivalents."""

    def __init__(self, prob: float = 0.25, max_swaps: int = 3) -> None:
        self.prob = prob
        self.max_swaps = max_swaps

    def augment(self, text: str) -> str:
        words = text.split()
        swapped = 0
        new_words = []

        for w in words:
            clean_w = re.sub(r"[^\w]", "", w.lower())
            if swapped < self.max_swaps and clean_w in BILINGUAL_LEXICON and random.random() < self.prob:
                replacement = random.choice(BILINGUAL_LEXICON[clean_w])
                new_words.append(replacement)
                swapped += 1
            else:
                new_words.append(w)

        return " ".join(new_words)
