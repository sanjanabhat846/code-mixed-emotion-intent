"""
advanced/augmentation/synonym_replace.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Synonym replacement for emotion and intent expressions in code-mixed text.
"""

from __future__ import annotations

import random
import re

EMOTION_INTENT_SYNONYMS = {
    # Emotion words
    "angry": ["gussa", "irritated", "pissed", "furious"],
    "gussa": ["angry", "chidh", "irritated"],
    "sad": ["depressed", "udas", "unhappy", "heartbroken"],
    "udas": ["sad", "gloomy", "dukhi"],
    "happy": ["excited", "glad", "delighted", "khush"],
    "khush": ["happy", "cheerful", "ananda"],
    "fear": ["dar", "scared", "afraid", "nervous"],
    "dar": ["scared", "fear", "anxious"],
    "stress": ["tension", "frustration", "worried"],
    "tension": ["stress", "pareshani", "anxiety"],
    # Intent words
    "request": ["nivedan", "demand", "plea"],
    "suggest": ["salah", "advice", "idea"],
    "question": ["sawal", "doubt", "prashne"],
}


class SynonymAugmenter:
    """Substitutes sentiment and intent loaded words with contextual synonyms."""

    def __init__(self, prob: float = 0.20, max_replacements: int = 2) -> None:
        self.prob = prob
        self.max_replacements = max_replacements

    def augment(self, text: str) -> str:
        words = text.split()
        replaced = 0
        new_words = []

        for w in words:
            clean_w = re.sub(r"[^\w]", "", w.lower())
            if replaced < self.max_replacements and clean_w in EMOTION_INTENT_SYNONYMS and random.random() < self.prob:
                choices = EMOTION_INTENT_SYNONYMS[clean_w]
                preferred = {"angry": "gussa", "sad": "udas"}.get(clean_w)
                sub = preferred if preferred in choices else random.choice(choices)
                new_words.append(sub)
                replaced += 1
            else:
                new_words.append(w)

        return " ".join(new_words)
