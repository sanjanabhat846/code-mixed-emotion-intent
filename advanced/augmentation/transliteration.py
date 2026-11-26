"""
advanced/augmentation/transliteration.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Rule-based back-transliteration for Indian Code-Mixed text (Latin ↔ Indic scripts).
"""

from __future__ import annotations

import re

# Character mappings for Devanagari and Kannada Romanized equivalents
HINDI_LATIN_MAP = {
    "namaste": "नमस्ते",
    "dhanyavad": "धन्यवाद",
    "kya": "क्या",
    "hai": "है",
    "aur": "और",
    "bahut": "बहुत",
    "accha": "अच्छा",
    "achha": "अच्छा",
    "madad": "मदद",
    "dost": "दोस्त",
    "yaar": "यार",
    "bhai": "भाई",
    "kaise": "कैसे",
    "kripya": "कृपया",
    "dukh": "दुख",
    "khushi": "खुशी",
    "gussa": "गुस्सा",
}

KANNADA_LATIN_MAP = {
    "namaskara": "ನಮಸ್ಕಾರ",
    "dhanyavada": "ಧನ್ಯವಾದ",
    "hegiddira": "ಹೇಗಿದ್ದೀರಾ",
    "beku": "ಬೇಕು",
    "sahaya": "ಸಹಾಯ",
    "chennagide": "ಚೆನ್ನಾಗಿದೆ",
    "geleyaru": "ಗೆಳೆಯರು",
    "khushi": "ಖುಷಿ",
    "kopist": "ಕೋಪ",
    "bidi": "ಬಿಡಿ",
    "dayavittu": "ದಯವಿಟ್ಟು",
}

INDIC_TO_LATIN = {v: k for k, v in {**HINDI_LATIN_MAP, **KANNADA_LATIN_MAP}.items()}


class TransliterationAugmenter:
    """Translates common Romanized words into Indic script and vice versa."""

    def __init__(self, prob: float = 0.3) -> None:
        self.prob = prob

    def augment(self, text: str, language_pair: str = "hindi_english") -> str:
        """Replace eligible words with their transliterated counterpart."""
        import random

        words = text.split()
        target_map = HINDI_LATIN_MAP if "hindi" in language_pair else KANNADA_LATIN_MAP

        new_words = []
        for w in words:
            clean_w = re.sub(r"[^\w]", "", w.lower())
            if random.random() < self.prob:
                if clean_w in target_map:
                    new_words.append(target_map[clean_w])
                    continue
                elif w in INDIC_TO_LATIN:
                    new_words.append(INDIC_TO_LATIN[w])
                    continue
            new_words.append(w)

        return " ".join(new_words)
