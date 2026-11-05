"""Spelling Variation Lexicon and Normalization Module.

Standardizes common Roman-script transliteration variants for Kannada and Hindi
while storing audit mappings to guarantee lossless provenance.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import yaml
import json

logger = logging.getLogger(__name__)


class SpellingVariantHandler:
    """Handles colloquial Roman-script orthographic variants for Indian code-mixed text."""

    DEFAULT_KANNADA_VARIANTS: Dict[str, str] = {
        # Variant -> Canonical Form
        "maadbeku": "madbeku",
        "madbaeku": "madbeku",
        "maadbek": "madbeku",
        "madbek": "madbeku",
        "aithu": "aaytu",
        "aythu": "aaytu",
        "aytu": "aaytu",
        "aayithu": "aaytu",
        "thumba": "tumba",
        "gothilla": "gottilla",
        "gothila": "gottilla",
        "gottila": "gottilla",
        "gotilla": "gottilla",
        "svalpa": "swalpa",
        "solpa": "swalpa",
        "bek": "beku",
        "baeku": "beku",
        "ila": "illa",
        "ille": "illa",
        "hogona": "hogona",
        "hogonaa": "hogona",
        "ivath": "ivattu",
        "ivathu": "ivattu",
        "yavaga": "yaavaga",
        "hegidya": "hegidiya",
        "chennagide": "chennagide",
        "channagide": "chennagide",
        "bedave": "beda",
    }

    DEFAULT_HINDI_VARIANTS: Dict[str, str] = {
        # Variant -> Canonical Form
        "nahi": "nahin",
        "nhi": "nahin",
        "nahii": "nahin",
        "bohot": "bahut",
        "bhot": "bahut",
        "boht": "bahut",
        "bahuth": "bahut",
        "kro": "karo",
        "karoo": "karo",
        "kyaa": "kya",
        "kye": "kya",
        "kyu": "kyun",
        "kyun": "kyun",
        "kyon": "kyun",
        "acha": "achha",
        "accha": "achha",
        "sukriya": "shukriya",
        "shukriyaa": "shukriya",
        "dosth": "dost",
        "dostoo": "dosto",
        "yar": "yaar",
        "yrr": "yaar",
        "bhaiya": "bhai",
        "bhaai": "bhai",
        "zaraa": "zara",
        "plz": "please",
        "pls": "please",
    }

    def __init__(self, custom_lexicon_path: Optional[Union[Path, str]] = None) -> None:
        self.kannada_variants: Dict[str, str] = dict(self.DEFAULT_KANNADA_VARIANTS)
        self.hindi_variants: Dict[str, str] = dict(self.DEFAULT_HINDI_VARIANTS)

        # Check for default config file if custom path not supplied
        default_config = Path(__file__).resolve().parent.parent / "configs" / "spelling_variants.yaml"
        if custom_lexicon_path:
            self.load_custom_lexicon(custom_lexicon_path)
        elif default_config.exists():
            try:
                self.load_custom_lexicon(default_config)
            except Exception as e:
                logger.warning("Could not auto-load default spelling config %s: %s", default_config, e)

    def load_custom_lexicon(self, path: Union[Path, str]) -> None:
        """Load external user-defined orthographic variant lexicon."""
        file_p = Path(path)
        if not file_p.exists():
            raise FileNotFoundError(f"Custom lexicon not found: {file_p}")

        with open(file_p, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) if file_p.suffix in [".yaml", ".yml"] else json.load(f)

        if isinstance(data, dict):
            if "kannada" in data and isinstance(data["kannada"], dict):
                self.kannada_variants.update({k.lower(): v.lower() for k, v in data["kannada"].items()})
            if "hindi" in data and isinstance(data["hindi"], dict):
                self.hindi_variants.update({k.lower(): v.lower() for k, v in data["hindi"].items()})
        logger.info("Custom spelling lexicon loaded from %s", file_p)

    def canonicalize_token(
        self, token: str, language_hint: Optional[str] = None
    ) -> Tuple[str, bool]:
        """Normalize an individual token if a known variant mapping exists.

        Returns (canonical_token, was_replaced).
        Never guesses or replaces words not in the lexicon.
        """
        tok_lower = token.lower()

        if language_hint in ["kn", "kannada", "kannada_english"]:
            if tok_lower in self.kannada_variants:
                return self.kannada_variants[tok_lower], True

        if language_hint in ["hi", "hindi", "hindi_english"]:
            if tok_lower in self.hindi_variants:
                return self.hindi_variants[tok_lower], True

        # Fallback check across combined variants if language unspecified
        if tok_lower in self.kannada_variants:
            return self.kannada_variants[tok_lower], True
        if tok_lower in self.hindi_variants:
            return self.hindi_variants[tok_lower], True

        return token, False

    def normalize_text_variants(
        self, text: str, language_hint: Optional[str] = None
    ) -> Tuple[str, Dict[str, str]]:
        """Scan text and replace variant spellings while capturing the replacement mappings."""
        words = text.split()
        normalized_words: List[str] = []
        applied_replacements: Dict[str, str] = {}

        for w in words:
            # Strip punctuation for lookup if needed
            clean_word = w.strip(".,!?:;\"'()[]{}")
            punct_prefix = w[: len(w) - len(w.lstrip(".,!?:;\"'()[]{}"))]
            punct_suffix = w[len(w.rstrip(".,!?:;\"'()[]{}")) :]

            canonical, replaced = self.canonicalize_token(clean_word, language_hint)
            if replaced:
                applied_replacements[clean_word] = canonical
                normalized_words.append(f"{punct_prefix}{canonical}{punct_suffix}")
            else:
                normalized_words.append(w)

        return " ".join(normalized_words), applied_replacements
