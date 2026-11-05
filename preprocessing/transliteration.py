"""Indic Transliteration Interface Module.

Provides an optional, modular integration point for Indic transliteration engines
(such as AI4Bharat IndicXlit or offline lexicons) with strict preservation of Romanized inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class TransliterationResult:
    """Rich metadata detailing transliteration execution without mutating original text."""

    original_text: str
    transliterated_text: Optional[str]
    was_transliterated: bool
    engine: str
    target_script: str
    token_mappings: Dict[str, str]


class IndicTransliterationInterface:
    """Optional interface for transliterating Roman-script Indic tokens into native scripts.

    IMPORTANT ARCHITECTURAL RULE: Transliterated output is strictly auxiliary metadata.
    It NEVER overwrites the original verbatim code-mixed message.
    """

    SUPPORTED_LANGUAGES = {"kn", "hi", "ta", "te"}

    def __init__(
        self,
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        use_mock_engine: bool = True,
    ) -> None:
        self.api_url = api_url
        self.api_key = api_key
        self.use_mock_engine = use_mock_engine
        self._init_mock_lexicon()

    def _init_mock_lexicon(self) -> None:
        """Deterministic mock dictionary for unit testing without network dependencies."""
        self.mock_transliterations: Dict[str, Dict[str, str]] = {
            "kn": {
                "madbeku": "ಮಾಡಬೇಕು",
                "aaytu": "ಆಯ್ತು",
                "tumba": "ತುಂಬಾ",
                "swalpa": "ಸ್ವಲ್ಪ",
                "chennagide": "ಚೆನ್ನಾಗಿದೆ",
                "kelsa": "ಕೆಲಸ",
                "gottilla": "ಗೊತ್ತಿಲ್ಲ",
                "ivattu": "ಇವತ್ತು",
                "naale": "ನಾಳೆ",
                "nanu": "ನಾನು",
                "college": "college",
                "ge": "ಗೆ",
                "hogtini": "ಹೋಗ್ತೀನಿ",
            },
            "hi": {
                "nahin": "नहीं",
                "bahut": "बहुत",
                "karo": "करो",
                "kya": "क्या",
                "shukriya": "शुक्रिया",
                "achha": "अच्छा",
                "bhai": "भाई",
                "dost": "दोस्त",
                "aaj": "आज",
                "mujhe": "मुझे",
                "jaana": "जाना",
                "hai": "है",
            },
        }

    def transliterate_token(self, token: str, lang_code: str) -> Optional[str]:
        """Transliterate a single Romanized token into native script if enabled."""
        if lang_code not in self.SUPPORTED_LANGUAGES:
            logger.debug("Unsupported transliteration language code: %s", lang_code)
            return None

        clean_token = token.lower().strip(".,!?:;\"'()[]{}")
        if not clean_token:
            return None

        if self.use_mock_engine:
            return self.mock_transliterations.get(lang_code, {}).get(clean_token, None)

        # For production IndicXlit endpoint (HTTP POST)
        if self.api_url:
            try:
                import requests
                response = requests.post(
                    f"{self.api_url}/transliterate",
                    json={"token": clean_token, "lang": lang_code},
                    timeout=2.0,
                )
                if response.status_code == 200:
                    data = response.json()
                    return data.get("transliterated")
            except Exception as e:
                logger.warning("IndicXlit request failed for token '%s': %s", token, str(e))
                return None

        return None

    def transliterate_text(
        self, text: str, lang_code: str
    ) -> Optional[str]:
        """Transliterate known Indic tokens in a sentence while preserving English tokens and emojis."""
        result = self.transliterate_with_metadata(text, lang_code)
        return result.transliterated_text

    def transliterate_with_metadata(
        self, text: str, lang_code: str
    ) -> TransliterationResult:
        """Transliterate text and return rich metadata detailing which tokens were converted."""
        if not text:
            return TransliterationResult(
                original_text=text,
                transliterated_text=text,
                was_transliterated=False,
                engine="none",
                target_script=lang_code,
                token_mappings={},
            )

        tokens = text.split()
        converted_tokens: List[str] = []
        mappings: Dict[str, str] = {}
        was_translit = False

        for t in tokens:
            translit = self.transliterate_token(t, lang_code)
            if translit and translit != t:
                converted_tokens.append(translit)
                mappings[t] = translit
                was_translit = True
            else:
                converted_tokens.append(t)

        engine_name = "mock_lexicon" if self.use_mock_engine else ("indicxlit_api" if self.api_url else "none")

        return TransliterationResult(
            original_text=text,
            transliterated_text=" ".join(converted_tokens),
            was_transliterated=was_translit,
            engine=engine_name,
            target_script=lang_code,
            token_mappings=mappings,
        )
