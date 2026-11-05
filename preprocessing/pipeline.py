"""End-to-End Preprocessing Pipeline.

Orchestrates Unicode normalization, emoji isolation, spelling canonicalization,
tokenization, and token-level language identification into a unified, reproducible pipeline.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import logging
from typing import Any, Dict, List, Optional

from .emoji_handler import EmojiHandler
from .language_identifier import LanguageIdentifier
from .normalization import NormalizationConfig, TextNormalizer
from .spelling_variants import SpellingVariantHandler
from .tokenization import CodeMixedTokenizer, TokenSpan
from .transliteration import IndicTransliterationInterface

logger = logging.getLogger(__name__)


@dataclass
class PreprocessedMessage:
    """Rich artifact containing outputs from all preprocessing stages."""

    original_text: str
    normalized_text: str
    language_pair: str
    token_tags: List[Dict[str, Any]]
    emojis_detected: List[Dict[str, Any]]
    spelling_replacements: Dict[str, str]
    auxiliary_transliteration: Optional[str] = None


class PreprocessingPipeline:
    """Production-grade modular preprocessing pipeline for Indian code-mixed text."""

    def __init__(
        self,
        norm_config: Optional[NormalizationConfig] = None,
        enable_spelling_variants: bool = True,
        enable_language_id: bool = True,
        enable_transliteration: bool = False,
    ) -> None:
        self.normalizer = TextNormalizer(config=norm_config)
        self.emoji_handler = EmojiHandler()
        self.spelling_handler = SpellingVariantHandler() if enable_spelling_variants else None
        self.tokenizer = CodeMixedTokenizer()
        self.language_identifier = LanguageIdentifier() if enable_language_id else None
        self.transliteration = (
            IndicTransliterationInterface() if enable_transliteration else None
        )

    def process(
        self,
        raw_text: str,
        language_pair: str = "kannada_english",
    ) -> PreprocessedMessage:
        """Run text through full normalization, emoji handling, spelling standardization, and token tagging."""
        original = raw_text

        # 1. Emoji handling: extract emoji metadata before invasive text transforms
        detected_emojis = self.emoji_handler.extract_emojis(original)
        emoji_metadata = [
            {
                "emoji": e.emoji,
                "description": e.description,
                "start_char": e.start_char,
                "end_char": e.end_char,
            }
            for e in detected_emojis
        ]

        # Ensure emojis are delimited by spaces so they don't stick to words
        text_with_spaced_emojis = self.emoji_handler.pad_emojis_with_whitespace(original)

        # 2. Text Normalization (Unicode NFKC, punctuation, repeat reduction, lowercasing)
        normalized_str = self.normalizer.normalize(text_with_spaced_emojis)

        # 3. Spelling Variant Standardization
        replacements: Dict[str, str] = {}
        if self.spelling_handler:
            lang_hint = "kn" if "kannada" in language_pair else ("hi" if "hindi" in language_pair else None)
            normalized_str, replacements = self.spelling_handler.normalize_text_variants(
                normalized_str, language_hint=lang_hint
            )

        # 4. Tokenization
        token_spans: List[TokenSpan] = self.tokenizer.tokenize(normalized_str)

        # 5. Token-level Language Identification
        if self.language_identifier:
            token_spans = self.language_identifier.tag_tokens(
                token_spans, language_pair_hint=language_pair
            )

        schema_token_tags = self.tokenizer.to_schema_format(token_spans)

        # 6. Auxiliary Transliteration (Optional)
        aux_translit = None
        if self.transliteration:
            lang_code = "kn" if "kannada" in language_pair else "hi"
            aux_translit = self.transliteration.transliterate_text(normalized_str, lang_code=lang_code)

        return PreprocessedMessage(
            original_text=original,
            normalized_text=normalized_str,
            language_pair=language_pair,
            token_tags=schema_token_tags,
            emojis_detected=emoji_metadata,
            spelling_replacements=replacements,
            auxiliary_transliteration=aux_translit,
        )

    def process_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Apply pipeline to a dataset record, updating normalized_text and token_language_tags.

        CRITICAL REQUIREMENT: Never overwrites record['original_text'].
        """
        updated = dict(record)
        raw_text = updated.get("original_text", "")
        lang_pair = updated.get("language_pair", "kannada_english")

        result = self.process(raw_text=raw_text, language_pair=lang_pair)

        updated["normalized_text"] = result.normalized_text
        updated["token_language_tags"] = result.token_tags

        flags = list(updated.get("quality_flags", []))
        if result.spelling_replacements:
            flags.append("SPELLING_STANDARDIZED")
        if result.emojis_detected:
            flags.append("CONTAINS_EMOJI")

        updated["quality_flags"] = list(set(flags))
        return updated

    def process_batch(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Process a batch of records sequentially."""
        return [self.process_record(r) for r in records]
