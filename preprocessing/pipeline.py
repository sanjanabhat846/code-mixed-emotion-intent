"""End-to-End Preprocessing Pipeline for Indian Code-Mixed Utterances.

Orchestrates Unicode normalization (NFC), emoji & emoticon isolation, spelling standardization,
tokenization, offset alignment, script detection, and token-level language identification
into a unified, reproducible, and fault-tolerant pipeline.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import logging
from typing import Any, Dict, List, Optional

from .alignment import OffsetAligner
from .emoji_handler import EmojiHandler
from .language_identifier import LanguageIdentifier
from .normalization import NormalizationConfig, TextNormalizer
from .script_detector import ScriptDetector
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
    tokens: List[Dict[str, Any]]
    token_tags: List[Dict[str, Any]]  # Canonical schema format for backward compatibility
    emojis_detected: List[Dict[str, Any]]
    spelling_replacements: Dict[str, str]
    auxiliary_transliteration: Optional[str] = None
    processing_status: str = "SUCCESS"
    language_prediction_status: str = "AUTOMATIC"
    requires_manual_review: bool = False
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary representation."""
        return {
            "original_text": self.original_text,
            "normalized_text": self.normalized_text,
            "language_pair": self.language_pair,
            "tokens": self.tokens,
            "token_tags": self.token_tags,
            "emojis_detected": self.emojis_detected,
            "spelling_replacements": self.spelling_replacements,
            "auxiliary_transliteration": self.auxiliary_transliteration,
            "processing_status": self.processing_status,
            "language_prediction_status": self.language_prediction_status,
            "requires_manual_review": self.requires_manual_review,
            "warnings": self.warnings,
        }


class PreprocessingPipeline:
    """Production-grade modular preprocessing pipeline for Indian code-mixed text."""

    def __init__(
        self,
        norm_config: Optional[NormalizationConfig] = None,
        confidence_threshold: float = 0.65,
        enable_spelling_variants: bool = True,
        enable_language_id: bool = True,
        enable_transliteration: bool = False,
    ) -> None:
        self.normalizer = TextNormalizer(config=norm_config)
        self.emoji_handler = EmojiHandler()
        self.spelling_handler = SpellingVariantHandler() if enable_spelling_variants else None
        self.tokenizer = CodeMixedTokenizer()
        self.script_detector = ScriptDetector()
        self.language_identifier = (
            LanguageIdentifier(confidence_threshold=confidence_threshold)
            if enable_language_id
            else None
        )
        self.transliteration = (
            IndicTransliterationInterface() if enable_transliteration else None
        )

    def process(
        self,
        raw_text: str,
        language_pair: str = "kannada_english",
    ) -> PreprocessedMessage:
        """Run text through full normalization, emoji handling, spelling standardization, and token tagging."""
        original = raw_text if raw_text is not None else ""
        warnings: List[str] = []

        if not original.strip():
            return PreprocessedMessage(
                original_text=original,
                normalized_text="",
                language_pair=language_pair,
                tokens=[],
                token_tags=[],
                emojis_detected=[],
                spelling_replacements={},
                auxiliary_transliteration=None,
                processing_status="EMPTY_TEXT",
                language_prediction_status="AUTOMATIC",
                requires_manual_review=False,
                warnings=["Input text is empty or consists purely of whitespace."],
            )

        # 1. Emoji handling: extract emoji metadata before invasive text transforms
        detected_emojis = self.emoji_handler.extract_emojis(original)
        emoji_metadata = [
            {
                "emoji": e.emoji,
                "description": e.description,
                "start_char": e.start_char,
                "end_char": e.end_char,
                "is_emoticon": e.is_emoticon,
            }
            for e in detected_emojis
        ]

        # Ensure emojis are delimited by spaces so they do not stick to adjacent words
        text_with_spaced_emojis = self.emoji_handler.pad_emojis_with_whitespace(original)

        # 2. Text Normalization (Unicode NFC, punctuation, repeat reduction, lowercasing)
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

        # 5. Alignment to Original Text Offsets
        token_spans = OffsetAligner.align_tokens_to_original(
            original_text=original,
            normalized_text=normalized_str,
            tokens=token_spans,
            spelling_replacements=replacements,
        )

        # Check for unaligned tokens
        unaligned_count = sum(1 for s in token_spans if s.original_start_offset is None)
        if unaligned_count > 0:
            warnings.append(f"{unaligned_count} tokens could not be uniquely aligned to original text offsets.")

        # 6. Token-level Language Identification & Script Detection
        if self.language_identifier:
            token_spans = self.language_identifier.tag_tokens(
                token_spans, language_pair_hint=language_pair
            )

        # 7. Check if any token requires manual review
        requires_review = any(s.requires_review for s in token_spans)

        # 8. Schema Format Export
        rich_tokens = [s.to_dict() for s in token_spans]
        schema_token_tags = self.tokenizer.to_schema_format(token_spans)

        # 9. Auxiliary Transliteration (Optional metadata)
        aux_translit = None
        if self.transliteration:
            lang_code = "kn" if "kannada" in language_pair else "hi"
            aux_translit = self.transliteration.transliterate_text(normalized_str, lang_code=lang_code)

        return PreprocessedMessage(
            original_text=original,
            normalized_text=normalized_str,
            language_pair=language_pair,
            tokens=rich_tokens,
            token_tags=schema_token_tags,
            emojis_detected=emoji_metadata,
            spelling_replacements=replacements,
            auxiliary_transliteration=aux_translit,
            processing_status="SUCCESS",
            language_prediction_status="AUTOMATIC",
            requires_manual_review=requires_review,
            warnings=warnings,
        )

    def process_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Apply pipeline to a dataset record, updating normalized_text and token_language_tags.

        CRITICAL REQUIREMENT: Never overwrites record['original_text'].
        Preserves original benchmark token-level tags in benchmark_token_language_tags.
        """
        updated = dict(record)
        raw_text = updated.get("original_text", "")
        lang_pair = updated.get("language_pair", "kannada_english")

        # Preserve existing benchmark token tags before updating
        existing_tags = updated.get("token_language_tags", [])
        if existing_tags and "benchmark_token_language_tags" not in updated:
            updated["benchmark_token_language_tags"] = existing_tags
        elif "benchmark_token_language_tags" not in updated:
            updated["benchmark_token_language_tags"] = []

        try:
            result = self.process(raw_text=raw_text, language_pair=lang_pair)

            updated["normalized_text"] = result.normalized_text
            updated["tokens"] = result.tokens
            updated["token_language_tags"] = result.token_tags
            updated["emojis_detected"] = result.emojis_detected
            updated["spelling_replacements"] = result.spelling_replacements
            updated["auxiliary_transliteration"] = result.auxiliary_transliteration
            updated["processing_status"] = result.processing_status
            updated["language_prediction_status"] = result.language_prediction_status
            updated["requires_manual_review"] = result.requires_manual_review
            updated["warnings"] = result.warnings

            flags = list(updated.get("quality_flags", []))
            flags.append("PREPROCESSED_PHASE3")
            if result.spelling_replacements:
                flags.append("SPELLING_STANDARDIZED")
            if result.emojis_detected:
                flags.append("CONTAINS_EMOJI")
            if result.requires_manual_review:
                flags.append("REQUIRES_MANUAL_LID_REVIEW")

            updated["quality_flags"] = sorted(list(set(flags)))

        except Exception as e:
            logger.error("Failed to process record %s: %s", updated.get("message_id", "unknown"), str(e))
            updated["processing_status"] = "FAILED"
            updated["warnings"] = [f"Processing exception: {str(e)}"]

        return updated

    def process_batch(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Process a batch of records sequentially with individual failure isolation."""
        processed: List[Dict[str, Any]] = []
        for r in records:
            processed.append(self.process_record(r))
        return processed
