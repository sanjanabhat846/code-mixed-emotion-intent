"""Corpus Builder Module.

Assembles, normalizes, and packages heterogeneous input streams into standardized
Code-Mixed Dataset records with deterministic hashing and synthetic flag tracking.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import uuid

logger = logging.getLogger(__name__)


class CorpusBuilder:
    """Builder for constructing conformant dataset records according to the project schema."""

    def __init__(self, default_language_pair: str = "kannada_english") -> None:
        self.default_language_pair = default_language_pair

    @staticmethod
    def generate_message_id(source: str, text: str, salt: str = "cmei_2026") -> str:
        """Create a deterministic, unique message identifier based on source and content."""
        payload = f"{source}::{salt}::{text.strip()}"
        hasher = hashlib.sha256(payload.encode("utf-8"))
        # First 16 hex chars prefixed with 'cmei_'
        return f"cmei_{hasher.hexdigest()[:16]}"

    def build_record(
        self,
        original_text: str,
        language_pair: Optional[str] = None,
        source: str = "manual_entry",
        source_dataset: str = "custom_corpus",
        is_synthetic: bool = False,
        consent_status: str = "CONSENT_GRANTED",
        emotion_labels: Optional[List[str]] = None,
        intent_label: str = "UNANNOTATED",
        token_language_tags: Optional[List[Dict[str, Any]]] = None,
        annotation_status: str = "UNANNOTATED",
        annotator_ids: Optional[List[str]] = None,
        quality_flags: Optional[List[str]] = None,
        collection_date: Optional[str] = None,
        message_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Construct a standardized single record conforming to the project schema."""
        clean_original = str(original_text).strip() if original_text is not None else ""
        lang_pair = language_pair or self.default_language_pair
        assigned_id = message_id or self.generate_message_id(source=source, text=clean_original)

        if not collection_date:
            collection_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        flags = list(quality_flags or [])
        if not clean_original:
            flags.append("EMPTY_TEXT")
        if is_synthetic:
            flags.append("SYNTHETIC_DATA")

        record: Dict[str, Any] = {
            "message_id": assigned_id,
            "original_text": clean_original,
            "normalized_text": clean_original,  # Downstream preprocessing will populate this
            "language_pair": lang_pair,
            "source": source,
            "source_dataset": source_dataset,
            "is_synthetic": bool(is_synthetic),
            "collection_date": collection_date,
            "consent_status": consent_status,
            "emotion_labels": list(set(emotion_labels or [])),
            "intent_label": intent_label,
            "token_language_tags": list(token_language_tags or []),
            "annotation_status": annotation_status,
            "annotator_ids": list(annotator_ids or []),
            "quality_flags": flags,
        }

        return record

    def build_batch(
        self,
        raw_items: List[Dict[str, Any]],
        source: str,
        source_dataset: str,
        language_pair: str,
        is_synthetic: bool = False,
        consent_status: str = "CONSENT_GRANTED",
    ) -> List[Dict[str, Any]]:
        """Transform a raw batch of dictionaries into schema-compliant records."""
        built_records: List[Dict[str, Any]] = []

        for item in raw_items:
            text = (
                item.get("text")
                or item.get("original_text")
                or item.get("utterance")
                or item.get("message")
                or ""
            )
            emotions = item.get("emotion_labels") or item.get("emotions") or []
            if isinstance(emotions, str):
                emotions = [emotions]

            intent = item.get("intent_label") or item.get("intent") or "UNANNOTATED"
            token_tags = item.get("token_language_tags") or []
            status = item.get("annotation_status") or (
                "ANNOTATED" if (emotions or (intent and intent != "UNANNOTATED")) else "UNANNOTATED"
            )

            rec = self.build_record(
                original_text=text,
                language_pair=item.get("language_pair", language_pair),
                source=item.get("source", source),
                source_dataset=item.get("source_dataset", source_dataset),
                is_synthetic=item.get("is_synthetic", is_synthetic),
                consent_status=item.get("consent_status", consent_status),
                emotion_labels=emotions,
                intent_label=intent,
                token_language_tags=token_tags,
                annotation_status=status,
                annotator_ids=item.get("annotator_ids", []),
                quality_flags=item.get("quality_flags", []),
                collection_date=item.get("collection_date"),
                message_id=item.get("message_id"),
            )
            built_records.append(rec)

        logger.info("CorpusBuilder assembled %d records from source %s", len(built_records), source)
        return built_records
