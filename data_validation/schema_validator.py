"""Schema Validator Module.

Validates individual dataset records and batches against strict type,
presence, and structure constraints.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)


class SchemaValidator:
    """Validates records against the canonical Indian Code-Mixed Dataset schema."""

    REQUIRED_FIELDS = [
        "message_id",
        "original_text",
        "normalized_text",
        "language_pair",
        "source",
        "source_dataset",
        "is_synthetic",
        "collection_date",
        "consent_status",
        "emotion_labels",
        "intent_label",
        "token_language_tags",
        "annotation_status",
        "annotator_ids",
        "quality_flags",
    ]

    ALLOWED_LANGUAGE_PAIRS = {
        "kannada_english",
        "hindi_english",
        "tamil_english",
        "telugu_english",
    }

    ALLOWED_CONSENT_STATUSES = {
        "CONSENT_GRANTED",
        "PUBLIC_DOMAIN_RESEARCH",
        "SYNTHETIC_FIXTURE",
        "EXPLICIT_OPT_IN",
        "RESTRICTED",
        "PENDING_VERIFICATION",
    }

    ALLOWED_ANNOTATION_STATUSES = {
        "UNANNOTATED",
        "IN_REVIEW",
        "ANNOTATED",
        "VERIFIED",
        "REJECTED",
    }

    DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

    def validate_record(self, record: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Validate a single record against schema rules."""
        errors: List[str] = []

        if not isinstance(record, dict):
            return False, ["Record is not a valid dictionary/object."]

        # 1. Required fields presence
        for field_name in self.REQUIRED_FIELDS:
            if field_name not in record:
                errors.append(f"Missing required field: '{field_name}'")

        # 2. Field type and constraint checks
        msg_id = record.get("message_id")
        if msg_id is None or not isinstance(msg_id, str) or not msg_id.strip():
            errors.append("Field 'message_id' must be a non-empty string.")

        orig_text = record.get("original_text")
        if orig_text is None or not isinstance(orig_text, str) or not orig_text.strip():
            errors.append("Field 'original_text' must be a non-empty string.")

        norm_text = record.get("normalized_text")
        if norm_text is not None and not isinstance(norm_text, str):
            errors.append("Field 'normalized_text' must be a string.")

        lang_pair = record.get("language_pair")
        if lang_pair not in self.ALLOWED_LANGUAGE_PAIRS:
            errors.append(
                f"Field 'language_pair' ('{lang_pair}') must be one of {sorted(list(self.ALLOWED_LANGUAGE_PAIRS))}"
            )

        is_synth = record.get("is_synthetic")
        if not isinstance(is_synth, bool):
            errors.append(f"Field 'is_synthetic' must be a boolean, got {type(is_synth).__name__}.")

        coll_date = record.get("collection_date")
        if coll_date and (not isinstance(coll_date, str) or not self.DATE_PATTERN.match(coll_date)):
            errors.append(
                f"Field 'collection_date' ('{coll_date}') must be in ISO YYYY-MM-DD format."
            )

        consent = record.get("consent_status")
        if consent not in self.ALLOWED_CONSENT_STATUSES:
            errors.append(
                f"Field 'consent_status' ('{consent}') must be one of {sorted(list(self.ALLOWED_CONSENT_STATUSES))}"
            )

        emotions = record.get("emotion_labels")
        if not isinstance(emotions, list):
            errors.append("Field 'emotion_labels' must be a list (multi-label).")

        intent = record.get("intent_label")
        if intent is not None and not isinstance(intent, str):
            errors.append("Field 'intent_label' must be a string.")

        token_tags = record.get("token_language_tags")
        if not isinstance(token_tags, list):
            errors.append("Field 'token_language_tags' must be a list of token annotations.")
        else:
            for idx, tag_item in enumerate(token_tags):
                if not isinstance(tag_item, dict) or "token" not in tag_item or "tag" not in tag_item:
                    errors.append(
                        f"token_language_tags[{idx}] must be a dict containing 'token' and 'tag' keys."
                    )

        annot_status = record.get("annotation_status")
        if annot_status not in self.ALLOWED_ANNOTATION_STATUSES:
            errors.append(
                f"Field 'annotation_status' ('{annot_status}') must be one of {sorted(list(self.ALLOWED_ANNOTATION_STATUSES))}"
            )

        annotators = record.get("annotator_ids")
        if not isinstance(annotators, list):
            errors.append("Field 'annotator_ids' must be a list.")

        flags = record.get("quality_flags")
        if not isinstance(flags, list):
            errors.append("Field 'quality_flags' must be a list.")

        is_valid = len(errors) == 0
        return is_valid, errors

    def validate_dataset(
        self, records: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], List[Tuple[int, Dict[str, Any], List[str]]]]:
        """Validate an entire collection of records, returning valid items and malformed items with errors."""
        valid_records: List[Dict[str, Any]] = []
        invalid_records: List[Tuple[int, Dict[str, Any], List[str]]] = []

        for idx, rec in enumerate(records):
            is_valid, errors = self.validate_record(rec)
            if is_valid:
                valid_records.append(rec)
            else:
                invalid_records.append((idx, rec, errors))

        logger.info(
            "Schema validation complete: %d valid records, %d invalid records",
            len(valid_records),
            len(invalid_records),
        )
        return valid_records, invalid_records
