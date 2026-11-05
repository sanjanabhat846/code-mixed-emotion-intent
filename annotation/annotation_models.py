"""Annotation Data Models and Lifecycle Workflow Management.

Provides structured classes for annotation tasks, independent annotator submissions,
and adjudication records for code-mixed emotion, intent, and token-level LID.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class AnnotationTask:
    """A single record packaged as a task for an assigned human annotator."""

    message_id: str
    duplicate_group_id: str
    canonical_record_id: str
    is_canonical: bool
    language_pair: str
    original_text: str
    normalized_text: str
    source: str
    source_dataset: str
    source_message_id: str
    token_language_tags: List[Dict[str, Any]] = field(default_factory=list)
    quality_flags: List[str] = field(default_factory=list)
    batch_id: str = "batch_unassigned"
    assigned_annotator_id: str = "unassigned"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_interim_record(
        cls, record: Dict[str, Any], batch_id: str = "batch_unassigned", annotator_id: str = "unassigned"
    ) -> AnnotationTask:
        return cls(
            message_id=record["message_id"],
            duplicate_group_id=record.get("duplicate_group_id", f"group_{record['message_id']}"),
            canonical_record_id=record.get("canonical_record_id", record["message_id"]),
            is_canonical=record.get("is_canonical", True),
            language_pair=record["language_pair"],
            original_text=record["original_text"],
            normalized_text=record.get("normalized_text", record["original_text"]),
            source=record.get("source", "benchmark_public"),
            source_dataset=record.get("source_dataset", "unknown"),
            source_message_id=record.get("source_message_id", record["message_id"]),
            token_language_tags=list(record.get("token_language_tags", [])),
            quality_flags=list(record.get("quality_flags", [])),
            batch_id=batch_id,
            assigned_annotator_id=annotator_id,
        )


@dataclass
class AnnotatorSubmission:
    """Independent annotation submitted by a specific annotator for a task.

    Annotations from different annotators are kept strictly segregated.
    """

    message_id: str
    annotator_id: str
    duplicate_group_id: str
    emotion_labels: List[str]
    intent_label: str
    token_language_tags: List[Dict[str, Any]]
    confidence: str = "HIGH"  # "HIGH", "MEDIUM", "LOW", "UNSPECIFIED"
    annotator_notes: str = ""
    annotation_status: str = "ANNOTATED"  # "ANNOTATED", "SKIPPED", "FLAGGED_AMBIGUOUS"
    submission_timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> AnnotatorSubmission:
        return cls(
            message_id=data["message_id"],
            annotator_id=data["annotator_id"],
            duplicate_group_id=data.get("duplicate_group_id", ""),
            emotion_labels=list(data.get("emotion_labels", [])),
            intent_label=data.get("intent_label", "UNANNOTATED"),
            token_language_tags=list(data.get("token_language_tags", [])),
            confidence=data.get("confidence", "HIGH"),
            annotator_notes=data.get("annotator_notes", ""),
            annotation_status=data.get("annotation_status", "ANNOTATED"),
            submission_timestamp=data.get(
                "submission_timestamp", datetime.now(timezone.utc).isoformat()
            ),
        )


@dataclass
class AdjudicationRecord:
    """Resolution of multi-annotator overlap instances."""

    message_id: str
    duplicate_group_id: str
    submissions: Dict[str, Dict[str, Any]]  # annotator_id -> submission dict
    has_disagreement: bool
    adjudication_status: str  # "RESOLVED", "PENDING", "AMBIGUOUS"
    consensus_emotion_labels: List[str] = field(default_factory=list)
    consensus_intent_label: str = "UNANNOTATED"
    consensus_token_tags: List[Dict[str, Any]] = field(default_factory=list)
    adjudicator_id: Optional[str] = None
    adjudication_notes: str = ""
    resolved_timestamp: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
