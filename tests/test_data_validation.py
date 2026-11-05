"""Unit tests for multi-task label validation, language-pair consistency, and privacy filters."""

import pytest
from data_validation.label_validator import LabelValidator
from data_validation.language_pair_validator import LanguagePairValidator
from data_collection.privacy_filter import PrivacyFilter
from data_validation.quality_report import QualityReporter


def test_emotion_labels_validation():
    validator = LabelValidator()

    # Valid single and multi-label emotions
    is_valid, issues = validator.validate_emotions(["JOY"])
    assert is_valid is True

    is_valid, issues = validator.validate_emotions(["ANGER", "STRESS_FRUSTRATION"])
    assert is_valid is True

    # Invalid emotion tag
    is_valid, issues = validator.validate_emotions(["ECSTASY"])
    assert is_valid is False
    assert any("ECSTASY" in i for i in issues)

    # Contradictory Neutral + Emotion
    is_valid, issues = validator.validate_emotions(["NEUTRAL", "ANGER"])
    assert is_valid is False
    assert any("Contradictory" in i for i in issues)


def test_intent_labels_validation():
    validator = LabelValidator()

    # Valid intents
    assert validator.validate_intent("SEEKING_HELP")[0] is True
    assert validator.validate_intent("GRATITUDE")[0] is True
    assert validator.validate_intent("UNRESOLVED_AMBIGUOUS")[0] is True

    # Invalid intent
    is_valid, issues = validator.validate_intent("RANDOM_TALK")
    assert is_valid is False
    assert any("RANDOM_TALK" in i for i in issues)


def test_language_pair_script_mismatch():
    validator = LanguagePairValidator()

    # Devanagari in Kannada-English record
    issues = validator.validate_script_consistency("ನಮಸ್ಕಾರ दोस्त", "kannada_english")
    assert len(issues) > 0
    assert any("Devanagari" in i for i in issues)

    # Kannada in Hindi-English record
    issues = validator.validate_script_consistency("नमस्ते ಗುರು", "hindi_english")
    assert len(issues) > 0
    assert any("Kannada" in i for i in issues)


def test_privacy_filter_pii_redaction():
    p_filter = PrivacyFilter()
    text = "Contact me at sanjay@example.com or call 9876543210 regarding project @myhandle"

    detections = p_filter.detect_pii(text)
    assert len(detections["emails"]) == 1
    assert len(detections["phone_numbers"]) == 1
    assert len(detections["usernames"]) == 1

    sanitized, flags = p_filter.redact_pii(text)
    assert "[EMAIL]" in sanitized
    assert "[PHONE]" in sanitized
    assert "[USERNAME]" in sanitized
    assert "sanjay@example.com" not in sanitized
    assert "9876543210" not in sanitized
    assert "PII_EMAIL_REDACTED" in flags
    assert "PII_PHONE_REDACTED" in flags


def test_quality_reporter_generation():
    reporter = QualityReporter()
    sample_records = [
        {
            "message_id": "rep_01",
            "original_text": "Ivattu exam result banta!",
            "normalized_text": "ivattu exam result banta!",
            "language_pair": "kannada_english",
            "source": "synthetic_fixture",
            "source_dataset": "test_batch",
            "is_synthetic": True,
            "collection_date": "2026-11-05",
            "consent_status": "SYNTHETIC_FIXTURE",
            "emotion_labels": ["JOY"],
            "intent_label": "GRATITUDE",
            "token_language_tags": [{"token": "ivattu", "tag": "KN"}],
            "annotation_status": "VERIFIED",
            "annotator_ids": ["ann_01"],
            "quality_flags": ["SYNTHETIC_DATA"],
        }
    ]

    report = reporter.generate_report(sample_records, dataset_name="Test Suite Audit")
    assert report["total_records"] == 1
    assert report["schema_conformance"]["valid_records_count"] == 1
    assert report["label_distributions"]["emotions"]["JOY"] == 1

    md_output = reporter.format_markdown_report(report)
    assert "# Quality Audit Report: Test Suite Audit" in md_output
    assert "JOY" in md_output
