"""Unit tests for dataset schema validation and integrity."""

import pytest
from pathlib import Path
from data_collection.dataset_loader import DatasetLoader
from data_validation.schema_validator import SchemaValidator


@pytest.fixture
def fixtures_dir():
    return Path(__file__).parent / "fixtures"


@pytest.fixture
def valid_record():
    return {
        "message_id": "test_msg_001",
        "original_text": "Ivattu exam banta, tumba happy aagide!",
        "normalized_text": "ivattu exam banta, tumba happy aagide!",
        "language_pair": "kannada_english",
        "source": "synthetic_fixture",
        "source_dataset": "test_batch",
        "is_synthetic": True,
        "collection_date": "2026-11-05",
        "consent_status": "SYNTHETIC_FIXTURE",
        "emotion_labels": ["JOY"],
        "intent_label": "GRATITUDE",
        "token_language_tags": [
            {"token": "ivattu", "tag": "KN", "start_char": 0, "end_char": 6}
        ],
        "annotation_status": "VERIFIED",
        "annotator_ids": ["ann_01"],
        "quality_flags": ["SYNTHETIC_DATA"],
    }


def test_schema_valid_record(valid_record):
    validator = SchemaValidator()
    is_valid, errors = validator.validate_record(valid_record)
    assert is_valid is True
    assert len(errors) == 0


def test_schema_missing_required_fields(valid_record):
    validator = SchemaValidator()
    del valid_record["original_text"]
    del valid_record["message_id"]

    is_valid, errors = validator.validate_record(valid_record)
    assert is_valid is False
    assert any("original_text" in err for err in errors)
    assert any("message_id" in err for err in errors)


def test_schema_empty_original_text(valid_record):
    validator = SchemaValidator()
    valid_record["original_text"] = "   "

    is_valid, errors = validator.validate_record(valid_record)
    assert is_valid is False
    assert any("original_text" in err for err in errors)


def test_schema_invalid_language_pair(valid_record):
    validator = SchemaValidator()
    valid_record["language_pair"] = "spanish_english"

    is_valid, errors = validator.validate_record(valid_record)
    assert is_valid is False
    assert any("language_pair" in err for err in errors)


def test_schema_invalid_synthetic_type(valid_record):
    validator = SchemaValidator()
    valid_record["is_synthetic"] = "yes"  # Must be bool

    is_valid, errors = validator.validate_record(valid_record)
    assert is_valid is False
    assert any("is_synthetic" in err for err in errors)


def test_schema_invalid_date_format(valid_record):
    validator = SchemaValidator()
    valid_record["collection_date"] = "05/11/2026"  # Must be YYYY-MM-DD

    is_valid, errors = validator.validate_record(valid_record)
    assert is_valid is False
    assert any("collection_date" in err for err in errors)


def test_synthetic_fixtures_conformance(fixtures_dir):
    loader = DatasetLoader()
    validator = SchemaValidator()

    jsonl_path = fixtures_dir / "synthetic_samples.jsonl"
    records = loader.load_file(jsonl_path)
    assert len(records) > 0

    valid_recs, invalid_recs = validator.validate_dataset(records)
    assert len(invalid_recs) == 0, f"Validation errors found: {invalid_recs}"
    assert len(valid_recs) == len(records)
