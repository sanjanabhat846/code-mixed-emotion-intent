"""Unit tests for benchmark ingestion, volunteer parsing, licensing, and immutability."""

import pytest
from pathlib import Path

from data_collection.benchmark_parsers import (
    DravidianCodeMixParser,
    SentiMixParser,
    VolunteerDataParser,
)
from data_collection.source_validator import SourceValidator
from data_collection.dataset_loader import DatasetLoader
from data_collection.privacy_filter import PrivacyFilter
from data_validation.schema_validator import SchemaValidator


@pytest.fixture
def project_root():
    return Path(__file__).resolve().parent.parent


def test_dravidian_codemix_ingestion(project_root):
    parser = DravidianCodeMixParser()
    validator = SchemaValidator()
    file_path = project_root / "data" / "raw" / "kannada_english" / "dravidian_codemix_kannada_sample.tsv"
    if not file_path.exists():
        pytest.skip(f"Local gitignored dataset not present: {file_path}")

    records = parser.parse_file(file_path)
    assert len(records) > 0

    for r in records:
        assert r["language_pair"] == "kannada_english"
        assert r["source"] == "benchmark_public"
        assert r["source_dataset"] == "dravidian_codemix_kn_en"
        assert r["is_synthetic"] is False
        assert r["consent_status"] == "PUBLIC_DOMAIN_RESEARCH"
        assert r["emotion_labels"] == []  # Not blindly copied from sentiment!
        assert r["intent_label"] == "UNANNOTATED"
        # Validate schema compliance
        is_valid, errors = validator.validate_record(r)
        assert is_valid is True, f"Validation errors: {errors}"


def test_sentimix_hindi_ingestion(project_root):
    parser = SentiMixParser()
    validator = SchemaValidator()
    file_path = project_root / "data" / "raw" / "hindi_english" / "semeval_2020_sentimix_hindi_sample.txt"
    if not file_path.exists():
        pytest.skip(f"Local gitignored dataset not present: {file_path}")

    records = parser.parse_conll_file(file_path)
    assert len(records) == 5

    for r in records:
        assert r["language_pair"] == "hindi_english"
        assert r["source"] == "benchmark_public"
        assert r["source_dataset"] == "semeval_2020_task9_hi_en"
        assert r["is_synthetic"] is False
        assert len(r["token_language_tags"]) > 0

        # Check tag mapping (hin -> HI, eng -> EN, etc.)
        tags = [t["tag"] for t in r["token_language_tags"]]
        for t in tags:
            assert t in {"HI", "EN", "EMOJI", "OTHER"}

        is_valid, errors = validator.validate_record(r)
        assert is_valid is True, f"Validation errors: {errors}"


def test_volunteer_data_ingestion_and_consent_gate(project_root, tmp_path):
    parser = VolunteerDataParser()
    validator = SchemaValidator()

    # Create CSV containing 1 consented and 1 unconsented entry
    test_csv = tmp_path / "test_volunteer.csv"
    test_csv.write_text(
        "submission_id,participant_pseudonym,consent_confirmed,language_pair,message_text,intended_emotion_hint,intended_intent_hint,submission_date\n"
        "vol_01,user_anon_1,TRUE,kannada_english,Result super aagide guru!,JOY,GRATITUDE,2026-11-05\n"
        "vol_02,user_anon_2,FALSE,hindi_english,Mera data bina consent ke mat lena.,ANGER,VENTING,2026-11-05\n",
        encoding="utf-8",
    )

    compliant, rejected = parser.parse_csv(test_csv)
    assert len(compliant) == 1
    assert len(rejected) == 1
    assert rejected[0]["rejection_reason"] == "ETHICAL_CONSENT_MISSING"

    rec = compliant[0]
    assert rec["consent_status"] == "EXPLICIT_OPT_IN"
    assert rec["source"] == "volunteer_study"
    assert rec["is_synthetic"] is False

    is_valid, errors = validator.validate_record(rec)
    assert is_valid is True


def test_license_validation():
    validator = SourceValidator()

    # Approved open licenses
    assert validator.validate_license("Creative Commons Attribution 4.0")[0] is True
    assert validator.validate_license("CC-BY-4.0")[0] is True
    assert validator.validate_license("MIT")[0] is True
    assert validator.validate_license("Apache-2.0")[0] is True
    assert validator.validate_license("Academic_Research")[0] is True

    # Restricted licenses
    assert validator.validate_license("Proprietary internal data")[0] is False
    assert validator.validate_license("Strictly Private and Confidential")[0] is False
    assert validator.validate_license("Scraped_without_terms")[0] is False


def test_raw_data_immutability(project_root, tmp_path):
    loader = DatasetLoader(base_data_dir=project_root / "data")
    existing_raw = project_root / "data" / "raw" / "kannada_english" / "dravidian_codemix_kannada_sample.tsv"
    if not existing_raw.exists():
        existing_raw = tmp_path / "data" / "raw" / "kannada_english" / "sample_raw.jsonl"
        existing_raw.parent.mkdir(parents=True, exist_ok=True)
        existing_raw.write_text('{"message_id": "raw_1", "original_text": "hello"}\n', encoding="utf-8")

    # Attempting to save to existing raw file must raise PermissionError
    dummy_records = [{"message_id": "test_dummy", "original_text": "dummy"}]
    with pytest.raises(PermissionError, match="Immutability safeguard triggered"):
        loader.save_file(dummy_records, existing_raw, allow_raw_overwrite=False)


def test_privacy_filter_audit_log():
    p_filter = PrivacyFilter()
    sample_record = {
        "message_id": "priv_audit_01",
        "original_text": "Call me on 9876543210 or email test@example.com",
        "quality_flags": [],
    }

    filtered = p_filter.filter_record(sample_record)
    assert "[PHONE]" in filtered["normalized_text"]
    assert "[EMAIL]" in filtered["normalized_text"]

    assert len(p_filter.audit_log) == 1
    entry = p_filter.audit_log[0]
    assert entry["message_id"] == "priv_audit_01"
    assert entry["redactions"]["emails"] == 1
    assert entry["redactions"]["phone_numbers"] == 1
    # Verify raw secret strings are NOT leaked into audit log
    assert "test@example.com" not in str(entry)
    assert "9876543210" not in str(entry)
