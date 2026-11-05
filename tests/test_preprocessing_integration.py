"""Integration tests for Phase 3 preprocessing, dataset records processing, and metadata preservation."""

import pytest
from preprocessing.pipeline import PreprocessingPipeline


def test_process_kannada_record_preserves_provenance():
    pipeline = PreprocessingPipeline()
    sample_record = {
        "message_id": "cmei_kn_test_001",
        "source_message_id": "src_kn_001",
        "canonical_record_id": "cmei_kn_test_001",
        "duplicate_group_id": "group_kn_001",
        "is_canonical": True,
        "original_text": "Bari olu nan makla, please stop this nonsense! 😡",
        "normalized_text": "",
        "language_pair": "kannada_english",
        "source": "benchmark_public",
        "source_dataset": "dravidian_codemix_kn_en",
        "is_synthetic": False,
        "collection_date": "2026-11-05",
        "consent_status": "PUBLIC_DOMAIN_RESEARCH",
        "emotion_labels": ["ANGER"],
        "intent_label": "VENTING",
        "token_language_tags": [],
        "annotation_status": "UNANNOTATED",
        "annotator_ids": [],
        "quality_flags": ["BENCHMARK_DRAVIDIAN_CODEMIX"],
    }

    processed = pipeline.process_record(sample_record)

    # Immutability and provenance verification
    assert processed["original_text"] == sample_record["original_text"]
    assert processed["message_id"] == "cmei_kn_test_001"
    assert processed["source_message_id"] == "src_kn_001"
    assert processed["duplicate_group_id"] == "group_kn_001"
    assert processed["canonical_record_id"] == "cmei_kn_test_001"
    assert processed["is_canonical"] is True
    assert processed["emotion_labels"] == ["ANGER"]
    assert processed["intent_label"] == "VENTING"

    # Processing outputs verification
    assert processed["processing_status"] == "SUCCESS"
    assert processed["language_prediction_status"] == "AUTOMATIC"
    assert len(processed["tokens"]) > 0
    assert len(processed["token_language_tags"]) == len(processed["tokens"])
    assert "CONTAINS_EMOJI" in processed["quality_flags"]
    assert "PREPROCESSED_PHASE3" in processed["quality_flags"]


def test_process_hindi_record_preserves_benchmark_tags():
    pipeline = PreprocessingPipeline()
    benchmark_tags = [
        {"token": "@", "tag": "OTHER", "start_char": 0, "end_char": 1},
        {"token": "AdilNisarButt", "tag": "HI", "start_char": 2, "end_char": 15},
        {"token": "pakistan", "tag": "HI", "start_char": 16, "end_char": 24},
    ]
    sample_record = {
        "message_id": "cmei_hi_test_001",
        "source_message_id": "src_hi_001",
        "canonical_record_id": "cmei_hi_test_001",
        "duplicate_group_id": "group_hi_001",
        "is_canonical": True,
        "original_text": "@ AdilNisarButt pakistan ka ghra tauq he",
        "normalized_text": "",
        "language_pair": "hindi_english",
        "source": "benchmark_public",
        "source_dataset": "semeval_2020_task9_hi_en",
        "is_synthetic": False,
        "collection_date": "2026-11-05",
        "consent_status": "PUBLIC_DOMAIN_RESEARCH",
        "emotion_labels": [],
        "intent_label": "UNANNOTATED",
        "token_language_tags": benchmark_tags,
        "annotation_status": "UNANNOTATED",
        "annotator_ids": [],
        "quality_flags": ["BENCHMARK_SEMEVAL_2020_TASK9"],
    }

    processed = pipeline.process_record(sample_record)

    # Benchmark ground-truth preservation
    assert "benchmark_token_language_tags" in processed
    assert processed["benchmark_token_language_tags"] == benchmark_tags
    assert processed["processing_status"] == "SUCCESS"


def test_empty_and_whitespace_records_handling():
    pipeline = PreprocessingPipeline()
    empty_record = {
        "message_id": "cmei_empty_01",
        "original_text": "    ",
        "language_pair": "kannada_english",
    }
    processed = pipeline.process_record(empty_record)
    assert processed["processing_status"] == "EMPTY_TEXT"
    assert len(processed["tokens"]) == 0
    assert len(processed["warnings"]) > 0


def test_batch_processing_fault_isolation():
    pipeline = PreprocessingPipeline()
    batch = [
        {"message_id": "m1", "original_text": "Good morning guru! 😊", "language_pair": "kannada_english"},
        {"message_id": "m2", "original_text": "Bahut shukriya bhai ❤️", "language_pair": "hindi_english"},
        {"message_id": "m3", "original_text": None, "language_pair": "hindi_english"},  # Malformed input
    ]

    results = pipeline.process_batch(batch)
    assert len(results) == 3
    assert results[0]["processing_status"] == "SUCCESS"
    assert results[1]["processing_status"] == "SUCCESS"
    assert results[2]["processing_status"] in {"EMPTY_TEXT", "FAILED"}
