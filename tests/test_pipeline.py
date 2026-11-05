"""Integration tests for the complete preprocessing pipeline."""

import pytest
from preprocessing.pipeline import PreprocessingPipeline


def test_pipeline_kannada_english():
    pipeline = PreprocessingPipeline()
    raw_text = "En maadbeku gottagtha illa, please help madi guru. 🎉"
    result = pipeline.process(raw_text=raw_text, language_pair="kannada_english")

    assert result.original_text == raw_text
    assert "madbeku" in result.normalized_text
    assert "maadbeku" in result.spelling_replacements
    assert len(result.emojis_detected) == 1
    assert result.emojis_detected[0]["emoji"] == "🎉"

    # Verify token-level language identification tags
    tags = [t["tag"] for t in result.token_tags]
    assert "KN" in tags
    assert "EN" in tags
    assert "EMOJI" in tags


def test_pipeline_hindi_english():
    pipeline = PreprocessingPipeline()
    raw_text = "Traffic itna worst hai, roz 2 ghante phas ke dimag fat jata hai! 😡"
    result = pipeline.process(raw_text=raw_text, language_pair="hindi_english")

    assert result.original_text == raw_text
    assert "traffic" in result.normalized_text
    assert len(result.emojis_detected) == 1
    assert result.emojis_detected[0]["emoji"] == "😡"

    tags = [t["tag"] for t in result.token_tags]
    assert "HI" in tags
    assert "EN" in tags
    assert "EMOJI" in tags


def test_process_record_immutability():
    pipeline = PreprocessingPipeline()
    raw_record = {
        "message_id": "test_immut_01",
        "original_text": "Ivattu exam banta! 🎉 Super happy guru!",
        "normalized_text": "",
        "language_pair": "kannada_english",
        "source": "synthetic_fixture",
        "source_dataset": "test",
        "is_synthetic": True,
        "collection_date": "2026-11-05",
        "consent_status": "SYNTHETIC_FIXTURE",
        "emotion_labels": ["JOY"],
        "intent_label": "GRATITUDE",
        "token_language_tags": [],
        "annotation_status": "VERIFIED",
        "annotator_ids": ["ann_01"],
        "quality_flags": [],
    }

    processed_record = pipeline.process_record(raw_record)

    # original_text MUST be preserved unchanged
    assert processed_record["original_text"] == raw_record["original_text"]
    assert processed_record["normalized_text"] != ""
    assert len(processed_record["token_language_tags"]) > 0
    assert "CONTAINS_EMOJI" in processed_record["quality_flags"]
