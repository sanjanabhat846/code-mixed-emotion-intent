"""Unit tests for duplicate and near-duplicate detection."""

import pytest
from data_validation.duplicate_detector import DuplicateDetector


def test_exact_duplicate_detection():
    detector = DuplicateDetector()
    records = [
        {"message_id": "1", "original_text": "Ivattu exam result banta!"},
        {"message_id": "2", "original_text": "Naale meeting ide."},
        {"message_id": "3", "original_text": "ivattu exam result banta! "},  # exact match ignoring case/spaces
    ]

    clusters = detector.find_exact_duplicates(records)
    assert len(clusters) == 1
    matched_indices = list(clusters.values())[0]
    assert matched_indices == [0, 2]


def test_near_duplicate_detection():
    detector = DuplicateDetector(near_duplicate_threshold=0.80)
    text1 = "please help me solve this coding error guru"
    text2 = "please help me solve this coding error guru!"  # minor punctuation difference
    text3 = "completely different weather today in bangalore"

    records = [
        {"message_id": "1", "original_text": text1},
        {"message_id": "2", "original_text": text2},
        {"message_id": "3", "original_text": text3},
    ]

    near_dups = detector.find_near_duplicates(records)
    assert len(near_dups) == 1
    idx1, idx2, sim = near_dups[0]
    assert (idx1, idx2) == (0, 1)
    assert sim >= 0.80


def test_flag_duplicates_preserves_all_records():
    detector = DuplicateDetector()
    records = [
        {"message_id": "1", "original_text": "Same text here", "quality_flags": []},
        {"message_id": "2", "original_text": "Same text here", "quality_flags": []},
        {"message_id": "3", "original_text": "Different text", "quality_flags": []},
    ]

    annotated = detector.flag_duplicates(records)
    assert len(annotated) == 3
    # Check flags
    assert "HAS_EXACT_DUPLICATES" in annotated[0]["quality_flags"]
    assert any("EXACT_DUPLICATE_OF_RECORD_0" in f for f in annotated[1]["quality_flags"])
    assert len(annotated[2]["quality_flags"]) == 0
