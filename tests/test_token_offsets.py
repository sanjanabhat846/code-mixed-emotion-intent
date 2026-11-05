"""Unit tests for tokenization character offsets, Unicode alignment, and boundary tracking."""

import pytest
from preprocessing.pipeline import PreprocessingPipeline
from preprocessing.tokenization import CodeMixedTokenizer


def test_token_offset_boundary_invariant():
    tokenizer = CodeMixedTokenizer()
    text = "Ivattu exam banta! 🎉 Super happy guru! 123 @user #life"
    spans = tokenizer.tokenize(text)

    assert len(spans) > 0
    # Strict start-inclusive, end-exclusive invariant verification:
    # text[start_offset:end_offset] == normalized_token
    for span in spans:
        extracted = text[span.start_offset : span.end_offset]
        assert extracted == span.normalized_token
        assert span.start_offset < span.end_offset


def test_token_offsets_monotonicity():
    tokenizer = CodeMixedTokenizer()
    text = "nanu college ge hogtini 😊"
    spans = tokenizer.tokenize(text)

    prev_end = 0
    for span in spans:
        assert span.start_offset >= prev_end
        prev_end = span.end_offset


def test_original_text_alignment_tracing():
    pipeline = PreprocessingPipeline()
    raw = "En   maadbeku   gottilla,   plzzzzz help madi! 🎉"
    result = pipeline.process(raw, language_pair="kannada_english")

    assert result.original_text == raw
    assert len(result.tokens) > 0

    # Verify that aligned tokens trace back to valid substrings in original text
    for tok in result.tokens:
        orig_s = tok["original_start_offset"]
        orig_e = tok["original_end_offset"]
        if orig_s is not None and orig_e is not None:
            assert orig_s < orig_e
            assert raw[orig_s:orig_e].strip().lower() in {
                tok["original_token"].lower(),
                tok["normalized_token"].lower(),
                "maadbeku",
                "plzzzzz",
                "!",
                "🎉",
            }


def test_grapheme_and_combining_mark_offsets():
    pipeline = PreprocessingPipeline()
    # Kannada sentence with combining marks and viramas
    raw = "ನಾನು ಕಾಲೇಜಿಗೆ ಹೋಗ್ತೀನಿ"
    result = pipeline.process(raw, language_pair="kannada_english")

    for tok in result.tokens:
        orig_s = tok["original_start_offset"]
        orig_e = tok["original_end_offset"]
        if orig_s is not None and orig_e is not None:
            assert raw[orig_s:orig_e] == tok["normalized_token"]


def test_emoticon_and_emoji_offsets():
    tokenizer = CodeMixedTokenizer()
    text = "Great news :) feeling awesome <3 🎉"
    spans = tokenizer.tokenize(text)

    tokens = [s.normalized_token for s in spans]
    assert ":)" in tokens
    assert "<3" in tokens
    assert "🎉" in tokens

    for s in spans:
        if s.normalized_token in {":)", "<3", "🎉"}:
            assert s.token_type in {"EMOJI", "EMOTICON"}
            assert text[s.start_offset : s.end_offset] == s.normalized_token
