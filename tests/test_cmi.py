"""Unit tests for Code-Mixing Index (CMI) and script distribution calculation."""

import pytest
from data_validation.cmi_calculator import CodeMixingIndexCalculator


def test_monolingual_cmi_is_zero():
    calc = CodeMixingIndexCalculator()
    # 4 Kannada tokens, 0 English tokens
    token_tags = [
        {"token": "ivattu", "tag": "KN"},
        {"token": "kelsa", "tag": "KN"},
        {"token": "tumba", "tag": "KN"},
        {"token": "ide", "tag": "KN"},
    ]
    metrics = calc.calculate_cmi(token_tags, lang1_tag="KN", lang2_tag="EN")
    assert metrics.cmi_score == 0.0
    assert metrics.dominant_language == "KN"
    assert metrics.is_code_mixed is False


def test_balanced_code_mixed_cmi():
    calc = CodeMixingIndexCalculator()
    # 2 Hindi tokens, 2 English tokens
    token_tags = [
        {"token": "bhai", "tag": "HI"},
        {"token": "please", "tag": "EN"},
        {"token": "help", "tag": "EN"},
        {"token": "karo", "tag": "HI"},
    ]
    metrics = calc.calculate_cmi(token_tags, lang1_tag="HI", lang2_tag="EN")
    # CMI = 100 * (1 - max(2, 2)/4) = 100 * (1 - 0.5) = 50.0
    assert metrics.cmi_score == 50.0
    assert metrics.is_code_mixed is True
    assert metrics.dominant_language == "BALANCED"


def test_independent_tokens_handling():
    calc = CodeMixingIndexCalculator()
    # 1 Kannada, 1 English, 2 independent tokens (emoji and punctuation)
    token_tags = [
        {"token": "super", "tag": "EN"},
        {"token": "guru", "tag": "KN"},
        {"token": "!", "tag": "OTHER"},
        {"token": "🎉", "tag": "EMOJI"},
    ]
    metrics = calc.calculate_cmi(token_tags, lang1_tag="KN", lang2_tag="EN")
    # total=4, independent=2, dependent=2, max(1,1)=1 -> CMI = 100 * (1 - 1/2) = 50.0
    assert metrics.total_tokens == 4
    assert metrics.language_independent_tokens == 2
    assert metrics.language_dependent_tokens == 2
    assert metrics.cmi_score == 50.0
    assert metrics.is_code_mixed is True


def test_empty_or_only_symbols_cmi():
    calc = CodeMixingIndexCalculator()
    token_tags = [
        {"token": "...", "tag": "OTHER"},
        {"token": "!!!", "tag": "OTHER"},
    ]
    metrics = calc.calculate_cmi(token_tags, lang1_tag="KN", lang2_tag="EN")
    assert metrics.cmi_score == 0.0
    assert metrics.language_dependent_tokens == 0
    assert metrics.is_code_mixed is False


def test_script_distribution():
    calc = CodeMixingIndexCalculator()
    token_tags = [
        {"token": "ತುಂಬಾ", "tag": "KN"},
        {"token": "happy", "tag": "EN"},
    ]
    metrics = calc.calculate_cmi(token_tags, lang1_tag="KN", lang2_tag="EN")
    assert metrics.script_distribution["Kannada"] == 0.5
    assert metrics.script_distribution["Latin"] == 0.5
