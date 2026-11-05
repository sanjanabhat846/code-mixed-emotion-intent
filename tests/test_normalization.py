"""Unit tests for text normalization and spelling variation modules."""

import pytest
from preprocessing.normalization import TextNormalizer, NormalizationConfig
from preprocessing.spelling_variants import SpellingVariantHandler


def test_unicode_and_whitespace_normalization():
    normalizer = TextNormalizer()
    text = "  Hello \u00A0 world \t!   "  # Non-breaking space and extra spaces
    result = normalizer.normalize(text)
    assert result == "hello world !"


def test_repeated_characters_reduction():
    # max_repeated_chars=2 should compress 3+ repeats down to 2, retaining emotional valence
    normalizer = TextNormalizer(NormalizationConfig(max_repeated_chars=2))
    raw = "sooooooo goooood plzzzzz"
    normalized = normalizer.normalize(raw)
    assert normalized == "soo good plzz"


def test_punctuation_standardization():
    normalizer = TextNormalizer(NormalizationConfig(normalize_punctuation=True))
    raw = "What is happening???? Are you serious!!!!!! ‘yes’"
    normalized = normalizer.normalize(raw)
    assert "??" in normalized
    assert "!!" in normalized
    assert "?????" not in normalized
    assert "!!!!!!" not in normalized
    assert "'" in normalized


def test_indic_script_preservation_under_normalization():
    normalizer = TextNormalizer()
    kn_text = "ತುಂಬಾ   ಧನ್ಯವಾದಗಳು guru!!!"
    normalized = normalizer.normalize(kn_text)
    assert "ತುಂಬಾ ಧನ್ಯವಾದಗಳು guru!!" in normalized

    hi_text = "बहुत   शुक्रिया bhai!!!"
    normalized_hi = normalizer.normalize(hi_text)
    assert "बहुत शुक्रिया bhai!!" in normalized_hi


def test_kannada_spelling_variants():
    handler = SpellingVariantHandler()
    token, replaced = handler.canonicalize_token("maadbeku", language_hint="kn")
    assert replaced is True
    assert token == "madbeku"

    token, replaced = handler.canonicalize_token("aithu", language_hint="kn")
    assert replaced is True
    assert token == "aaytu"

    token, replaced = handler.canonicalize_token("thumba", language_hint="kn")
    assert replaced is True
    assert token == "tumba"


def test_hindi_spelling_variants():
    handler = SpellingVariantHandler()
    token, replaced = handler.canonicalize_token("nahi", language_hint="hi")
    assert replaced is True
    assert token == "nahin"

    token, replaced = handler.canonicalize_token("bohot", language_hint="hi")
    assert replaced is True
    assert token == "bahut"

    token, replaced = handler.canonicalize_token("kro", language_hint="hi")
    assert replaced is True
    assert token == "karo"


def test_sentence_spelling_normalization():
    handler = SpellingVariantHandler()
    text = "en maadbeku gottilla, bohot tension aagide"
    normalized, replacements = handler.normalize_text_variants(text)
    assert "madbeku" in normalized
    assert "bahut" in normalized
    assert "maadbeku" in replacements
    assert "bohot" in replacements
