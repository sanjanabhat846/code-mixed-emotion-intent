"""Unit tests for script identification across Indian multilingual scripts and emojis."""

import pytest
from preprocessing.script_detector import Script, ScriptDetector


def test_native_kannada_script_detection():
    detector = ScriptDetector()
    assert detector.detect_char_script("ಕ") == Script.KANNADA
    assert detector.detect_char_script("ಾ") == Script.KANNADA  # Matra
    assert detector.detect_char_script("್") == Script.KANNADA  # Virama
    assert detector.detect_token_script("ಧನ್ಯವಾದಗಳು") == Script.KANNADA
    assert detector.detect_token_script("ಮಾಡಬೇಕು") == Script.KANNADA


def test_native_devanagari_script_detection():
    detector = ScriptDetector()
    assert detector.detect_char_script("क") == Script.DEVANAGARI
    assert detector.detect_char_script("ा") == Script.DEVANAGARI  # Matra
    assert detector.detect_char_script("्") == Script.DEVANAGARI  # Halant
    assert detector.detect_token_script("शुक्रिया") == Script.DEVANAGARI
    assert detector.detect_token_script("नमस्ते") == Script.DEVANAGARI


def test_latin_script_detection():
    detector = ScriptDetector()
    assert detector.detect_char_script("a") == Script.LATIN
    assert detector.detect_char_script("Z") == Script.LATIN
    assert detector.detect_token_script("chennagide") == Script.LATIN
    assert detector.detect_token_script("shukriya") == Script.LATIN
    assert detector.detect_token_script("college") == Script.LATIN


def test_other_indic_scripts():
    detector = ScriptDetector()
    assert detector.detect_token_script("நன்றி") == Script.TAMIL
    assert detector.detect_token_script("ధన్యవాదాలు") == Script.TELUGU
    assert detector.detect_token_script("നന്ദി") == Script.MALAYALAM
    assert detector.detect_token_script("ধন্যবাদ") == Script.BENGALI


def test_emojis_and_emoticons_detection():
    detector = ScriptDetector()
    assert detector.detect_token_script("🎉") == Script.EMOJI
    assert detector.detect_token_script("😊") == Script.EMOJI
    assert detector.detect_token_script("👨‍💻") == Script.EMOJI
    assert detector.detect_token_script(":)") == Script.EMOJI
    assert detector.detect_token_script("<3") == Script.EMOJI


def test_punctuation_and_common_digits():
    detector = ScriptDetector()
    assert detector.detect_char_script("1") == Script.COMMON
    assert detector.detect_char_script("?") == Script.COMMON
    assert detector.detect_token_script("12345") == Script.COMMON
    assert detector.detect_token_script("!!") == Script.COMMON
    assert detector.detect_token_script("...") == Script.COMMON


def test_mixed_script_detection():
    detector = ScriptDetector()
    assert detector.detect_token_script("guru123") == Script.LATIN  # Alpha is Latin, digits COMMON
    assert detector.detect_token_script("guruಕನ್ನಡ") == Script.MIXED


def test_text_script_distribution():
    detector = ScriptDetector()
    text = "Ivattu ತುಂಬಾ happy aagide! 🎉"
    dist = detector.detect_text_distribution(text)
    assert Script.LATIN.value in dist
    assert Script.KANNADA.value in dist
    assert Script.EMOJI.value in dist
    assert Script.COMMON.value in dist
    assert sum(dist.values()) == pytest.approx(1.0, abs=0.01)
