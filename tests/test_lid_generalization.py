"""Dedicated Generalized Code-Mixed Language Identification Test Suite.

Tests:
  - Kannada-English, Hindi-English, English, and Code-mixed / Ambiguous suites
  - True OOV generalization when target Romanized words are excluded from lexicons/training
  - Spelling and typographical variations
  - Native Indic vs Romanized scripts
  - Emoji-only, very short, and long multi-clause utterances
  - Calibrated uncertainty on ambiguous or out-of-distribution tokens
"""

from __future__ import annotations

import pytest

from preprocessing.language_identifier import LanguageIdentifier
from preprocessing.tokenization import CodeMixedTokenizer


@pytest.fixture(scope="module")
def tokenizer() -> CodeMixedTokenizer:
    return CodeMixedTokenizer()


@pytest.fixture(scope="module")
def lid_full() -> LanguageIdentifier:
    return LanguageIdentifier(confidence_threshold=0.65)


@pytest.fixture(scope="module")
def lid_oov() -> LanguageIdentifier:
    """Identifier with target test words removed from lexicons & char-model training."""
    return LanguageIdentifier(
        confidence_threshold=0.65,
        exclude_training_words={
            "KN": {
                "matte", "hogtini", "ivattu", "ide", "naale", "barthini",
                "swalpa", "maadi", "nanage", "gothilla", "avanu", "manege",
                "hodanu", "chennagide", "tumba", "hogbeku", "sari",
            },
            "HI": {
                "jaana", "hai", "kaha", "thoda", "karo", "samajh", "nahi",
                "aaya", "bahut", "accha", "ghar", "raha", "hoon", "baad", "karna",
            },
        },
    )


def _tag_map(lid: LanguageIdentifier, tok: CodeMixedTokenizer, text: str, hint: str | None = None):
    spans = tok.tokenize(text)
    tagged = lid.tag_tokens(spans, language_pair_hint=hint)
    return {s.normalized_token: s for s in tagged}


@pytest.mark.parametrize(
    "sentence,expected",
    [
        ("nanu matte college ge hogtini", {"nanu": "KN", "matte": "KN", "college": "EN", "ge": "KN", "hogtini": "KN"}),
        ("ivattu class ide", {"ivattu": "KN", "class": "EN", "ide": "KN"}),
        ("naale barthini", {"naale": "KN", "barthini": "KN"}),
        ("swalpa wait maadi", {"swalpa": "KN", "wait": "EN", "maadi": "KN"}),
        ("nanage gothilla", {"nanage": "KN", "gothilla": "KN"}),
        ("avanu manege hodanu", {"avanu": "KN", "manege": "KN", "hodanu": "KN"}),
        ("chennagide", {"chennagide": "KN"}),
        ("tumba chennagide", {"tumba": "KN", "chennagide": "KN"}),
    ],
)
def test_kannada_english_cases(lid_full, tokenizer, sentence, expected):
    tmap = _tag_map(lid_full, tokenizer, sentence, hint="kannada_english")
    for word, tag in expected.items():
        assert tmap[word].language_tag == tag, f"{word} in '{sentence}' -> {tmap[word].language_tag}"


@pytest.mark.parametrize(
    "sentence,expected",
    [
        ("mujhe kal jaana hai", {"mujhe": "HI", "kal": "HI", "jaana": "HI", "hai": "HI"}),
        ("tum kaha ho", {"tum": "HI", "kaha": "HI", "ho": "HI"}),
        ("thoda wait karo", {"thoda": "HI", "wait": "EN", "karo": "HI"}),
        ("mujhe samajh nahi aaya", {"mujhe": "HI", "samajh": "HI", "nahi": "HI", "aaya": "HI"}),
        ("bahut accha hai", {"bahut": "HI", "accha": "HI", "hai": "HI"}),
        ("main ghar ja raha hoon", {"main": "HI", "ghar": "HI", "ja": "HI", "raha": "HI", "hoon": "HI"}),
    ],
)
def test_hindi_english_cases(lid_full, tokenizer, sentence, expected):
    tmap = _tag_map(lid_full, tokenizer, sentence, hint="hindi_english")
    for word, tag in expected.items():
        assert tmap[word].language_tag == tag, f"{word} in '{sentence}' -> {tmap[word].language_tag}"


@pytest.mark.parametrize(
    "sentence,words",
    [
        ("I will attend the meeting.", ["I", "will", "attend", "the", "meeting"]),
        ("Please send the assignment.", ["Please", "send", "the", "assignment"]),
        ("The weather is beautiful today.", ["The", "weather", "is", "beautiful", "today"]),
    ],
)
def test_english_sentences(lid_full, tokenizer, sentence, words):
    tmap = _tag_map(lid_full, tokenizer, sentence, hint=None)
    for w in words:
        assert tmap[w].language_tag == "EN", f"{w} in '{sentence}' -> {tmap[w].language_tag}"


def test_codemixed_and_ambiguous_cases(lid_full, tokenizer):
    # "I am matte busy today." — matte is a KN insertion in an EN frame
    m1 = _tag_map(lid_full, tokenizer, "I am matte busy today.", hint=None)
    assert m1["I"].language_tag == "EN"
    assert m1["am"].language_tag == "EN"
    assert m1["matte"].language_tag == "KN"
    assert m1["busy"].language_tag == "EN"

    m2 = _tag_map(lid_full, tokenizer, "kal meeting ide.", hint="kannada_english")
    assert m2["kal"].language_tag == "KN"
    assert m2["meeting"].language_tag == "EN"
    assert m2["ide"].language_tag == "KN"

    m3 = _tag_map(lid_full, tokenizer, "office ge hogbeku.", hint=None)
    assert m3["office"].language_tag == "EN"
    assert m3["ge"].language_tag == "KN"
    assert m3["hogbeku"].language_tag == "KN"

    m4 = _tag_map(lid_full, tokenizer, "meeting ke baad call karna.", hint=None)
    assert m4["meeting"].language_tag == "EN"
    assert m4["ke"].language_tag == "HI"
    assert m4["call"].language_tag == "EN"
    assert m4["karna"].language_tag == "HI"

    m5 = _tag_map(lid_full, tokenizer, "okay, sari.", hint="kannada_english")
    assert m5["okay"].language_tag == "EN"
    assert m5["sari"].language_tag == "KN"


def test_emojis_and_short_utterances(lid_full, tokenizer):
    m1 = _tag_map(lid_full, tokenizer, "haha 😂", hint=None)
    assert m1["😂"].language_tag == "EMOJI"

    m2 = _tag_map(lid_full, tokenizer, "😊", hint=None)
    assert m2["😊"].language_tag == "EMOJI"

    spans3 = lid_full.tag_tokens(tokenizer.tokenize("🔥🔥"), language_pair_hint=None)
    assert all(s.language_tag == "EMOJI" for s in spans3)


def test_unseen_oov_generalization_without_lexicons(lid_oov, tokenizer):
    """Verify unseen/excluded words (matte, hogtini, barthini, chennagide, samajh, karna) generalize."""
    kn_spans = _tag_map(lid_oov, tokenizer, "nanu matte college ge hogtini", hint=None)
    assert kn_spans["matte"].language_tag == "KN"
    assert kn_spans["hogtini"].language_tag == "KN"
    assert kn_spans["college"].language_tag == "EN"

    kn2 = _tag_map(lid_oov, tokenizer, "naale barthini tumba chennagide", hint="kannada_english")
    assert kn2["barthini"].language_tag == "KN"
    assert kn2["chennagide"].language_tag == "KN"

    # Unseen inflected Kannada forms never present in any lexicon
    kn_inflected = _tag_map(lid_oov, tokenizer, "naanu project maadthidini barbekaagittu", hint=None)
    assert kn_inflected["maadthidini"].language_tag == "KN"
    assert kn_inflected["barbekaagittu"].language_tag == "KN"
    assert kn_inflected["project"].language_tag == "EN"

    # Unseen inflected Hindi forms
    hi_inflected = _tag_map(lid_oov, tokenizer, "main assignment samjhaunga aur likhunga", hint=None)
    assert hi_inflected["samjhaunga"].language_tag == "HI"
    assert hi_inflected["likhunga"].language_tag == "HI"
    assert hi_inflected["assignment"].language_tag == "EN"


def test_spelling_and_typo_variations(lid_full, tokenizer):
    m = _tag_map(lid_full, tokenizer, "naaaanu maaaadbeku gothagthilla pleaseee", hint="kannada_english")
    assert m["naaaanu"].language_tag == "KN"
    assert m["maaaadbeku"].language_tag == "KN"
    assert m["gothagthilla"].language_tag == "KN"
    assert m["pleaseee"].language_tag == "EN"


def test_native_and_long_mixed_sentence(lid_full, tokenizer):
    long_text = (
        "ನಾನು ಬೆಳಗ್ಗೆಯಿಂದ trying to finish this deployment, aadre server crash agtha ide "
        "aur mujhe bilkul samajh nahi aa raha why the pipeline keeps failing today!"
    )
    spans = lid_full.tag_tokens(tokenizer.tokenize(long_text), language_pair_hint=None)
    tags = {s.normalized_token: s.language_tag for s in spans}
    assert tags["ನಾನು"] == "KN"
    assert tags["deployment"] == "EN"
    assert tags["agtha"] == "KN"
    assert tags["samajh"] == "HI"
    assert tags["failing"] == "EN"


def test_uncertain_out_of_distribution_token_flags_review(lid_full, tokenizer):
    spans = lid_full.tag_tokens(tokenizer.tokenize("xyzqwerty"), language_pair_hint=None)
    assert len(spans) == 1
    assert spans[0].requires_review is True
    assert spans[0].is_ambiguous is True
    assert spans[0].language_confidence < 0.72
