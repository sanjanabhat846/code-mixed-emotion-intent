"""Unit tests for token-level language identification, context disambiguation, and confidence scoring."""

import pytest
from preprocessing.language_identifier import LanguageIdentifier
from preprocessing.tokenization import CodeMixedTokenizer


@pytest.fixture
def tokenizer_and_lid():
    return CodeMixedTokenizer(), LanguageIdentifier()


def test_native_script_language_identification(tokenizer_and_lid):
    tok, lid = tokenizer_and_lid

    # Native Kannada
    kn_text = "ಇವತ್ತು class ide"
    spans = tok.tokenize(kn_text)
    tagged = lid.tag_tokens(spans, language_pair_hint="kannada_english")
    tag_map = {s.normalized_token: s.language_tag for s in tagged}
    assert tag_map["ಇವತ್ತು"] == "KN"
    assert tag_map["class"] == "EN"
    assert tag_map["ide"] == "KN"

    # Native Devanagari Hindi
    hi_text = "आज college जाना है"
    spans_hi = tok.tokenize(hi_text)
    tagged_hi = lid.tag_tokens(spans_hi, language_pair_hint="hindi_english")
    tag_map_hi = {s.normalized_token: s.language_tag for s in tagged_hi}
    assert tag_map_hi["आज"] == "HI"
    assert tag_map_hi["college"] == "EN"
    assert tag_map_hi["जाना"] == "HI"
    assert tag_map_hi["है"] == "HI"


def test_romanized_kannada_identification(tokenizer_and_lid):
    tok, lid = tokenizer_and_lid
    text = "nanu college ge hogtini 😊"
    spans = tok.tokenize(text)
    tagged = lid.tag_tokens(spans, language_pair_hint="kannada_english")

    tag_map = {s.normalized_token: s.language_tag for s in tagged}
    assert tag_map["nanu"] == "KN"
    assert tag_map["college"] == "EN"
    assert tag_map["ge"] == "KN"
    assert tag_map["hogtini"] == "KN"
    assert tag_map["😊"] == "EMOJI"


def test_romanized_kannada_locative(tokenizer_and_lid):
    tok, lid = tokenizer_and_lid
    text = "naan office alli iddini"
    spans = tok.tokenize(text)
    tagged = lid.tag_tokens(spans, language_pair_hint="kannada_english")

    tag_map = {s.normalized_token: s.language_tag for s in tagged}
    assert tag_map["naan"] == "KN"
    assert tag_map["office"] == "EN"
    assert tag_map["alli"] == "KN"
    assert tag_map["iddini"] == "KN"


def test_romanized_hindi_identification(tokenizer_and_lid):
    tok, lid = tokenizer_and_lid
    text = "mujhe college jaana hai"
    spans = tok.tokenize(text)
    tagged = lid.tag_tokens(spans, language_pair_hint="hindi_english")

    tag_map = {s.normalized_token: s.language_tag for s in tagged}
    assert tag_map["mujhe"] == "HI"
    assert tag_map["college"] == "EN"
    assert tag_map["jaana"] == "HI"
    assert tag_map["hai"] == "HI"


def test_context_aware_code_switch_disambiguation(tokenizer_and_lid):
    tok, lid = tokenizer_and_lid
    text = "I am tumse talking"
    spans = tok.tokenize(text)
    tagged = lid.tag_tokens(spans, language_pair_hint="hindi_english")

    tag_map = {s.normalized_token: s.language_tag for s in tagged}
    assert tag_map["I"] == "EN"
    assert tag_map["am"] == "EN"
    assert tag_map["tumse"] == "HI"
    assert tag_map["talking"] == "EN"


def test_cross_lingual_homograph_disambiguation(tokenizer_and_lid):
    tok, lid = tokenizer_and_lid
    text = "kal meeting ide"
    spans = tok.tokenize(text)
    tagged = lid.tag_tokens(spans, language_pair_hint="kannada_english")

    tag_map = {s.normalized_token: s.language_tag for s in tagged}
    assert tag_map["kal"] == "KN"
    assert tag_map["meeting"] == "EN"
    assert tag_map["ide"] == "KN"


def test_confidence_scores_and_thresholding(tokenizer_and_lid):
    tok, lid = tokenizer_and_lid
    text = "dhanyavada guru! #blessed 123"
    spans = tok.tokenize(text)
    tagged = lid.tag_tokens(spans, language_pair_hint="kannada_english")

    for s in tagged:
        assert 0.0 <= s.language_confidence <= 1.0
        assert s.identification_method != "unassigned"


def test_deterministic_predictions(tokenizer_and_lid):
    tok, lid = tokenizer_and_lid
    text = "nanu college ge hogtini"
    spans1 = tok.tokenize(text)
    tagged1 = lid.tag_tokens(spans1, language_pair_hint="kannada_english")

    spans2 = tok.tokenize(text)
    tagged2 = lid.tag_tokens(spans2, language_pair_hint="kannada_english")

    for s1, s2 in zip(tagged1, tagged2):
        assert s1.language_tag == s2.language_tag
        assert s1.language_confidence == s2.language_confidence
