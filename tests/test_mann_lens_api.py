"""Unit and integration tests for the Mann Lens FastAPI /analyze endpoint contract."""

from __future__ import annotations

from api.server import (
    CANONICAL_EMOTIONS,
    AnalyzeRequest,
    TranslateRequest,
    analyze,
    health,
    translate_endpoint,
)
from preprocessing.pipeline import PreprocessingPipeline
from preprocessing.translator import CodeMixedTranslator


def test_health_endpoint():
    res = health()
    assert res["status"] == "ok"
    assert res["supported_emotions"] == CANONICAL_EMOTIONS
    assert "is_neural_model_loaded" in res


def test_analyze_contract_unseen_kannada_english():
    req = AnalyzeRequest(
        text="nanu matte college ge hogtini 😭",
        language_pair="auto",
    )
    data = analyze(req)

    assert data["original_text"] == req.text
    assert data["language_pair"] == "Kannada + English"
    assert isinstance(data["cmi"], float) and 0.0 <= data["cmi"] <= 1.0
    assert isinstance(data["cmi_percent"], float)
    assert isinstance(data["switch_points"], int) and data["switch_points"] >= 2

    tok_map = {t["text"]: t for t in data["tokens"]}
    assert tok_map["nanu"]["lang"] == "KN"
    assert tok_map["matte"]["lang"] == "KN"
    assert tok_map["college"]["lang"] == "EN"
    assert tok_map["ge"]["lang"] == "KN"
    assert tok_map["hogtini"]["lang"] == "KN"
    assert tok_map["😭"]["lang"] == "EMOJI"

    # Verify per-token fields
    for tok in data["tokens"]:
        assert {"text", "normalized", "lang", "confidence", "probabilities", "native", "method", "uncertain"}.issubset(tok.keys())

    # Honest multi-tier check:
    # - Tier 1 (neural checkpoint) or Tier 2 (classical TFIDFBaseline) provides real 6-class emotions, intent, and attribution
    # - Only if neither checkpoint exists should emotions/intent/explainability report unavailable
    if data["model_info"]["is_neural_model_loaded"] or data["model_info"].get("is_baseline_model_loaded"):
        assert set(data["emotions"].keys()) == set(CANONICAL_EMOTIONS)
        assert "surprise" not in data["emotions"]
        assert data["primary_emotion"] in CANONICAL_EMOTIONS
        assert isinstance(data["intent"]["confidence"], float)
        assert data["explainability"]["available"] is True
        assert any((tok["importance"] or 0.0) > 0 for tok in data["tokens"])
    else:
        assert data["emotions"] is None
        assert data["intent"] is None
        assert data["explainability"]["available"] is False

    assert isinstance(data["emoji"], list) and data["emoji"][0]["char"] == "😭"


def test_analyze_empty_input():
    data = analyze(AnalyzeRequest(text="   "))
    assert data["tokens"] == []
    assert data["cmi"] == 0.0
    assert data["emotions"] is None
    assert data["intent"] is None
    assert data["translation"] is None


def test_analyze_and_translate_single_language():
    mixed = "nanu alli hogtini but mai dekhta huu"
    res = analyze(AnalyzeRequest(text=mixed, translate_to="hi"))
    assert res["translation"] is not None
    assert res["translation"]["target_language"] == "hi"
    assert res["translation"]["translated_text"]
    # Should produce Hindi Devanagari output with zero untranslated 'hogtini' or 'dekhta'
    hi_txt = res["translation"]["translated_text"].lower()
    assert "hogtini" not in hi_txt and "dekhta" not in hi_txt

    for code in ("en", "hi", "kn"):
        t_res = translate_endpoint(TranslateRequest(text=mixed, target_language=code))
        assert t_res["target_language"] == code
        assert t_res["translated_text"]


def test_code_mixed_translator_offline_unit():
    tr = CodeMixedTranslator(pipeline=PreprocessingPipeline(), enable_online=False)
    mixed = "nanu alli hogtini but mai dekhta huu"

    en_out = tr.translate(mixed, "en")
    hi_out = tr.translate(mixed, "hi")
    kn_out = tr.translate(mixed, "kn")

    assert en_out["translated_text"] == "I will go there but I am watching"
    assert "मैं" in hi_out["translated_text"] and "हूँ" in hi_out["translated_text"]
    assert "ನಾನು" in kn_out["translated_text"] and "ಹೋಗುತ್ತೇನೆ" in kn_out["translated_text"]

    # Check SOV adverbial reorder on "nanu matte hogtini so lets see"
    natural = tr.translate("nanu matte hogtini so lets see", "en")
    assert natural["translated_text"] == "I will go again so let's see"
    natural_hi = tr.translate("nanu matte hogtini so lets see", "hi")
    assert "फिर से जाऊँगा" in natural_hi["translated_text"]
    natural_kn = tr.translate("nanu matte hogtini so lets see", "kn")
    assert "ಮತ್ತೆ ಹೋಗುತ್ತೇನೆ" in natural_kn["translated_text"]

    # Check morphological elongation collapse + case postposition + WH-inversion
    typo_sent = tr.translate("hey nanu hogta idddini college ige tum kaise ho", "en")
    assert typo_sent["translated_text"] == "Hey, I am going to college. How are you?"

    # Check unseen noun+suffix + 3rd person WH inversion
    unseen_sent = tr.translate("bhai kal office alli meeting ide woh kahan hai", "en")
    assert unseen_sent["translated_text"] == "Brother tomorrow there is a meeting in office. Where is he/she?"
