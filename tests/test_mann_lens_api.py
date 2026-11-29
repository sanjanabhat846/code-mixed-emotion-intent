"""Unit and integration tests for the Mann Lens FastAPI /analyze endpoint contract."""

from __future__ import annotations

from api.server import CANONICAL_EMOTIONS, AnalyzeRequest, analyze, health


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

    # Honest provenance check: when no neural checkpoint is loaded, emotions/intent/IG are explicitly unavailable (not fabricated)
    if not data["model_info"]["is_neural_model_loaded"]:
        assert data["emotions"] is None
        assert data["intent"] is None
        assert data["explainability"]["available"] is False
    else:
        assert set(data["emotions"].keys()) == set(CANONICAL_EMOTIONS)
        assert "surprise" not in data["emotions"]
        assert data["explainability"]["available"] is True

    assert isinstance(data["emoji"], list) and data["emoji"][0]["char"] == "😭"


def test_analyze_empty_input():
    data = analyze(AnalyzeRequest(text="   "))
    assert data["tokens"] == []
    assert data["cmi"] == 0.0
    assert data["emotions"] is None
    assert data["intent"] is None
