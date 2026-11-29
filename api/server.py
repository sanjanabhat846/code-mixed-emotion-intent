"""
api/server.py
━━━━━━━━━━━━━
FastAPI server exposing POST /analyze and GET /health for Mann Lens.

Strict honesty & provenance separation:
  • Token-level LID, script detection, normalization, emoji metadata, and CMI
    are always computed live using the repository's real PreprocessingPipeline
    (6-layer generalized hybrid LanguageIdentifier) and CodeMixingIndexCalculator.
  • Emotion classification, Intent classification, and Integrated Gradients
    explainability are served from MultiTaskPredictor ONLY when a trained
    checkpoint exists at multitask/checkpoints/best. When no checkpoint is
    present on disk, those fields are returned as unavailable (None) with
    explicit metadata — never fabricated.
  • User input text is never stored or logged.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from advanced.emoji_sarcasm.emoji_encoder import EMOJI_SENTIMENT_MAP
from data_validation.cmi_calculator import CodeMixingIndexCalculator
from preprocessing.pipeline import PreprocessingPipeline
from preprocessing.transliteration import IndicTransliterationInterface

logger = logging.getLogger("mann_lens_api")

app = FastAPI(title="Mann Lens API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"],
)

CANONICAL_EMOTIONS = [
    "anger",
    "fear",
    "joy",
    "neutral",
    "sadness",
    "stress_frustration",
]

_PIPELINE = PreprocessingPipeline(confidence_threshold=0.65)
_CMI_CALC = CodeMixingIndexCalculator()
_TRANSLIT = IndicTransliterationInterface(use_mock_engine=True)

_CKPT_DIR = _ROOT / "multitask" / "checkpoints" / "best"
_PREDICTOR = None
_EXPLAINER = None

if _CKPT_DIR.exists() and (_CKPT_DIR / "multitask_model_config.json").exists():
    try:
        from advanced.explainability.attribution import IntegratedGradientsExplainer
        from multitask.inference.predictor import MultiTaskPredictor

        _PREDICTOR = MultiTaskPredictor(_CKPT_DIR, device="cpu", use_preprocessor=True)
        _EXPLAINER = IntegratedGradientsExplainer(_PREDICTOR.model, num_steps=12)
        logger.info("Loaded MultiTaskPredictor and IntegratedGradientsExplainer from %s", _CKPT_DIR)
    except Exception as exc:
        logger.warning("Could not load MultiTaskPredictor checkpoint (%s)", exc)
        _PREDICTOR = None
        _EXPLAINER = None


class AnalyzeRequest(BaseModel):
    text: str = Field("", max_length=2000)
    language_pair: Optional[str] = Field(
        default=None,
        description="Optional hint: 'kannada_english', 'hindi_english', or 'auto'/None",
    )


def _resolve_language_pair(text: str, requested_pair: Optional[str]) -> tuple[str, str]:
    """Resolve user-supplied or auto-detected language pair using generalized LID."""
    req = (requested_pair or "").strip().lower()
    if req in {"kannada_english", "hindi_english"}:
        return req, req

    # Auto-detect matrix Indic language via hint-free generalized LID
    spans = _PIPELINE.tokenizer.tokenize(text)
    tagged = _PIPELINE.language_identifier.tag_tokens(spans, language_pair_hint=None)
    counts = {"KN": 0, "HI": 0, "EN": 0}
    for s in tagged:
        if s.language_tag in counts:
            counts[s.language_tag] += 1

    if counts["KN"] > counts["HI"]:
        return "kannada_english", "auto"
    if counts["HI"] > counts["KN"]:
        return "hindi_english", "auto"
    return "kannada_english", "auto"


def _format_language_pair_label(tokens: list[dict[str, Any]], hint_pair: str, mode: str) -> str:
    counts = {"KN": 0, "HI": 0, "TA": 0, "TE": 0, "EN": 0}
    for t in tokens:
        lang = t["lang"]
        if lang in counts:
            counts[lang] += 1

    names = {"KN": "Kannada", "HI": "Hindi", "TA": "Tamil", "TE": "Telugu"}
    best_indic = max(["KN", "HI", "TA", "TE"], key=lambda k: counts[k])
    if counts[best_indic] > 0 and counts["EN"] > 0:
        return f"{names[best_indic]} + English"
    if counts[best_indic] > 0:
        return f"{names[best_indic]} (Roman/Native)"
    if counts["EN"] > 0:
        return "English"
    if mode != "auto":
        return "Kannada + English" if "kannada" in hint_pair else "Hindi + English"
    return "Undetermined"


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "lid_engine": "HybridGeneralizedLID",
        "is_neural_model_loaded": _PREDICTOR is not None,
        "checkpoint_path": str(_CKPT_DIR.relative_to(_ROOT)).replace("\\", "/"),
        "supported_emotions": CANONICAL_EMOTIONS,
    }


@app.post("/analyze")
def analyze(req: AnalyzeRequest) -> dict[str, Any]:
    started = time.perf_counter()
    original_text = req.text or ""
    trimmed = original_text.strip()

    if not trimmed:
        return {
            "original_text": original_text,
            "normalized_text": "",
            "emotions": None,
            "primary_emotion": None,
            "secondary_emotion": None,
            "intent": None,
            "tokens": [],
            "language_pair": "Undetermined",
            "cmi": 0.0,
            "cmi_percent": 0.0,
            "switch_points": 0,
            "token_distribution": {"KN": 0, "HI": 0, "EN": 0, "EMOJI": 0, "OTHER": 0},
            "emoji": [],
            "explainability": {
                "available": False,
                "method": "unavailable",
                "source": "none",
                "reason": "Empty input.",
            },
            "model_info": {
                "lid_engine": "HybridGeneralizedLID (6-layer: script + char-ngram LR + morphology + context)",
                "lid_type": "learned_hybrid_preprocessing",
                "emotion_intent_model": "multitask_muril" if _PREDICTOR else "unavailable_no_checkpoint",
                "is_neural_model_loaded": _PREDICTOR is not None,
                "checkpoint_path": str(_CKPT_DIR.relative_to(_ROOT)).replace("\\", "/"),
                "supported_emotions": CANONICAL_EMOTIONS,
            },
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        }

    pair_hint, pair_mode = _resolve_language_pair(trimmed, req.language_pair)
    # Run PreprocessingPipeline; if auto mode, also keep hint=None for neutral token probabilities
    lid_hint = None if pair_mode == "auto" else pair_hint
    proc = _PIPELINE.process(trimmed, language_pair=pair_hint)
    if lid_hint is None:
        # Re-tag without forcing pair prior when user selected Auto
        spans = _PIPELINE.tokenizer.tokenize(proc.normalized_text)
        spans = _PIPELINE.language_identifier.tag_tokens(spans, language_pair_hint=None)
        proc.tokens = [s.to_dict() for s in spans]
        proc.token_tags = _PIPELINE.tokenizer.to_schema_format(spans)

    all_norm_tokens = [t["normalized_token"] for t in proc.tokens]

    # Compute neural predictions & Integrated Gradients ONLY when real checkpoint is loaded
    emotions_out: dict[str, float] | None = None
    primary_emotion: str | None = None
    secondary_emotion: str | None = None
    intent_out: dict[str, Any] | None = None
    explainability_out: dict[str, Any]
    token_importances: list[float | None] = [None] * len(proc.tokens)

    if _PREDICTOR is not None:
        pred = _PREDICTOR.predict(trimmed, language_pair=pair_hint)
        raw_em = pred.get("emotion_scores", {})
        emotions_out = {
            k: round(float(raw_em.get(k.upper(), 0.0)), 4)
            for k in CANONICAL_EMOTIONS
        }
        ranked_em = sorted(emotions_out.items(), key=lambda x: x[1], reverse=True)
        primary_emotion = ranked_em[0][0]
        secondary_emotion = ranked_em[1][0]

        int_conf = round(float(pred.get("intent_confidence", 0.0)), 4)
        intent_out = {
            "label": str(pred.get("intent", "")).lower(),
            "confidence": int_conf,
            "is_uncertain": int_conf < 0.5,
            "threshold": 0.5,
            "source": "actual_model",
        }

        if _EXPLAINER is not None:
            enc = _PREDICTOR.tokenizer(
                proc.normalized_text,
                max_length=_PREDICTOR.model.max_seq_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
                return_offsets_mapping=True,
            )
            sub_scores = _EXPLAINER.explain_tokens(
                enc["input_ids"].to(_PREDICTOR.device),
                enc["attention_mask"].to(_PREDICTOR.device),
                task="intent",
            )
            offsets = enc["offset_mapping"][0].tolist()
            # Aggregate subword attributions back onto preprocessed word spans
            word_scores = []
            for tok in proc.tokens:
                ts, te = tok["start_offset"], tok["end_offset"]
                total_attr = sum(
                    sub_scores[si]
                    for si, (ss, se) in enumerate(offsets)
                    if not (ss == 0 and se == 0) and max(ts, ss) < min(te, se)
                )
                word_scores.append(float(total_attr))
            wsum = sum(word_scores) or 1.0
            token_importances = [round(w / wsum, 4) for w in word_scores]

        explainability_out = {
            "available": True,
            "method": "integrated_gradients",
            "source": "actual_model",
            "note": "Token attributions computed via Integrated Gradients on the loaded MultiTaskModel.",
        }
    else:
        explainability_out = {
            "available": False,
            "method": "unavailable",
            "source": "none",
            "reason": (
                "No trained MultiTaskModel checkpoint found at multitask/checkpoints/best. "
                "Train a model via scripts/train_multitask.py to enable emotion, intent, and Integrated Gradients outputs."
            ),
        }

    # Build enriched token objects with per-class LID probabilities and ambiguity flags
    tokens_out: list[dict[str, Any]] = []
    distribution = {"KN": 0, "HI": 0, "EN": 0, "EMOJI": 0, "OTHER": 0}

    for idx, tok in enumerate(proc.tokens):
        lang = tok["language_tag"]
        if lang in distribution:
            distribution[lang] += 1
        else:
            distribution["OTHER"] += 1

        pred_detail = _PIPELINE.language_identifier.identify_token(
            tok["normalized_token"],
            token_index=idx,
            all_tokens=all_norm_tokens,
            language_pair_hint=lid_hint,
        )

        # Native script representation (preserve if already native, else transliteration lookup if available)
        native_form = tok["original_token"]
        if tok.get("script") not in {"KANNADA", "DEVANAGARI", "TAMIL", "TELUGU"} and lang in {"KN", "HI"}:
            tl = _TRANSLIT.transliterate_token(tok["normalized_token"], lang.lower())
            if tl:
                native_form = tl

        tokens_out.append({
            "text": tok["original_token"],
            "normalized": tok["normalized_token"],
            "lang": lang,
            "confidence": round(float(tok.get("language_confidence", pred_detail.confidence)), 4),
            "probabilities": pred_detail.probabilities,
            "native": native_form,
            "importance": token_importances[idx],
            "method": tok.get("identification_method", pred_detail.method),
            "is_ambiguous": bool(tok.get("is_ambiguous", pred_detail.is_ambiguous)),
            "requires_review": bool(tok.get("requires_review", pred_detail.requires_review)),
            "uncertain": bool(tok.get("is_ambiguous", False) or tok.get("requires_review", False)),
            "script": tok.get("script", "UNKNOWN"),
        })

    # Compute CMI using CodeMixingIndexCalculator
    l1 = "HI" if pair_hint == "hindi_english" else "KN"
    cmi_metrics = _CMI_CALC.calculate_cmi(proc.token_tags, lang1_tag=l1, lang2_tag="EN")
    cmi_ratio = round(cmi_metrics.cmi_score / 100.0, 4)

    lang_seq = [t["lang"] for t in tokens_out if t["lang"] in {"KN", "HI", "TA", "TE", "EN"}]
    switch_points = sum(1 for i in range(1, len(lang_seq)) if lang_seq[i] != lang_seq[i - 1])

    # Emoji metadata (factual Unicode description + sentiment valence; no invented model delta)
    emojis_out: list[dict[str, Any]] = []
    for em_info in proc.emojis_detected:
        ch = em_info.get("emoji", "")
        valence = EMOJI_SENTIMENT_MAP.get(ch)
        emojis_out.append({
            "char": ch,
            "description": str(em_info.get("description", "emoji")).replace("_", " "),
            "valence": valence,
            "is_emoticon": bool(em_info.get("is_emoticon", False)),
        })

    latency_ms = round((time.perf_counter() - started) * 1000, 2)

    return {
        "original_text": original_text,
        "normalized_text": proc.normalized_text,
        "emotions": emotions_out,
        "primary_emotion": primary_emotion,
        "secondary_emotion": secondary_emotion,
        "intent": intent_out,
        "tokens": tokens_out,
        "language_pair": _format_language_pair_label(tokens_out, pair_hint, pair_mode),
        "cmi": cmi_ratio,
        "cmi_percent": cmi_metrics.cmi_score,
        "switch_points": switch_points,
        "token_distribution": distribution,
        "emoji": emojis_out,
        "explainability": explainability_out,
        "model_info": {
            "lid_engine": "HybridGeneralizedLID (6-layer: script + char-ngram LR + morphology + context)",
            "lid_type": "learned_hybrid_preprocessing",
            "emotion_intent_model": "multitask_muril" if _PREDICTOR else "unavailable_no_checkpoint",
            "is_neural_model_loaded": _PREDICTOR is not None,
            "checkpoint_path": str(_CKPT_DIR.relative_to(_ROOT)).replace("\\", "/"),
            "supported_emotions": CANONICAL_EMOTIONS,
        },
        "latency_ms": latency_ms,
    }
