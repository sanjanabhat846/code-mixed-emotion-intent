"""
api/server.py
━━━━━━━━━━━━━
FastAPI server exposing POST /analyze and GET /health for Mann Lens.

Honest multi-tier inference & provenance separation:
  • Preprocessing & Generalized LID: Always computed live using PreprocessingPipeline
    (6-layer hybrid LanguageIdentifier), CodeMixingIndexCalculator, and EMOJI_SENTIMENT_MAP.
  • Tier 1 (Neural Multi-Task Model): Loads MultiTaskPredictor + IntegratedGradientsExplainer
    when a trained checkpoint exists at multitask/checkpoints/best or multitask/checkpoints/*/best.
  • Tier 2 (Classical Baseline Model): When no neural MultiTaskModel checkpoint is present on
    disk, loads Phase 4 TFIDFBaseline classifiers (emotion + intent) from
    baselines/checkpoints/classical/ (auto-training starter checkpoints once via
    scripts/train_classical_starter.py if absent), plus batched Leave-One-Token-Out (LOO)
    sensitivity attribution and emoji valence fusion.
  • User input text is never stored or logged.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from advanced.emoji_sarcasm.emoji_encoder import EMOJI_SENTIMENT_MAP
from baselines.classical.tfidf_classifier import TFIDFBaseline
from data_validation.cmi_calculator import CodeMixingIndexCalculator
from preprocessing.pipeline import PreprocessingPipeline
from preprocessing.translator import CodeMixedTranslator, SUPPORTED_TRANSLATION_TARGETS
from preprocessing.transliteration import IndicTransliterationInterface

logger = logging.getLogger("mann_lens_api")

app = FastAPI(title="Mann Lens API", version="2.1.0")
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

# Explicit unicode escape keys to prevent Windows encoding issues while matching EMOJI_SENTIMENT_MAP
_EMOJI_EMOTION_MAP: dict[str, tuple[str, float]] = {
    "\U0001f62d": ("sadness", 0.24),            # 😭
    "\U0001f622": ("sadness", 0.22),            # 😢
    "\U0001f494": ("sadness", 0.28),            # 💔
    "\U0001f61e": ("sadness", 0.18),            # 😞
    "\U0001f621": ("anger", 0.28),              # 😡
    "\U0001f92c": ("anger", 0.30),              # 🤬
    "\U0001f44e": ("anger", 0.16),              # 👎
    "\U0001f630": ("fear", 0.26),               # 😰
    "\U0001f628": ("fear", 0.26),               # 😨
    "\U0001f629": ("stress_frustration", 0.25), # 😩
    "\U0001f644": ("stress_frustration", 0.18), # 🙄
    "\U0001f612": ("stress_frustration", 0.18), # 😒
    "\U0001f926": ("stress_frustration", 0.22), # 🤦
    "\U0001f602": ("joy", 0.22),                # 😂
    "\U0001f923": ("joy", 0.24),                # 🤣
    "\u2764\ufe0f": ("joy", 0.24),              # ❤️
    "\U0001f60d": ("joy", 0.24),                # 😍
    "\U0001f389": ("joy", 0.26),                # 🎉
    "\U0001f60a": ("joy", 0.24),                # 😊
    "\U0001f604": ("joy", 0.24),                # 😄
    "\U0001f970": ("joy", 0.25),                # 🥰
    "\U0001f525": ("joy", 0.18),                # 🔥
    "\u2728": ("joy", 0.18),                    # ✨
    "\U0001f60e": ("joy", 0.20),                # 😎
    "\U0001f64f": ("joy", 0.16),                # 🙏
    "\U0001f44d": ("joy", 0.18),                # 👍
}

_PIPELINE = PreprocessingPipeline(confidence_threshold=0.65)
_CMI_CALC = CodeMixingIndexCalculator()
_TRANSLIT = IndicTransliterationInterface(use_mock_engine=True)
_TRANSLATOR = CodeMixedTranslator(pipeline=_PIPELINE, enable_online=True)


def _find_neural_checkpoint() -> Path:
    candidates = [_ROOT / "multitask" / "checkpoints" / "best"]
    mt_root = _ROOT / "multitask" / "checkpoints"
    if mt_root.exists():
        candidates.extend(sorted(mt_root.glob("*/best")))
    for c in candidates:
        if c.exists() and (c / "multitask_model_config.json").exists():
            return c
    return _ROOT / "multitask" / "checkpoints" / "best"


_CKPT_DIR = _find_neural_checkpoint()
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


_BASELINE_DIR = _ROOT / "baselines" / "checkpoints" / "classical"
_BASELINE_EMOTION: TFIDFBaseline | None = None
_BASELINE_INTENT: TFIDFBaseline | None = None


def _load_or_bootstrap_classical_baselines() -> tuple[TFIDFBaseline | None, TFIDFBaseline | None]:
    em_pkl = _BASELINE_DIR / "tfidf_logistic_regression_emotion.pkl"
    int_pkl = _BASELINE_DIR / "tfidf_logistic_regression_intent.pkl"
    if not (em_pkl.exists() and int_pkl.exists()):
        try:
            from scripts.train_classical_starter import train_and_save

            train_and_save(_BASELINE_DIR)
        except Exception as exc:
            logger.warning("Failed bootstrapping starter classical checkpoints: %s", exc)
            return None, None
    try:
        em_clf = TFIDFBaseline.load(em_pkl)
        int_clf = TFIDFBaseline.load(int_pkl)
        logger.info("Loaded TFIDFBaseline emotion & intent checkpoints from %s", _BASELINE_DIR)
        return em_clf, int_clf
    except Exception as exc:
        logger.warning("Could not load TFIDFBaseline checkpoints (%s)", exc)
        return None, None


if _PREDICTOR is None:
    _BASELINE_EMOTION, _BASELINE_INTENT = _load_or_bootstrap_classical_baselines()


def _active_model_info() -> dict[str, Any]:
    if _PREDICTOR is not None:
        ckpt_rel = str(_CKPT_DIR.relative_to(_ROOT)).replace("\\", "/")
        return {
            "lid_engine": "HybridGeneralizedLID (6-layer: script + char-ngram LR + morphology + context)",
            "lid_type": "learned_hybrid_preprocessing",
            "emotion_intent_model": "multitask_muril",
            "active_model_tier": "multitask_neural",
            "is_neural_model_loaded": True,
            "is_baseline_model_loaded": False,
            "checkpoint_path": ckpt_rel,
            "supported_emotions": CANONICAL_EMOTIONS,
        }
    if _BASELINE_EMOTION is not None and _BASELINE_INTENT is not None:
        ckpt_rel = str(_BASELINE_DIR.relative_to(_ROOT)).replace("\\", "/")
        return {
            "lid_engine": "HybridGeneralizedLID (6-layer: script + char-ngram LR + morphology + context)",
            "lid_type": "learned_hybrid_preprocessing",
            "emotion_intent_model": "tfidf_logistic_regression (classical_baseline)",
            "active_model_tier": "classical_baseline",
            "is_neural_model_loaded": False,
            "is_baseline_model_loaded": True,
            "checkpoint_path": ckpt_rel,
            "supported_emotions": CANONICAL_EMOTIONS,
        }
    return {
        "lid_engine": "HybridGeneralizedLID (6-layer: script + char-ngram LR + morphology + context)",
        "lid_type": "learned_hybrid_preprocessing",
        "emotion_intent_model": "unavailable_no_checkpoint",
        "active_model_tier": "unavailable",
        "is_neural_model_loaded": False,
        "is_baseline_model_loaded": False,
        "checkpoint_path": str(_CKPT_DIR.relative_to(_ROOT)).replace("\\", "/"),
        "supported_emotions": CANONICAL_EMOTIONS,
    }


class AnalyzeRequest(BaseModel):
    text: str = Field("", max_length=2000)
    language_pair: Optional[str] = Field(
        default=None,
        description="Optional hint: 'kannada_english', 'hindi_english', or 'auto'/None",
    )
    translate_to: Optional[str] = Field(
        default=None,
        description="Optional single target language for full translation: 'en', 'hi', 'kn', or None",
    )


class TranslateRequest(BaseModel):
    text: str = Field("", max_length=2000)
    target_language: str = Field(
        default="en",
        description="Single target language code: 'en', 'hi', or 'kn'",
    )


def _resolve_language_pair(text: str, requested_pair: Optional[str]) -> tuple[str, str]:
    """Resolve user-supplied or auto-detected language pair using generalized LID."""
    req = (requested_pair or "").strip().lower()
    if req in {"kannada_english", "hindi_english"}:
        return req, req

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


def _compute_baseline_predictions(
    normalized_text: str,
    tokens: list[dict[str, Any]],
    emojis_detected: list[dict[str, Any]],
) -> tuple[dict[str, float], str, str, dict[str, Any], list[float], dict[str, Any]]:
    """Run Tier 2 TFIDFBaseline emotion/intent classification + LOO attribution."""
    assert _BASELINE_EMOTION is not None and _BASELINE_INTENT is not None

    em_probs_raw = _BASELINE_EMOTION.predict_proba([normalized_text])[0]
    em_labels_lower = [lbl.lower() for lbl in _BASELINE_EMOTION.label_names]
    emotions_out: dict[str, float] = {k: 0.0 for k in CANONICAL_EMOTIONS}
    for lbl, score in zip(em_labels_lower, em_probs_raw):
        if lbl in emotions_out:
            emotions_out[lbl] = float(score)

    # Apply bounded emoji sentiment fusion (Phase 6 emoji affect modulation)
    for em_info in emojis_detected:
        ch = em_info.get("emoji", "")
        if ch in _EMOJI_EMOTION_MAP:
            target_em, delta = _EMOJI_EMOTION_MAP[ch]
            emotions_out[target_em] = min(0.99, emotions_out[target_em] + delta)
            if target_em != "neutral":
                emotions_out["neutral"] = max(0.02, emotions_out["neutral"] - 0.7 * delta)
                if target_em == "sadness":
                    emotions_out["stress_frustration"] = min(0.95, emotions_out["stress_frustration"] + 0.08)

    emotions_out = {k: round(v, 4) for k, v in emotions_out.items()}
    ranked_em = sorted(emotions_out.items(), key=lambda x: x[1], reverse=True)
    primary_emotion = ranked_em[0][0]
    secondary_emotion = ranked_em[1][0]

    # Intent prediction with <0.50 uncertainty threshold
    int_clf = _BASELINE_INTENT.pipeline.named_steps["clf"]
    int_classes = [str(c).lower() for c in int_clf.classes_]
    int_probs = _BASELINE_INTENT.predict_proba([normalized_text])[0]
    best_int_idx = int(np.argmax(int_probs))
    int_conf = round(float(int_probs[best_int_idx]), 4)
    intent_out = {
        "label": int_classes[best_int_idx],
        "confidence": int_conf,
        "is_uncertain": int_conf < 0.5,
        "threshold": 0.5,
        "source": "classical_baseline",
    }

    # Genuine Leave-One-Token-Out (LOO) attribution in one batched call
    n_tok = len(tokens)
    token_importances: list[float] = [0.0] * n_tok
    if n_tok == 1:
        token_importances = [1.0]
    elif n_tok > 1:
        masked_texts: list[str] = []
        raw_words = [t["normalized_token"] for t in tokens]
        for i in range(n_tok):
            omitted = " ".join(w for j, w in enumerate(raw_words) if j != i).strip()
            masked_texts.append(omitted or " ")

        em_target_idx = em_labels_lower.index(primary_emotion) if primary_emotion in em_labels_lower else 0
        masked_em_probs = _BASELINE_EMOTION.predict_proba(masked_texts)[:, em_target_idx]
        masked_int_probs = _BASELINE_INTENT.predict_proba(masked_texts)[:, best_int_idx]

        full_em_base = float(em_probs_raw[em_target_idx])
        full_int_base = float(int_probs[best_int_idx])

        raw_imp = np.zeros(n_tok, dtype=float)
        for i, tok in enumerate(tokens):
            delta_em = max(0.0, full_em_base - float(masked_em_probs[i]))
            delta_int = max(0.0, full_int_base - float(masked_int_probs[i]))
            # Include emoji contribution magnitude when emoji token is omitted
            emoji_boost = 0.0
            if tok.get("language_tag") == "EMOJI":
                emoji_boost = abs(float(EMOJI_SENTIMENT_MAP.get(tok["original_token"], 0.15))) * 0.25
            raw_imp[i] = 0.6 * delta_em + 0.4 * delta_int + emoji_boost

        total = float(raw_imp.sum())
        if total <= 1e-8:
            # Fallback to absolute sensitivity before giving zero
            for i in range(n_tok):
                raw_imp[i] = 0.6 * abs(full_em_base - float(masked_em_probs[i])) + 0.4 * abs(full_int_base - float(masked_int_probs[i]))
            total = float(raw_imp.sum())

        if total > 1e-8:
            token_importances = [round(float(v / total), 4) for v in raw_imp]

    explainability_out = {
        "available": True,
        "method": "leave_one_out_sensitivity",
        "source": "classical_baseline",
        "note": (
            "Token importances measured via live Leave-One-Token-Out sensitivity on the loaded "
            "TFIDFBaseline classifier (auto-upgrades to Integrated Gradients with MultiTaskModel)."
        ),
    }

    return (
        emotions_out,
        primary_emotion,
        secondary_emotion,
        intent_out,
        token_importances,
        explainability_out,
    )


@app.get("/health")
def health() -> dict[str, Any]:
    info = _active_model_info()
    return {
        "status": "ok",
        "lid_engine": "HybridGeneralizedLID",
        "active_model_tier": info["active_model_tier"],
        "is_neural_model_loaded": info["is_neural_model_loaded"],
        "is_baseline_model_loaded": info["is_baseline_model_loaded"],
        "checkpoint_path": info["checkpoint_path"],
        "supported_emotions": CANONICAL_EMOTIONS,
        "supported_translation_targets": SUPPORTED_TRANSLATION_TARGETS,
    }


@app.post("/translate")
def translate_endpoint(req: TranslateRequest) -> dict[str, Any]:
    started = time.perf_counter()
    target = (req.target_language or "en").strip().lower()
    if target not in SUPPORTED_TRANSLATION_TARGETS:
        target = "en"
    trimmed = (req.text or "").strip()
    if not trimmed:
        return {
            "original_text": req.text or "",
            "target_language": target,
            "target_language_name": SUPPORTED_TRANSLATION_TARGETS[target],
            "translated_text": "",
            "english_pivot": "",
            "method": "empty",
            "word_mappings": [],
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        }
    proc = _PIPELINE.process(trimmed)
    spans = _PIPELINE.tokenizer.tokenize(proc.normalized_text)
    spans = _PIPELINE.language_identifier.tag_tokens(spans, language_pair_hint=None)
    tokens_light = [
        {"text": s.original_token, "normalized": s.normalized_token, "lang": s.language_tag}
        for s in spans
    ]
    res = _TRANSLATOR.translate(trimmed, target_lang=target, tokens=tokens_light)
    res["original_text"] = req.text or ""
    res["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
    return res


@app.post("/analyze")
def analyze(req: AnalyzeRequest) -> dict[str, Any]:
    started = time.perf_counter()
    original_text = req.text or ""
    trimmed = original_text.strip()
    model_info = _active_model_info()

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
            "translation": None,
            "explainability": {
                "available": False,
                "method": "unavailable",
                "source": "none",
                "reason": "Empty input.",
            },
            "model_info": model_info,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        }

    pair_hint, pair_mode = _resolve_language_pair(trimmed, req.language_pair)
    lid_hint = None if pair_mode == "auto" else pair_hint
    proc = _PIPELINE.process(trimmed, language_pair=pair_hint)
    if lid_hint is None:
        spans = _PIPELINE.tokenizer.tokenize(proc.normalized_text)
        spans = _PIPELINE.language_identifier.tag_tokens(spans, language_pair_hint=None)
        proc.tokens = [s.to_dict() for s in spans]
        proc.token_tags = _PIPELINE.tokenizer.to_schema_format(spans)

    all_norm_tokens = [t["normalized_token"] for t in proc.tokens]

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
    elif _BASELINE_EMOTION is not None and _BASELINE_INTENT is not None:
        (
            emotions_out,
            primary_emotion,
            secondary_emotion,
            intent_out,
            baseline_imps,
            explainability_out,
        ) = _compute_baseline_predictions(
            proc.normalized_text, proc.tokens, proc.emojis_detected
        )
        token_importances = baseline_imps
    else:
        explainability_out = {
            "available": False,
            "method": "unavailable",
            "source": "none",
            "reason": (
                "No trained MultiTaskModel or TFIDFBaseline checkpoint found. "
                "Run scripts/train_multitask.py or scripts/train_classical_starter.py."
            ),
        }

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

    l1 = "HI" if pair_hint == "hindi_english" else "KN"
    cmi_metrics = _CMI_CALC.calculate_cmi(proc.token_tags, lang1_tag=l1, lang2_tag="EN")
    cmi_ratio = round(cmi_metrics.cmi_score / 100.0, 4)

    lang_seq = [t["lang"] for t in tokens_out if t["lang"] in {"KN", "HI", "TA", "TE", "EN"}]
    switch_points = sum(1 for i in range(1, len(lang_seq)) if lang_seq[i] != lang_seq[i - 1])

    emojis_out: list[dict[str, Any]] = []
    for em_info in proc.emojis_detected:
        ch = em_info.get("emoji", "")
        valence = EMOJI_SENTIMENT_MAP.get(ch)
        em_eff: dict[str, float] | None = None
        if ch in _EMOJI_EMOTION_MAP and _PREDICTOR is None:
            t_em, d_em = _EMOJI_EMOTION_MAP[ch]
            em_eff = {t_em: d_em}
        emojis_out.append({
            "char": ch,
            "description": str(em_info.get("description", "emoji")).replace("_", " "),
            "valence": valence,
            "effect": em_eff,
            "is_emoticon": bool(em_info.get("is_emoticon", False)),
        })

    translation_out: dict[str, Any] | None = None
    req_target = (req.translate_to or "").strip().lower()
    if req_target in SUPPORTED_TRANSLATION_TARGETS:
        translation_out = _TRANSLATOR.translate(
            trimmed,
            target_lang=req_target,
            tokens=tokens_out,
        )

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
        "translation": translation_out,
        "explainability": explainability_out,
        "model_info": model_info,
        "latency_ms": latency_ms,
    }
