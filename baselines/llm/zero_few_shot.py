"""
baselines/llm/zero_few_shot.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
LLM zero-shot and few-shot baseline for emotion and intent classification.

Supported providers:
  • gemini  — Google Gemini (default: gemini-1.5-flash)  via google-generativeai
  • openai  — OpenAI (default: gpt-4o-mini)              via openai

The model is asked to return a JSON object:
  {"emotion_labels": ["JOY", "NEUTRAL"], "intent_label": "GRATITUDE"}

Cost tracking: input tokens, output tokens, estimated USD cost per record
and total, written to reports/baselines/llm_cost_report.json.

Usage
-----
    from baselines.llm.zero_few_shot import LLMBaseline
    baseline = LLMBaseline(provider="gemini", mode="few_shot", k=3)
    results, cost = baseline.evaluate(
        X_test, y_emotion_test, y_intent_test,
        X_train=X_train,
        y_emotion_train=y_emotion_train,
        y_intent_train=y_intent_train,
        label_names_emotion=EMOTION_LABELS,
        label_names_intent=INTENT_LABELS,
    )
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from dotenv import load_dotenv

logger = logging.getLogger(__name__)
load_dotenv()

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

EMOTION_LABELS = ["ANGER", "FEAR", "JOY", "NEUTRAL", "SADNESS", "STRESS_FRUSTRATION"]
INTENT_LABELS  = ["ASKING_INFORMATION", "GRATITUDE", "MAKING_REQUEST",
                  "SEEKING_HELP", "SEEKING_MOTIVATION", "VENTING"]

# Cost per 1M tokens (USD) — approximate as of mid-2026
COST_TABLE = {
    "gemini-1.5-flash": {"input": 0.075, "output": 0.30},
    "gemini-1.5-pro":   {"input": 3.50,  "output": 10.50},
    "gpt-4o-mini":      {"input": 0.15,  "output": 0.60},
    "gpt-4o":           {"input": 5.00,  "output": 15.00},
}


def _load_config() -> dict[str, Any]:
    path = _PROJECT_ROOT / "configs" / "baselines_config.yaml"
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ─── Provider clients ─────────────────────────────────────────────────────────

class _GeminiClient:
    def __init__(self, model_name: str, temperature: float) -> None:
        try:
            import google.generativeai as genai
        except ImportError:
            raise ImportError("Install: pip install google-generativeai")
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GOOGLE_API_KEY not found in environment. "
                "Set it in your .env file."
            )
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)
        self.model_name = model_name
        self.temperature = temperature

    def call(self, prompt: str) -> tuple[str, int, int]:
        """Return (response_text, input_tokens, output_tokens)."""
        import google.generativeai as genai
        response = self.model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                temperature=self.temperature,
                response_mime_type="application/json",
            ),
        )
        text        = response.text or ""
        in_tokens   = response.usage_metadata.prompt_token_count      if response.usage_metadata else 0
        out_tokens  = response.usage_metadata.candidates_token_count   if response.usage_metadata else 0
        return text, in_tokens, out_tokens


class _OpenAIClient:
    def __init__(self, model_name: str, temperature: float) -> None:
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("Install: pip install openai")
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY not found in environment.")
        self.client     = OpenAI(api_key=api_key)
        self.model_name = model_name
        self.temperature = temperature

    def call(self, prompt: str) -> tuple[str, int, int]:
        resp = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            response_format={"type": "json_object"},
        )
        text       = resp.choices[0].message.content or ""
        in_tokens  = resp.usage.prompt_tokens
        out_tokens = resp.usage.completion_tokens
        return text, in_tokens, out_tokens


# ─── Prompt builders ──────────────────────────────────────────────────────────

def _build_zero_shot_prompt(text: str) -> str:
    return f"""\
You are an expert in Indian code-mixed natural language processing.
Classify the following text (which may mix English with Kannada or Hindi in Roman script).

Emotion labels (one or more from): ANGER, FEAR, JOY, NEUTRAL, SADNESS, STRESS_FRUSTRATION
Intent label (exactly one from): ASKING_INFORMATION, GRATITUDE, MAKING_REQUEST, SEEKING_HELP, SEEKING_MOTIVATION, VENTING

Text: "{text}"

Respond ONLY with a JSON object in this exact format:
{{"emotion_labels": ["LABEL1"], "intent_label": "LABEL"}}
"""


def _build_few_shot_prompt(
    text: str,
    examples: list[dict],
) -> str:
    example_block = "\n".join(
        f'Text: "{ex["text"]}"\n'
        f'Response: {{"emotion_labels": {json.dumps(ex["emotion_labels"])}, "intent_label": "{ex["intent_label"]}"}}\n'
        for ex in examples
    )
    return f"""\
You are an expert in Indian code-mixed natural language processing.
Classify the following text (which may mix English with Kannada or Hindi in Roman script).

Emotion labels (one or more from): ANGER, FEAR, JOY, NEUTRAL, SADNESS, STRESS_FRUSTRATION
Intent label (exactly one from): ASKING_INFORMATION, GRATITUDE, MAKING_REQUEST, SEEKING_HELP, SEEKING_MOTIVATION, VENTING

Here are some examples:

{example_block}
Now classify this text:
Text: "{text}"

Respond ONLY with a JSON object in this exact format:
{{"emotion_labels": ["LABEL1"], "intent_label": "LABEL"}}
"""


# ─── Response parser ─────────────────────────────────────────────────────────

def _parse_response(
    raw: str,
    label_names_emotion: list[str],
    label_names_intent: list[str],
) -> tuple[list[str], str]:
    """Parse the LLM JSON response. Returns (emotion_labels, intent_label)."""
    # Strip markdown code fences if present
    raw = re.sub(r"```(?:json)?", "", raw).strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("JSON parse failed for response: %s", raw[:200])
        return ["NEUTRAL"], "VENTING"

    # Validate and filter emotion labels
    em_raw  = data.get("emotion_labels", ["NEUTRAL"])
    if isinstance(em_raw, str):
        em_raw = [em_raw]
    em_labels = [l for l in em_raw if l in label_names_emotion] or ["NEUTRAL"]

    # Validate intent label
    int_raw = data.get("intent_label", "VENTING")
    int_label = int_raw if int_raw in label_names_intent else "VENTING"

    return em_labels, int_label


# ─── Main LLM Baseline ────────────────────────────────────────────────────────

class LLMBaseline:
    """
    Zero-shot and few-shot LLM baseline using Gemini or OpenAI.

    Parameters
    ----------
    provider : str         ``"gemini"`` or ``"openai"``
    mode : str             ``"zero_shot"`` or ``"few_shot"``
    k : int                Number of examples per class (few-shot only)
    max_samples : int | None  Cap on test set size for cost control
    config_override : dict | None
    """

    def __init__(
        self,
        provider: str | None = None,
        mode: str = "few_shot",
        k: int | None = None,
        max_samples: int | None = None,
        config_override: dict | None = None,
    ) -> None:
        cfg     = _load_config()
        lcfg    = cfg["llm"]
        if config_override:
            lcfg.update(config_override)

        self.provider    = provider or lcfg["provider"]
        self.mode        = mode
        self.k           = k if k is not None else lcfg["few_shot"]["k"]
        self.max_samples = max_samples if max_samples is not None else lcfg.get("max_test_samples", 200)
        self.temperature = lcfg.get("temperature", 0.0)
        self.retry_max   = lcfg.get("retry_on_parse_error", 3)

        model_name = lcfg["models"].get(self.provider, "gemini-1.5-flash")
        self.model_name = model_name
        self._client: _GeminiClient | _OpenAIClient | None = None

    # ── Public interface ──────────────────────────────────────────────────────

    def evaluate(
        self,
        X_test: list[str],
        y_emotion_test: np.ndarray,
        y_intent_test: list[str],
        X_train: list[str] | None = None,
        y_emotion_train: np.ndarray | None = None,
        y_intent_train: list[str] | None = None,
        label_names_emotion: list[str] = EMOTION_LABELS,
        label_names_intent:  list[str] = INTENT_LABELS,
        language_pair: str = "unknown",
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """
        Evaluate the LLM baseline on the test set.

        Returns
        -------
        (predictions_dict, cost_report_dict)

        predictions_dict keys: ``"emotion_pred"`` (ndarray), ``"intent_pred"`` (list[str])
        """
        # Build few-shot example pool
        examples: list[dict] = []
        if self.mode == "few_shot" and X_train is not None:
            examples = self._sample_few_shot_examples(
                X_train, y_emotion_train, y_intent_train,
                label_names_emotion, label_names_intent,
            )

        # Cap test samples
        n = min(len(X_test), self.max_samples) if self.max_samples else len(X_test)
        X_test          = X_test[:n]
        y_emotion_test  = np.asarray(y_emotion_test)[:n]
        y_intent_test   = y_intent_test[:n]

        logger.info(
            "LLM baseline (%s | %s | %s): evaluating %d samples",
            self.model_name, self.mode, language_pair, n,
        )

        client = self._get_client()

        # Binarizer (inverse of MultiLabelBinarizer)
        from sklearn.preprocessing import MultiLabelBinarizer
        mlb = MultiLabelBinarizer(classes=label_names_emotion)
        mlb.fit([label_names_emotion])

        em_preds_list: list[list[str]] = []
        int_preds: list[str] = []
        total_in  = 0
        total_out = 0
        errors    = 0

        for i, text in enumerate(X_test):
            prompt = (
                _build_few_shot_prompt(text, examples)
                if self.mode == "few_shot"
                else _build_zero_shot_prompt(text)
            )

            em_labels, int_label = ["NEUTRAL"], "VENTING"
            for attempt in range(self.retry_max):
                try:
                    raw, in_tok, out_tok = client.call(prompt)
                    em_labels, int_label = _parse_response(
                        raw, label_names_emotion, label_names_intent
                    )
                    total_in  += in_tok
                    total_out += out_tok
                    break
                except Exception as exc:
                    logger.warning("API error (attempt %d): %s", attempt + 1, exc)
                    time.sleep(2 ** attempt)      # exponential back-off
                    errors += 1

            em_preds_list.append(em_labels)
            int_preds.append(int_label)

            if (i + 1) % 20 == 0:
                logger.info(
                    "  Progress: %d/%d  tokens_in=%d  tokens_out=%d",
                    i + 1, n, total_in, total_out,
                )

        em_preds_bin = mlb.transform(em_preds_list)

        # Cost calculation
        cost_per_1m = COST_TABLE.get(self.model_name, {"input": 0, "output": 0})
        cost_usd = (total_in / 1_000_000) * cost_per_1m["input"] + \
                   (total_out / 1_000_000) * cost_per_1m["output"]

        cost_report = {
            "provider":        self.provider,
            "model":           self.model_name,
            "mode":            self.mode,
            "language_pair":   language_pair,
            "n_samples":       n,
            "total_input_tokens":  total_in,
            "total_output_tokens": total_out,
            "estimated_cost_usd":  round(cost_usd, 4),
            "cost_per_sample_usd": round(cost_usd / max(n, 1), 6),
            "api_errors":      errors,
        }

        logger.info(
            "LLM baseline complete. Cost: $%.4f for %d samples (%.6f/sample).",
            cost_usd, n, cost_usd / max(n, 1),
        )

        return (
            {"emotion_pred": em_preds_bin, "intent_pred": int_preds},
            cost_report,
        )

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _get_client(self):
        if self._client is None:
            if self.provider == "gemini":
                self._client = _GeminiClient(self.model_name, self.temperature)
            elif self.provider == "openai":
                self._client = _OpenAIClient(self.model_name, self.temperature)
            else:
                raise ValueError(f"Unknown provider: {self.provider!r}")
        return self._client

    def _sample_few_shot_examples(
        self,
        X_train: list[str],
        y_emotion_train: np.ndarray,
        y_intent_train: list[str],
        label_names_emotion: list[str],
        label_names_intent: list[str],
    ) -> list[dict]:
        """Sample k examples per intent class (stratified by intent label)."""
        examples: list[dict] = []
        seen_intents: dict[str, int] = {}
        from sklearn.preprocessing import MultiLabelBinarizer
        mlb = MultiLabelBinarizer(classes=label_names_emotion)
        mlb.fit([label_names_emotion])

        y_em = np.asarray(y_emotion_train)
        indices = list(range(len(X_train)))
        # Shuffle deterministically
        rng = np.random.default_rng(42)
        rng.shuffle(indices)

        for i in indices:
            intent = y_intent_train[i]
            if seen_intents.get(intent, 0) >= self.k:
                continue
            em_labels = mlb.inverse_transform(y_em[i:i+1])[0]
            examples.append({
                "text":          X_train[i],
                "emotion_labels": list(em_labels) or ["NEUTRAL"],
                "intent_label":  intent,
            })
            seen_intents[intent] = seen_intents.get(intent, 0) + 1

            if all(seen_intents.get(l, 0) >= self.k for l in label_names_intent):
                break

        logger.info("Built %d few-shot examples.", len(examples))
        return examples
