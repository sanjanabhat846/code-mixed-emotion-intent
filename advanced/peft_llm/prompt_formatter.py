"""
advanced/peft_llm/prompt_formatter.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Instruction prompt formatting and parsing for joint Emotion + Intent LLM generation.
"""

from __future__ import annotations

import json
import re
from typing import Any

INSTRUCTION_SYSTEM_PROMPT = """You are an expert NLP classifier for Indian Code-Mixed (Hindi-English and Kannada-English) social conversations.
Analyze the following user utterance and output:
1. Emotion(s) from: [ANGER, FEAR, JOY, NEUTRAL, SADNESS, STRESS_FRUSTRATION]
2. Intent from: [ASKING_INFORMATION, GRATITUDE, MAKING_REQUEST, SEEKING_HELP, SEEKING_MOTIVATION, VENTING]

Format your output strictly as a JSON object:
{"emotions": ["..."], "intent": "..."}"""


def format_instruction_prompt(text: str, language_pair: str = "hindi_english") -> str:
    """Format single utterance into instruction prompt."""
    return f"""<|im_start|>system
{INSTRUCTION_SYSTEM_PROMPT}<|im_end|>
<|im_start|>user
Language pair: {language_pair}
Message: "{text}"<|im_end|>
<|im_start|>assistant
"""


def parse_llm_response(response_text: str) -> dict[str, Any]:
    """Parse JSON or extract label keywords from LLM generated response."""
    # Try finding JSON block
    match = re.search(r"\{.*?\}", response_text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            return {
                "emotions": data.get("emotions", ["NEUTRAL"]),
                "intent": data.get("intent", "VENTING"),
            }
        except json.JSONDecodeError:
            pass

    # Fallback regex extraction
    detected_emotions = []
    for em in ["ANGER", "FEAR", "JOY", "NEUTRAL", "SADNESS", "STRESS_FRUSTRATION"]:
        if em in response_text.upper():
            detected_emotions.append(em)

    detected_intent = "VENTING"
    for intent in ["ASKING_INFORMATION", "GRATITUDE", "MAKING_REQUEST", "SEEKING_HELP", "SEEKING_MOTIVATION", "VENTING"]:
        if intent in response_text.upper():
            detected_intent = intent
            break

    return {
        "emotions": detected_emotions or ["NEUTRAL"],
        "intent": detected_intent,
    }
