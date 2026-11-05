"""Code-Mixed Tokenization Module.

Splits mixed Indian-English messages into rich token spans preserving exact Unicode
character boundaries, emojis, contractions, punctuation separation, and script tags.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import re
import string
from typing import Any, Dict, List, Optional

from .emoji_handler import EmojiHandler
from .script_detector import Script, ScriptDetector

try:
    import regex as _re_engine
except ImportError:
    import re as _re_engine

logger = logging.getLogger(__name__)


@dataclass
class TokenSpan:
    """Rich token span capturing linguistic, positional, and orthographic properties."""

    token_index: int
    original_token: str
    normalized_token: str
    start_offset: int
    end_offset: int
    original_start_offset: Optional[int] = None
    original_end_offset: Optional[int] = None
    script: str = "UNKNOWN"
    language_tag: str = "OTHER"
    language_confidence: float = 0.0
    token_type: str = "WORD"
    identification_method: str = "unassigned"
    is_ambiguous: bool = False
    requires_review: bool = False

    # Backward-compatible properties
    @property
    def token_id(self) -> int:
        return self.token_index

    @property
    def start_char(self) -> int:
        return self.start_offset

    @property
    def end_char(self) -> int:
        return self.end_offset

    @property
    def is_emoji(self) -> bool:
        return self.token_type in {"EMOJI", "EMOTICON"}

    @property
    def is_punctuation(self) -> bool:
        return self.token_type in {"PUNCTUATION", "SYMBOL"}

    def to_dict(self) -> Dict[str, Any]:
        """Convert TokenSpan to dictionary compatible with dataset schema and Phase 3 requirements."""
        return {
            # Canonical schema fields (ensures compatibility with Phase 0/1/2 schema validators)
            "token": self.normalized_token,
            "original_token": self.original_token,
            "tag": self.language_tag,
            "start_char": self.start_offset,
            "end_char": self.end_offset,
            # Phase 3 rich fields for downstream multi-task model
            "token_index": self.token_index,
            "normalized_token": self.normalized_token,
            "start_offset": self.start_offset,
            "end_offset": self.end_offset,
            "original_start_offset": self.original_start_offset,
            "original_end_offset": self.original_end_offset,
            "script": self.script,
            "language_tag": self.language_tag,
            "language_confidence": round(self.language_confidence, 4),
            "token_type": self.token_type,
            "identification_method": self.identification_method,
            "is_ambiguous": self.is_ambiguous,
            "requires_review": self.requires_review,
        }


class CodeMixedTokenizer:
    """Regex-based code-mixed tokenizer aware of Indian scripts, emojis, and punctuation."""

    def __init__(self) -> None:
        self.emoji_handler = EmojiHandler()
        self.script_detector = ScriptDetector()
        self.punctuation_set = set(string.punctuation)
        self._init_tokenizer_regex()

    def _init_tokenizer_regex(self) -> None:
        """Compile regex pattern matching code-mixed tokens with strict boundary preservation."""
        # Order of alternatives matters:
        # 1. URLs
        # 2. Mentions & Hashtags
        # 3. Emojis & ZWJ pictographics
        # 4. Textual emoticons
        # 5. Indic scripts (Kannada, Devanagari, Tamil, Telugu, etc.)
        # 6. Latin words & contractions
        # 7. Numbers (decimal and integer)
        # 8. Punctuation runs (!!, ??, ...)
        # 9. Individual symbols / punctuation
        emoticon_patterns = [re.escape(e) for e in sorted(self.emoji_handler.EMOTICON_MAP.keys(), key=len, reverse=True)]
        emoticon_str = "|".join(emoticon_patterns)

        pattern = (
            r"(?P<URL>https?://\S+|www\.\S+)"
            r"|(?P<MENTION>@[\w_]+)"
            r"|(?P<HASHTAG>#[\w_]+)"
            r"|(?P<EMOJI>\p{Extended_Pictographic}(?:[\uFE0E\uFE0F]|\U0001F3FB-\U0001F3FF)?(?:\u200D\p{Extended_Pictographic}(?:[\uFE0E\uFE0F]|\U0001F3FB-\U0001F3FF)?)*|[\U0001F1E6-\U0001F1FF]{2})"
            rf"|(?P<EMOTICON>(?<=^|\s)(?:{emoticon_str})(?=$|\s|[.,!?]))"
            r"|(?P<KANNADA>[\u0C80-\u0CFF]+)"
            r"|(?P<DEVANAGARI>[\u0900-\u097F]+)"
            r"|(?P<TAMIL>[\u0B80-\u0BFF]+)"
            r"|(?P<TELUGU>[\u0C00-\u0C7F]+)"
            r"|(?P<LATIN>[a-zA-Z]+(?:['’][a-zA-Z]+)?)"
            r"|(?P<NUMBER>\d+(?:\.\d+)?)"
            r"|(?P<PUNCT_RUN>!{2,}|\?{2,}|\.{2,})"
            r"|(?P<SYMBOL>[^\s\w])"
        )
        try:
            self.tokenizer_regex = _re_engine.compile(pattern)
        except Exception:
            # Fallback for standard re without \p{}
            fallback_pattern = (
                r"(?P<URL>https?://\S+|www\.\S+)"
                r"|(?P<MENTION>@[\w_]+)"
                r"|(?P<HASHTAG>#[\w_]+)"
                r"|(?P<EMOJI>[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F900-\U0001F9FF\U0001FA70-\U0001FAFF\U00002702-\U000027B0\U000024C2-\U0001F251]+)"
                rf"|(?P<EMOTICON>(?<=^|\s)(?:{emoticon_str})(?=$|\s|[.,!?]))"
                r"|(?P<KANNADA>[\u0C80-\u0CFF]+)"
                r"|(?P<DEVANAGARI>[\u0900-\u097F]+)"
                r"|(?P<TAMIL>[\u0B80-\u0BFF]+)"
                r"|(?P<TELUGU>[\u0C00-\u0C7F]+)"
                r"|(?P<LATIN>[a-zA-Z]+(?:['’][a-zA-Z]+)?)"
                r"|(?P<NUMBER>\d+(?:\.\d+)?)"
                r"|(?P<PUNCT_RUN>!{2,}|\?{2,}|\.{2,})"
                r"|(?P<SYMBOL>[^\s\w])"
            )
            self.tokenizer_regex = re.compile(fallback_pattern, flags=re.UNICODE)

    def tokenize(self, text: str) -> List[TokenSpan]:
        """Tokenize text into rich TokenSpan sequence preserving offsets and token types."""
        if not text:
            return []

        spans: List[TokenSpan] = []
        token_index = 0

        for match in self.tokenizer_regex.finditer(text):
            tok_text = match.group()
            start = match.start()
            end = match.end()

            # Determine matched named group
            group_name = match.lastgroup

            if group_name == "EMOJI":
                token_type = "EMOJI"
                script_val = Script.EMOJI.value
                default_tag = "EMOJI"
            elif group_name == "EMOTICON":
                token_type = "EMOTICON"
                script_val = Script.EMOJI.value
                default_tag = "EMOJI"
            elif group_name == "URL":
                token_type = "URL"
                script_val = Script.COMMON.value
                default_tag = "OTHER"
            elif group_name == "MENTION":
                token_type = "MENTION"
                script_val = Script.COMMON.value
                default_tag = "OTHER"
            elif group_name == "HASHTAG":
                token_type = "HASHTAG"
                script_val = self.script_detector.detect_token_script(tok_text[1:]).value
                default_tag = "OTHER"
            elif group_name == "NUMBER":
                token_type = "NUMBER"
                script_val = Script.COMMON.value
                default_tag = "OTHER"
            elif group_name in {"PUNCT_RUN", "SYMBOL"}:
                token_type = "PUNCTUATION" if tok_text in self.punctuation_set or all(c in string.punctuation for c in tok_text) else "SYMBOL"
                script_val = Script.COMMON.value
                default_tag = "OTHER"
            elif group_name == "KANNADA":
                token_type = "WORD"
                script_val = Script.KANNADA.value
                default_tag = "KN"
            elif group_name == "DEVANAGARI":
                token_type = "WORD"
                script_val = Script.DEVANAGARI.value
                default_tag = "HI"
            elif group_name == "TAMIL":
                token_type = "WORD"
                script_val = Script.TAMIL.value
                default_tag = "TA"
            elif group_name == "TELUGU":
                token_type = "WORD"
                script_val = Script.TELUGU.value
                default_tag = "TE"
            elif group_name == "LATIN":
                token_type = "WORD"
                script_val = Script.LATIN.value
                default_tag = "OTHER"
            else:
                token_type = "OTHER"
                script_val = self.script_detector.detect_token_script(tok_text).value
                default_tag = "OTHER"

            span = TokenSpan(
                token_index=token_index,
                original_token=tok_text,
                normalized_token=tok_text,
                start_offset=start,
                end_offset=end,
                original_start_offset=start,
                original_end_offset=end,
                script=script_val,
                language_tag=default_tag,
                language_confidence=1.0 if default_tag in {"EMOJI", "OTHER"} and token_type != "WORD" else 0.0,
                token_type=token_type,
                identification_method="rule_orthographic" if default_tag in {"EMOJI", "OTHER"} and token_type != "WORD" else "unassigned",
                is_ambiguous=False,
                requires_review=False,
            )
            spans.append(span)
            token_index += 1

        return spans

    def to_schema_format(self, spans: List[TokenSpan]) -> List[Dict[str, Any]]:
        """Export list of TokenSpan into the canonical dataset schema tag structure."""
        return [span.to_dict() for span in spans]
