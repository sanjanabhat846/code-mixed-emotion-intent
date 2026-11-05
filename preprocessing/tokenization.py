"""Code-Mixed Tokenization Module.

Splits mixed Indian-English messages into token spans preserving exact character
boundaries, Unicode emoji boundaries, punctuation separation, and language tag slots.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
import re
from typing import Any, Dict, List
import string

from .emoji_handler import EmojiHandler

logger = logging.getLogger(__name__)


@dataclass
class TokenSpan:
    """Rich token span capturing linguistic, positional, and orthographic properties."""

    token_id: int
    original_token: str
    normalized_token: str
    start_char: int
    end_char: int
    language_tag: str = "OTHER"
    is_emoji: bool = False
    is_punctuation: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Convert TokenSpan to dictionary compatible with schema."""
        return {
            "token": self.normalized_token,
            "original_token": self.original_token,
            "tag": self.language_tag,
            "start_char": self.start_char,
            "end_char": self.end_char,
        }


class CodeMixedTokenizer:
    """Regex-based code-mixed tokenizer aware of Indian scripts, emojis, and punctuation."""

    # Regex token pattern matching:
    # 1. URLs
    # 2. User mentions / hashtags
    # 3. Native Kannada script sequences (\u0C80-\u0CFF)
    # 4. Native Devanagari script sequences (\u0900-\u097F)
    # 5. Latin words (English / Romanized Indic)
    # 6. Emojis (delegated or matched)
    # 7. Numbers
    # 8. Punctuation and individual symbols
    TOKEN_REGEX = re.compile(
        r"(https?://\S+)"                                  # URLs
        r"|(@\w+|#\w+)"                                     # Mentions/Hashtags
        r"|([\u0C80-\u0CFF]+)"                              # Kannada script
        r"|([\u0900-\u097F]+)"                              # Devanagari script
        r"|([\u0B80-\u0BFF]+)"                              # Tamil script
        r"|([\u0C00-\u0C7F]+)"                              # Telugu script
        r"|([a-zA-Z]+(?:'[a-zA-Z]+)?)"                      # Latin words & contractions
        r"|(\d+(?:\.\d+)?)"                                 # Numbers
        r"|(["                                              # Unicode Emojis
        r"\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF"
        r"\U0001F700-\U0001F77F\U0001F780-\U0001F7FF\U0001F800-\U0001F8FF"
        r"\U0001F900-\U0001F9FF\U0001FA00-\U0001FA6F\U0001FA70-\U0001FAFF"
        r"\U00002702-\U000027B0\U000024C2-\U0001F251"
        r"]+)"
        r"|([^\s\w])",                                      # Any other punctuation / symbols
        flags=re.UNICODE,
    )

    def __init__(self) -> None:
        self.emoji_handler = EmojiHandler()
        self.punctuation_set = set(string.punctuation)

    def tokenize(self, text: str) -> List[TokenSpan]:
        """Tokenize text into rich TokenSpan sequence preserving offsets."""
        if not text:
            return []

        spans: List[TokenSpan] = []
        token_id = 0

        for match in self.TOKEN_REGEX.finditer(text):
            tok_text = match.group()
            start = match.start()
            end = match.end()

            is_emoji = self.emoji_handler.is_emoji(tok_text)
            is_punct = tok_text in self.punctuation_set or (
                len(tok_text) == 1 and not tok_text.isalnum() and not is_emoji
            )

            tag = "EMOJI" if is_emoji else ("OTHER" if is_punct else "OTHER")

            span = TokenSpan(
                token_id=token_id,
                original_token=tok_text,
                normalized_token=tok_text,
                start_char=start,
                end_char=end,
                language_tag=tag,
                is_emoji=is_emoji,
                is_punctuation=is_punct,
            )
            spans.append(span)
            token_id += 1

        return spans

    def to_schema_format(self, spans: List[TokenSpan]) -> List[Dict[str, Any]]:
        """Export list of TokenSpan into the canonical dataset schema tag structure."""
        return [
            {
                "token": span.normalized_token,
                "tag": span.language_tag,
                "start_char": span.start_char,
                "end_char": span.end_char,
            }
            for span in spans
        ]
