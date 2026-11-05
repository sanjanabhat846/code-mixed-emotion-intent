"""Emoji and Emoticon Handler Module.

Detects, isolates, and annotates emoji characters, ZWJ sequences, skin-tone modifiers,
and common textual emoticons while strictly preserving their position and avoiding
fixed-emotion reductionism.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import re
from typing import Dict, List, Optional

try:
    import regex as _re_engine
except ImportError:
    import re as _re_engine

logger = logging.getLogger(__name__)


@dataclass
class EmojiToken:
    """Representation of an isolated emoji or emoticon token and its positional metadata."""

    emoji: str
    description: str
    start_char: int
    end_char: int
    is_emoticon: bool = False


class EmojiHandler:
    """Detects emojis, ZWJ sequences, and emoticons, extracting semantic descriptors while preserving offsets."""

    # Robust regex matching:
    # 1. Extended pictographic sequences (single emojis, skin tone modifiers, ZWJ sequences like 👨‍💻, 🤦‍♂️)
    # 2. Regional indicator symbol letter pairs (Flags like 🇮🇳)
    # 3. Standard unicode emoji blocks
    EMOJI_PATTERN_STR = (
        r"(\p{Extended_Pictographic}"
        r"(?:[\uFE0E\uFE0F]|\U0001F3FB-\U0001F3FF)?"
        r"(?:\u200D\p{Extended_Pictographic}(?:[\uFE0E\uFE0F]|\U0001F3FB-\U0001F3FF)?)*"
        r"|[\U0001F1E6-\U0001F1FF]{2}"
        r"|[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F900-\U0001F9FF\U0001FA70-\U0001FAFF\U00002702-\U000027B0\U000024C2-\U0001F251])"
    )

    try:
        EMOJI_REGEX = _re_engine.compile(EMOJI_PATTERN_STR)
    except Exception:
        # Fallback to standard re if regex engine does not support \p{}
        EMOJI_REGEX = re.compile(
            r"["
            r"\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF"
            r"\U0001F700-\U0001F77F\U0001F780-\U0001F7FF\U0001F800-\U0001F8FF"
            r"\U0001F900-\U0001F9FF\U0001FA00-\U0001FA6F\U0001FA70-\U0001FAFF"
            r"\U00002702-\U000027B0\U000024C2-\U0001F251"
            r"]+",
            flags=re.UNICODE,
        )

    # Standard textual emoticons lexicon
    EMOTICON_MAP: Dict[str, str] = {
        ":)": "smiling_face_emoticon",
        ":-)": "smiling_face_emoticon",
        ":(": "frowning_face_emoticon",
        ":-(": "frowning_face_emoticon",
        ":D": "grinning_face_emoticon",
        ":-D": "grinning_face_emoticon",
        ";)": "winking_face_emoticon",
        ";-)": "winking_face_emoticon",
        ":P": "tongue_out_emoticon",
        ":-P": "tongue_out_emoticon",
        ":p": "tongue_out_emoticon",
        ":-p": "tongue_out_emoticon",
        "<3": "heart_emoticon",
        "</3": "broken_heart_emoticon",
        "XD": "laughing_emoticon",
        "xd": "laughing_emoticon",
        "-_-": "annoyed_emoticon",
        "^_^": "joyful_emoticon",
        "T_T": "crying_emoticon",
        ":/": "skeptical_emoticon",
        ":-/": "skeptical_emoticon",
        ":O": "surprised_emoticon",
        ":-O": "surprised_emoticon",
        ":o": "surprised_emoticon",
        ":-o": "surprised_emoticon",
    }

    # High-frequency emoji descriptions
    COMMON_EMOJI_DESCRIPTIONS: Dict[str, str] = {
        "😀": "grinning_face",
        "😃": "grinning_face_with_big_eyes",
        "😄": "grinning_face_with_smiling_eyes",
        "😁": "beaming_face",
        "😆": "grinning_squinting_face",
        "😅": "grinning_face_with_sweat",
        "😂": "face_with_tears_of_joy",
        "🤣": "rolling_on_the_floor_laughing",
        "😊": "smiling_face_with_smiling_eyes",
        "😇": "smiling_face_with_halo",
        "🙂": "slightly_smiling_face",
        "🙃": "upside_down_face",
        "😉": "winking_face",
        "😍": "heart_eyes",
        "🥰": "smiling_face_with_hearts",
        "😘": "face_blowing_a_kiss",
        "😋": "face_savoring_food",
        "😎": "smiling_face_with_sunglasses",
        "🥳": "partying_face",
        "😏": "smirking_face",
        "😒": "unamused_face",
        "😞": "disappointed_face",
        "😔": "pensive_face",
        "😟": "worried_face",
        "😕": "confused_face",
        "🙁": "slightly_frowning_face",
        "😣": "persevering_face",
        "😖": "confounded_face",
        "😫": "tired_face",
        "😩": "weary_face",
        "🥺": "pleading_face",
        "😢": "crying_face",
        "😭": "loudly_crying_face",
        "😤": "face_with_steam_from_nose",
        "😠": "angry_face",
        "😡": "pouting_face",
        "🤬": "face_with_symbols_on_mouth",
        "🤯": "exploding_head",
        "😳": "flushed_face",
        "🥵": "hot_face",
        "🥶": "cold_face",
        "😱": "face_screaming_in_fear",
        "😨": "fearful_face",
        "😰": "anxious_face_with_sweat",
        "😥": "sad_but_relieved_face",
        "😓": "downcast_face_with_sweat",
        "🤗": "smiling_face_with_open_hands",
        "🤔": "thinking_face",
        "🤭": "face_with_hand_over_mouth",
        "🤫": "shushing_face",
        "🤥": "lying_face",
        "😶": "face_without_mouth",
        "😐": "neutral_face",
        "😑": "expressionless_face",
        "😬": "grimacing_face",
        "🙄": "face_with_rolling_eyes",
        "😴": "sleeping_face",
        "😷": "face_with_medical_mask",
        "🤕": "face_with_head_bandage",
        "🤢": "nauseated_face",
        "🤮": "face_vomiting",
        "🤧": "sneezing_face",
        "👍": "thumbs_up",
        "👎": "thumbs_down",
        "👏": "clapping_hands",
        "🙌": "raising_hands",
        "🙏": "folded_hands",
        "🤝": "handshake",
        "💪": "flexed_biceps",
        "❤️": "red_heart",
        "💔": "broken_heart",
        "🔥": "fire",
        "✨": "sparkles",
        "🎉": "party_popper",
        "💯": "hundred_points",
        "🤦‍♂️": "man_facepalming",
        "🤦‍♀️": "woman_facepalming",
        "🤷‍♂️": "man_shrugging",
        "🤷‍♀️": "woman_shrugging",
    }

    def __init__(self) -> None:
        # Build emoticon regex pattern
        escaped_emoticons = [re.escape(e) for e in sorted(self.EMOTICON_MAP.keys(), key=len, reverse=True)]
        self.emoticon_regex_pattern = r"(?<=^|\s)(" + "|".join(escaped_emoticons) + r")(?=$|\s|[.,!?])"
        try:
            self.EMOTICON_REGEX = _re_engine.compile(self.emoticon_regex_pattern)
        except Exception:
            self.EMOTICON_REGEX = None

    def is_emoji(self, text: str) -> bool:
        """Check if a string consists exclusively of emoji characters or ZWJ sequences."""
        if not text:
            return False
        stripped = text.strip()
        # Verify full match using compiled emoji regex
        match = self.EMOJI_REGEX.fullmatch(stripped)
        return bool(match)

    def is_emoticon(self, text: str) -> bool:
        """Check if a string is a recognized emoticon."""
        if not text:
            return False
        return text.strip() in self.EMOTICON_MAP

    def get_description(self, emoji_str: str) -> str:
        """Retrieve standard semantic descriptor for an emoji or emoticon."""
        clean_str = emoji_str.strip()
        if clean_str in self.COMMON_EMOJI_DESCRIPTIONS:
            return self.COMMON_EMOJI_DESCRIPTIONS[clean_str]
        if clean_str in self.EMOTICON_MAP:
            return self.EMOTICON_MAP[clean_str]
        # Return generic hex representation if specific name not indexed
        hex_codes = "_".join(f"u{ord(c):x}" for c in clean_str)
        return f"emoji_{hex_codes}"

    def extract_emojis(self, text: str) -> List[EmojiToken]:
        """Extract all emojis and emoticons with character offsets and descriptions."""
        if not text:
            return []

        tokens: List[EmojiToken] = []

        # 1. Extract unicode emojis and ZWJ sequences
        for match in self.EMOJI_REGEX.finditer(text):
            emoji_str = match.group()
            desc = self.get_description(emoji_str)
            tokens.append(
                EmojiToken(
                    emoji=emoji_str,
                    description=desc,
                    start_char=match.start(),
                    end_char=match.end(),
                    is_emoticon=False,
                )
            )

        # 2. Extract textual emoticons (if not overlapping with existing emoji matches)
        if self.EMOTICON_REGEX:
            for match in self.EMOTICON_REGEX.finditer(text):
                emoticon_str = match.group(1)
                start = match.start(1)
                end = match.end(1)
                # Check for overlap with emoji matches
                if not any(t.start_char <= start < t.end_char for t in tokens):
                    tokens.append(
                        EmojiToken(
                            emoji=emoticon_str,
                            description=self.EMOTICON_MAP.get(emoticon_str, "emoticon"),
                            start_char=start,
                            end_char=end,
                            is_emoticon=True,
                        )
                    )

        # Sort tokens by starting offset
        tokens.sort(key=lambda t: t.start_char)
        return tokens

    def pad_emojis_with_whitespace(self, text: str) -> str:
        """Surround emojis and emoticons with whitespace to ensure clean token boundaries."""
        if not text:
            return ""

        def _pad(match: _re_engine.Match) -> str:
            return f" {match.group()} "

        spaced = self.EMOJI_REGEX.sub(_pad, text)

        if self.EMOTICON_REGEX:
            def _pad_emoticon(match: _re_engine.Match) -> str:
                return f" {match.group(1)} "
            spaced = self.EMOTICON_REGEX.sub(_pad_emoticon, spaced)

        return " ".join(spaced.split())
