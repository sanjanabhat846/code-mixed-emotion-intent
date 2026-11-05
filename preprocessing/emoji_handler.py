"""Emoji Handler Module.

Detects, isolates, and annotates emoji characters while strictly preserving
their position and avoiding fixed-emotion reductionism.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import re
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class EmojiToken:
    """Representation of an isolated emoji token and its positional metadata."""

    emoji: str
    description: str
    start_char: int
    end_char: int


class EmojiHandler:
    """Detects emojis, extracts semantic descriptions, and preserves positional tokens."""

    # Unicode emoji ranges: Miscellaneous Symbols, Dingbats, Emoticons, Transport/Map, Supplemental Symbols
    EMOJI_REGEX = re.compile(
        r"["
        r"\U0001F600-\U0001F64F"  # Emoticons
        r"\U0001F300-\U0001F5FF"  # Misc Symbols and Pictographs
        r"\U0001F680-\U0001F6FF"  # Transport and Map
        r"\U0001F700-\U0001F77F"  # Alchemical Symbols
        r"\U0001F780-\U0001F7FF"  # Geometric Shapes Extended
        r"\U0001F800-\U0001F8FF"  # Supplemental Arrows-C
        r"\U0001F900-\U0001F9FF"  # Supplemental Symbols and Pictographs
        r"\U0001FA00-\U0001FA6F"  # Chess Symbols
        r"\U0001FA70-\U0001FAFF"  # Symbols and Pictographs Extended-A
        r"\U00002702-\U000027B0"  # Dingbats
        r"\U000024C2-\U0001F251"  # Enclosed Characters
        r"]+",
        flags=re.UNICODE,
    )

    # Standard descriptive lexicon for high-frequency code-mixed digital emojis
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

    def is_emoji(self, text: str) -> bool:
        """Check if a string consists exclusively of emoji characters."""
        if not text:
            return False
        return bool(self.EMOJI_REGEX.fullmatch(text.strip()))

    def extract_emojis(self, text: str) -> List[EmojiToken]:
        """Extract all emojis with their start/end character offsets and descriptions."""
        if not text:
            return []

        tokens: List[EmojiToken] = []
        for match in self.EMOJI_REGEX.finditer(text):
            emoji_str = match.group()
            desc = self.get_description(emoji_str)
            tokens.append(
                EmojiToken(
                    emoji=emoji_str,
                    description=desc,
                    start_char=match.start(),
                    end_char=match.end(),
                )
            )
        return tokens

    def get_description(self, emoji_str: str) -> str:
        """Retrieve standard semantic descriptor for an emoji, avoiding affective presumption."""
        if emoji_str in self.COMMON_EMOJI_DESCRIPTIONS:
            return self.COMMON_EMOJI_DESCRIPTIONS[emoji_str]
        # Return generic hex representation if specific name not indexed
        hex_codes = "_".join(f"u{ord(c):x}" for c in emoji_str)
        return f"emoji_{hex_codes}"

    def pad_emojis_with_whitespace(self, text: str) -> str:
        """Surround emojis with whitespace to ensure clean token boundaries."""
        if not text:
            return ""

        def _pad(match: re.Match) -> str:
            return f" {match.group()} "

        spaced = self.EMOJI_REGEX.sub(_pad, text)
        return " ".join(spaced.split())
