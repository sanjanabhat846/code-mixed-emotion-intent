"""Unit tests for EmojiHandler module."""

import pytest
from preprocessing.emoji_handler import EmojiHandler


def test_is_emoji():
    handler = EmojiHandler()
    assert handler.is_emoji("🎉") is True
    assert handler.is_emoji("😄") is True
    assert handler.is_emoji("❤️") is True
    assert handler.is_emoji("hello") is False
    assert handler.is_emoji("123") is False
    assert handler.is_emoji("!@#") is False


def test_extract_emojis_with_offsets():
    handler = EmojiHandler()
    text = "Super result banta! 🎉 Feeling happy 😄"
    extracted = handler.extract_emojis(text)

    assert len(extracted) == 2
    assert extracted[0].emoji == "🎉"
    assert extracted[0].description == "party_popper"
    assert text[extracted[0].start_char : extracted[0].end_char] == "🎉"

    assert extracted[1].emoji == "😄"
    assert "grinning" in extracted[1].description


def test_pad_emojis_with_whitespace():
    handler = EmojiHandler()
    text = "Great news🎉party time"
    padded = handler.pad_emojis_with_whitespace(text)
    assert padded == "Great news 🎉 party time"


def test_emojis_in_multilingual_context():
    handler = EmojiHandler()
    text = "ಧನ್ಯವಾದಗಳು guru 🙏 shukriya bhai ❤️"
    extracted = handler.extract_emojis(text)
    assert len(extracted) == 2
    assert extracted[0].emoji == "🙏"
    assert extracted[0].description == "folded_hands"
    assert extracted[1].emoji == "❤️"
    assert extracted[1].description == "red_heart"
