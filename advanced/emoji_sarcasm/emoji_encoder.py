"""
advanced/emoji_sarcasm/emoji_encoder.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Emoji extraction, valence scoring, and embedding projection layer.
"""

from __future__ import annotations

import re
import torch
import torch.nn as nn

# Common code-mixed emoji sentiment weights
EMOJI_SENTIMENT_MAP = {
    "😂": 0.8, "🤣": 0.9, "❤️": 1.0, "😍": 0.9, "👍": 0.6, "🔥": 0.7, "🎉": 0.8,
    "🙏": 0.5, "😊": 0.7, "🥰": 0.9, "✨": 0.5, "😎": 0.6,
    "😭": -0.8, "💔": -1.0, "😡": -0.9, "🤬": -1.0, "😢": -0.7, "😞": -0.6,
    "👎": -0.6, "🙄": -0.5, "😒": -0.5, "🤦": -0.6, "🤡": -0.7,
}


def extract_emojis(text: str) -> list[str]:
    """Extract emoji characters from text."""
    # Matches common Unicode emoji blocks
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"  # emoticons
        "\U0001F300-\U0001F5FF"  # symbols & pictographs
        "\U0001F680-\U0001F6FF"  # transport & map
        "\U0001F1E0-\U0001F1FF"  # flags
        "\U00002702-\U000027B0"
        "\U000024C2-\U0001F251"
        "]+",
        flags=re.UNICODE,
    )
    matches = emoji_pattern.findall(text)
    # Flatten single emojis
    emojis = []
    for m in matches:
        emojis.extend(list(m))
    return emojis


def compute_emoji_valence(emojis: list[str]) -> float:
    """Return average sentiment valence of emojis in [-1.0, 1.0]."""
    if not emojis:
        return 0.0
    valences = [EMOJI_SENTIMENT_MAP.get(e, 0.0) for e in emojis]
    return float(sum(valences) / len(valences))


class EmojiEmbeddingProjection(nn.Module):
    """
    Extracts emoji features (count, valence, presence) and projects them
    to a dense embedding vector that can be concatenated to transformer pooled outputs.
    """

    def __init__(self, out_dim: int = 32) -> None:
        super().__init__()
        # Input features: [count, positive_sum, negative_sum, net_valence]
        self.fc = nn.Sequential(
            nn.Linear(4, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
        )

    def extract_features(self, texts: list[str], device: torch.device) -> torch.Tensor:
        """Extract a [B, 4] tensor of emoji statistics."""
        feats = []
        for t in texts:
            emojis = extract_emojis(t)
            count = float(len(emojis))
            pos_sum = sum(EMOJI_SENTIMENT_MAP.get(e, 0.0) for e in emojis if EMOJI_SENTIMENT_MAP.get(e, 0.0) > 0)
            neg_sum = sum(abs(EMOJI_SENTIMENT_MAP.get(e, 0.0)) for e in emojis if EMOJI_SENTIMENT_MAP.get(e, 0.0) < 0)
            valence = compute_emoji_valence(emojis)
            feats.append([count, pos_sum, neg_sum, valence])

        return torch.tensor(feats, dtype=torch.float32, device=device)

    def forward(self, texts: list[str], device: torch.device) -> torch.Tensor:
        """Return projected emoji embeddings [B, out_dim]."""
        raw_feats = self.extract_features(texts, device)
        return self.fc(raw_feats)
