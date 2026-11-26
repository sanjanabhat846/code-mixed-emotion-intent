"""
advanced/explainability/visualizer.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Visualizer for token-level prediction explanations.
"""

from __future__ import annotations

import html


class ExplanationVisualizer:
    """Formats word-importance attribution scores into colored terminal text and HTML."""

    @staticmethod
    def render_terminal(tokens: list[str], attributions: list[float]) -> str:
        """Render tokens with green color intensity corresponding to attribution."""
        rendered = []
        max_attr = max(attributions) if attributions and max(attributions) > 0 else 1.0

        for tok, attr in zip(tokens, attributions):
            intensity = int((attr / max_attr) * 5)
            if intensity >= 4:
                # Bright Green
                rendered.append(f"\033[1;32m{tok}\033[0m")
            elif intensity >= 2:
                # Dim Green
                rendered.append(f"\033[32m{tok}\033[0m")
            else:
                rendered.append(tok)

        return " ".join(rendered)

    @staticmethod
    def render_html(tokens: list[str], attributions: list[float]) -> str:
        """Render HTML spans with alpha transparency background highlights."""
        spans = []
        max_attr = max(attributions) if attributions and max(attributions) > 0 else 1.0

        for tok, attr in zip(tokens, attributions):
            alpha = min(0.9, (attr / max_attr) * 0.8 + 0.1) if attr > 0.05 else 0.0
            color = f"rgba(46, 204, 113, {alpha:.2f})"
            escaped_tok = html.escape(tok)
            spans.append(f'<span style="background-color: {color}; padding: 2px 4px; border-radius: 3px;">{escaped_tok}</span>')

        return " ".join(spans)
