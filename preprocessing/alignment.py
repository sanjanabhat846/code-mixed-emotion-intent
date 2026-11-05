"""Token Offset and Character Alignment Module.

Maintains traceable Unicode character offsets linking normalized tokens back to
their exact start and end positions in the original message.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class OffsetAligner:
    """Performs monotonic character alignment between original text and normalized tokens."""

    @staticmethod
    def align_tokens_to_original(
        original_text: str,
        normalized_text: str,
        tokens: List[Any],
        spelling_replacements: Optional[Dict[str, str]] = None,
    ) -> List[Any]:
        """Align a sequence of tokens from normalized_text back to original_text.

        Updates each token's original_token, original_start_offset, and original_end_offset.
        If an exact alignment cannot be established with certainty, sets offsets to None.
        """
        if not original_text or not tokens:
            return tokens

        # Inversion of spelling replacements to check original forms: {canonical: [variants]}
        inverse_replacements: Dict[str, List[str]] = {}
        if spelling_replacements:
            for orig_var, canon in spelling_replacements.items():
                canon_lower = canon.lower()
                inverse_replacements.setdefault(canon_lower, []).append(orig_var)

        orig_cursor = 0
        orig_len = len(original_text)

        for span in tokens:
            tok_norm = span.normalized_token

            # Skip alignment if cursor has exceeded original text
            if orig_cursor >= orig_len:
                span.original_start_offset = None
                span.original_end_offset = None
                continue

            found_start: Optional[int] = None
            found_end: Optional[int] = None

            # Candidate search strings to try in priority order
            candidates: List[str] = [tok_norm]

            # If spelling was normalized, candidate could be the original spelling
            if tok_norm.lower() in inverse_replacements:
                candidates.extend(inverse_replacements[tok_norm.lower()])

            # Priority 1: Exact substring match from cursor forward
            for cand in candidates:
                # Case-preserving match
                pos = original_text.find(cand, orig_cursor)
                if pos != -1 and (pos - orig_cursor) < 40:  # Proximity threshold
                    found_start = pos
                    found_end = pos + len(cand)
                    break

                # Case-insensitive match
                sub_orig = original_text[orig_cursor:]
                lower_sub = sub_orig.lower()
                lower_cand = cand.lower()
                pos_ci = lower_sub.find(lower_cand)
                if pos_ci != -1 and pos_ci < 40:
                    found_start = orig_cursor + pos_ci
                    found_end = found_start + len(cand)
                    break

            # Priority 2: Repeated character expansion (e.g. 'soo' matching 'sooooooo')
            if found_start is None and re.match(r"^[a-zA-Z]+$", tok_norm) and len(tok_norm) >= 2:
                # Build regex where repeated characters match 1 or more
                # e.g., 'soo' -> s+o+
                pattern_parts = []
                for char in tok_norm:
                    pattern_parts.append(re.escape(char) + "+")
                regex_pattern = "".join(pattern_parts)
                try:
                    match = re.search(regex_pattern, original_text[orig_cursor:], flags=re.IGNORECASE)
                    if match and match.start() < 40:
                        found_start = orig_cursor + match.start()
                        found_end = orig_cursor + match.end()
                except Exception:
                    pass

            # Priority 3: Punctuation run matching (e.g. '!!' matching '!!!!!!')
            if found_start is None and len(tok_norm) > 0 and all(c in "!?.~-" for c in tok_norm):
                char = tok_norm[0]
                punct_pat = re.escape(char) + "+"
                match = re.search(punct_pat, original_text[orig_cursor:])
                if match and match.start() < 40:
                    found_start = orig_cursor + match.start()
                    found_end = orig_cursor + match.end()

            # Record alignment results
            if found_start is not None and found_end is not None:
                span.original_start_offset = found_start
                span.original_end_offset = found_end
                span.original_token = original_text[found_start:found_end]
                orig_cursor = found_end
            else:
                # Mark alignment as unavailable rather than inventing offsets
                span.original_start_offset = None
                span.original_end_offset = None
                # Retain original token as normalized fallback
                if not span.original_token:
                    span.original_token = tok_norm

        return tokens
