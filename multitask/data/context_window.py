"""
multitask/data/context_window.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Context window builder for conversational multi-turn data.

Prepends up to ``max_prev_turns`` previous utterances to each record's
``normalized_text``, separated by the tokenizer's separator token.

Status: SCAFFOLDED — context window is DISABLED by default
(``context_window.enabled: false`` in multitask_config.yaml) because the current
JSONL schema does not include ``conversation_id`` or turn ordering fields.

Enable once conversation threading metadata is added to the records.

Usage
-----
    from multitask.data.context_window import ConversationContextBuilder
    builder = ConversationContextBuilder(max_prev_turns=2)
    enriched_records = builder.build(records)
    # Each record now has an augmented "context_text" field if conversation_id exists
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

logger = logging.getLogger(__name__)


class ConversationContextBuilder:
    """
    Groups records by ``conversation_id``, sorts by turn, and prepends
    previous utterances as context.

    Parameters
    ----------
    max_prev_turns : int
        Maximum number of previous turns to prepend (default 2).
    separator : str
        Token inserted between turns (default "[SEP]").
    text_field : str
        Field name to use as the utterance text (default "normalized_text").
    output_field : str
        Field where the context-augmented text is written (default "context_text").
    enabled : bool
        If False, ``build()`` returns records unchanged (safe no-op when
        conversation IDs are unavailable).
    """

    def __init__(
        self,
        max_prev_turns: int = 2,
        separator: str = "[SEP]",
        text_field: str = "normalized_text",
        output_field: str = "context_text",
        enabled: bool = False,
    ) -> None:
        self.max_prev_turns = max_prev_turns
        self.separator      = separator
        self.text_field     = text_field
        self.output_field   = output_field
        self.enabled        = enabled

    def build(self, records: list[dict]) -> list[dict]:
        """
        Augment records with conversational context.

        If ``enabled=False`` or no record has a ``conversation_id``, the original
        list is returned unchanged (each record gets ``context_text = normalized_text``
        for downstream compatibility).

        Parameters
        ----------
        records : list[dict]  — preprocessed JSONL records

        Returns
        -------
        list[dict]  — same records, each with ``context_text`` added
        """
        # Always populate context_text for downstream compatibility
        for rec in records:
            rec.setdefault(self.output_field, rec.get(self.text_field, ""))

        if not self.enabled:
            return records

        # Check whether conversation metadata is present
        has_conv_id = any("conversation_id" in r for r in records)
        if not has_conv_id:
            logger.warning(
                "ConversationContextBuilder is enabled but no records have "
                "'conversation_id'. Falling back to single-utterance mode."
            )
            return records

        # Group by conversation_id
        convs: dict[str, list[dict]] = defaultdict(list)
        for rec in records:
            cid = rec.get("conversation_id", rec["message_id"])
            convs[cid].append(rec)

        # Sort by turn_index within each conversation
        for cid in convs:
            convs[cid].sort(key=lambda r: r.get("turn_index", 0))

        # Build context-augmented texts
        for cid, turns in convs.items():
            for t_idx, turn in enumerate(turns):
                prev_texts = [
                    turns[i].get(self.text_field, "")
                    for i in range(max(0, t_idx - self.max_prev_turns), t_idx)
                ]
                if prev_texts:
                    context = f" {self.separator} ".join(prev_texts)
                    curr    = turn.get(self.text_field, "")
                    turn[self.output_field] = f"{context} {self.separator} {curr}"
                # else: context_text already set to normalized_text above

        n_with_context = sum(
            1 for r in records
            if r.get(self.output_field, "") != r.get(self.text_field, "")
        )
        logger.info(
            "ConversationContextBuilder: %d / %d records augmented with context",
            n_with_context, len(records),
        )
        return records

    @classmethod
    def from_config(cls, cfg: dict) -> "ConversationContextBuilder":
        """Build from the ``context_window`` section of multitask_config.yaml."""
        cw = cfg.get("context_window", {})
        return cls(
            max_prev_turns=cw.get("max_prev_turns", 2),
            separator=cw.get("separator_token", "[SEP]"),
            enabled=cw.get("enabled", False),
        )
