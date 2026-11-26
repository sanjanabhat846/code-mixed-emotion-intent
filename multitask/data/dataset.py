"""
multitask/data/dataset.py
━━━━━━━━━━━━━━━━━━━━━━━━
PyTorch Dataset for the multi-task model.

Tokenises ``normalized_text``, aligns token-level LID tags to subword offsets,
binarises emotion labels, and returns integer intent labels — all in one
``__getitem__`` call.

Usage
-----
    from multitask.data.dataset import MultiTaskDataset
    ds = MultiTaskDataset.from_records(records, tokenizer, language_pair="hindi_english")
    item = ds[0]
    # item["input_ids"], item["attention_mask"],
    # item["emotion_labels"], item["intent_label"],
    # item["lid_labels"], item["lid_loss_mask"]
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

# ── Label constants (match baselines.common.data_loader exactly) ──────────────
EMOTION_LABELS = ["ANGER", "FEAR", "JOY", "NEUTRAL", "SADNESS", "STRESS_FRUSTRATION"]
INTENT_LABELS  = ["ASKING_INFORMATION", "GRATITUDE", "MAKING_REQUEST",
                  "SEEKING_HELP", "SEEKING_MOTIVATION", "VENTING"]
LID_LABELS     = ["KN", "HI", "EN", "EMOJI", "OTHER"]
LID2IDX        = {t: i for i, t in enumerate(LID_LABELS)}

EMOTION2IDX = {l: i for i, l in enumerate(EMOTION_LABELS)}
INTENT2IDX  = {l: i for i, l in enumerate(INTENT_LABELS)}


class MultiTaskDataset(Dataset):
    """
    Multi-task dataset wrapping preprocessed JSONL records.

    Each item is a dict with keys:
      input_ids      : LongTensor [max_seq_len]
      attention_mask : LongTensor [max_seq_len]
      emotion_labels : FloatTensor [6]  — multi-label binary
      intent_label   : LongTensor scalar — class index
      lid_labels     : LongTensor [max_seq_len]  — per-subword LID tag (-100 = pad)
      lid_loss_mask  : FloatTensor [max_seq_len] — 1 keep, 0 mask (unverified tokens)

    Parameters
    ----------
    records       : list of preprocessed JSONL record dicts
    tokenizer     : HuggingFace fast tokenizer (must support return_offsets_mapping)
    language_pair : str  — used to decide whether to mask automatic LID labels
    max_seq_length : int
    mask_automatic_lid : bool
        If True, LID loss is masked for records where ``language_prediction_status``
        is not ``"BENCHMARK"`` (i.e. auto-predicted KN-EN labels).
    confidence_threshold : float
        Tokens with ``language_confidence`` below this are masked from LID loss.
    """

    def __init__(
        self,
        records: list[dict],
        tokenizer,
        language_pair: str = "hindi_english",
        max_seq_length: int = 128,
        mask_automatic_lid: bool = True,
        confidence_threshold: float = 0.65,
    ) -> None:
        self.records              = records
        self.tokenizer            = tokenizer
        self.language_pair        = language_pair
        self.max_seq_length       = max_seq_length
        self.mask_automatic_lid   = mask_automatic_lid
        self.confidence_threshold = confidence_threshold

        # Pre-filter UNRESOLVED_AMBIGUOUS intent records
        before = len(self.records)
        self.records = [
            r for r in self.records
            if r.get("intent_label", "") != "UNRESOLVED_AMBIGUOUS"
        ]
        dropped = before - len(self.records)
        if dropped:
            logger.info("Dropped %d UNRESOLVED_AMBIGUOUS records", dropped)

    # ── Constructors ──────────────────────────────────────────────────────────

    @classmethod
    def from_records(
        cls,
        records: list[dict],
        tokenizer,
        language_pair: str = "hindi_english",
        max_seq_length: int = 128,
        **kwargs,
    ) -> "MultiTaskDataset":
        return cls(records, tokenizer, language_pair, max_seq_length, **kwargs)

    @classmethod
    def from_jsonl(
        cls,
        path: str | Path,
        tokenizer,
        language_pair: str,
        max_seq_length: int = 128,
        **kwargs,
    ) -> "MultiTaskDataset":
        """Load directly from a .jsonl file."""
        import json
        records = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return cls(records, tokenizer, language_pair, max_seq_length, **kwargs)

    # ── Dataset interface ─────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.records[idx]
        text = rec.get("normalized_text") or rec.get("original_text", "")

        # ── Tokenise with offset mapping for LID alignment ────────────────────
        enc = self.tokenizer(
            text,
            max_length=self.max_seq_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
            return_offsets_mapping=True,
        )

        input_ids      = enc["input_ids"].squeeze(0)        # [L]
        attention_mask = enc["attention_mask"].squeeze(0)   # [L]
        offset_mapping = enc["offset_mapping"].squeeze(0)   # [L, 2]

        # ── Emotion labels — multi-label binary ───────────────────────────────
        raw_em = rec.get("emotion_labels") or ["NEUTRAL"]
        em_vec = torch.zeros(len(EMOTION_LABELS), dtype=torch.float32)
        for lbl in raw_em:
            if lbl in EMOTION2IDX:
                em_vec[EMOTION2IDX[lbl]] = 1.0

        # ── Intent label — class index ────────────────────────────────────────
        raw_intent = rec.get("intent_label", "VENTING")
        intent_idx = INTENT2IDX.get(raw_intent, INTENT2IDX["VENTING"])
        intent_label = torch.tensor(intent_idx, dtype=torch.long)

        # ── LID labels — per subword token ───────────────────────────────────
        lid_labels, lid_loss_mask = self._align_lid_labels(
            rec, offset_mapping, len(input_ids), text
        )

        return {
            "input_ids":      input_ids,
            "attention_mask": attention_mask,
            "emotion_labels": em_vec,
            "intent_label":   intent_label,
            "lid_labels":     lid_labels,
            "lid_loss_mask":  lid_loss_mask,
        }

    # ── LID alignment ─────────────────────────────────────────────────────────

    def _align_lid_labels(
        self,
        rec: dict,
        offset_mapping: torch.Tensor,
        seq_len: int,
        text: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Align character-level LID tags from the token_language_tags field
        to subword token positions using offset mapping.

        Returns
        -------
        lid_labels : LongTensor [seq_len]  — class index; -100 for pad/special
        lid_loss_mask : FloatTensor [seq_len] — 1 for valid, 0 for masked
        """
        lid_labels    = torch.full((seq_len,), -100, dtype=torch.long)
        lid_loss_mask = torch.zeros(seq_len, dtype=torch.float32)

        # Determine if this record has verified LID annotations
        lang_pred_status = rec.get("language_prediction_status", "AUTOMATIC")
        is_verified = lang_pred_status in {"BENCHMARK", "MANUAL_REVIEW"}

        # Build a char-index → (tag, confidence) lookup from token_language_tags
        # (Falls back gracefully if field is absent — scaffold data)
        token_tags: list[dict] = rec.get("token_language_tags") or []
        char_to_lid: dict[int, tuple[str, float]] = {}
        for tok in token_tags:
            tag   = tok.get("tag", "OTHER")
            start = tok.get("start_char", 0)
            end   = tok.get("end_char", 0)
            conf  = float(tok.get("language_confidence", 1.0))
            for c in range(start, end):
                char_to_lid[c] = (tag, conf)

        # Map each subword span to a LID label
        for i, (sub_start, sub_end) in enumerate(offset_mapping.tolist()):
            # Skip special tokens (offset = [0, 0])
            if sub_start == 0 and sub_end == 0:
                continue

            # Find the LID tag for the character span
            # Use majority vote over characters in the span
            tags_in_span: list[str] = []
            confs_in_span: list[float] = []
            for c in range(int(sub_start), int(sub_end)):
                if c in char_to_lid:
                    t, conf = char_to_lid[c]
                    tags_in_span.append(t)
                    confs_in_span.append(conf)

            if tags_in_span:
                # Majority vote
                from collections import Counter
                tag = Counter(tags_in_span).most_common(1)[0][0]
                avg_conf = float(np.mean(confs_in_span))
            else:
                tag      = "OTHER"
                avg_conf = 1.0

            lid_idx = LID2IDX.get(tag, LID2IDX["OTHER"])
            lid_labels[i] = lid_idx

            # Loss mask: include only if verified AND above confidence threshold
            if self.mask_automatic_lid:
                keep = is_verified and (avg_conf >= self.confidence_threshold)
            else:
                keep = avg_conf >= self.confidence_threshold

            lid_loss_mask[i] = 1.0 if keep else 0.0

        return lid_labels, lid_loss_mask


# ── Scaffold-data factory (for testing without real processed files) ───────────

def build_scaffold_dataset(
    tokenizer,
    language_pair: str = "hindi_english",
    n_samples: int = 300,
    seed: int = 42,
    max_seq_length: int = 128,
) -> MultiTaskDataset:
    """
    Build a MultiTaskDataset backed by synthetic scaffold records.
    Uses BaselineDataLoader's scaffold generator for consistency with Phase 4.
    """
    from baselines.common.data_loader import _generate_scaffold, _load_config
    cfg = _load_config()
    records = _generate_scaffold(language_pair, n_samples, seed, cfg)
    # Add minimal LID fields so the dataset doesn't crash
    for r in records:
        if "token_language_tags" not in r:
            r["token_language_tags"] = []
        r["language_prediction_status"] = "AUTOMATIC"
    return MultiTaskDataset(records, tokenizer, language_pair, max_seq_length)
