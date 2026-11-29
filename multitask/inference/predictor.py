"""
multitask/inference/predictor.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MultiTaskPredictor: inference engine for single-turn and batch predictions.

Combines:
  1. Preprocessing normalization (via PreprocessingPipeline when available)
  2. Subword tokenization
  3. MultiTaskModel inference
  4. Output decoding:
     • Emotion labels with sigmoid probabilities
     • Intent class label with softmax confidence
     • Token-level LID tags mapped back to input words
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from multitask.model.multitask_model import (
    EMOTION_LABELS,
    INTENT_LABELS,
    LID_LABELS,
    MultiTaskModel,
)

logger = logging.getLogger(__name__)


class MultiTaskPredictor:
    """End-to-end inference for Indian Code-Mixed text."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        device: str | torch.device = "cpu",
        emotion_threshold: float = 0.5,
        use_preprocessor: bool = True,
    ) -> None:
        self.device = torch.device(device)
        self.emotion_threshold = emotion_threshold
        self.checkpoint_dir = Path(checkpoint_dir)

        # Load trained MultiTaskModel
        self.model = MultiTaskModel.from_pretrained(self.checkpoint_dir)
        self.model.to(self.device)
        self.model.eval()

        self.tokenizer = self.model.tokenizer

        # Optional PreprocessingPipeline integration
        self.preprocessor = None
        if use_preprocessor:
            try:
                from preprocessing.pipeline import PreprocessingPipeline
                self.preprocessor = PreprocessingPipeline()
                logger.info("PreprocessingPipeline initialized for MultiTaskPredictor.")
            except Exception as e:
                logger.debug("PreprocessingPipeline not loaded: %s", e)

    def predict(
        self,
        text: str,
        language_pair: str = "hindi_english",
    ) -> dict[str, Any]:
        """
        Run inference on a single utterance.

        Parameters
        ----------
        text : str
            Input utterance (raw or code-mixed).
        language_pair : str
            'hindi_english' or 'kannada_english'.

        Returns
        -------
        dict with:
          - 'normalized_text': processed string
          - 'emotions': list of detected emotion labels
          - 'emotion_scores': dict[str, float]
          - 'intent': predicted intent string
          - 'intent_confidence': float
          - 'token_lids': list of dicts with word and tag
        """
        norm_text = text
        if self.preprocessor is not None:
            try:
                res = self.preprocessor.process(text, language_pair=language_pair)
                if isinstance(res, dict):
                    norm_text = res.get("normalized_text") or text
                else:
                    norm_text = getattr(res, "normalized_text", None) or text
            except Exception:
                norm_text = text

        tokens_enc = self.tokenizer(
            norm_text,
            max_length=self.model.max_seq_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
            return_offsets_mapping=True,
        )

        input_ids = tokens_enc["input_ids"].to(self.device)
        attention_mask = tokens_enc["attention_mask"].to(self.device)
        offsets = tokens_enc["offset_mapping"][0].tolist()

        with torch.no_grad():
            output = self.model(input_ids=input_ids, attention_mask=attention_mask)

            # Emotions: Sigmoid
            em_probs = torch.sigmoid(output.emotion_logits)[0].cpu().numpy()
            emotions = [
                EMOTION_LABELS[i]
                for i, p in enumerate(em_probs)
                if p >= self.emotion_threshold
            ]
            if not emotions:
                # Fallback to class with maximum probability if none pass threshold
                best_idx = int(np.argmax(em_probs))
                emotions = [EMOTION_LABELS[best_idx]]

            em_scores = {EMOTION_LABELS[i]: float(em_probs[i]) for i in range(len(EMOTION_LABELS))}

            # Intent: Softmax
            int_probs = torch.softmax(output.intent_logits, dim=-1)[0].cpu().numpy()
            int_idx = int(np.argmax(int_probs))
            intent = INTENT_LABELS[int_idx]
            int_conf = float(int_probs[int_idx])

            # LID: Argmax per token
            lid_preds = output.lid_logits[0].argmax(dim=-1).cpu().numpy()

            # Align subword predictions to non-special words
            words = norm_text.split()
            token_lids = []
            for w in words:
                token_lids.append({"word": w, "tag": "OTHER"})

            # Fill in tags based on character offsets
            for i, (start, end) in enumerate(offsets):
                if start == 0 and end == 0:
                    continue
                tag_idx = int(lid_preds[i])
                tag = LID_LABELS[tag_idx]
                # Map to words
                char_idx = start
                w_start = 0
                for w_idx, w in enumerate(words):
                    w_end = w_start + len(w)
                    if w_start <= char_idx <= w_end:
                        token_lids[w_idx]["tag"] = tag
                        break
                    w_start = w_end + 1

        return {
            "normalized_text": norm_text,
            "emotions": emotions,
            "emotion_scores": em_scores,
            "intent": intent,
            "intent_confidence": int_conf,
            "token_lids": token_lids,
        }

    def predict_batch(
        self,
        texts: list[str],
        language_pair: str = "hindi_english",
    ) -> list[dict[str, Any]]:
        """Run prediction on a list of texts."""
        return [self.predict(t, language_pair=language_pair) for t in texts]
