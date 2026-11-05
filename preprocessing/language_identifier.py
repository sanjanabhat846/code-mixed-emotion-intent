"""Token-Level Language Identification Module for Indian Code-Mixed Utterances.

Implements a layered architecture for identifying token-level language:
1. Script detection (native Kannada & Devanagari Unicode)
2. Orthographic & special token rules (Emojis, emoticons, URLs, mentions, numbers, punctuation)
3. Lexicon matching (high-coverage Romanized Kannada, Hindi, and English vocabularies)
4. Context-aware sequence disambiguation for cross-lingual ambiguous tokens
5. Character n-gram probabilistic modeling with smoothed log-likelihoods
6. Calibrated confidence scoring and uncertainty/manual review flagging.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import logging
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Set, Tuple
import yaml

from .script_detector import Script, ScriptDetector
from .tokenization import TokenSpan

logger = logging.getLogger(__name__)


@dataclass
class LanguagePrediction:
    """Rich language prediction result for an individual token."""

    token: str
    language_tag: str
    confidence: float
    method: str
    is_ambiguous: bool
    requires_review: bool
    probabilities: Dict[str, float]


class LanguageIdentifier:
    """Production-conscious, multi-strategy code-mixed token language identification engine."""

    # Canonical language tags supported
    SUPPORTED_TAGS = {"KN", "HI", "EN", "EMOJI", "OTHER"}

    def __init__(
        self,
        confidence_threshold: float = 0.65,
        resources_dir: Optional[Path | str] = None,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.script_detector = ScriptDetector()

        # Locate language resources directory
        base_dir = Path(__file__).resolve().parent
        self.resources_dir = Path(resources_dir) if resources_dir else base_dir / "language_resources"

        self._load_lexicons()
        self._init_ngram_profiles()

    def _load_lexicons(self) -> None:
        """Load curated Romanized and English vocabularies and ambiguity rules."""
        self.kn_lexicon: Set[str] = set()
        self.hi_lexicon: Set[str] = set()
        self.en_lexicon: Set[str] = set()
        self.ambiguous_rules: Dict[str, Any] = {}

        kn_file = self.resources_dir / "kannada_roman_lexicon.txt"
        hi_file = self.resources_dir / "hindi_roman_lexicon.txt"
        en_file = self.resources_dir / "english_lexicon.txt"
        amb_file = self.resources_dir / "ambiguous_words.yaml"

        if kn_file.exists():
            with open(kn_file, "r", encoding="utf-8") as f:
                self.kn_lexicon = {line.strip().lower() for line in f if line.strip() and not line.startswith("#")}

        if hi_file.exists():
            with open(hi_file, "r", encoding="utf-8") as f:
                self.hi_lexicon = {line.strip().lower() for line in f if line.strip() and not line.startswith("#")}

        if en_file.exists():
            with open(en_file, "r", encoding="utf-8") as f:
                self.en_lexicon = {line.strip().lower() for line in f if line.strip() and not line.startswith("#")}

        if amb_file.exists():
            try:
                with open(amb_file, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f)
                    if isinstance(data, dict) and "ambiguous_tokens" in data:
                        self.ambiguous_rules = data["ambiguous_tokens"]
            except Exception as e:
                logger.warning("Could not load ambiguous words config %s: %s", amb_file, e)

        # Common cross-lingual particles
        self.kn_postpositions = {"ge", "kke", "alli", "inda", "annu", "na", "re", "kano", "kanri", "ide", "idhe", "ive"}
        self.hi_postpositions = {"ka", "ki", "ke", "ko", "se", "me", "mein", "pe", "par", "tak", "liye", "bhi", "toh", "hai", "tha"}

    def _init_ngram_profiles(self) -> None:
        """Build character tri/quad-gram frequency distributions for statistical fallback."""
        self.kn_ngrams = self._build_ngram_profile(self.kn_lexicon, n=3)
        self.hi_ngrams = self._build_ngram_profile(self.hi_lexicon, n=3)
        self.en_ngrams = self._build_ngram_profile(self.en_lexicon, n=3)

    @staticmethod
    def _build_ngram_profile(words: Set[str], n: int = 3) -> Counter[str]:
        counter: Counter[str] = Counter()
        for w in words:
            padded = f"_{w.lower()}_"
            for i in range(len(padded) - n + 1):
                counter[padded[i : i + n]] += 1
        return counter

    def _score_ngrams(self, word: str, profile: Counter[str], n: int = 3) -> float:
        padded = f"_{word.lower()}_"
        total = sum(profile.values())
        vocab_size = len(profile) + 100
        if total == 0:
            return -100.0
        score = 0.0
        for i in range(len(padded) - n + 1):
            ngram = padded[i : i + n]
            count = profile.get(ngram, 0)
            score += math.log((count + 1.0) / (total + vocab_size))
        return score

    def _disambiguate_with_context(
        self,
        token_lower: str,
        token_index: int,
        all_tokens: List[str],
        language_pair_hint: Optional[str] = None,
    ) -> Optional[Tuple[str, float]]:
        """Context-aware sequence disambiguation using surrounding tokens and grammatical cues."""
        if token_lower not in self.ambiguous_rules:
            return None

        rule = self.ambiguous_rules[token_lower]

        # Gather context window (2 tokens before, 2 tokens after)
        start_idx = max(0, token_index - 2)
        end_idx = min(len(all_tokens), token_index + 3)
        context_window = [
            all_tokens[i].lower().strip(".,!?:;\"'()[]{}")
            for i in range(start_idx, end_idx)
            if i != token_index
        ]

        # Check surrounding words against rule neighbors
        hi_neighbors = set(rule.get("hi_neighbors", []))
        en_neighbors = set(rule.get("en_neighbors", []))
        kn_neighbors = set(rule.get("kn_neighbors", []))

        hi_matches = sum(1 for w in context_window if w in hi_neighbors or w in self.hi_lexicon)
        en_matches = sum(1 for w in context_window if w in en_neighbors or w in self.en_lexicon)
        kn_matches = sum(1 for w in context_window if w in kn_neighbors or w in self.kn_lexicon)

        # Look at immediate adjacent tokens
        prev_tok = all_tokens[token_index - 1].lower() if token_index > 0 else ""
        next_tok = all_tokens[token_index + 1].lower() if token_index + 1 < len(all_tokens) else ""

        if "kannada" in str(language_pair_hint) or kn_matches > 0:
            if kn_matches > en_matches or prev_tok in self.kn_lexicon or next_tok in self.kn_lexicon:
                return "KN", 0.88
            if en_matches > kn_matches or prev_tok in self.en_lexicon or next_tok in self.en_lexicon:
                return "EN", 0.88

        if "hindi" in str(language_pair_hint) or hi_matches > 0:
            if hi_matches > en_matches or prev_tok in self.hi_lexicon or next_tok in self.hi_lexicon:
                return "HI", 0.88
            if en_matches > hi_matches or prev_tok in self.en_lexicon or next_tok in self.en_lexicon:
                return "EN", 0.88

        # Fallback to language-pair default
        if "kannada" in str(language_pair_hint):
            default_tag = rule.get("default_kn", "KN" if token_lower in self.kn_lexicon else "EN")
            return default_tag, 0.70
        elif "hindi" in str(language_pair_hint):
            default_tag = rule.get("default_hi", "HI" if token_lower in self.hi_lexicon else "EN")
            return default_tag, 0.70

        return rule.get("default_en", "EN"), 0.70

    def identify_token(
        self,
        token: str,
        token_index: int = 0,
        all_tokens: Optional[List[str]] = None,
        language_pair_hint: Optional[str] = None,
    ) -> LanguagePrediction:
        """Execute layered identification on an individual token with positional context."""
        tok = token.strip()
        if not tok:
            return LanguagePrediction(
                token=token,
                language_tag="OTHER",
                confidence=1.0,
                method="rule_empty",
                is_ambiguous=False,
                requires_review=False,
                probabilities={"OTHER": 1.0},
            )

        # 1. Script Detection (Native Kannada, Devanagari, Tamil, Telugu)
        script = self.script_detector.detect_token_script(tok)

        if script == Script.KANNADA:
            return LanguagePrediction(
                token=token,
                language_tag="KN",
                confidence=0.99,
                method="native_script",
                is_ambiguous=False,
                requires_review=False,
                probabilities={"KN": 0.99, "OTHER": 0.01},
            )
        elif script == Script.DEVANAGARI:
            return LanguagePrediction(
                token=token,
                language_tag="HI",
                confidence=0.99,
                method="native_script",
                is_ambiguous=False,
                requires_review=False,
                probabilities={"HI": 0.99, "OTHER": 0.01},
            )
        elif script in {Script.TAMIL, Script.TELUGU, Script.MALAYALAM, Script.BENGALI}:
            # Future Indic scripts marked as OTHER or specific tag
            tag = "TA" if script == Script.TAMIL else ("TE" if script == Script.TELUGU else "OTHER")
            return LanguagePrediction(
                token=token,
                language_tag=tag if tag in self.SUPPORTED_TAGS else "OTHER",
                confidence=0.99,
                method="native_script_indic",
                is_ambiguous=False,
                requires_review=False,
                probabilities={"OTHER": 0.99},
            )

        # 2. Orthographic & Special Tokens Rules
        if script == Script.EMOJI or self.script_detector.emoji_handler.is_emoji(tok) or self.script_detector.emoji_handler.is_emoticon(tok):
            return LanguagePrediction(
                token=token,
                language_tag="EMOJI",
                confidence=1.0,
                method="rule_emoji",
                is_ambiguous=False,
                requires_review=False,
                probabilities={"EMOJI": 1.0},
            )

        if tok.startswith("http") or tok.startswith("www.") or tok.startswith("@") or tok.startswith("#"):
            return LanguagePrediction(
                token=token,
                language_tag="OTHER",
                confidence=1.0,
                method="rule_special_token",
                is_ambiguous=False,
                requires_review=False,
                probabilities={"OTHER": 1.0},
            )

        if not any(c.isalpha() for c in tok):
            return LanguagePrediction(
                token=token,
                language_tag="OTHER",
                confidence=1.0,
                method="rule_non_alpha",
                is_ambiguous=False,
                requires_review=False,
                probabilities={"OTHER": 1.0},
            )

        # 3. Clean alphabetic token for Romanized analysis
        tok_clean = tok.lower().strip(".,!?:;\"'()[]{}")
        if not tok_clean:
            return LanguagePrediction(
                token=token,
                language_tag="OTHER",
                confidence=1.0,
                method="rule_punctuation",
                is_ambiguous=False,
                requires_review=False,
                probabilities={"OTHER": 1.0},
            )

        # 4. Context-aware Disambiguation for Ambiguous Tokens
        if all_tokens and tok_clean in self.ambiguous_rules:
            res = self._disambiguate_with_context(tok_clean, token_index, all_tokens, language_pair_hint)
            if res:
                tag, conf = res
                is_amb = conf < 0.85
                return LanguagePrediction(
                    token=token,
                    language_tag=tag,
                    confidence=conf,
                    method="context_disambiguation",
                    is_ambiguous=is_amb,
                    requires_review=conf < self.confidence_threshold,
                    probabilities={tag: conf, "OTHER": 1.0 - conf},
                )

        # 5. Grammatical Suffix / Postposition Rule (Kannada & Hindi)
        if "kannada" in str(language_pair_hint):
            if tok_clean in self.kn_postpositions:
                return LanguagePrediction(
                    token=token,
                    language_tag="KN",
                    confidence=0.96,
                    method="grammatical_postposition",
                    is_ambiguous=False,
                    requires_review=False,
                    probabilities={"KN": 0.96, "EN": 0.04},
                )
        elif "hindi" in str(language_pair_hint):
            if tok_clean in self.hi_postpositions and tok_clean not in {"me", "to", "is"}:
                return LanguagePrediction(
                    token=token,
                    language_tag="HI",
                    confidence=0.96,
                    method="grammatical_postposition",
                    is_ambiguous=False,
                    requires_review=False,
                    probabilities={"HI": 0.96, "EN": 0.04},
                )

        # 6. Exact Lexicon Matching
        in_kn = tok_clean in self.kn_lexicon
        in_hi = tok_clean in self.hi_lexicon
        in_en = tok_clean in self.en_lexicon

        # Language-pair specific exact match prioritization
        if "kannada" in str(language_pair_hint):
            if in_kn and not in_en:
                return LanguagePrediction(
                    token=token,
                    language_tag="KN",
                    confidence=0.96,
                    method="lexicon_exact",
                    is_ambiguous=False,
                    requires_review=False,
                    probabilities={"KN": 0.96, "EN": 0.04},
                )
            elif in_en and not in_kn:
                return LanguagePrediction(
                    token=token,
                    language_tag="EN",
                    confidence=0.95,
                    method="lexicon_exact",
                    is_ambiguous=False,
                    requires_review=False,
                    probabilities={"EN": 0.95, "KN": 0.05},
                )
            elif in_kn and in_en:
                # Ambiguous collision: check context if available
                res = self._disambiguate_with_context(tok_clean, token_index, all_tokens or [tok_clean], language_pair_hint)
                tag = res[0] if res else "KN"
                conf = res[1] if res else 0.70
                return LanguagePrediction(
                    token=token,
                    language_tag=tag,
                    confidence=conf,
                    method="lexicon_collision_resolved",
                    is_ambiguous=True,
                    requires_review=conf < self.confidence_threshold,
                    probabilities={tag: conf, "OTHER": 1.0 - conf},
                )
        elif "hindi" in str(language_pair_hint):
            if in_hi and not in_en:
                return LanguagePrediction(
                    token=token,
                    language_tag="HI",
                    confidence=0.96,
                    method="lexicon_exact",
                    is_ambiguous=False,
                    requires_review=False,
                    probabilities={"HI": 0.96, "EN": 0.04},
                )
            elif in_en and not in_hi:
                return LanguagePrediction(
                    token=token,
                    language_tag="EN",
                    confidence=0.95,
                    method="lexicon_exact",
                    is_ambiguous=False,
                    requires_review=False,
                    probabilities={"EN": 0.95, "HI": 0.05},
                )
            elif in_hi and in_en:
                res = self._disambiguate_with_context(tok_clean, token_index, all_tokens or [tok_clean], language_pair_hint)
                tag = res[0] if res else "HI"
                conf = res[1] if res else 0.70
                return LanguagePrediction(
                    token=token,
                    language_tag=tag,
                    confidence=conf,
                    method="lexicon_collision_resolved",
                    is_ambiguous=True,
                    requires_review=conf < self.confidence_threshold,
                    probabilities={tag: conf, "OTHER": 1.0 - conf},
                )

        # 7. Character N-Gram Statistical Fallback
        if re.match(r"^[a-zA-Z]+$", tok_clean) and len(tok_clean) >= 2:
            score_en = self._score_ngrams(tok_clean, self.en_ngrams)

            if "kannada" in str(language_pair_hint):
                score_kn = self._score_ngrams(tok_clean, self.kn_ngrams)
                # Compute 2-class softmax probability
                max_s = max(score_kn, score_en)
                exp_kn = math.exp(score_kn - max_s)
                exp_en = math.exp(score_en - max_s)
                p_kn = exp_kn / (exp_kn + exp_en)
                p_en = exp_en / (exp_kn + exp_en)

                pred_tag = "KN" if p_kn >= p_en else "EN"
                best_prob = max(p_kn, p_en)
                is_amb = abs(p_kn - p_en) < 0.20

                return LanguagePrediction(
                    token=token,
                    language_tag=pred_tag,
                    confidence=round(best_prob, 4),
                    method="ngram_probabilistic",
                    is_ambiguous=is_amb,
                    requires_review=best_prob < self.confidence_threshold or is_amb,
                    probabilities={"KN": round(p_kn, 4), "EN": round(p_en, 4)},
                )
            elif "hindi" in str(language_pair_hint):
                score_hi = self._score_ngrams(tok_clean, self.hi_ngrams)
                max_s = max(score_hi, score_en)
                exp_hi = math.exp(score_hi - max_s)
                exp_en = math.exp(score_en - max_s)
                p_hi = exp_hi / (exp_hi + exp_en)
                p_en = exp_en / (exp_hi + exp_en)

                pred_tag = "HI" if p_hi >= p_en else "EN"
                best_prob = max(p_hi, p_en)
                is_amb = abs(p_hi - p_en) < 0.20

                return LanguagePrediction(
                    token=token,
                    language_tag=pred_tag,
                    confidence=round(best_prob, 4),
                    method="ngram_probabilistic",
                    is_ambiguous=is_amb,
                    requires_review=best_prob < self.confidence_threshold or is_amb,
                    probabilities={"HI": round(p_hi, 4), "EN": round(p_en, 4)},
                )

        # 8. Deterministic Unknown Fallback
        return LanguagePrediction(
            token=token,
            language_tag="EN" if re.match(r"^[a-zA-Z]+$", tok_clean) else "OTHER",
            confidence=0.50,
            method="fallback_unknown",
            is_ambiguous=True,
            requires_review=True,
            probabilities={"OTHER": 0.50, "EN": 0.50},
        )

    def tag_tokens(
        self, tokens: List[TokenSpan], language_pair_hint: Optional[str] = None
    ) -> List[TokenSpan]:
        """Assign language tags, confidence scores, and review flags across a token sequence."""
        all_token_strings = [span.normalized_token for span in tokens]

        for idx, span in enumerate(tokens):
            pred = self.identify_token(
                token=span.normalized_token,
                token_index=idx,
                all_tokens=all_token_strings,
                language_pair_hint=language_pair_hint,
            )

            span.language_tag = pred.language_tag
            span.language_confidence = pred.confidence
            span.identification_method = pred.method
            span.is_ambiguous = pred.is_ambiguous
            span.requires_review = pred.requires_review

        return tokens
