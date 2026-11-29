"""Generalized Hybrid Token-Level Language Identification for Indian Code-Mixed Text.

Architecture (6 Layers):
  1. Script Identification      — Decouples Unicode script (Kannada, Devanagari, Tamil,
                                  Telugu, Latin, Emoji, Common) from language.
  2. Character-Level Features   — TF-IDF character n-grams (2–5) + calibrated Logistic
                                  Regression trained on curated Romanized KN/HI/EN lexicons,
                                  augmented with phonotactic & orthographic pattern cues.
  3. Morphological & Grammar    — Soft log-odds evidence from Kannada/Hindi/English
                                  suffixes, verb inflections, postpositions, and particles.
  4. Contextual Sequence Model  — Sentence-level matrix language estimation + Forward-Backward
                                  / Viterbi sequence smoothing over neighboring tokens.
  5. Lexicon-Assisted Evidence  — Soft log-odds from KN/HI/EN lexicons and homograph rules
                                  (evidence rather than absolute override).
  6. Calibrated Uncertainty     — Temperature-calibrated probabilities, entropy-based ambiguity
                                  detection, and manual review flagging without EN default bias.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import logging
import math
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
import yaml

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .script_detector import Script, ScriptDetector
from .tokenization import TokenSpan

logger = logging.getLogger(__name__)

LANG_CLASSES = ("KN", "HI", "EN")
_CLASS_TO_IDX = {c: i for i, c in enumerate(LANG_CLASSES)}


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
    """Generalized, context-aware hybrid code-mixed token language identifier."""

    SUPPORTED_TAGS = {"KN", "HI", "EN", "EMOJI", "OTHER"}

    # Morphological & phonotactic regexes (generalize across unseen inflected words)
    _KN_MORPH_PATTERNS: Tuple[Tuple[re.Pattern[str], float], ...] = (
        (re.compile(r"(?:tini|teeni|tene|tidini|thini|theeni|thidini)$"), 2.4),
        (re.compile(r"(?:beku|baeku|bekaagittu|bekagittu|beda|bedave|bedappa)$"), 2.5),
        (re.compile(r"(?:illa|gothilla|gottilla|baralla|barolla|agthilla|aagthilla|madthilla)$"), 2.2),
        (re.compile(r"(?:idini|iddini|idhe|ide|ive|irthini|irtini)$"), 2.1),
        (re.compile(r"(?:aaytu|aytu|aithu|aagide|agide|hodanu|banthu|bande|hogona|madona|nodona)$"), 2.3),
        (re.compile(r"(?:alli|inda|annu|anna|avaru|avnu|avlu|avru|ivru|ige|kke)$"), 1.9),
        (re.compile(r"(?:maad|mad|hog|nod|kals|hel|goth|gott|baaru|bart|hogt)"), 1.6),
    )

    _KN_PHONO_PATTERNS: Tuple[Tuple[re.Pattern[str], float], ...] = (
        # Dravidian geminate stops/liquids + vowel endings (e.g., matte, ivattu, nanna)
        (re.compile(r"(?:tt|dd|kk|pp|ll|nn|mm)[aeiou]$"), 1.35),
        (re.compile(r"(?:tt|dd|kk|pp|ll|nn|mm)"), 0.55),
        (re.compile(r"^(?:nan|nin|av|iv|ell|yav|yaav|hog|bar|mad|maad|nod|hel|kel|goth)"), 0.65),
        (re.compile(r"^[a-z]{2,}(?:u|e|a|i)$"), 0.25),
    )

    _HI_MORPH_PATTERNS: Tuple[Tuple[re.Pattern[str], float], ...] = (
        (re.compile(r"(?:unga|ungi|enge|oge|oonga|oongi|aunga|aungi|aaunga)$"), 2.6),
        (re.compile(r"(?:raha|rahi|rahe|chahiye|sakta|sakti|sakte|padega|padegi)$"), 2.3),
        (re.compile(r"(?:karo|karna|karta|karti|karte|karenge|kiya|karke|kardo|kardiya)$"), 2.2),
        (re.compile(r"(?:jaana|jana|aana|aaya|gaya|gayi|gaye|hona|hoga|hogi|hoge|hoon|hain)$"), 2.1),
        (re.compile(r"(?:wala|wali|wale|mein|nahi|nahin|nhi|bohot|bahut|bhi|toh)$"), 2.0),
    )

    _HI_PHONO_PATTERNS: Tuple[Tuple[re.Pattern[str], float], ...] = (
        (re.compile(r"(?:aa|ee|oo)"), 0.65),
        (re.compile(r"(?:kh|gh|bh|ph|jh|chh|dh|th)"), 0.50),
        (re.compile(r"(?:oon|ein|ain|iya|aya)$"), 0.85),
    )

    _EN_MORPH_PATTERNS: Tuple[Tuple[re.Pattern[str], float], ...] = (
        (re.compile(r"(?:tion|sion|ment|ness|able|ible|ious|eous|ance|ence|ship|hood|ward)$"), 2.5),
        (re.compile(r"(?:ing|ised|ized|izing|ising|ated|ating|fully|less)$"), 1.9),
        (re.compile(r"(?:n't|'re|'ve|'ll|'d|'m|'s)$"), 2.2),
        (re.compile(r"(?:ght|tch|dge|ck$|sh$|ch$|qu|wh|wr)"), 1.15),
    )

    _EN_PHONO_PATTERNS: Tuple[Tuple[re.Pattern[str], float], ...] = (
        (re.compile(r"^(?:str|scr|spl|spr|thr|shr|wh|qu|kn|wr)"), 1.25),
        (re.compile(r"(?:ly|ed|er|est|ies|ied)$"), 0.70),
    )

    def __init__(
        self,
        confidence_threshold: float = 0.65,
        resources_dir: Optional[Path | str] = None,
        exclude_training_words: Optional[Dict[str, Set[str]]] = None,
        custom_lexicons: Optional[Dict[str, Set[str]]] = None,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.script_detector = ScriptDetector()

        base_dir = Path(__file__).resolve().parent
        self.resources_dir = Path(resources_dir) if resources_dir else base_dir / "language_resources"

        self._exclude_training_words = exclude_training_words or {}
        self._custom_lexicons = custom_lexicons

        self._load_lexicons()
        self._train_char_model()

    # ------------------------------------------------------------------
    # Resource loading & Layer 2 model training
    # ------------------------------------------------------------------

    def _load_lexicons(self) -> None:
        """Load curated Romanized Kannada, Hindi, English vocabularies and homograph rules."""
        self.kn_lexicon: Set[str] = set()
        self.hi_lexicon: Set[str] = set()
        self.en_lexicon: Set[str] = set()
        self.ambiguous_rules: Dict[str, Any] = {}

        if self._custom_lexicons is not None:
            self.kn_lexicon = {w.lower() for w in self._custom_lexicons.get("KN", set())}
            self.hi_lexicon = {w.lower() for w in self._custom_lexicons.get("HI", set())}
            self.en_lexicon = {w.lower() for w in self._custom_lexicons.get("EN", set())}
        else:
            kn_file = self.resources_dir / "kannada_roman_lexicon.txt"
            hi_file = self.resources_dir / "hindi_roman_lexicon.txt"
            en_file = self.resources_dir / "english_lexicon.txt"

            if kn_file.exists():
                with open(kn_file, "r", encoding="utf-8") as f:
                    self.kn_lexicon = {
                        line.strip().lower() for line in f if line.strip() and not line.startswith("#")
                    }
            if hi_file.exists():
                with open(hi_file, "r", encoding="utf-8") as f:
                    self.hi_lexicon = {
                        line.strip().lower() for line in f if line.strip() and not line.startswith("#")
                    }
            if en_file.exists():
                with open(en_file, "r", encoding="utf-8") as f:
                    self.en_lexicon = {
                        line.strip().lower() for line in f if line.strip() and not line.startswith("#")
                    }

        # Support held-out evaluation by excluding specified OOV words from lexicons & training
        if self._exclude_training_words:
            self.kn_lexicon -= {w.lower() for w in self._exclude_training_words.get("KN", set())}
            self.hi_lexicon -= {w.lower() for w in self._exclude_training_words.get("HI", set())}
            self.en_lexicon -= {w.lower() for w in self._exclude_training_words.get("EN", set())}

        amb_file = self.resources_dir / "ambiguous_words.yaml"
        if amb_file.exists():
            try:
                with open(amb_file, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f)
                    if isinstance(data, dict) and "ambiguous_tokens" in data:
                        self.ambiguous_rules = data["ambiguous_tokens"]
            except Exception as e:
                logger.warning("Could not load ambiguous words config %s: %s", amb_file, e)

        self.kn_postpositions = {
            "ge", "kke", "ige", "alli", "inda", "annu", "anna",
            "kano", "kanri", "ide", "idhe", "ive",
        }
        self.hi_postpositions = {
            "ka", "ki", "ke", "ko", "se", "mein", "pe", "par",
            "tak", "liye", "bhi", "toh", "hai", "hain", "tha", "thi", "the",
        }
        # Cross-lingual collisions that require context
        self.homograph_collisions = (
            set(self.ambiguous_rules.keys())
            | (self.kn_lexicon & self.en_lexicon)
            | (self.hi_lexicon & self.en_lexicon)
            | (self.kn_lexicon & self.hi_lexicon)
            | {"me", "to", "is", "in", "us", "so", "no", "he", "man", "mat", "band", "kal", "main", "re", "na"}
        )

    def _train_char_model(self) -> None:
        """Train calibrated char n-gram classifier (2–5 char_wb) over disjoint lexicon words."""
        texts: List[str] = []
        labels: List[int] = []

        # Exclude multi-language colliding tokens from training so the char model learns clean patterns
        kn_clean = [w for w in sorted(self.kn_lexicon) if w not in self.en_lexicon and w not in self.hi_lexicon and len(w) >= 2]
        hi_clean = [w for w in sorted(self.hi_lexicon) if w not in self.en_lexicon and w not in self.kn_lexicon and len(w) >= 2]
        en_clean = [w for w in sorted(self.en_lexicon) if w not in self.kn_lexicon and w not in self.hi_lexicon and len(w) >= 2]

        for w in kn_clean:
            texts.append(w)
            labels.append(_CLASS_TO_IDX["KN"])
        for w in hi_clean:
            texts.append(w)
            labels.append(_CLASS_TO_IDX["HI"])
        for w in en_clean:
            texts.append(w)
            labels.append(_CLASS_TO_IDX["EN"])

        self._char_vectorizer: Optional[TfidfVectorizer] = None
        self._char_clf: Optional[LogisticRegression] = None

        if len(set(labels)) >= 2 and len(texts) >= 12:
            self._char_vectorizer = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(2, 5),
                sublinear_tf=True,
                min_df=1,
                lowercase=True,
            )
            X = self._char_vectorizer.fit_transform(texts)
            self._char_clf = LogisticRegression(
                C=2.5,
                max_iter=500,
                class_weight="balanced",
                random_state=42,
            )
            self._char_clf.fit(X, labels)

        # Keep smoothed trigram counts too as a lightweight secondary signal for rare char n-grams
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
            return -10.0
        steps = max(1, len(padded) - n + 1)
        score = 0.0
        for i in range(len(padded) - n + 1):
            ngram = padded[i : i + n]
            count = profile.get(ngram, 0)
            score += math.log((count + 1.0) / (total + vocab_size))
        # Length-normalized log-likelihood so longer words don't over-saturate softmax
        return score / steps

    # ------------------------------------------------------------------
    # Feature extractors (Layers 2, 3, 5)
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_alpha(token: str) -> str:
        return token.lower().strip(".,!?:;\"'()[]{}")

    @staticmethod
    def _collapse_elongation(word: str) -> str:
        """Collapse 3+ repeated Latin chars (e.g. 'maaaatte' -> 'maatte' / 'matte')."""
        return re.sub(r"([a-z])\1{2,}", r"\1\1", word.lower())

    def _char_model_log_probs(self, tok_clean: str) -> Tuple[np.ndarray, float]:
        """Return 3-class [KN, HI, EN] log-evidence and n-gram vocabulary coverage ratio."""
        collapsed = self._collapse_elongation(tok_clean)
        single_collapsed = re.sub(r"([a-z])\1+", r"\1", tok_clean)

        if self._char_vectorizer is not None and self._char_clf is not None:
            variants = [tok_clean]
            if collapsed != tok_clean:
                variants.append(collapsed)
            X = self._char_vectorizer.transform(variants)
            nnz = int(X[0].nnz)
            # Expected char_wb n-grams (n=2..5) for a token of length L
            L = len(tok_clean)
            expected_ngrams = sum(max(1, L + 2 - n + 1) for n in range(2, 6))
            ngram_cov = min(1.0, nnz / max(1.0, expected_ngrams * 0.75))

            probs = self._char_clf.predict_proba(X).mean(axis=0)
            ordered = np.full(3, 1e-4, dtype=float)
            for col_idx, cls_id in enumerate(self._char_clf.classes_):
                ordered[int(cls_id)] = float(probs[col_idx])
            ordered /= ordered.sum()

            length_scale = 0.55 if L <= 3 else 1.0
            cov_scale = 0.25 + 0.85 * ngram_cov
            log_ev = np.log(ordered + 1e-6) * cov_scale * length_scale
            return log_ev, ngram_cov

        s_kn = self._score_ngrams(single_collapsed, self.kn_ngrams)
        s_hi = self._score_ngrams(single_collapsed, self.hi_ngrams)
        s_en = self._score_ngrams(single_collapsed, self.en_ngrams)
        return np.array([s_kn, s_hi, s_en], dtype=float), 0.5

    def _morph_and_phono_evidence(
        self, tok_clean: str, language_pair_hint: Optional[str]
    ) -> Tuple[np.ndarray, bool]:
        """Layer 2b + Layer 3: Phonotactic and morphological log-odds [KN, HI, EN]."""
        ev = np.zeros(3, dtype=float)
        has_strong_morph = False

        # Test both raw and collapsed forms for robustness to spelling elongation
        candidates = {tok_clean, self._collapse_elongation(tok_clean), re.sub(r"([a-z])\1+", r"\1", tok_clean)}

        best_kn_morph = 0.0
        for cand in candidates:
            for pat, w in self._KN_MORPH_PATTERNS:
                if pat.search(cand):
                    best_kn_morph = max(best_kn_morph, w)
        if best_kn_morph > 0:
            ev[0] += best_kn_morph
            has_strong_morph = True

        best_hi_morph = 0.0
        for cand in candidates:
            for pat, w in self._HI_MORPH_PATTERNS:
                if pat.search(cand):
                    best_hi_morph = max(best_hi_morph, w)
        if best_hi_morph > 0:
            ev[1] += best_hi_morph
            has_strong_morph = True

        best_en_morph = 0.0
        for pat, w in self._EN_MORPH_PATTERNS:
            if pat.search(tok_clean):
                best_en_morph = max(best_en_morph, w)
        if best_en_morph > 0:
            ev[2] += best_en_morph
            has_strong_morph = True

        # Standalone grammatical particles
        if tok_clean in self.kn_postpositions:
            ev[0] += 2.3 if "kannada" in str(language_pair_hint) else 1.5
            has_strong_morph = True
        if tok_clean in self.hi_postpositions and tok_clean not in {"me", "to", "is"}:
            ev[1] += 2.3 if "hindi" in str(language_pair_hint) else 1.5
            has_strong_morph = True

        # Phonotactics (soft continuous evidence)
        for pat, w in self._KN_PHONO_PATTERNS:
            if pat.search(tok_clean):
                ev[0] += w
        for pat, w in self._HI_PHONO_PATTERNS:
            if pat.search(tok_clean):
                ev[1] += w
        for pat, w in self._EN_PHONO_PATTERNS:
            if pat.search(tok_clean):
                ev[2] += w

        return ev, has_strong_morph

    def _lexicon_evidence(
        self,
        tok_clean: str,
        token_index: int,
        all_tokens: Optional[List[str]],
        language_pair_hint: Optional[str],
    ) -> Tuple[np.ndarray, bool, bool]:
        """Layer 5: Soft lexicon & homograph-rule evidence [KN, HI, EN].

        Returns (log_odds_vector, is_lexicon_hit, is_collision).
        """
        ev = np.zeros(3, dtype=float)
        collapsed = self._collapse_elongation(tok_clean)
        single = re.sub(r"([a-z])\1+", r"\1", tok_clean)

        in_kn = tok_clean in self.kn_lexicon or collapsed in self.kn_lexicon
        in_hi = tok_clean in self.hi_lexicon or collapsed in self.hi_lexicon
        in_en = tok_clean in self.en_lexicon or (len(tok_clean) > 3 and single in self.en_lexicon)

        # Avoid counting 2-letter tokens in single-collapsed EN blindly
        hits = int(in_kn) + int(in_hi) + int(in_en)
        is_collision = hits > 1 or tok_clean in self.homograph_collisions

        if hits == 1 and not is_collision:
            if in_kn:
                ev[0] += 2.5
            elif in_hi:
                ev[1] += 2.5
            elif in_en:
                ev[2] += 2.3
        elif hits >= 1:
            # Soft shared evidence when token collides across languages
            if in_kn:
                ev[0] += 0.9
            if in_hi:
                ev[1] += 0.9
            if in_en:
                ev[2] += 0.9

        # English pronoun "I" vs homograph "the" context resolution
        if tok_clean == "i":
            ev[2] += 1.9
            is_collision = False

        if all_tokens and tok_clean == "the":
            start_idx = max(0, token_index - 2)
            end_idx = min(len(all_tokens), token_index + 3)
            window = [self._clean_alpha(all_tokens[i]) for i in range(start_idx, end_idx) if i != token_index]
            hi_past = {"rahe", "aaye", "gaye", "kar", "karte", "log", "sab", "wo", "woh", "hum"}
            if any(w in hi_past for w in window):
                ev[1] += 1.6
            elif any(w in self.en_lexicon and w not in self.hi_lexicon for w in window):
                ev[2] += 1.8

        # Homograph neighbor clues from ambiguous_words.yaml
        if all_tokens and tok_clean in self.ambiguous_rules:
            rule = self.ambiguous_rules[tok_clean]
            start_idx = max(0, token_index - 2)
            end_idx = min(len(all_tokens), token_index + 3)
            window = [
                self._clean_alpha(all_tokens[i])
                for i in range(start_idx, end_idx)
                if i != token_index
            ]
            kn_nb = set(rule.get("kn_neighbors", []))
            hi_nb = set(rule.get("hi_neighbors", []))
            en_nb = set(rule.get("en_neighbors", []))

            kn_m = sum(1 for w in window if w in kn_nb or w in self.kn_lexicon)
            hi_m = sum(1 for w in window if w in hi_nb or w in self.hi_lexicon)
            en_m = sum(1 for w in window if w in en_nb or w in self.en_lexicon)

            if kn_m > max(hi_m, en_m):
                ev[0] += 1.8
            elif hi_m > max(kn_m, en_m):
                ev[1] += 1.8
            elif en_m > max(kn_m, hi_m):
                ev[2] += 1.8

        return ev, hits > 0, is_collision

    def _compute_token_emission(
        self,
        tok_clean: str,
        token_index: int,
        all_tokens: Optional[List[str]],
        language_pair_hint: Optional[str],
    ) -> Tuple[np.ndarray, str, bool, float]:
        """Combine Layers 2, 3, and 5 into unnormalized log-scores over [KN, HI, EN].

        Returns (log_scores, primary_method_hint, is_collision, evidence_strength).
        """
        char_ev, ngram_cov = self._char_model_log_probs(tok_clean)
        morph_ev, has_morph = self._morph_and_phono_evidence(tok_clean, language_pair_hint)
        lex_ev, has_lex, is_collision = self._lexicon_evidence(
            tok_clean, token_index, all_tokens, language_pair_hint
        )

        # Pair prior: mild nudge when user/dataset declares the language pair, never blocking cross-pair
        prior = np.zeros(3, dtype=float)
        hint_str = str(language_pair_hint or "").lower()
        if "kannada" in hint_str:
            prior = np.array([0.45, -1.15, 0.35], dtype=float)
        elif "hindi" in hint_str:
            prior = np.array([-1.15, 0.45, 0.35], dtype=float)

        combined = char_ev + morph_ev + lex_ev + prior
        # Strength measures observed lexical, morphological, and character-ngram coverage
        evidence_strength = float(
            np.max(morph_ev + lex_ev) + (0.75 * ngram_cov if len(tok_clean) >= 4 else 0.25 * ngram_cov)
        )
        if not has_lex and not has_morph and ngram_cov < 0.45:
            # Out-of-distribution character sequence: shrink toward uncertainty
            combined = combined * 0.45
            evidence_strength = min(evidence_strength, 0.40)

        if has_lex and not is_collision:
            method = "hybrid_lexicon_char"
        elif is_collision:
            method = "hybrid_homograph_context"
        elif has_morph:
            method = "hybrid_morphology_char"
        else:
            method = "hybrid_char_ngram"

        return combined, method, is_collision, evidence_strength

    # ------------------------------------------------------------------
    # Layer 4: Contextual Sequence Smoothing (Forward-Backward / Viterbi)
    # ------------------------------------------------------------------

    @staticmethod
    def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
        scaled = logits / max(temperature, 1e-3)
        m = np.max(scaled)
        exps = np.exp(scaled - m)
        return exps / np.sum(exps)

    def _contextual_sequence_posteriors(
        self,
        emissions: List[np.ndarray],
        language_pair_hint: Optional[str],
    ) -> np.ndarray:
        """Layer 4: Forward-Backward smoothing with code-switching transition matrix."""
        n = len(emissions)
        if n == 0:
            return np.zeros((0, 3), dtype=float)

        # Estimate sentence-level matrix language from confident emission peaks
        matrix_votes = np.zeros(3, dtype=float)
        for em in emissions:
            p = self._softmax(em, temperature=1.0)
            if np.max(p) >= 0.70:
                matrix_votes[int(np.argmax(p))] += float(np.max(p))

        hint_str = str(language_pair_hint or "").lower()
        sentence_prior = np.zeros(3, dtype=float)
        if matrix_votes.sum() > 0:
            # If the sentence clearly uses KN + EN, suppress HI; if HI + EN, suppress KN
            if matrix_votes[0] > 0.8 and matrix_votes[1] < 0.5 and "hindi" not in hint_str:
                sentence_prior = np.array([0.4, -1.2, 0.2], dtype=float)
            elif matrix_votes[1] > 0.8 and matrix_votes[0] < 0.5 and "kannada" not in hint_str:
                sentence_prior = np.array([-1.2, 0.4, 0.2], dtype=float)
            elif matrix_votes[2] >= 2.0 and matrix_votes[0] == 0 and matrix_votes[1] == 0:
                sentence_prior = np.array([-0.3, -0.3, 0.5], dtype=float)

        # Code-switching transition log-matrix:
        # High self-transition (0.72), realistic Indic<->EN switch (0.18), low KN<->HI switch (0.04)
        trans = np.log(
            np.array(
                [
                    [0.74, 0.04, 0.22],
                    [0.04, 0.74, 0.22],
                    [0.14, 0.14, 0.72],
                ],
                dtype=float,
            )
        )

        # Moderate contextual weight so isolated code-switches (e.g. 'thoda wait karo') stay intact
        # while low-margin homographs/OOV tokens benefit from surrounding context
        ctx_weight = 0.26
        log_emit = np.stack([em + sentence_prior for em in emissions], axis=0)

        # Forward pass (log-sum-exp)
        alpha = np.zeros((n, 3), dtype=float)
        alpha[0] = log_emit[0]
        for t in range(1, n):
            for cur in range(3):
                vals = alpha[t - 1] + ctx_weight * trans[:, cur]
                m = np.max(vals)
                alpha[t, cur] = log_emit[t, cur] + m + math.log(float(np.sum(np.exp(vals - m))))

        # Backward pass
        beta = np.zeros((n, 3), dtype=float)
        for t in range(n - 2, -1, -1):
            for cur in range(3):
                vals = ctx_weight * trans[cur, :] + log_emit[t + 1] + beta[t + 1]
                m = np.max(vals)
                beta[t, cur] = m + math.log(float(np.sum(np.exp(vals - m))))

        # Posterior per position with calibration temperature
        posteriors = np.zeros((n, 3), dtype=float)
        for t in range(n):
            log_post = alpha[t] + beta[t]
            posteriors[t] = self._softmax(log_post, temperature=1.35)
        return posteriors

    # ------------------------------------------------------------------
    # Rule / Script pre-filter (Layers 1 & 2a)
    # ------------------------------------------------------------------

    def _identify_non_latin_or_special(self, token: str) -> Optional[LanguagePrediction]:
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
        if script == Script.DEVANAGARI:
            return LanguagePrediction(
                token=token,
                language_tag="HI",
                confidence=0.99,
                method="native_script",
                is_ambiguous=False,
                requires_review=False,
                probabilities={"HI": 0.99, "OTHER": 0.01},
            )
        if script in {Script.TAMIL, Script.TELUGU, Script.MALAYALAM, Script.BENGALI, Script.GUJARATI, Script.GURMUKHI}:
            return LanguagePrediction(
                token=token,
                language_tag="OTHER",
                confidence=0.99,
                method="native_script_indic",
                is_ambiguous=False,
                requires_review=False,
                probabilities={"OTHER": 0.99},
            )

        if (
            script == Script.EMOJI
            or self.script_detector.emoji_handler.is_emoji(tok)
            or self.script_detector.emoji_handler.is_emoticon(tok)
        ):
            return LanguagePrediction(
                token=token,
                language_tag="EMOJI",
                confidence=1.0,
                method="rule_emoji",
                is_ambiguous=False,
                requires_review=False,
                probabilities={"EMOJI": 1.0},
            )

        if tok.startswith(("http", "www.", "@", "#")):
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

        tok_clean = self._clean_alpha(tok)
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

        return None

    # ------------------------------------------------------------------
    # Calibrated decision builder (Layer 6)
    # ------------------------------------------------------------------

    def _build_calibrated_prediction(
        self,
        original_token: str,
        tok_clean: str,
        probs: np.ndarray,
        method: str,
        is_collision: bool,
        evidence_strength: float,
    ) -> LanguagePrediction:
        p_kn, p_hi, p_en = float(probs[0]), float(probs[1]), float(probs[2])

        # Calibration penalty if token is very short or out-of-distribution with weak evidence
        if evidence_strength < 0.55:
            probs = 0.55 * probs + 0.45 * np.array([1 / 3, 1 / 3, 1 / 3])
            p_kn, p_hi, p_en = float(probs[0]), float(probs[1]), float(probs[2])
        elif evidence_strength < 0.75 and len(tok_clean) <= 3:
            probs = 0.70 * probs + 0.30 * np.array([1 / 3, 1 / 3, 1 / 3])
            p_kn, p_hi, p_en = float(probs[0]), float(probs[1]), float(probs[2])

        sorted_probs = sorted([p_kn, p_hi, p_en], reverse=True)
        best_prob = sorted_probs[0]
        margin = sorted_probs[0] - sorted_probs[1]
        best_idx = int(np.argmax(probs))
        pred_tag = LANG_CLASSES[best_idx]

        # Normalized Shannon entropy in [0, 1]
        entropy = -sum(p * math.log(max(p, 1e-9)) for p in [p_kn, p_hi, p_en]) / math.log(3.0)

        is_ambiguous = bool(
            is_collision and margin < 0.35
            or margin < 0.18
            or entropy > 0.85
            or (evidence_strength < 0.65 and best_prob < 0.72)
        )
        requires_review = bool(best_prob < self.confidence_threshold or is_ambiguous)

        return LanguagePrediction(
            token=original_token,
            language_tag=pred_tag,
            confidence=round(best_prob, 4),
            method=method,
            is_ambiguous=is_ambiguous,
            requires_review=requires_review,
            probabilities={
                "KN": round(p_kn, 4),
                "HI": round(p_hi, 4),
                "EN": round(p_en, 4),
            },
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def identify_token(
        self,
        token: str,
        token_index: int = 0,
        all_tokens: Optional[List[str]] = None,
        language_pair_hint: Optional[str] = None,
    ) -> LanguagePrediction:
        """Identify language for a single token (using sequence context if all_tokens provided)."""
        special = self._identify_non_latin_or_special(token)
        if special is not None:
            return special

        if all_tokens and len(all_tokens) > 1 and 0 <= token_index < len(all_tokens):
            # Run contextual sequence pass over alphabetic tokens in the utterance
            alpha_indices: List[int] = []
            alpha_clean: List[str] = []
            emissions: List[np.ndarray] = []
            methods: List[str] = []
            collisions: List[bool] = []
            strengths: List[float] = []

            for i, raw in enumerate(all_tokens):
                if self._identify_non_latin_or_special(raw) is None:
                    tc = self._clean_alpha(raw)
                    em, mth, col, strg = self._compute_token_emission(
                        tc, i, all_tokens, language_pair_hint
                    )
                    alpha_indices.append(i)
                    alpha_clean.append(tc)
                    emissions.append(em)
                    methods.append(mth)
                    collisions.append(col)
                    strengths.append(strg)

            if token_index in alpha_indices:
                pos = alpha_indices.index(token_index)
                posteriors = self._contextual_sequence_posteriors(emissions, language_pair_hint)
                return self._build_calibrated_prediction(
                    token,
                    alpha_clean[pos],
                    posteriors[pos],
                    f"{methods[pos]}_ctx",
                    collisions[pos],
                    strengths[pos],
                )

        tok_clean = self._clean_alpha(token)
        em, method, is_col, strength = self._compute_token_emission(
            tok_clean, token_index, all_tokens, language_pair_hint
        )
        probs = self._softmax(em, temperature=1.35)
        return self._build_calibrated_prediction(
            token, tok_clean, probs, method, is_col, strength
        )

    def tag_tokens(
        self, tokens: List[TokenSpan], language_pair_hint: Optional[str] = None
    ) -> List[TokenSpan]:
        """Assign contextual language tags, calibrated confidences, and review flags across a sequence."""
        all_token_strings = [span.normalized_token for span in tokens]

        alpha_positions: List[int] = []
        alpha_clean: List[str] = []
        emissions: List[np.ndarray] = []
        methods: List[str] = []
        collisions: List[bool] = []
        strengths: List[float] = []

        for idx, span in enumerate(tokens):
            special = self._identify_non_latin_or_special(span.normalized_token)
            if special is not None:
                span.language_tag = special.language_tag
                span.language_confidence = special.confidence
                span.identification_method = special.method
                span.is_ambiguous = special.is_ambiguous
                span.requires_review = special.requires_review
            else:
                tc = self._clean_alpha(span.normalized_token)
                em, mth, col, strg = self._compute_token_emission(
                    tc, idx, all_token_strings, language_pair_hint
                )
                alpha_positions.append(idx)
                alpha_clean.append(tc)
                emissions.append(em)
                methods.append(mth)
                collisions.append(col)
                strengths.append(strg)

        if emissions:
            posteriors = self._contextual_sequence_posteriors(emissions, language_pair_hint)
            for k, idx in enumerate(alpha_positions):
                span = tokens[idx]
                pred = self._build_calibrated_prediction(
                    span.normalized_token,
                    alpha_clean[k],
                    posteriors[k],
                    f"{methods[k]}_ctx" if len(emissions) > 1 else methods[k],
                    collisions[k],
                    strengths[k],
                )
                span.language_tag = pred.language_tag
                span.language_confidence = pred.confidence
                span.identification_method = pred.method
                span.is_ambiguous = pred.is_ambiguous
                span.requires_review = pred.requires_review

        return tokens
