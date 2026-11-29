# Phase 3 Preprocessing Architecture

## 1. Overview

The Indian Code-Mixed Preprocessing Pipeline converts raw, noisy, social-media messages in Kannada-English and Hindi-English into structured, model-ready representations for multi-task Natural Language Processing.

The system explicitly decouples **Orthographic Script Detection** from **Token Language Identification**, ensuring that Romanized Indic words are never erroneously conflated with English.

```mermaid
flowchart TD
    RawInput["Raw Code-Mixed Message\n(original_text)"] --> UnicodeSanitize["1. Unicode NFC & Sanitization\n(Preserve Indic Combining Marks)"]
    UnicodeSanitize --> EmojiHandler["2. Emoji & Emoticon Isolation\n(ZWJ sequences, Skin Tones, Flags)"]
    EmojiHandler --> Normalizer["3. Text Normalization\n(Repeat Reduction, Punctuation Standardization)"]
    Normalizer --> SpellingVariants["4. Spelling Variant Standardization\n(configs/spelling_variants.yaml)"]
    SpellingVariants --> Tokenizer["5. Code-Mixed Tokenization\n(Preserve Exact Token Spans)"]
    Tokenizer --> OffsetAligner["6. Monotonic Offset Alignment\n(Map Normalized Spans to original_text)"]
    OffsetAligner --> ScriptDetector["7. Script Detection\n(Kannada, Devanagari, Latin, etc.)"]
    ScriptDetector --> LIDLayer["8. Layered Language Identification\n(Script -> Rules -> Grammar -> Lexicon -> Context -> N-Gram)"]
    LIDLayer --> ConfidenceReview["9. Confidence & Ambiguity Evaluation\n(Flag Low-Confidence & Ambiguous Tokens)"]
    ConfidenceReview --> AuxiliaryTranslit["10. Optional Auxiliary Transliteration\n(IndicXlit / Offline Lexicon)"]
    AuxiliaryTranslit --> StructuredOutput["Structured Multi-Task Output Record\n(data/processed/*.jsonl)"]
```

---

## 2. Pipeline Processing Stages

### Stage 1: Input Validation and Unicode Normalization
- **Module:** [`preprocessing/normalization.py`](../preprocessing/normalization.py)
- **Unicode NFC Formulation:** Employs Unicode Canonical Composition (`NFC`) as the default conservative standard. Unlike NFKC, NFC does not aggressively decompose font variants or Indic ligatures.
- **Indic Mark Preservation:** Protects dependent vowel signs (matras: `\u093E-\u094C`, `\u0CBE-\u0CCC`) and virama/halant (`\u094D`, `\u0CCD`) from detachment or stripping.
- **Surrogate Sanitization:** Safely encodes surrogate code points to prevent decoding crashes.

### Stage 2: Emoji and Emoticon Isolation
- **Module:** [`preprocessing/emoji_handler.py`](../preprocessing/emoji_handler.py)
- **Extended Pictographic Regex:** Matches single emojis, zero-width joiner (ZWJ `\u200D`) sequences (e.g. `👨‍💻`, `🤦‍♂️`), variation selectors (`\uFE0F`), skin tone modifiers, and flag pairs.
- **Emoticon Recognition:** Detects ASCII emoticons (`:)`, `:(`, `:-D`, `;-)`, `<3`, `XD`) and surrounds them with whitespace delimiters to prevent adhesion to words.
- **Affective Integrity:** Emojis are preserved as discrete tokens; descriptions are stored as metadata without fixed-sentiment reductionism.

### Stage 3: Controlled Repeated-Character & Punctuation Normalization
- **Module:** [`preprocessing/normalization.py`](../preprocessing/normalization.py)
- **Alphabet-Targeted Reduction:** Reduces 3+ consecutive identical Latin alphabetic characters to 2 (`([a-zA-Z])\1{2,} -> \1\1`).
  - *Example:* `sooooooo` $\to$ `soo`, `plzzzzz` $\to$ `plzz`.
  - *Safety Guarantee:* Numbers (`1000`, `9999`) and Indic characters remain completely unaffected.
- **Punctuation Bounding:** Maps curly quotes (`“”‘’`) to straight quotes (`" '`), standardizes dashes (`—`), and bounds runaway punctuation (`!` $\ge 3 \to !!$, `?` $\ge 3 \to ??$, `.` $\ge 4 \to ...$) to retain emotional valence while stabilizing token lengths.

### Stage 4: Orthographic Spelling Standardization
- **Module:** [`preprocessing/spelling_variants.py`](../preprocessing/spelling_variants.py)
- **Configuration:** Externalized dictionary in [`configs/spelling_variants.yaml`](../configs/spelling_variants.yaml).
- **Audit Mapping:** Every replaced variant is captured in `spelling_replacements: {original_variant: canonical_token}`.
- **Conservative Principle:** Unknown or unregistered tokens are never automatically guessed or spell-corrected.

### Stage 5: Code-Mixed Tokenization
- **Module:** [`preprocessing/tokenization.py`](../preprocessing/tokenization.py)
- **Order Preservation:** Preserves sequential token order.
- **Grapheme & Word Boundaries:** Simultaneously supports URLs, mentions (`@user`), hashtags (`#tag`), native Indic scripts, Latin words with apostrophes/contractions (`don't`), numbers, emoticons, and individual punctuation marks.
- **Offsets:** Records `start_offset` and `end_offset` in `normalized_text` (start-inclusive, end-exclusive).

### Stage 6: Monotonic Character Offset Alignment
- **Module:** [`preprocessing/alignment.py`](../preprocessing/alignment.py)
- **Original Span Recovery:** Computes `original_start_offset` and `original_end_offset` in `original_text`.
- **Search Strategy:** Performs forward-monotonic search from the current cursor, accommodating repeated-character expansions and spelling replacements.
- **Safe Fallback:** If a token cannot be unambiguously aligned, its offsets are set to `None` rather than fabricated.

### Stage 7: Script Detection
- **Module:** [`preprocessing/script_detector.py`](../preprocessing/script_detector.py)
- **Taxonomy:** `KANNADA`, `DEVANAGARI`, `LATIN`, `TAMIL`, `TELUGU`, `MALAYALAM`, `BENGALI`, `EMOJI`, `COMMON`, `MIXED`, `UNKNOWN`.
- **Decoupling Rule:** Script describes orthography; Language describes linguistic identity.
  $$\text{Token: 'chennagide'} \implies \text{Script: LATIN}, \quad \text{Language: KN}$$

### Stage 8: Generalized 6-Layer Hybrid Token-Level Language Identification
- **Module:** [`preprocessing/language_identifier.py`](../preprocessing/language_identifier.py)
- **Strict Decoupling Principle:** Orthographic Latin script never defaults unknown tokens to `EN`.
- **Layer 1: Unicode Script Evidence:** Native Kannada Unicode $\to$ `KN`; Native Devanagari Unicode $\to$ `HI`; Emojis $\to$ `EMOJI`; URLs, handles, numerals, punctuation $\to$ `OTHER`.
- **Layer 2: Statistical Character N-Gram ML & Phonotactics:** Character n-gram (`2–5`, `char_wb`) TF-IDF + balanced Logistic Regression over non-colliding Kannada/Hindi/English vocabulary combined with phonotactic scoring, elongation collapse (`niiicee` $\to$ `nice`, `maaaadbeku` $\to$ `madbeku`), and OOV n-gram coverage scaling.
- **Layer 3: Morphological & Functional Postpositions:** Productive Kannada suffixes (`-ge`, `-alli`, `-inda`, `-beku`, `-illa`, `-agide`, `-tini`), Hindi inflections/postpositions (`ka`, `ki`, `ke`, `ko`, `hai`, `nahi`, `karo`, `-wala`), and English productive inflections (`-tion`, `-ment`, `-ing`, `-able`, `-ous`).
- **Layer 4: Forward-Backward Contextual Sequence Smoothing:** Soft transition matrix over neighboring tokens combining isolated token log-posteriors with bidirectional sequence evidence (`ctx_weight=0.26`).
- **Layer 5: Lexicon & Homograph Context Evidence:** Soft curated Romanized lexicon evidence plus $\pm 2$ context disambiguation from `ambiguous_words.yaml` for cross-lingual homographs (`to`, `is`, `in`, `me`, `the`, `kal`, `he`, `mane`, `matte`).
- **Layer 6: Calibrated Confidence & Uncertainty Representation:** Temperature-scaled posterior distribution (`KN`, `HI`, `EN`), normalized Shannon entropy, `is_ambiguous`, and `requires_review`.

### Stage 9: Confidence Estimation & Review Triggering
- **Confidence Formula:** Calibrated top posterior probability alongside margin over runner-up and normalized Shannon entropy.
- **Review Trigger:** If $\text{confidence} < 0.65$, margin $< 0.18$, normalized entropy is high, OOV character n-gram coverage is low (out-of-distribution tokens), or `is_ambiguous = True`, the token flags `requires_review = True`, and the record receives `quality_flags: ["REQUIRES_MANUAL_LID_REVIEW"]`.

### Stage 10: Optional Auxiliary Transliteration
- **Module:** [`preprocessing/transliteration.py`](../preprocessing/transliteration.py)
- Auxiliary metadata only; original text and normalized tokens are never overwritten.
