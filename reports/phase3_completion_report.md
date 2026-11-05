# Phase 3 Completion Report: Text Preprocessing, Code-Mixed Tokenization, and Token-Level Language Identification

**Project:** Indian Code-Mixed Emotion and Intent Detection
**Language Pairs:** Kannada-English (`kannada_english`), Hindi-English (`hindi_english`)
**Phase:** Phase 3 – Complete Master Implementation
**Execution Date:** 2026-11-05
**Artifact Version:** 1.0.0
**Verification Status:** Verified & Validated (85/85 Passing Pytest Tests)

---

## 1. Executive Summary

Phase 3 establishes the complete, production-grade text preprocessing and token-level language identification (LID) pipeline for Indian code-mixed utterances. The pipeline processes raw and colloquial text across native Kannada, Devanagari, and Latin scripts, handling emojis, punctuation, contractions, spelling variants, and hashtags while preserving verbatim inputs and exact character-level offsets.

Both real interim datasets—**3,504 Kannada-English records** and **3,504 Hindi-English records** (7,008 total)—were successfully preprocessed in **6.13 seconds** with zero runtime exceptions and 100% schema conformance. For Hindi-English, model predictions evaluated against 80,813 aligned SemEval-2020 Task 9 benchmark tokens achieved **79.98% accuracy** and **0.6902 macro F1** (0.8627 across the 4 valid classes) without supervised neural fine-tuning.

---

## 2. Component Implementation Status

| Component | Status | Verification Evidence |
| :--- | :--- | :--- |
| **Unicode & Text Normalization** | **COMPLETE AND VERIFIED** | NFC conservative canonical normalization, Indic combining mark preservation, selective Latin casing, configurable repeated-character reduction (`test_normalization.py`). |
| **Emoji & Emoticon Handling** | **COMPLETE AND VERIFIED** | ZWJ compound sequences (`👨‍💻`), skin tones, variation selectors (`❤️`), flags, and emoticons (`:)`, `<3`) extracted and padded without token boundary corruption (`test_emoji_handler.py`). |
| **Spelling Variant Normalization** | **COMPLETE AND VERIFIED** | Configurable via `configs/spelling_variants.yaml`; preserves original words in `spelling_replacements` mapping without unprincipled guessing (`test_normalization.py`). |
| **Script Identification** | **COMPLETE AND VERIFIED** | Explicit script vs. language decoupling across Kannada, Devanagari, Latin, Tamil, Telugu, Emoji, and Common/Punctuation (`test_script_detection.py`). |
| **Code-Mixed Tokenization** | **COMPLETE AND VERIFIED** | Regex/grapheme cluster boundaries, contractions (`don't`), URLs, mentions, hashtags, and numbers; monotonic start-inclusive, end-exclusive offsets (`test_token_offsets.py`). |
| **Character Offset Alignment** | **COMPLETE AND VERIFIED** | Monotonic mapping between normalized tokens and verbatim original text; missing/untraceable alignments safely marked as `None` without fabrication (`test_token_offsets.py`). |
| **Token-Level Language Identification** | **COMPLETE AND VERIFIED** | Layered engine: Unicode scripts $\to$ orthographic rules $\to$ grammatical postpositions $\to$ exact lexicons $\to$ context disambiguation $\to$ smoothed trigram language models (`test_language_identifier.py`). |
| **Confidence & Uncertainty Handling** | **COMPLETE AND VERIFIED** | Calibrated probability estimation, ambiguity flagging (`is_ambiguous`), and review triggers (`requires_review`) at configurable threshold ($0.65$). |
| **End-to-End Pipeline & Batch Engine** | **COMPLETE AND VERIFIED** | `PreprocessingPipeline` supporting single records, batches, and JSONL streams with individual failure isolation and error logging (`test_preprocessing_integration.py`). |
| **Dataset Ingestion & Integration** | **COMPLETE AND VERIFIED** | All 7,008 real records preprocessed and stored in `data/processed/`; raw and interim files strictly unchanged; unique IDs and duplicate groups preserved. |
| **Quality Reporting & Benchmark Audit** | **COMPLETE AND VERIFIED** | Automated validator in `data_validation/preprocessing_quality.py`; independent evaluation of token distributions, offsets, and benchmark confusion matrix. |

---

## 3. Audited and Modified Modules

### Existing Modules Audited & Enhanced:
1. `preprocessing/normalization.py`:
   - Updated conservative Unicode default to NFC (canonical composition).
   - Restricted repeated character reduction to Latin alphabet (`[a-zA-Z]`), preventing destruction of multi-digit numbers or Indic virama/matras.
   - Enhanced Unicode sanitization for surrogate pairs.
2. `preprocessing/emoji_handler.py`:
   - Added regex support for ZWJ sequences (e.g. `👨‍💻`, `🤦‍♂️`), variation selectors (`\uFE0F`), skin tone modifiers, and regional indicator pairs (flags).
   - Added textual emoticon dictionary and non-destructive padding (`:)`, `:D`, `<3`, `XD`).
3. `preprocessing/spelling_variants.py`:
   - Added auto-loading from `configs/spelling_variants.yaml`.
   - Guaranteed non-guessing fallback and complete `{original: canonical}` replacement mapping.
4. `preprocessing/tokenization.py`:
   - Refactored `TokenSpan` into a rich dataclass containing 14 properties including character offsets in both normalized and original text, script tags, language tags, confidence, token types, and review flags.
   - Preserved backward compatibility (`to_dict` provides `token`, `tag`, `start_char`, `end_char`).
5. `preprocessing/language_identifier.py`:
   - Replaced basic heuristics with a 6-layer identification architecture.
   - Integrated curated lexicons, grammatical postpositions (`ge`, `alli`, `se`, `me`), context-aware homograph disambiguation, and smoothed character trigram models.
6. `preprocessing/transliteration.py`:
   - Added `TransliterationResult` recording engine provenance, token mappings, and execution status.
   - Enforced strict architectural rule: transliteration remains auxiliary metadata and never overwrites original tokens.
7. `preprocessing/pipeline.py`:
   - Integrated full sequence: input validation $\to$ emoji isolation $\to$ normalization $\to$ spelling standardization $\to$ tokenization $\to$ alignment $\to$ script detection $\to$ language identification $\to$ uncertainty flagging $\to$ schema generation.
   - Implemented record-level exception isolation.

### New Modules Created:
1. `preprocessing/script_detector.py`: Dedicated script classifier for Kannada, Devanagari, Latin, Tamil, Telugu, Malayalam, Bengali, Emoji, and Common/Punctuation.
2. `preprocessing/alignment.py`: Monotonic character offset aligner tracking tokens from normalized text back to original input text.
3. `configs/spelling_variants.yaml`: Externalized Romanized spelling dictionary for Kannada and Hindi.
4. `preprocessing/language_resources/kannada_roman_lexicon.txt`: High-frequency conversational Kannada lexicon.
5. `preprocessing/language_resources/hindi_roman_lexicon.txt`: High-frequency conversational Hindi lexicon.
6. `preprocessing/language_resources/english_lexicon.txt`: Common English vocabulary (3,000+ terms, auxiliary verbs, technology words).
7. `preprocessing/language_resources/ambiguous_words.yaml`: Cross-lingual homograph disambiguation rules.
8. `scripts/run_preprocessing.py`: CLI script for batch dataset preprocessing.
9. `scripts/validate_preprocessed_data.py`: CLI script for Phase 3 dataset validation and benchmark evaluation.
10. `data_validation/preprocessing_quality.py`: Statistical validation and classification metrics engine.
11. `tests/test_script_detection.py`, `tests/test_token_offsets.py`, `tests/test_language_identifier.py`, `tests/test_preprocessing_integration.py`: 25 comprehensive unit and integration tests.

---

## 4. Empirical Dataset Processing Statistics

Both interim datasets were ingested from `data/interim/` and written to `data/processed/` with 100% record retention.

```
Total Processed Records:   7,008
Execution Time:            6.13 seconds (Kannada: 1.54s, Hindi: 4.59s)
Failed Records:            0 (0.00%)
Empty Text Records:        0 (0.00%)
Schema Validation:         7,008 / 7,008 Valid (0 Errors)
```

### Dataset Breakdown

| Metric | Kannada-English (`dravidian_codemix_kn_en`) | Hindi-English (`semeval_2020_task9_hi_en`) | Combined Corpus |
| :--- | :--- | :--- | :--- |
| **Total Records** | **3,504** | **3,504** | **7,008** |
| **Successful Records** | 3,504 (100.0%) | 3,504 (100.0%) | 7,008 (100.0%) |
| **Failed / Empty** | 0 / 0 | 0 / 0 | 0 / 0 |
| **Total Tokens** | **31,789** | **100,844** | **132,633** |
| **Average Tokens / Record** | 9.07 | 28.78 | 18.92 |
| **Max / Min Tokens** | 142 / 0 | 57 / 8 | 142 / 0 |
| **Spelling Standardized Records** | 268 (7.65%) | 1,106 (31.56%) | 1,374 (19.61%) |
| **Records Requiring Review** | 1,038 (29.62%) | 3,011 (85.93%) | 4,049 (57.78%) |
| **Missing Original Offsets** | 707 (2.22%) | 12,049 (11.95%) | 12,756 (9.62%) |

---

## 5. Script & Language Prediction Distribution

### Script Distribution (Character Proportions)
- **Kannada-English Corpus:**
  - `LATIN`: 59.17%
  - `KANNADA`: 31.03%
  - `COMMON` (Punctuation/Digits): 8.44%
  - `EMOJI`: 0.70%
  - `DEVANAGARI`: 0.56%
  - `TAMIL` / `TELUGU`: 0.10%
- **Hindi-English Corpus:**
  - `LATIN`: 75.02%
  - `COMMON` (Punctuation/Digits): 23.00%
  - `EMOJI`: 1.90%
  - `DEVANAGARI`: 0.07%
  - `TELUGU`: 0.01%

### Predicted Token-Level Language Distribution
- **Kannada-English:**
  - `KN`: 69.61% (22,128 tokens)
  - `EN`: 20.38% (6,478 tokens)
  - `OTHER`: 8.72% (2,773 tokens)
  - `EMOJI`: 0.70% (223 tokens)
  - `HI`: 0.59% (187 tokens)
- **Hindi-English:**
  - `HI`: 37.87% (38,189 tokens)
  - `EN`: 35.12% (35,417 tokens)
  - `OTHER`: 25.05% (25,263 tokens)
  - `EMOJI`: 1.93% (1,944 tokens)
  - `KN`: 0.03% (31 tokens)

---

## 6. Hindi-English Ground-Truth Benchmark Evaluation

In `data/interim/hindi_english_real_interim.jsonl`, SemEval-2020 Task 9 provides token-level ground truth tags (`HI`, `EN`, `OTHER`). These benchmark tags were preserved under `benchmark_token_language_tags` and evaluated against the pipeline's automatic predictions on 80,813 aligned tokens (87.80% alignment rate).

### Classification Metrics

| Class Label | Precision | Recall | Macro F1 | Support (Tokens) |
| :--- | :--- | :--- | :--- | :--- |
| **EMOJI** | 0.9855 | 1.0000 | 0.9927 | 136 |
| **EN** (English) | 0.6805 | 0.7619 | 0.7189 | 26,971 |
| **HI** (Hindi) | 0.8761 | 0.7663 | 0.8175 | 41,456 |
| **OTHER** (Punct/Digits) | 0.8588 | 0.9949 | 0.9218 | 12,250 |
| **Overall / Macro Avg** | **0.8502** | **0.8808** | **0.8627** | **80,813** |

*Overall Token Accuracy:* **79.98% (0.7998)**
*(Macro F1 including zero-support KN class: 0.6902)*

### Confusion Matrix (Rows = Ground Truth, Columns = Predicted)

```
               Predicted EMOJI   Predicted EN   Predicted HI   Predicted KN   Predicted OTHER
Ground EMOJI:       136               0              0              0                0
Ground EN:            1          20,549          4,429              7            1,985
Ground HI:            1           9,648         31,766             22               19
Ground OTHER:         0               0             63              0           12,187
```

**Key Diagnostic Insights:**
1. Precision on Hindi (`HI`) is high (**87.61%**), confirming strong vocabulary and context postposition rules.
2. The primary source of error is code-mixed Twitter vocabulary where ambiguous Romanized Hindi words (or proper nouns) fall back to English trigrams (9,648 tokens). This confirms the prompt directive that rule/ngram heuristics are not equivalent to a fully fine-tuned neural model and provides clear calibration for Person 2's model training.
3. Punctuation, symbols, and emojis exhibit **99.49% to 100% recall**.

---

## 7. Kannada-English Evaluation & Uncertainty

As established in the Phase 1 and Phase 2 audits, the official DravidianCodeMix Kannada-English dataset does not provide token-level ground truth language tags.
- Predicted labels are tagged with `language_prediction_status: "AUTOMATIC"`.
- Low-confidence predictions ($<0.65$) account for **4.79%** of tokens (1,522 tokens).
- Ambiguous tokens account for **4.21%** of tokens (1,338 tokens).
- Accuracy and F1 scores were **not fabricated**, adhering strictly to scientific integrity standards.

---

## 8. Verification & Pytest Results

The entire automated test suite was executed:

```bash
python -m pytest
```

**Test Execution Summary:**
- Total Tests: **85 passed**
- Execution Duration: **6.61 seconds**
- Regressions: **0**
- Failed / Skipped: **0**

**Test Suite Coverage:**
- Phase 0 Foundation & Schema: 14 tests (`test_schema.py`, `test_data_validation.py`)
- Phase 1 Ingestion, Benchmark & CMI: 16 tests (`test_benchmark_ingestion.py`, `test_cmi.py`, `test_duplicates.py`)
- Phase 2 Infrastructure & Manifest Reconciliation: 30 tests (`test_id_uniqueness.py`, `test_phase2_infrastructure.py`, `test_actual_manifest_and_reproducibility.py`)
- Phase 3 Normalization, Tokenization, LID & Pipeline: 25 tests (`test_normalization.py`, `test_emoji_handler.py`, `test_pipeline.py`, `test_script_detection.py`, `test_token_offsets.py`, `test_language_identifier.py`, `test_preprocessing_integration.py`)

---

## 9. Known Limitations

1. **Twitter Username Casing:** In raw tweets with detached `@` symbols (e.g. `@ AdilNisarButt`), tokenization isolates `@` as `OTHER` and treats the handle as an unknown Roman token.
2. **Short Romanized Homographs:** Single-syllable cross-lingual tokens (e.g. `is`, `to`, `in`, `me`) depend heavily on immediate neighbors; when surrounding tokens are non-standard slang, predictions exhibit uncertainty and are correctly flagged with `requires_review = True`.
3. **External Transliteration:** IndicXlit integration remains modular and optional; offline operation relies on deterministic mock and rule dictionaries.

---

## 10. Handover to Person 2 (Downstream Modeling)

The preprocessed datasets in `data/processed/` are ready for downstream multi-task modeling:
- Multi-task targets:
  1. **Emotion Classification:** Read `emotion_labels` (multi-label).
  2. **Intent Classification:** Read `intent_label` (single-label).
  3. **Token-Level Language Identification:** Consume `tokens` for token embeddings, subword alignment, and token-level sequence classification (`KN`, `HI`, `EN`, `EMOJI`, `OTHER`).
- Token alignment: Use `start_offset` and `end_offset` in `normalized_text` (or `original_start_offset`/`original_end_offset` in `original_text`).
- Full specification documented in [`docs/preprocessing_model_handover.md`](../docs/preprocessing_model_handover.md).
