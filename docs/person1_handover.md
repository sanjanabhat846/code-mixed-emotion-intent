# Person 1 Final Engineering Handover: Data Engineering, Annotation Infrastructure & Text Preprocessing

**Project Title:** Indian Code-Mixed Emotion and Intent Detection
**Author / Responsibility:** Person 1 (Data Collection, Dataset Engineering, Annotation Management, Text Preprocessing)
**Target Audience:** Person 2 (AI/ML Modeling Lead) & Person 3 (Full-Stack Backend, API, UI & Deployment Lead)
**Supported Language Pairs:**
1. **Kannada-English (`kannada_english`)**
2. **Hindi-English (`hindi_english`)**
**Extensible Targets:** Tamil-English (`tamil_english`), Telugu-English (`telugu_english`)
**Document Version:** 1.0.0
**Status:** Phases 0–3 Complete and Verified (85/85 Passing Pytest Tests)

---

## 1. Project Overview & Scope Division

This project implements a multi-task NLP architecture designed to understand code-mixed Indian vernacular messages commonly encountered on social media and chat platforms. The eventual system solves three tasks:

1. **Emotion Classification (Multi-Label):** Identifies emotional valence (`JOY`, `SADNESS`, `ANGER`, `FEAR`, `STRESS_FRUSTRATION`, `NEUTRAL`).
2. **Intent Classification (Single-Label):** Identifies primary intent (`SEEKING_HELP`, `SEEKING_MOTIVATION`, `VENTING`, `ASKING_INFORMATION`, `MAKING_REQUEST`, `GRATITUDE`).
3. **Token-Level Language Identification (Sequence Tagging):** Tags each token's linguistic identity (`KN`, `HI`, `EN`, `EMOJI`, `OTHER`).

### Division of Responsibilities
- **Person 1 (Completed):** Data collection, raw tier immutability, benchmark ingestion, PII redaction, duplicate management, annotation schemas/guidelines, batch generation, manifest reconciliation, Unicode NFC normalization, emoji isolation, spelling canonicalization, code-mixed tokenization, monotonic character offset alignment, script detection, layered token-level LID, and preprocessed dataset outputs.
- **Person 2 (Pending):** Human annotation collection, consensus adjudication, token-level subword alignment, multi-task model architecture (shared multilingual encoder + task-specific heads), loss weighting, training loops, evaluation metrics.
- **Person 3 (Pending):** Serving infrastructure, FastAPI / gRPC endpoints, inference caching, interactive web frontend, monitoring, and containerized deployment.

---

## 2. Summary of Completed Phases

### Phase 0 – Foundation Architecture
- Project configuration (`configs/project_config.yaml`, `configs/data_config.yaml`, `configs/label_config.yaml`).
- Authoritative multi-task label taxonomies (6 emotions, 6 intents, 5 LID tags).
- Strict canonical schema validation (`data_validation/schema_validator.py`).
- Isolated synthetic test fixtures (`tests/fixtures/synthetic_samples.jsonl`).

### Phase 1 – Real Dataset Collection & Verification
- Ingested 3,504 real Kannada-English messages from DravidianCodeMix (Zenodo / YouTube comments).
- Ingested 3,504 real Hindi-English messages from SemEval-2020 Task 9 (Twitter / SentiMix CoNLL).
- Total real interim records: **7,008 records** (3,504 per language pair).
- Benchmark sentiment strictly isolated from emotion/intent labels.
- Raw files preserved as read-only in `data/raw/`.

### Phase 2 – Annotation Infrastructure & Manifest Reconciliation
- Generated deterministic globally unique IDs (`cmei_kn_*`, `cmei_hi_*`).
- Preserved duplicate clusters and canonical references (`canonical_record_id`, `duplicate_group_id`, `is_canonical`).
- Created human annotation manual (`annotation/annotation_guidelines.md`).
- Generated 36 balanced batches (~195 items each; 18 batches per language pair; 18.11% dual-annotation overlap) in `data/annotated/batches/`.
- Mathematically verified manifest invariant:
  $$\text{Total canonical } (6,902) = \text{Canonical}_{\text{Zero}} (0) + \text{Canonical}_{\text{One}} (5,652) + \text{Canonical}_{\text{Two}} (1,250)$$

### Phase 3 – Preprocessing, Tokenization & Token-Level LID
- Conservative Unicode NFC normalization and Indic combining mark preservation.
- Non-destructive emoji, ZWJ compound (`👨‍💻`), and emoticon (`:)`, `<3`) isolation.
- Configurable spelling variant normalization (`configs/spelling_variants.yaml`).
- Code-mixed tokenization with exact start-inclusive, end-exclusive Unicode character offsets.
- Monotonic alignment mapping tokens from normalized text back to original raw text.
- Decoupled script identification (Kannada, Devanagari, Latin, Tamil, Telugu, Emoji, Common).
- Layered token-level LID achieving **79.98% baseline accuracy** on 80,813 aligned SemEval tokens.
- Generated preprocessed datasets in `data/processed/` (7,008 records processed in 6.13 seconds).

---

## 3. Directory & Module Reference

```text
code-mixed-emotion-intent/
│
├── configs/
│   ├── project_config.yaml          # Project metadata, language pairs, and logging
│   ├── data_config.yaml             # Storage formats, schema rules, and split ratios
│   ├── label_config.yaml            # Multi-task label taxonomies and class definitions
│   └── spelling_variants.yaml       # Romanized Indic orthographic standardization mapping
│
├── annotation/
│   ├── emotion_labels.json          # Emotion taxonomy definitions and guidelines
│   ├── intent_labels.json           # Intent taxonomy definitions and ambiguous criteria
│   ├── language_labels.json         # Token language tags and script definitions
│   ├── annotation_schema.json       # JSON Schema enforcing annotation structure
│   ├── annotation_guidelines.md     # Comprehensive human annotator instruction manual
│   ├── annotation_models.py         # Pydantic/dataclass models for annotations & adjudication
│   ├── batch_generator.py           # Cluster-preserving 18% overlap batch generator
│   └── agreement_calculator.py      # Cohen's Kappa & token accuracy evaluation engine
│
├── data_collection/
│   ├── dataset_registry.py          # Registry of external/internal data sources & licenses
│   ├── dataset_loader.py            # Format-agnostic loader with raw immutability checks
│   ├── source_validator.py          # Provenance, license, and consent validator
│   ├── privacy_filter.py            # PII detector & redactor (phone, email, handles)
│   ├── duplicate_manager.py         # Deterministic ID generation & duplicate clustering
│   └── benchmark_parsers.py         # DravidianCodeMix, SentiMix, and Volunteer parsers
│
├── data_validation/
│   ├── schema_validator.py          # Validates records against canonical schema
│   ├── duplicate_detector.py        # Exact and MinHash near-duplicate detector
│   ├── cmi_calculator.py            # Gambäck & Das (2014) Code-Mixing Index & script profiler
│   └── preprocessing_quality.py     # Diagnostic metrics & benchmark confusion matrix validator
│
├── preprocessing/
│   ├── normalization.py             # Unicode NFC, Latin repeat reduction, punctuation hygiene
│   ├── emoji_handler.py             # ZWJ emoji & emoticon isolation and padding
│   ├── spelling_variants.py         # Variant canonicalization with audit replacement tracking
│   ├── script_detector.py           # Orthographic Unicode script classifier
│   ├── tokenization.py              # Span-preserving multilingual tokenizer
│   ├── alignment.py                 # Monotonic character offset aligner to original_text
│   ├── language_identifier.py       # 6-layer token-level language identification engine
│   ├── transliteration.py           # Auxiliary Indic transliteration interface
│   ├── pipeline.py                  # End-to-end preprocessing pipeline orchestrator
│   └── language_resources/
│       ├── kannada_roman_lexicon.txt # Curated Romanized Kannada vocabulary
│       ├── hindi_roman_lexicon.txt   # Curated Romanized Hindi vocabulary
│       ├── english_lexicon.txt       # Curated English vocabulary (3,000+ words)
│       └── ambiguous_words.yaml      # Cross-lingual homograph disambiguation rules
│
├── scripts/
│   ├── ingest_real_datasets.py      # Phase 1 benchmark ingestion CLI
│   ├── generate_actual_batches.py   # Phase 2 annotation batch generation CLI
│   ├── run_preprocessing.py         # Phase 3 full corpus preprocessing CLI
│   └── validate_preprocessed_data.py # Phase 3 quality and benchmark audit CLI
│
├── tests/                           # 85 automated pytest unit and integration tests
├── docs/                            # In-depth architectural & workflow documentation
└── reports/                         # Technical audit reports and statistical summaries
```

---

## 4. Dataset Licensing & Redistribution Restrictions

1. **SemEval-2020 Task 9 (Hindi-English):**
   - Originates from Twitter. Twitter Developer Terms and redistribution policies restrict direct redistribution of raw tweet text.
   - Raw benchmark files (`data/raw/`) and derived full-text corpora (`data/interim/`, `data/processed/`, `data/annotated/`) are **excluded from Git tracking via `.gitignore`**.
   - Reproducibility is guaranteed via `scripts/ingest_real_datasets.py` and `scripts/download_external_datasets.py`.
2. **DravidianCodeMix (Kannada-English):**
   - Released under Creative Commons Attribution 4.0 International (CC-BY 4.0) via Zenodo.
   - Originates from public YouTube comments. PII filtering has been applied.
3. **Local Files vs. Public Repository:**
   - The local workspace contains all 7,008 raw, interim, annotated, and processed records.
   - The Git repository tracks only code, tests, documentation, schemas, language resources, and `.gitkeep` structural placeholders.

---

## 5. Preprocessing Output Schema (For Person 2)

Preprocessed records are located at:
- `data/processed/kannada_english/kannada_english_preprocessed.jsonl`
- `data/processed/hindi_english/hindi_english_preprocessed.jsonl`

### Essential Record Fields:

| Field Name | Type | Description |
| :--- | :--- | :--- |
| `message_id` | `str` | Deterministic primary key (e.g. `cmei_kn_81b3bab2fb_00001`). |
| `original_text` | `str` | **Verbatim, unmodified input text.** (Never mutated). |
| `normalized_text` | `str` | Normalized text (Unicode NFC, spaced emojis, standardized variants). |
| `language_pair` | `str` | `"kannada_english"` or `"hindi_english"`. |
| `tokens` | `list[dict]` | Rich token sequence (see below). |
| `token_language_tags` | `list[dict]` | Schema-compatible token tags `[{"token", "tag", "start_char", "end_char"}]`. |
| `benchmark_token_language_tags` | `list[dict]` | Preserved human ground-truth tags from benchmark (empty for Kannada). |
| `emojis_detected` | `list[dict]` | Extracted emojis, descriptions, and offsets. |
| `spelling_replacements` | `dict[str, str]` | Audit map `{original_variant: canonical_word}`. |
| `quality_flags` | `list[str]` | Diagnostic tags (e.g. `CONTAINS_EMOJI`, `PREPROCESSED_PHASE3`). |
| `duplicate_group_id` | `str` | Links exact duplicate records. |
| `is_canonical` | `bool` | True for the primary unique representative of a text cluster. |

### Token Object Structure (`tokens` array):

```json
{
  "token_index": 0,
  "normalized_token": "nanu",
  "original_token": "nanu",
  "start_offset": 0,
  "end_offset": 4,
  "original_start_offset": 0,
  "original_end_offset": 4,
  "script": "LATIN",
  "language_tag": "KN",
  "language_confidence": 0.96,
  "token_type": "WORD",
  "identification_method": "lexicon_exact",
  "is_ambiguous": false,
  "requires_review": false
}
```

- **Offset Invariant:** `normalized_text[start_offset:end_offset] == normalized_token` holds for 100% of tokens. Offsets are Unicode character indices (start-inclusive, end-exclusive).
- **Original Offsets:** `original_start_offset` and `original_end_offset` map the token to `original_text`. If severe rewriting prevents unambiguous alignment, offsets are set to `null` (never fabricated).

---

## 6. How to Run the System

### 1. Installation

```bash
# Clone repository and enter directory
cd code-mixed-emotion-intent

# Create virtual environment (Python 3.11 recommended)
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Test Suite

```bash
python -m pytest -v
```
*Expected Result:* **85 passed** in ~7–9 seconds.

### 3. Re-run Preprocessing Over Real Corpus

```bash
python scripts/run_preprocessing.py
```
*Execution Time:* ~6 seconds for 7,008 records.

### 4. Validate Dataset Quality & Benchmark Confusion Matrix

```bash
python scripts/validate_preprocessed_data.py
```

### 5. Python API Usage

```python
from preprocessing.pipeline import PreprocessingPipeline

pipeline = PreprocessingPipeline(confidence_threshold=0.65)
result = pipeline.process("nanu college ge hogtini 😊", language_pair="kannada_english")

print("Normalized:", result.normalized_text)
print("Tokens:", [(t["normalized_token"], t["language_tag"], t["language_confidence"]) for t in result.tokens])
```

---

## 7. Critical Scientific & Engineering Limitations

To ensure research integrity, the following limitations must remain visible:

1. **Human Annotation Pending:**
   - Real messages currently have `annotation_status: "UNANNOTATED"`, `emotion_labels: []`, and `intent_label: "UNANNOTATED"`.
   - The Phase 2 batch infrastructure is generated, but human annotation and consensus adjudication have not yet taken place.
2. **Provisional Language Identification Baseline:**
   - The 79.98% accuracy on Hindi-English is a baseline from rule-based, lexicon, and character n-gram heuristics. It is not equivalent to a fine-tuned neural model.
   - Kannada token-level LID is marked as `"AUTOMATIC"` because DravidianCodeMix does not provide token-level ground truth tags.
3. **Missing Original Offsets:**
   - 9.62% of tokens (primarily in Hindi social text) underwent punctuation reduction, spelling standardization, or informal word contractions where exact character-level alignment to `original_text` could not be established with certainty. These are safely marked as `null` rather than fabricated.
4. **No Model Trained:**
   - No neural network training or train/val/test split execution has been conducted. That belongs to Person 2.

---

## 8. Integration Directives for Person 2 (Modeling Lead)

1. **Multi-Task Architecture:**
   - Recommended backbone: Multilingual transformer encoder (`xlm-roberta-base`, `google/muril-base-cased`, or `ai4bharat/indic-bert`).
   - Task 1: Sequence Classification head (BCEWithLogitsLoss for multi-label Emotion).
   - Task 2: Sequence Classification head (CrossEntropyLoss for single-label Intent).
   - Task 3: Token Classification head (CrossEntropyLoss for Token-Level LID).
2. **Subword-to-Token Alignment:**
   - Use `AutoTokenizer(..., return_offsets_mapping=True)` on `record["normalized_text"]`.
   - Align HuggingFace subwords to token labels using `[start_offset, end_offset)`.
3. **Handling Ambiguous Tokens:**
   - Tokens flagged with `requires_review: true` or `confidence < 0.65` can be masked out of the LID token loss during initial training or weighted softly.
4. **Train / Val / Test Splits:**
   - When creating splits, stratify on canonical records and ensure all records in the same `duplicate_group_id` are placed in the **same split** to prevent data leakage.

---

## 9. Integration Directives for Person 3 (Backend & Deployment Lead)

1. **Inference Pipeline:**
   - Import `PreprocessingPipeline` from `preprocessing.pipeline`.
   - Run incoming user queries through `pipeline.process(raw_text, language_pair)` before passing token embeddings to Person 2's ONNX / PyTorch model.
2. **Offline Self-Sufficiency:**
   - The pipeline requires zero external network calls. All lexicons in `preprocessing/language_resources/` load locally.
3. **API Contracts:**
   - FastAPI endpoints should expose:
     - `POST /api/v1/preprocess`: returns normalized text, tokens, offsets, scripts.
     - `POST /api/v1/predict`: full end-to-end inference (preprocessing + Person 2 model inference).
4. **Containerization:**
   - Python 3.11-slim Dockerfile. Ensure UTF-8 locale is set (`ENV LANG=C.UTF-8 LC_ALL=C.UTF-8`).
