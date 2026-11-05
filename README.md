# Indian Code-Mixed Emotion and Intent Detection

**A Production-Conscious, Multi-Task Natural Language Processing System for Indian Vernacular Code-Mixed Discourse.**

[![Python Version](https://img.shields.io/badge/python-3.11+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)]()

---

## 1. Project Objective

In Indian digital discourse (messaging, support forums, social interactions), communication frequently alternates between regional Indian languages and English within the same sentence. Standard monolingual NLP pipelines perform poorly on such code-mixed text due to non-standard Roman transliterations, diverse morphological inflections, and mixed syntax.

This project implements an extensible, research-grade engineering foundation designed to perform three multi-task objectives:

1. **Emotion Classification (Multi-Label):** Identifies the complex emotional state (`JOY`, `SADNESS`, `ANGER`, `FEAR`, `STRESS_FRUSTRATION`, `NEUTRAL`). Supports compound emotional valences.
2. **Intent Classification (Single-Label):** Discovers the primary communicative intent (`SEEKING_HELP`, `SEEKING_MOTIVATION`, `VENTING`, `ASKING_INFORMATION`, `MAKING_REQUEST`, `GRATITUDE`). Features a documented `UNRESOLVED_AMBIGUOUS` quarantine state for unresolvable utterances.
3. **Token-Level Language Identification (Sequence Tagging):** Tags each token with fine-grained language provenance (`KN` for Kannada, `HI` for Hindi, `EN` for English, `EMOJI` for Unicode emojis, and `OTHER` for punctuation and symbols).

### Supported Languages
- **Initial MVP:**
  - **Kannada + English** (`kannada_english`)
  - **Hindi + English** (`hindi_english`)
- **Extensible Architecture:** Designed to admit **Tamil + English** (`tamil_english`) and **Telugu + English** (`telugu_english`) seamlessly without pipeline redesign.

---

## 2. Repository Architecture

```text
code-mixed-emotion-intent/
│
├── data/
│   ├── raw/
│   │   ├── kannada_english/         # Immutable verbatim Kannada-English raw data
│   │   └── hindi_english/           # Immutable verbatim Hindi-English raw data
│   ├── interim/                     # PII-redacted and structured interim data
│   ├── annotated/                   # Human and verified annotations
│   ├── processed/                   # Fully normalized and token-tagged data
│   ├── splits/                      # Train (70%), validation (15%), test (15%) splits
│   └── external/                    # Third-party benchmark caches
│
├── configs/
│   ├── project_config.yaml          # Project metadata, language pairs, and logging
│   ├── data_config.yaml             # Storage formats, schema rules, and split ratios
│   └── label_config.yaml            # Multi-task label taxonomies and class definitions
│
├── annotation/
│   ├── emotion_labels.json          # Emotion taxonomy definitions and guidelines
│   ├── intent_labels.json           # Intent taxonomy definitions and ambiguous criteria
│   ├── language_labels.json         # Token language tags and script definitions
│   ├── annotation_schema.json       # JSON Schema enforcing record structure
│   └── annotation_guidelines.md     # Comprehensive human annotator instruction manual
│
├── preprocessing/
│   ├── __init__.py
│   ├── normalization.py             # Unicode NFKC, repeat limiter, punctuation hygiene
│   ├── emoji_handler.py             # Emoji isolation, offset tracking, semantic mapping
│   ├── spelling_variants.py         # Romanized Indic orthographic standardization
│   ├── tokenization.py              # Span-preserving multilingual tokenizer
│   ├── language_identifier.py       # Rule-based and character n-gram language tagging
│   ├── transliteration.py           # Optional AI4Bharat IndicXlit auxiliary interface
│   └── pipeline.py                  # End-to-end preprocessing pipeline orchestrator
│
├── data_collection/
│   ├── __init__.py
│   ├── dataset_registry.py          # Registry of external/internal data sources & licenses
│   ├── dataset_loader.py            # Format-agnostic loader with raw immutability checks
│   ├── source_validator.py          # Provenance, license, and consent validator
│   ├── privacy_filter.py            # PII detector & redactor (phone, email, handles)
│   └── corpus_builder.py            # Standard record assembler with SHA-256 IDs
│
├── data_validation/
│   ├── __init__.py
│   ├── schema_validator.py          # Validates records against canonical schema
│   ├── duplicate_detector.py        # Exact and character n-gram near-duplicate detector
│   ├── label_validator.py           # Multi-task label and combination validator
│   ├── language_pair_validator.py   # Script and token tag cross-pair validator
│   └── quality_report.py            # Comprehensive Markdown/JSON quality auditing
│
├── scripts/
│   ├── setup_environment.py         # Directory and configuration validation CLI
│   ├── inspect_dataset.py           # Sample preview and field inspection CLI
│   ├── validate_dataset.py          # Batch validation and quality audit CLI
│   └── generate_dataset_statistics.py # Token length, class balance, and vocabulary stats
│
├── tests/
│   ├── fixtures/
│   │   ├── synthetic_samples.jsonl  # Gold synthetic test samples (JSONL)
│   │   └── synthetic_samples.csv    # Gold synthetic test samples (CSV)
│   ├── test_normalization.py        # Normalizer and spelling variant unit tests
│   ├── test_emoji_handler.py        # Emoji extraction and spacing unit tests
│   ├── test_schema.py               # Schema integrity and constraint unit tests
│   ├── test_duplicates.py           # Exact and near-duplicate detection unit tests
│   ├── test_data_validation.py      # Multi-task label, script, and PII unit tests
│   └── test_pipeline.py             # End-to-end pipeline integration tests
│
├── notebooks/
│   └── 01_dataset_exploration.ipynb # Interactive exploration and audit notebook
│
├── docs/
│   ├── architecture.md              # Deep dive into system design and data lifecycle
│   ├── data_dictionary.md           # Authoritative specification of all schema fields
│   └── development_workflow.md      # Step-by-step developer and annotator workflow
│
├── reports/                         # Audit reports and statistical summaries
├── logs/                            # Runtime execution logs
├── .gitignore                       # Git ignore rules protecting large data tiers
├── .env.example                     # Environment variables template
├── requirements.txt                 # Pinned project dependencies
├── pyproject.toml                   # Standard package and tool metadata
├── README.md                        # Project documentation
└── LICENSE                          # Apache-2.0 License
```

---

## 3. Installation and Setup

### Prerequisites
- Python 3.11+
- Git

### Quick Setup

```bash
# Clone the repository and navigate to root
cd code-mixed-emotion-intent

# Create virtual environment
python -m venv --system-site-packages .venv

# Activate virtual environment
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# Verify environment setup
python scripts/setup_environment.py
```

---

## 4. How to Run Tests

Run the comprehensive test suite across all modules:

```bash
# Run pytest with standard output
pytest

# Run pytest with verbose coverage report
pytest -v
```

---

## 5. How to Inspect and Validate Data

### Inspect Dataset Records
Preview records, columns, and sample entries in any JSONL or CSV dataset file:

```bash
python scripts/inspect_dataset.py --file tests/fixtures/synthetic_samples.jsonl --samples 5
```

### Run Quality and Schema Audit
Audit schema compliance, duplicate rates, label distributions, and privacy flags:

```bash
python scripts/validate_dataset.py --file tests/fixtures/synthetic_samples.jsonl --output-dir reports
```

### Generate Dataset Statistics
Compute sequence length distributions, vocabulary metrics, and class balances:

```bash
python scripts/generate_dataset_statistics.py --file tests/fixtures/synthetic_samples.jsonl
```

---

## 6. How to Use the Preprocessing Pipeline in Code

```python
from preprocessing.pipeline import PreprocessingPipeline

# Initialize modular pipeline
pipeline = PreprocessingPipeline()

# Example: Kannada-English code-mixed sentence with spelling variation and emoji
utterance = "En maadbeku gottagtha illa, please help madi guru! 🎉"
result = pipeline.process(utterance, language_pair="kannada_english")

print("Normalized Text:", result.normalized_text)
# Output: en madbeku gottagtha illa, please help madi guru! 🎉

print("Spelling Replacements:", result.spelling_replacements)
# Output: {'maadbeku': 'madbeku'}

print("Token Language Tags:")
for t in result.token_tags:
    print(f"  {t['token']:<12} -> {t['tag']}")
# Output:
#   en           -> KN
#   madbeku      -> KN
#   gottagtha    -> KN
#   illa         -> KN
#   please       -> EN
#   help         -> EN
#   madi         -> KN
#   guru         -> KN
#   🎉           -> EMOJI
```

---

## 7. How to Add a New Dataset

1. **Ethical & Licensing Verification:** Confirm source conforms to `CONSENT_GRANTED` or `PUBLIC_DOMAIN_RESEARCH`.
2. **Register Dataset:** Add metadata and schema mapping in `data_collection/dataset_registry.py`.
3. **Store Verbatim Raw File:** Place in `data/raw/<language_pair>/`. Raw files are treated as immutable.
4. **Audit & Validate:** Run `python scripts/validate_dataset.py --file <path>`.

---

## 8. License

Licensed under the [Apache License, Version 2.0](LICENSE).
