# Development Workflow and Operational Guide

**Project:** Indian Code-Mixed Emotion and Intent Detection  
**Target Environment:** Python 3.11+  

This guide describes the standard operating procedures for developers, data engineers, and annotators working on the codebase.

---

## 1. Local Environment Setup

### Prerequisites
- Python 3.11 installed.
- Git 2.40+ installed.

### Virtual Environment Initialization
From the repository root (`code-mixed-emotion-intent`):

```bash
# Create virtual environment
python -m venv --system-site-packages .venv

# Activate virtual environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# Verify environment setup
python scripts/setup_environment.py
```

---

## 2. Ingesting a New Dataset

To add an external or volunteer dataset:

1. **Verify Licensing and Provenance:**
   - Confirm CC-BY, Apache-2.0, or explicit volunteer opt-in.
   - Do **NOT** perform unauthorized web scraping.
2. **Register Dataset in Registry:**
   - Open `data_collection/dataset_registry.py` or `configs/data_config.yaml`.
   - Register the metadata (name, URL, license, permitted usage, emotion/intent label mappings).
3. **Deposit Raw File in `data/raw/<language_pair>/`:**
   - Place JSONL or CSV file in the designated subfolder (e.g. `data/raw/kannada_english/`).
   - Treat this file as read-only.
4. **Run Ingestion and Schema Validation:**
   ```bash
   python scripts/validate_dataset.py --file data/raw/kannada_english/my_dataset.jsonl
   ```
5. **Inspect Class Balance and Length Metrics:**
   ```bash
   python scripts/generate_dataset_statistics.py --file data/raw/kannada_english/my_dataset.jsonl
   ```

---

## 3. Running Preprocessing

To run raw or interim records through normalization, emoji extraction, spelling variant standardization, and token-level language identification:

```python
from data_collection.dataset_loader import DatasetLoader
from preprocessing.pipeline import PreprocessingPipeline

loader = DatasetLoader()
pipeline = PreprocessingPipeline()

raw_records = loader.load_file("data/raw/kannada_english/batch_01.jsonl")
processed_records = pipeline.process_batch(raw_records)

# Save to processed tier (raw data is never overwritten)
loader.save_file(processed_records, "data/processed/kannada_english/batch_01_processed.jsonl")
```

---

## 4. Running the Quality Assurance Test Suite

All tests are executed using `pytest`:

```bash
# Run all unit and integration tests
pytest

# Run tests with verbose summary and coverage report
pytest -v --cov=preprocessing --cov=data_collection --cov=data_validation
```

Test coverage targets:
- Text normalization, casing, repeat handling (`tests/test_normalization.py`)
- Emoji isolation and descriptions (`tests/test_emoji_handler.py`)
- Schema conformance and type safety (`tests/test_schema.py`)
- Duplicate and near-duplicate detection (`tests/test_duplicates.py`)
- Multi-label emotion, intent, and PII checks (`tests/test_data_validation.py`)
- Full preprocessing pipeline integration (`tests/test_pipeline.py`)

---

## 5. Data Versioning (Git & DVC)

- **Source Code & Configs:** Tracked via Git.
- **Large Datasets:** Never commit raw data files (>1MB) directly to GitHub.
- **DVC Integration (Optional / Recommended for Scale):**
  ```bash
  dvc init
  dvc add data/raw
  dvc add data/processed
  git add data/raw.dvc data/processed.dvc .gitignore
  git commit -m "chore: track datasets with DVC"
  ```
