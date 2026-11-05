# Data Collection and Ingestion Workflow

**Project:** Indian Code-Mixed Emotion and Intent Detection
**Phase:** 1 – Real Dataset Research, Collection, and Ingestion
**Document Version:** 1.0.0

---

## 1. Overview and Operational Guidelines

Phase 1 establishes an auditable, reproducible, and ethically compliant data collection framework. This workflow manages the transition of external research benchmarks and consent-backed volunteer contributions from raw files into canonical interim records ready for Phase 2 annotation.

### Non-Negotiable Operational Constraints
1. **Raw Tier Immutability:** Files stored in `data/raw/` are permanent and read-only. Ingestion pipelines read from `data/raw/` and write outputs exclusively to `data/interim/` or `data/processed/`.
2. **No Data Fabrication:** Synthetic test fixtures are strictly isolated in `tests/fixtures/` and are **never** reported as real collected data.
3. **No Unsanctioned Web Scraping:** Scraping social media, forums, or websites without explicit API terms of service or participant consent is prohibited.
4. **Sentiment $\neq$ Emotion:** When ingesting sentiment datasets, sentiment labels are recorded under `quality_flags` as provenance metadata. `emotion_labels` is kept empty `[]` and `intent_label` is kept as `"UNANNOTATED"` to prevent label leakage.

---

## 2. Ingestion Architecture

```mermaid
flowchart TD
    subgraph RawTiers["data/raw/ (Immutable Source Files)"]
        R1["data/raw/kannada_english/<br>dravidian_codemix_*.tsv"]
        R2["data/raw/hindi_english/<br>semeval_2020_sentimix_*.txt"]
        R3["data/raw/<br>volunteer_submissions_*.csv"]
    end

    subgraph Parsers["data_collection/benchmark_parsers.py"]
        R1 --> P1["DravidianCodeMixParser<br>(Kannada-English)"]
        R2 --> P2["SentiMixParser<br>(Hindi-English CoNLL)"]
        R3 --> P3["VolunteerDataParser<br>(Consent Verification Gate)"]
    end

    subgraph Filters["Compliance & Validation Pipeline"]
        P1 & P2 & P3 --> F1["PrivacyFilter<br>(Scrub Phone, Email, Handles)"]
        F1 --> F2["CodeMixingIndexCalculator<br>(Gambäck & Das CMI Scoring)"]
        F2 --> F3["SchemaValidator<br>(Enforce Canonical Schema)"]
    end

    subgraph InterimTiers["data/interim/ & reports/"]
        F3 --> O1[("data/interim/<br>kannada_english_real_interim.jsonl")]
        F3 --> O2[("data/interim/<br>hindi_english_real_interim.jsonl")]
        F3 --> O3["reports/phase1_interim_audit.md<br>& reports/phase1_collection_status.md"]
    end
```

---

## 3. Step-by-Step Data Ingestion Procedures

### Procedure A: Ingesting DravidianCodeMix Kannada-English Data
1. **Source File Placement:** Deposit the verified raw TSV file from the official Zenodo/GitHub release into `data/raw/kannada_english/`.
2. **Execute Ingestion:**
   ```python
   from data_collection.benchmark_parsers import DravidianCodeMixParser
   from data_collection.dataset_loader import DatasetLoader

   parser = DravidianCodeMixParser()
   loader = DatasetLoader()

   records = parser.parse_file("data/raw/kannada_english/dravidian_codemix_kannada_sample.tsv")
   loader.save_file(records, "data/interim/kannada_english_real_interim.jsonl")
   ```
3. **Verify Field Integrity:**
   - `language_pair`: `"kannada_english"`
   - `source`: `"benchmark_public"`
   - `source_dataset`: `"dravidian_codemix_kn_en"`
   - `consent_status`: `"PUBLIC_DOMAIN_RESEARCH"`
   - `is_synthetic`: `False`

---

### Procedure B: Ingesting SemEval-2020 Task 9 Hindi-English Data
1. **Source File Placement:** Deposit the CoNLL-formatted text file into `data/raw/hindi_english/`.
2. **Execute Ingestion:**
   ```python
   from data_collection.benchmark_parsers import SentiMixParser
   from data_collection.dataset_loader import DatasetLoader

   parser = SentiMixParser()
   loader = DatasetLoader()

   records = parser.parse_conll_file("data/raw/hindi_english/semeval_2020_sentimix_hindi_sample.txt")
   loader.save_file(records, "data/interim/hindi_english_real_interim.jsonl")
   ```
3. **Verify Tag Mapping:**
   - `hin` $\rightarrow$ `HI`
   - `eng` $\rightarrow$ `EN`
   - `EMT` $\rightarrow$ `EMOJI`
   - `O` $\rightarrow$ `OTHER`

---

### Procedure C: Ingesting Volunteer Submissions (Ethical Consent Gate)
1. **Distribute Contribution Form:** Share [`data_collection/templates/volunteer_collection_guide.md`](../data_collection/templates/volunteer_collection_guide.md) with participants.
2. **Collect Submissions:** Use the template in [`data_collection/templates/volunteer_submission_template.csv`](../data_collection/templates/volunteer_submission_template.csv).
3. **Execute Ingestion via Volunteer Parser:**
   ```python
   from data_collection.benchmark_parsers import VolunteerDataParser

   parser = VolunteerDataParser()
   compliant_recs, rejected_recs = parser.parse_csv("data/raw/volunteer_submissions_batch1.csv")
   ```
4. **Consent Enforcement:**
   - Rows where `consent_confirmed` is not `TRUE` are rejected with `ETHICAL_CONSENT_MISSING`.
   - Accepted records receive `consent_status: EXPLICIT_OPT_IN` and `source: volunteer_study`.

---

## 4. How to Download Full-Scale Benchmark Releases

For scaling to the 3,000 utterances per pair target:

### 1. DravidianCodeMix Kannada-English (7,600 Utterances)
- **Direct Zenodo URL:** [zenodo.org/record/4009318](https://zenodo.org/record/4009318)
- **Download Instructions:** Download `kannada_sentiment_train.tsv`, `kannada_sentiment_dev.tsv`, and `kannada_sentiment_test.tsv`. Place them inside `data/raw/kannada_english/`. No registration is required.

### 2. SemEval-2020 Task 9 SentiMix Hindi-English (17,000 Utterances)
- **Competition Portal:** [competitions.codalab.org/competitions/20654](https://competitions.codalab.org/competitions/20654)
- **Archived Public GitHub Mirror:** [github.com/Prashant-Patwa/SentiMix](https://github.com/Prashant-Patwa/SentiMix)
- **Download Instructions:** If accessing via CodaLab, create a free researcher account and download the task data archive (`Hinglish_train.txt`). Alternatively, clone from the official task organizer's GitHub repository and place into `data/raw/hindi_english/`.

---

## 5. Running the Complete Ingestion Pipeline

To ingest all raw assets deposited in `data/raw/`, run:

```powershell
Set-Location "C:\Users\sanja\.gemini\antigravity\scratch\code-mixed-emotion-intent"
& ".\.venv\Scripts\python.exe" "scripts\ingest_real_datasets.py"
```
