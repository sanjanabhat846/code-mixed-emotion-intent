# Phase 1 Final Audit Report: Verified Ground Truth & Anomaly Reconciliation

**Project:** Indian Code-Mixed Emotion and Intent Detection
**Document Type:** Final Data Quality & Provenance Audit
**Date:** 2026-11-05
**Audit Scope:** Independent inspection of raw benchmark files, interim storage, script distributions, duplicate clusters, licensing terms, and Code-Mixing Index (CMI) formulations.

---

## 1. Executive Summary & Verification Tenets

This independent audit verifies the integrity, provenance, and statistical validity of the raw-to-interim ingestion pipeline completed for Phase 1.

All figures in this document were computed directly from disk files via deterministic ground-truth verification scripts ([`scripts/audit_phase1_ground_truth.py`](../scripts/audit_phase1_ground_truth.py)).

### Key Findings at a Glance
- **Verified Real Corpus:** Exactly **7,008 human-authored records** reside in `data/interim/` (3,504 Kannada-English, 3,504 Hindi-English). Both language pairs exceed the 3,000 MVP target (**116.8% achievement**).
- **Synthetic Isolation:** **0 synthetic records** are in the interim dataset (100.0% real). Synthetic fixtures (7 records) are isolated in [`tests/fixtures/synthetic_sample_corpus.jsonl`](../tests/fixtures/synthetic_sample_corpus.jsonl).
- **Benchmark Selection Method:** Identified as **deterministic head truncation / sequential prefix slicing** (`records[:3500]`). No random seed was utilized.
- **Script Statistics Anomaly Resolved:** The prior report's sum of 6,995 records and supposed "13 missing records" was caused by:
  1. Evaluating script distributions at the token level using `token_language_tags`, which were empty for all 3,504 Kannada records.
  2. Mislabelling 3,477 punctuation/symbol/emoji tokens in Hindi tweets (`Other`) as "Native Dravidian scripts".
  3. Treating multi-script token occurrences as mutually exclusive records. Full character-level reconciliation now accounts for all 7,008 records with exact 100.00% precision.
- **Licence Distinctions Established:** DravidianCodeMix (Zenodo 4750858) is verified CC-BY 4.0. SemEval-2020 Task 9 dataset is bound by Twitter Developer ToS and CodaLab research-use competition terms; raw text redistribution is restricted, requiring ID-based or feature-based dissemination.
- **Label Integrity Maintained:** 100.00% of records have `emotion_labels: []`, `intent_label: "UNANNOTATED"`, and `annotation_status: "UNANNOTATED"`. Original benchmark sentiment is strictly isolated in `quality_flags: ["ORIGINAL_SENTIMENT:..."]`.

---

## 2. Independent Verification of Record Counts & Provenance

### 2.1 File-by-File Ingestion Audit

| Dataset Origin | Raw Source File | Raw Records Parsed | Selection Method | Records Ingested | Interim File Destination |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **DravidianCodeMix** | [`dravidian_codemix_kannada_full.tsv`](../data/raw/kannada_english/dravidian_codemix_kannada_full.tsv) | 7,671 | Head truncation (`[:3500]`) | 3,500 | [`kannada_english_real_interim.jsonl`](../data/interim/kannada_english_real_interim.jsonl) |
| **SemEval-2020 Task 9** | [`semeval_2020_sentimix_hindi_full.txt`](../data/raw/hindi_english/semeval_2020_sentimix_hindi_full.txt) | 15,130 | Head truncation (`[:3500]`) | 3,500 | [`hindi_english_real_interim.jsonl`](../data/interim/hindi_english_real_interim.jsonl) |
| **Volunteer Study Batch 1** | [`volunteer_submissions_batch1.csv`](../data/raw/volunteer_submissions_batch1.csv) | 8 | Consent check (8 accepted, 0 rejected) | 8 (4 KN, 4 HI) | Distributed to respective interim files |
| **Total Real Interim Corpus** | | **22,809** | | **7,008** | |

### 2.2 Selection Method Explanation
- In [`scripts/ingest_real_datasets.py`](../scripts/ingest_real_datasets.py) (lines 70–81), the ingestion code applied a simple slice:
  ```python
  if target_per_pair and len(dcm_records) > target_per_pair:
      dcm_records = dcm_records[:target_per_pair]
  if target_per_pair and len(sm_records) > target_per_pair:
      sm_records = sm_records[:target_per_pair]
  ```
- **Identification:** The selection method is an **unshuffled sequential prefix slice** (taking the first 3,500 rows in raw file order).
- **Random Seed:** **None / Not Applicable**. No random generator was invoked.
- **Implication:** The selection preserves the natural order of the benchmark releases but means the remaining 4,171 raw Kannada records and 11,630 raw Hindi records remain in reserve in `data/raw/` for future corpus scaling.

### 2.3 Provenance and Consent Tracking
- **Kannada-English interim:** 3,500 records marked with `source: "benchmark_public"`, `source_dataset: "dravidian_codemix_kn_en"`, `consent_status: "PUBLIC_DOMAIN_RESEARCH"`; 4 records with `source: "volunteer_submission"`, `consent_status: "EXPLICIT_OPT_IN"`.
- **Hindi-English interim:** 3,500 records marked with `source: "benchmark_public"`, `source_dataset: "semeval_2020_task9_hi_en"`, `consent_status: "PUBLIC_DOMAIN_RESEARCH"`; 4 records with `source: "volunteer_submission"`, `consent_status: "EXPLICIT_OPT_IN"`.

---

## 3. Script Statistics Reconciliation: The "6,995 vs 7,008" Anomaly

### 3.1 Root Cause of the Discrepancy
The previous interim report listed:
- Latin: 3,500
- Devanagari: 18
- "Native Dravidian scripts": 3,477
- Total reported sum: 6,995 (a perceived deficit of 13 records against 7,008).

Our code and data audit revealed the exact technical reasons for this error:
1. **Empty Token Tags for Kannada:** The script counting function in [`quality_reporter.py`](../data_validation/quality_report.py) iterated over `token_language_tags`. Because DravidianCodeMix is a sentence-level dataset lacking token-level tags, `token_language_tags` was empty (`[]`) for **all 3,504 Kannada records**. Consequently, zero Kannada records contributed to the token-level script counter.
2. **Misinterpretation of "Other":** In the 3,500 Hindi records with CoNLL tags, non-alphabetic tokens (punctuation marks `@`, `#`, `!`, `?`, numbers, emojis, and symbols) were categorized as `Other`. 3,477 Hindi records contained at least one such token. The prior report mistakenly reported `'Other': 3477` as "Native Dravidian scripts".
3. **Omission of Telugu Script:** 1 Hindi tweet contained a Telugu script character (`Telugu: 1`). The sum was $3500 + 3477 + 18 = 6995$, which inadvertently dropped the single Telugu occurrence (which would have yielded 6,996).
4. **Token Multi-Counting vs Record Partition:** In a multi-script utterance, a message contains Latin tokens, punctuation (`Other`), and occasionally Devanagari tokens simultaneously. Aggregating presence flags produced overlapping counts, not a mutual partition of 7,008 records.

### 3.2 Ground-Truth Character-Level Script Distribution (Mutually Exclusive)

To provide an exact, mathematically reconciled audit, every character in `original_text` was evaluated against official Unicode blocks:
- **Latin:** `[a-zA-Z]`
- **Kannada:** `[\u0C80-\u0CFF]`
- **Devanagari:** `[\u0900-\u097F]`
- **Tamil:** `[\u0B80-\u0BFF]`
- **Telugu:** `[\u0C00-\u0C7F]`

#### Exact Classification Table

| Script Category (Mutually Exclusive) | Kannada-English Corpus | Hindi-English Corpus | Total Records | % of Combined Corpus |
| :--- | :--- | :--- | :--- | :--- |
| **Latin Script Only** (Transliterated Roman script) | 2,475 | 3,485 | **5,960** | **85.05%** |
| **Native Indic Script Only** (Kannada) | 574 | 0 | **574** | **8.19%** |
| **Native Indic Script Only** (Devanagari) | 2 | 0 | **2** | **0.03%** |
| **Native Indic Script Only** (Tamil) | 2 | 0 | **2** | **0.03%** |
| **Native Indic Script Only** (Telugu) | 3 | 0 | **3** | **0.04%** |
| **Dual Script** (Latin + Native Kannada) | 441 | 0 | **441** | **6.29%** |
| **Dual Script** (Latin + Devanagari) | 3 | 18 | **21** | **0.30%** |
| **Dual Script** (Latin + Telugu) | 0 | 1 | **1** | **0.01%** |
| **Triple Script** (Latin + Kannada + Devanagari) | 1 | 0 | **1** | **0.01%** |
| **Non-Alphabetic Only** (Emojis, symbols, punctuation) | 3 | 0 | **3** | **0.04%** |
| **Reconciled Total** | **3,504** | **3,504** | **7,008** | **100.00%** |

*All 7,008 records are accounted for with zero unclassified records.*

---

## 4. Dataset Licences and Redistribution Terms

### 4.1 DravidianCodeMix (Kannada-English)
- **Host & DOI:** Zenodo Record `4750858` (DOI: `10.5281/zenodo.4750858`).
- **Citation:** Chakravarthi et al. (2020, 2021), *DravidianCodeMix: Sentiment Analysis and Offensive Language Identification Dataset for Dravidian Languages in Code-Mixed Text*, FIRE 2020.
- **Verified Licence:** **Creative Commons Attribution 4.0 International (CC BY 4.0)**.
- **Evidence:** Zenodo metadata explicitly specifies `access_right: "open"`, `license: "cc-by-4.0"`.
- **Redistribution Status:** Unrestricted redistribution and adaptation permitted for research and commercial use with proper academic attribution.

### 4.2 SemEval-2020 Task 9: SentiMix (Hindi-English)
- **Host & Platform:** CodaLab Competitions (Competition 20654), Patwa et al. (2020).
- **Licence Distinction (Critical):**
  - The *overview paper* published in the ACL Anthology is released under **CC BY 4.0**.
  - **However, the competition dataset itself** consists of raw user tweets extracted from Twitter. Under the Twitter Developer Terms of Service, mass direct redistribution of raw tweet text is strictly restricted.
  - The dataset was released under CodaLab shared-task competition terms, intended for **academic research and system evaluation only**.
- **Redistribution Implications:**
  - Raw and interim tweets cannot be pushed to an unrestricted public repository.
  - To release this corpus publicly in Phase 4/5, our project must either:
    1. Distribute Tweet IDs alongside our new emotion and intent annotation labels for local rehydration.
    2. Provide derived feature representations (e.g. contextual embeddings or sanitized token tags) rather than raw tweet text.
    3. Require user registration under an academic research agreement.

---

## 5. Duplicate Reconciliation and Data Leakage Mitigation

### 5.1 Verified Duplicate Metrics

| Metric | Ground-Truth Count | Language Pair Breakdown | Description |
| :--- | :--- | :--- | :--- |
| **Exact Duplicate Clusters** | **55 clusters** | 55 in Kannada, 0 in Hindi | Sets of 2 or more records with identical `original_text.strip()`. |
| **Excess Duplicate Records** | **129 records** | 129 in Kannada, 0 in Hindi | Duplicate instances beyond the single canonical primary record ($\sum (|cluster| - 1)$). |
| **Near-Duplicate Pairs** | **130 pairs** | 104 in Kannada, 26 in Hindi | Record pairs with character 3-gram Jaccard similarity $\ge 0.85$ and $< 1.0$. |

#### Top Exact-Duplicate Clusters in Kannada
1. `'ಚಂದನ್ ಶೆಟ್ಟಿ ಟ್ರೊಲ್ ವಿಡಿಯೋ ನೀವು ನೋಡಿ ನೆಗಡ್ಡೆ ಇದ್ರೆ ನಾವ್ ಗ್ಯಾ...'`: **19 occurrences** (1 canonical + 18 duplicates)
2. `'jai d boss'`: **18 occurrences** (1 canonical + 17 duplicates)
3. `'super song'`: **10 occurrences** (1 canonical + 9 duplicates)
4. `'super bro'`: **9 occurrences** (1 canonical + 8 duplicates)
5. `'super movie'`: **6 occurrences** (1 canonical + 5 duplicates)

### 5.2 Data Leakage Mitigation Protocol
If identical or near-identical records are partitioned randomly into train, validation, and test splits:
- The model memorizes training phrases (e.g. `'jai d boss'`) and artificially inflates test performance.
- This creates severe **data leakage** and invalidates evaluation benchmarks.

#### Mandatory Handling Protocol
1. **Duplicate Clustering:** During Phase 2 annotation, exact duplicate clusters will be grouped. Annotating the primary canonical record will automatically propagate the consensus emotion and intent labels to all 129 duplicate entries, saving manual effort.
2. **Cluster-Aware Splitting (Phase 3):** When dataset splits (`data/splits/`) are generated, a **Group-Based Partitioning strategy** (e.g., connected-component graph grouping of near-duplicates and exact clusters) must be enforced. All instances of a duplicate cluster and its connected near-duplicates will be allocated exclusively to the training set or exclusively to the test set.

---

## 6. Verification of Code-Mixing Index (CMI)

### 6.1 Mathematical Formulation
The project implements the standard utterance-level Code-Mixing Index defined by **Gambäck & Das (2014)** (*Comparing the Level of Code-Switching in Corpora*, LREC 2014):

$$\text{CMI} = 100 \times \left(1 - \frac{\max(w_{L1}, w_{L2})}{n - u}\right) \quad \text{for } (n - u) > 0$$

where:
- $n$: Total number of tokens in the utterance.
- $u$: Number of language-independent tokens (punctuation marks, emojis, numerals, URLs, symbols).
- $n - u$: Number of language-dependent tokens.
- $w_{L1}$: Count of tokens belonging to language 1 ($L_1$, e.g., Hindi `HI` or Kannada `KN`).
- $w_{L2}$: Count of tokens belonging to language 2 ($L_2$, e.g., English `EN`).
- $\max(w_{L1}, w_{L2})$: Token count of the dominant language among language-dependent tokens.
- If $n - u = 0$ or $n = 0$, $\text{CMI} = 0.0$.

### 6.2 Recalculation & Language-Pair Decomposition

The previous report stated a mean CMI of **14.86%** and **3,496 verified code-mixed utterances**. Our audit decomposed this figure to explain its exact derivation:

| Metric | Kannada-English Corpus | Hindi-English Corpus | Combined Interim Corpus |
| :--- | :--- | :--- | :--- |
| **Token-Level Tag Availability** | 0 records (sentence-level only) | 3,500 records (CoNLL tagged) | 3,500 records (49.94%) |
| **Eligible Utterances ($n - u > 0$)** | 0 records | 3,500 records | 3,500 records |
| **Mean CMI (Eligible Utterances)** | N/A (unannotated token tags) | **29.75%** | **29.75%** |
| **Mean CMI (All 3,504 Records)** | **0.00%** (uncomputed) | **29.72%** | **14.86%** |
| **Utterances with CMI $\ge 10.0$** | 0 | **3,499 (99.86%)** | **3,499 (49.93%)** |
| **Utterances with CMI $< 10.0$** | 3,504 | 5 (0.14%) | 3,509 (50.07%) |

#### Methodological Conclusions
- **The reported 14.86% mean CMI is an unweighted average** across the 3,504 tagged Hindi records (mean 29.72%) and 3,504 untagged Kannada records (evaluated as 0.00% due to lack of token tags).
- Among the token-tagged Hindi-English utterances, code-mixing is exceptionally prevalent: **99.86%** of messages exhibit a CMI $\ge 10.0$, with an average CMI of **29.75%**.
- Token-level language identification for Kannada is one of our system's three core prediction objectives. Once token tags are annotated in Phase 2, the true Kannada CMI will be calculable.

---

## 7. Audit Summary & Ground-Truth Verification Signoff

| Audit Requirement | Verification Status | Ground-Truth Finding |
| :--- | :--- | :--- |
| **Record Counts** | **Verified** | 3,504 Kannada-English + 3,504 Hindi-English = 7,008 total real records. |
| **Selection Method** | **Verified** | Sequential prefix truncation (`[:3500]`). No random seed. |
| **Synthetic Separation** | **Verified** | 0 synthetic records in interim storage; 7 fixtures in test suite. |
| **Script Distribution** | **Reconciled** | Exactly accounts for 7,008 records (5,960 Latin, 581 Native Indic, 464 Multi-script, 3 Symbols). |
| **Licensing Status** | **Clarified** | DravidianCodeMix is CC-BY 4.0; SemEval-2020 Task 9 is Twitter-bound academic research. |
| **Duplicates** | **Reconciled** | 55 exact clusters (129 excess records); 130 near-duplicate pairs. |
| **CMI Methodology** | **Verified** | Gambäck & Das (2014) formula verified. Hindi mean is 29.75%; combined 14.86% explained. |
| **Label Cleanliness** | **Verified** | 100% unannotated for emotion and intent; sentiment strictly isolated in metadata flags. |
