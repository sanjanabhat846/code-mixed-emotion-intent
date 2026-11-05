# Phase 2 – Task 2: Actual Annotation Batch Generation and Assignment Verification Report

**Project:** Indian Code-Mixed Emotion and Intent Detection
**Phase:** 2 – Task 2: Actual Annotation Batch Generation & Assignment Verification
**Date:** 2026-11-05
**Verification Verdict:** **ALL PRE-CHECKS & POST-VALIDATION CHECKS PASSED (36 BATCHES GENERATED)**

> [!IMPORTANT]
> **Infrastructure Validation Standard:** This report certifies the execution, reproducibility, and mathematical validity of the **batch assignment infrastructure**. In strict adherence to project guidelines, **zero real records have been annotated**, zero human annotations were fabricated, and no train/val/test splits were constructed.

---

## 1. Executive Summary & Verification Sign-Off

The batch generation engine was executed on all **7,008 real human-authored records** stored in `data/interim/`.

- **Total Assigned:** Exactly **7,008 / 7,008 records (100.00%)** were partitioned into balanced annotation batches. Unassigned records: **0**.
- **Batch Count:** Exactly **36 batches** across both language pairs (**18 batches** for Kannada-English and **18 batches** for Hindi-English).
- **Nominal Batch Size:** ~195 records per batch (Kannada range: 184–199 records; Hindi range: 189–195 records). No oversized batches exist.
- **Double-Annotation Overlap:** **1,250 canonical messages (18.11%)** are assigned to independent dual annotators, precisely within the configured 15%–20% target.
- **Duplicate Co-location:** **0 exact duplicate clusters** and **0 near-duplicate pairs** were split across batches. 100% of duplicate clusters are co-located within the same batch.
- **Reproducibility:** Seed `42` yields identical batch assignments bit-for-bit across independent runs.

---

## 2. Pre-Generation Data Integrity Audit

Before batch partitioning, deterministic integrity assertions ran across the complete interim corpus:

| Integrity Dimension | Ground-Truth Standard | Audit Result | Status |
| :--- | :--- | :--- | :--- |
| **Kannada-English Corpus Size** | Exactly 3,504 records | 3,504 records | **PASSED** |
| **Hindi-English Corpus Size** | Exactly 3,504 records | 3,504 records | **PASSED** |
| **Total Ingested Interim Records** | Exactly 7,008 records | 7,008 records | **PASSED** |
| **Primary Message ID Uniqueness** | Zero duplicate IDs | 7,008 unique IDs / 7,008 | **PASSED** |
| **Canonical Duplicate References** | All `canonical_record_id`s exist in corpus | 7,008 / 7,008 valid references | **PASSED** |
| **Exact-Duplicate Group Linkage** | Every record has valid `duplicate_group_id` | 7,008 / 7,008 valid group IDs | **PASSED** |
| **Source Provenance Retention** | Valid `source`, `source_dataset`, `source_message_id` | 7,008 / 7,008 verified | **PASSED** |
| **Synthetic Fixture Segregation** | `is_synthetic: false` across all records | 0 synthetic records in interim | **PASSED** |

---

## 3. Batch Assignment Architecture & Statistics

Batch generation was executed using [`AnnotationBatchGenerator`](../annotation/batch_generator.py) with parameters:
- `target_batch_size = 200`
- `overlap_ratio = 0.18` (18% target)
- `random_seed = 42`

### 3.1 Global Partitioning Summary

| Metric | Kannada-English (`kannada_english`) | Hindi-English (`hindi_english`) | Master Combined Corpus |
| :--- | :--- | :--- | :--- |
| **Total Records Assigned** | **3,504** | **3,504** | **7,008** |
| **Total Batches Generated** | **18 batches** | **18 batches** | **36 batches** |
| **Average Records per Batch** | 194.7 | 194.7 | 194.7 |
| **Batch Size Range (Min – Max)** | 184 – 199 | 189 – 195 | 184 – 199 |
| **Canonical Records** | 3,398 | 3,504 | 6,902 |
| **Excess Exact Duplicates** | 106 | 0 | 106 |
| **Double-Annotated Canonical Items** | 622 (18.31%) | 628 (17.92%) | **1,250 (18.11%)** |
| **Total Items in Overlap** | 631 (18.01%) | 628 (17.92%) | **1,259 (17.97%)** |
| **Assigned to 2 Annotators** | 631 | 628 | **1,259 records** |
| **Assigned to 1 Annotator** | 2,873 | 2,876 | **5,749 records** |
| **Assigned to 0 Annotators** | 0 | 0 | **0 records** |
| **Unassigned Records** | 0 | 0 | **0 records** |

---

## 4. Duplicate Co-Location & Zero-Leakage Verification

To guarantee that duplicate or near-duplicate messages never leak across annotator task batches, [`AnnotationBatchGenerator`](../annotation/batch_generator.py) constructs an indivisible cluster graph using **Disjoint Set Union (Union-Find)**:

1. **Exact-Duplicate Clusters:** All records sharing identical text (`duplicate_group_id`) are unioned into a single node.
2. **Connected Near-Duplicates:** Pairs with character 3-gram Jaccard similarity $\ge 0.85$ are unioned into the same component.
3. **Co-location Results:**
   - **Exact-Duplicate Groups Split:** **0** (All 48 multi-record duplicate clusters in Kannada are 100% co-located within a single batch).
   - **Near-Duplicate Pairs Split:** **0 / 104** (Zero connected near-duplicate pairs are split across batches).
4. **Canonical Double-Annotation Protocol:**
   - Overlap designation operates on the **canonical message unit**.
   - When a canonical message is chosen for double annotation, independent submissions are solicited from Annotator A and Annotator B for that canonical message. Linked exact duplicates inherit consensus annotations without creating duplicate manual work.

---

## 5. Reproducibility & Seed Sensitivity Audit

Automated regression tests in [`tests/test_actual_manifest_and_reproducibility.py`](../tests/test_actual_manifest_and_reproducibility.py) verified:

1. **Identical Re-runs (Seed 42):**
   - Running the generator twice on the same dataset with seed `42` produces 100% identical batch groupings, identical record sequences, and identical overlap task IDs.
2. **Seed Variation (Seed 999):**
   - Modifying the seed to `999` alters the cluster ordering and batch compositions as expected.
   - Crucially, under seed `999`, **0 duplicate groups were split**, confirming that cluster indivisibility is structurally enforced regardless of random permutation.

---

## 6. Synthetic Annotation Storage & Label Propagation Verification

A synthetic scenario was executed to validate the multi-annotator storage and adjudication pipeline without touching real corpus data:

```mermaid
sequenceDiagram
    participant AnnA as Annotator 01
    participant AnnB as Annotator 02
    participant Store as Segregated Storage
    participant Calc as AgreementCalculator
    participant Adj as Adjudication Lead
    participant Dup as Exact Duplicates

    AnnA->>Store: Submit Task (cmei_canon_001): JOY + SEEKING_MOTIVATION
    AnnB->>Store: Submit Task (cmei_canon_001): SADNESS + VENTING
    Note over Store: Stored under (cmei_canon_001, annotator_id)<br>Zero Overwriting!
    Store->>Calc: Evaluate Overlap
    Calc-->>Adj: Flag Disagreement (INTENT & EMOTION)
    Adj->>Store: Resolve Consensus: JOY + SEEKING_MOTIVATION
    Store->>Dup: Propagate Consensus to cmei_dup_002
    Note over Dup: Inherits verified labels without conflicting submissions!
```

- **Annotator Isolation:** Submissions are keyed by `(message_id, annotator_id)`. Neither annotator's work can overwrite the other.
- **Automated Disagreement Flagging:** Conflicting intent or emotion labels automatically queue the record for adjudication.
- **Canonical Label Propagation:** Adjudicated consensus labels propagate to duplicate instances (`is_canonical: false`) referencing `canonical_record_id`.

---

## 7. Deliverables & File Layout

All batch tasks, manifests, and metadata have been written to [`data/annotated/batches/`](../data/annotated/batches/):

```text
data/annotated/batches/
├── master_batch_assignment_manifest.json
│
├── kannada_english/
│   ├── kannada_english_manifest.json
│   ├── batch_kannada_english_001/
│   │   ├── batch_metadata.json
│   │   ├── annotator_1_tasks.jsonl  (195 tasks)
│   │   └── annotator_2_tasks.jsonl  (35 overlap tasks)
│   ├── ... [batches 002 through 017]
│   └── batch_kannada_english_018/
│       ├── batch_metadata.json
│       ├── annotator_1_tasks.jsonl  (184 tasks)
│       └── annotator_2_tasks.jsonl  (34 overlap tasks)
│
└── hindi_english/
    ├── hindi_english_manifest.json
    ├── batch_hindi_english_001/
    │   ├── batch_metadata.json
    │   ├── annotator_1_tasks.jsonl  (195 tasks)
    │   └── annotator_2_tasks.jsonl  (35 overlap tasks)
    ├── ... [batches 002 through 017]
    └── batch_hindi_english_018/
        ├── batch_metadata.json
        ├── annotator_1_tasks.jsonl  (189 tasks)
        └── annotator_2_tasks.jsonl  (34 overlap tasks)
```

---

## 8. Test Suite Execution & Signoff

The test suite now comprises **59 comprehensive unit tests**:

```text
tests/test_actual_manifest_and_reproducibility.py .....                  [  8%]
tests/test_benchmark_ingestion.py ......                                 [ 18%]
tests/test_cmi.py .....                                                  [ 27%]
tests/test_data_validation.py .....                                      [ 35%]
tests/test_duplicates.py ...                                             [ 40%]
tests/test_emoji_handler.py ....                                         [ 47%]
tests/test_id_uniqueness.py ....                                         [ 54%]
tests/test_normalization.py .......                                      [ 66%]
tests/test_phase2_infrastructure.py ..........                           [ 83%]
tests/test_pipeline.py ...                                               [ 88%]
tests/test_schema.py .......                                             [100%]

============================= 59 passed in 6.98s ==============================
```

- **Passed:** 59 / 59 tests.
- **Failures / Regressions:** Zero.
- **Readiness:** The assignment manifests and task files are generated and verified on disk. Human annotators can be onboarded to begin labeling designated batch task files.
