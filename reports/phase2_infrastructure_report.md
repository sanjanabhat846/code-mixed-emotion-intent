# Phase 2 Infrastructure Report: Annotation Preparation & Data Integrity

**Project:** Indian Code-Mixed Emotion and Intent Detection
**Phase:** 2 – Task 1: Annotation Infrastructure and Data Integrity Preparation
**Date:** 2026-11-05
**Infrastructure Readiness Verdict:** **100% READY FOR HUMAN ANNOTATION**

---

## 1. Executive Summary

Following the Phase 1 final audit, this task implemented the complete data integrity preparation, annotation data structures, batch assignment engine, updated guidelines, and inter-annotator agreement infrastructure required for **Phase 2: Annotation Management**.

All 7,008 interim records (3,504 Kannada-English and 3,504 Hindi-English) have been enriched with collision-free, globally unique primary IDs, verifiable provenance references, and explicit duplicate group links. A suite of 54 automated unit tests validates the complete pipeline.

---

## 2. Duplicate Message ID Resolution & Provenance Preservation

### 2.1 The Issue Resolved
In Phase 1, [`CorpusBuilder.generate_message_id`](../data_collection/corpus_builder.py) hashed `source` and `text`, causing 106 duplicate ID collisions across 55 exact duplicate clusters in the Kannada-English corpus (e.g. 18 identical instances of `'jai d boss'`).

### 2.2 The Disambiguation Implementation
A dedicated module, [`DuplicateManager`](../data_collection/duplicate_manager.py), was introduced and executed via [`scripts/enrich_interim_unique_ids.py`](../scripts/enrich_interim_unique_ids.py). It enforces the following guarantees:

1. **Deterministic Unique Primary Key:**
   $$\text{message\_id} = \text{"cmei\_"} + \text{lang\_prefix} + \text{"\_"} + \text{hash[:10]} + \text{"\_"} + \text{seq:05d}$$
   *(e.g., `cmei_kn_81b3bab2fb_00001`)*.
2. **Provenance Preservation:** The prior benchmark/interim identifier is preserved verbatim in `source_message_id`.
3. **Exact-Duplicate Grouping:** All records sharing identical text share the same `duplicate_group_id` *(e.g., `group_kn_81b3bab2fbe1`)*.
4. **Canonical Primary Reference:** All records in a duplicate group reference the primary record's `message_id` via `canonical_record_id`.
5. **Canonical Flag:** The primary instance is marked with `is_canonical: true`, while secondary duplicate records are marked with `is_canonical: false`.
6. **Zero Record Alteration/Deletion:** All 7,008 records are preserved one-to-one; no records were deleted, merged, or dropped.

### 2.3 Verification Results
- **Kannada-English Unique IDs:** **3,504 / 3,504 (100.0%)**
- **Hindi-English Unique IDs:** **3,504 / 3,504 (100.0%)**
- **Global Corpus Unique IDs:** **7,008 / 7,008 (100.0%)**
- **Schema Conformance Rate:** **100.00%** (validated against [`annotation/annotation_schema.json`](../annotation/annotation_schema.json)).

---

## 3. Annotation Data Structures & Workflow Architecture

The annotation workflow is implemented in [`annotation/annotation_models.py`](../annotation/annotation_models.py) with three core lifecycle classes:

```mermaid
flowchart LR
    Task["AnnotationTask<br>(Packaged Unit of Work)"] --> SubA["AnnotatorSubmission (A)<br>(Independent Storage)"]
    Task --> SubB["AnnotatorSubmission (B)<br>(Independent Storage)"]
    SubA --> Adj["AdjudicationRecord<br>(Agreement Check & Consensus)"]
    SubB --> Adj
```

1. **[`AnnotationTask`](../annotation/annotation_models.py):** Encapsulates the verbatim message, provenance, batch identifier, and pre-existing/placeholder token spans.
2. **[`AnnotatorSubmission`](../annotation/annotation_models.py):** Encapsulates an individual annotator's multi-label emotion labels, single-label intent, token-level LID tags, confidence rating (`HIGH`, `MEDIUM`, `LOW`), annotator notes, and timestamp.
3. **Strict Annotator Segregation:** Submissions from Annotator A and Annotator B are stored under keyed namespaces `(message_id, annotator_id)`. Annotator B can never view, overwrite, or corrupt Annotator A's work.
4. **[`AdjudicationRecord`](../annotation/annotation_models.py):** Packages both submissions for overlap items, flags disagreements automatically, and records final consensus labels.

---

## 4. Annotation Batch Assignment Infrastructure

The batch partitioning system in [`annotation/batch_generator.py`](../annotation/batch_generator.py) satisfies all operational criteria:

### 4.1 Co-location of Duplicates (Zero Leakage)
- Using a **Disjoint Set Union (Union-Find)** graph algorithm, all exact duplicates (`duplicate_group_id`) and connected near-duplicates (character 3-gram Jaccard $\ge 0.85$) are grouped into **indivisible meta-clusters**.
- **Guarantee:** No exact or near-duplicate messages are split across different batches or assigned to different annotators as independent samples.

### 4.2 Stratified Partitioning & Double-Annotation Overlap
- **Batch Size:** Target of ~200 records per batch (bounds: 160–240 records).
- **Double-Annotation Overlap:** **15% to 20% overlap** is deterministically assigned to dual annotators (Annotator 1 and Annotator 2) within each batch.
- **Reproducibility:** Controlled by an explicit `random_seed` (default `42`) recorded alongside assignment metadata in a JSON manifest.

---

## 5. Comprehensive Annotation Guidelines

The project guidelines at [`annotation/annotation_guidelines.md`](../annotation/annotation_guidelines.md) have been expanded to **Version 2.0.0**:

- **Synthetic Illustrative Examples:** Every guideline category includes realistic code-mixed examples explicitly tagged with `[SYNTHETIC-EXAMPLE]`.
- **Emotion vs. Intent Independence:** Explains that Emotion reflects internal affective states (multi-label), while Intent reflects external pragmatic goals (single-label).
- **Sarcasm Protocol:** Mandates labeling the underlying communicative intent and emotion rather than literal surface semantics (e.g. sarcastic praise annotated as `ANGER` + `STRESS_FRUSTRATION` with intent `VENTING`).
- **Bound Morphology Rules:** Distinguishes inflected English loan words (*serveralli* $\rightarrow$ `KN`) from uninflected loan words (*server me* $\rightarrow$ `server`=`EN`, `me`=`HI`).
- **Insufficient Context Protocol:** Establishes `UNRESOLVED_AMBIGUOUS` for conversational fillers lacking clear predicate context.

---

## 6. Inter-Annotator Agreement (IAA) & Quality Measurement

The quality calculation engine in [`annotation/agreement_calculator.py`](../annotation/agreement_calculator.py) provides mathematically sound multi-task agreement metrics:

### 6.1 Intent Agreement: Cohen's Kappa
For nominal single-label intent, standard multiclass Cohen's Kappa is implemented:
$$\kappa = \frac{P_o - P_e}{1 - P_e}$$
Alongside full $K \times K$ confusion matrices and per-class precision, recall, and F1 agreement.

### 6.2 Emotion Agreement: Decomposed Multi-Label Formulation
Standard Fleiss' Kappa is not applied directly to multi-label set annotations because treating power sets ($2^6 = 64$ combinations) as nominal categories artificially penalizes partial agreement. Instead, we implement:
1. **Label-Wise Cohen's Kappa:** Binary Kappa computed independently for each of the 6 emotion classes, averaged into **Macro Kappa**:
   $$\text{Macro } \kappa = \frac{1}{|C|} \sum_{c \in C} \kappa_c$$
2. **Mean Multi-Label Jaccard Agreement:** Instance-level overlap across label sets:
   $$J(A_i, B_i) = \frac{|A_i \cap B_i|}{|A_i \cup B_i|}$$
3. **Hamming Agreement:** Fraction of identical binary inclusion decisions across all records and classes.

### 6.3 Sequence Language Identification Agreement
- **Token Accuracy:** Percentage of identical token tag decisions.
- **Token-Level Cohen's Kappa:** Multi-class Kappa computed across all aligned token instances for the tag set $\{KN, HI, EN, EMOJI, OTHER\}$.

### 6.4 Adjudication Queue Generation
The calculator automatically detects overlapping instances with conflicting intent or emotion labels and outputs an adjudication queue for consensus review.

---

## 7. Verification Test Suite & Signoff

The test suite was expanded with 14 new comprehensive unit tests:
- [`tests/test_id_uniqueness.py`](../tests/test_id_uniqueness.py) (4 tests)
- [`tests/test_phase2_infrastructure.py`](../tests/test_phase2_infrastructure.py) (10 tests)

### Test Results
```text
tests/test_benchmark_ingestion.py ......                                 [ 11%]
tests/test_cmi.py .....                                                  [ 20%]
tests/test_data_validation.py .....                                      [ 29%]
tests/test_duplicates.py ...                                             [ 35%]
tests/test_emoji_handler.py ....                                         [ 42%]
tests/test_id_uniqueness.py ....                                         [ 50%]
tests/test_normalization.py .......                                      [ 62%]
tests/test_phase2_infrastructure.py ..........                           [ 81%]
tests/test_pipeline.py ...                                               [ 87%]
tests/test_schema.py .......                                             [100%]

============================= 54 passed in 6.32s ==============================
```
- **Total Tests:** 54 passed / 0 failed.
- **Regressions:** Zero.

The project infrastructure is fully verified, mathematically sound, and ready for human annotator onboarding.
