# Batch Assignment and Annotation Management Workflow

**Document Version:** 1.0.0
**Phase:** 2 – Annotation Management and Quality Engineering
**Scope:** Specification of batch generation algorithms, cluster co-location, dual-annotation assignment protocols, and task file structures.

---

## 1. Overview & Architectural Goals

The batch assignment system partitions the 7,008 real code-mixed messages in `data/interim/` into balanced, manageable units of work for human annotators while guaranteeing:

1. **Zero Cross-Batch Duplicate Leakage:** Exact duplicate groups and connected near-duplicates are never distributed across different batches or independent single-annotator assignments.
2. **Deterministic Reproducibility:** Given a fixed random seed (`seed = 42`), the partitioning algorithm produces identical batch task allocations.
3. **Calibrated Double-Annotation Overlap:** Each batch deterministically designates **15% to 20% of records** to be annotated by two independent annotators (Annotator A and Annotator B) to measure Inter-Annotator Agreement (IAA).
4. **Canonical Message Unit Isolation:** Overlap selection operates on the canonical message unit. Dual annotators independently label the canonical record; linked exact duplicate records automatically inherit the consensus label upon adjudication.

---

## 2. Partitioning Algorithm & Cluster Co-location

```mermaid
flowchart TD
    Interim["Interim Real Corpus<br>(3,504 records per pair)"] --> ExactGroup["Exact Duplicate Grouping<br>(duplicate_group_id)"]
    ExactGroup --> NearDup["Near-Duplicate Graph<br>(Jaccard >= 0.85)"]
    NearDup --> DSU["Disjoint Set Union (DSU)<br>Cluster Formation"]
    DSU --> Shuffle["Deterministic Sort & Shuffle<br>(random_seed = 42)"]
    Shuffle --> BinPack["Nominal Size Bin-Packing<br>(Target = 200 / batch)"]
    BinPack --> OverlapSelect["Overlap Designation<br>(15-20% Dual Assignment)"]
    OverlapSelect --> TaskFiles["Generate annotator_1_tasks.jsonl &<br>annotator_2_tasks.jsonl"]
```

### 2.1 Graph-Based Indivisible Clustering
1. **Exact-Duplicate Unification:** Records with verbatim identical cleaned text share the same `duplicate_group_id`. All records in a duplicate group are unioned into a single cluster.
2. **Near-Duplicate Unification:** Character 3-gram sets are indexed for every utterance. Pairs exhibiting Jaccard similarity $J(A, B) \ge 0.85$ are unioned into the same component using a `DisjointSetUnion` (Union-Find) algorithm with path compression.
3. **Co-location Guarantee:** Each connected component in the graph is treated as an atomic cluster. An atomic cluster is placed entirely into a single batch, preventing near-duplicate leakage.

### 2.2 Sizing and Bin-Packing
- **Target Batch Size:** 200 records.
- **Batch Count Formulation:**
  $$\text{target\_batch\_count} = \max\left(1, \text{round}\left(\frac{N}{\text{target\_batch\_size}}\right)\right)$$
  For $N = 3,504$, $\text{round}(3504 / 200) = \mathbf{18\text{ batches}}$ per language pair (36 batches total across both pairs).
- **Nominal Cutoff:** Each batch is sealed when $\text{accumulated\_records} \ge \frac{N}{\text{target\_batch\_count}}$ ($\approx 194.7$ records), producing tight, uniform batches (184–199 records).

---

## 3. Dual-Annotation Assignment Protocol

Within each batch $B$:
1. All records in the batch are assigned to **Annotator 1** (Primary Annotator).
2. A deterministic subset comprising **15% to 20% of records** is designated as the **Overlap Set** and assigned to **Annotator 2** (Verification Annotator).
3. **Atomic Overlap Selection:** If a canonical message is chosen for overlap, its duplicate group is included as a unit.
4. **Physical Task Isolation:**
   - Annotator 1 receives `annotator_1_tasks.jsonl` (contains all batch records).
   - Annotator 2 receives `annotator_2_tasks.jsonl` (contains only the overlap records).
   - Annotators work in segregated environments. Neither annotator can see the other's submissions until both submissions are recorded.

---

## 4. Directory Layout & File Formats

Batches reside under `data/annotated/batches/`:

```text
data/annotated/batches/
├── master_batch_assignment_manifest.json
│
├── kannada_english/
│   ├── kannada_english_manifest.json
│   ├── batch_kannada_english_001/
│   │   ├── batch_metadata.json
│   │   ├── annotator_1_tasks.jsonl
│   │   └── annotator_2_tasks.jsonl
│   └── ... [batches 002 to 018]
│
└── hindi_english/
    ├── hindi_english_manifest.json
    ├── batch_hindi_english_001/
    │   ├── batch_metadata.json
    │   ├── annotator_1_tasks.jsonl
    │   └── annotator_2_tasks.jsonl
    └── ... [batches 002 to 018]
```

### 4.1 Batch Metadata Structure (`batch_metadata.json`)
```json
{
  "batch_id": "batch_kannada_english_001",
  "language_pair": "kannada_english",
  "total_records": 195,
  "canonical_records_count": 195,
  "overlap_records_count": 35,
  "overlap_canonical_count": 35,
  "annotator_a_id": "annotator_kn_01",
  "annotator_b_id": "annotator_kn_02",
  "annotator_a_task_count": 195,
  "annotator_b_task_count": 35
}
```

### 4.2 Task Format (`annotator_X_tasks.jsonl`)
Each task line conforms to the canonical JSON schema:
```json
{
  "message_id": "cmei_kn_492a1d6b5a_00032",
  "duplicate_group_id": "group_kn_492a1d6b5a77",
  "canonical_record_id": "cmei_kn_492a1d6b5a_00032",
  "is_canonical": true,
  "language_pair": "kannada_english",
  "original_text": "Super sir",
  "normalized_text": "Super sir",
  "source": "benchmark_public",
  "source_dataset": "dravidian_codemix_kn_en",
  "source_message_id": "cmei_kn_sample_01",
  "token_language_tags": [],
  "quality_flags": ["BENCHMARK_DRAVIDIAN_CODEMIX", "HAS_EXACT_DUPLICATES", "ORIGINAL_SENTIMENT:Positive"],
  "batch_id": "batch_kannada_english_001",
  "assigned_annotator_id": "annotator_kn_01"
}
```

---

## 5. Execution & Regeneration CLI

To regenerate or verify batch assignments:

```bash
# Run batch generation and validation
python scripts/generate_actual_batches.py

# Execute manifest and reproducibility unit tests
pytest tests/test_actual_manifest_and_reproducibility.py -v
```
