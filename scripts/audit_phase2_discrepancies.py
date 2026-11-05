"""Script to investigate Phase 2 arithmetic, duplicate metrics, and task file contents."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data_collection.dataset_loader import DatasetLoader
from data_validation.duplicate_detector import DuplicateDetector


def main():
    loader = DatasetLoader()
    kn_path = PROJECT_ROOT / "data" / "interim" / "kannada_english_real_interim.jsonl"
    hi_path = PROJECT_ROOT / "data" / "interim" / "hindi_english_real_interim.jsonl"

    kn_records = loader.load_file(kn_path)
    hi_records = loader.load_file(hi_path)

    print("=== 1. DUPLICATE METRICS INVESTIGATION ===")
    detector = DuplicateDetector()

    # Exact duplicates: lower vs case-sensitive
    # Case-sensitive exact
    exact_case_sensitive = defaultdict(list)
    for idx, r in enumerate(kn_records):
        txt = r["original_text"].strip()
        exact_case_sensitive[txt].append(idx)
    cs_clusters = {k: v for k, v in exact_case_sensitive.items() if len(v) > 1}
    cs_excess = sum(len(v) - 1 for v in cs_clusters.values())

    # Case-insensitive exact
    exact_case_insensitive = defaultdict(list)
    for idx, r in enumerate(kn_records):
        txt = r["original_text"].strip().lower()
        exact_case_insensitive[txt].append(idx)
    ci_clusters = {k: v for k, v in exact_case_insensitive.items() if len(v) > 1}
    ci_excess = sum(len(v) - 1 for v in ci_clusters.values())

    print(f"Kannada Case-Sensitive exact clusters:   {len(cs_clusters)}, excess records: {cs_excess}")
    print(f"Kannada Case-Insensitive exact clusters: {len(ci_clusters)}, excess records: {ci_excess}")

    # DuplicateManager grouping in interim
    kn_group_ids = defaultdict(list)
    for r in kn_records:
        kn_group_ids[r["duplicate_group_id"]].append(r["message_id"])
    dm_clusters = {k: v for k, v in kn_group_ids.items() if len(v) > 1}
    dm_excess = sum(len(v) - 1 for v in dm_clusters.values())
    print(f"Kannada duplicate_group_id clusters:    {len(dm_clusters)}, excess records: {dm_excess}")

    # Near duplicates
    near_kn = detector.find_near_duplicates(kn_records)
    near_hi = detector.find_near_duplicates(hi_records)
    print(f"Near-duplicate pairs: Kannada={len(near_kn)}, Hindi={len(near_hi)}, Combined={len(near_kn) + len(near_hi)}")

    print("\n=== 2. CANONICAL ASSIGNMENT ARITHMETIC ===")
    master_manifest_path = PROJECT_ROOT / "data" / "annotated" / "batches" / "master_batch_assignment_manifest.json"
    with open(master_manifest_path, "r", encoding="utf-8") as f:
        master_manifest = json.load(f)

    batches_dir = PROJECT_ROOT / "data" / "annotated" / "batches"

    for lang, lang_dir in [("Kannada-English", batches_dir / "kannada_english"), ("Hindi-English", batches_dir / "hindi_english")]:
        batch_folders = sorted([d for d in lang_dir.iterdir() if d.is_dir() and d.name.startswith("batch_")])
        print(f"\n--- {lang} Task Files Analysis ({len(batch_folders)} batches) ---")

        all_t1_records = []
        all_t2_records = []

        for b_dir in batch_folders:
            t1_recs = loader.load_file(b_dir / "annotator_1_tasks.jsonl")
            t2_recs = loader.load_file(b_dir / "annotator_2_tasks.jsonl")
            all_t1_records.extend(t1_recs)
            all_t2_records.extend(t2_recs)

        t1_ids = [r["message_id"] for r in all_t1_records]
        t2_ids = [r["message_id"] for r in all_t2_records]

        # Canonical vs duplicate breakdown in task files
        t1_canonical = [r for r in all_t1_records if r.get("is_canonical") is True]
        t1_duplicates = [r for r in all_t1_records if r.get("is_canonical") is False]

        t2_canonical = [r for r in all_t2_records if r.get("is_canonical") is True]
        t2_duplicates = [r for r in all_t2_records if r.get("is_canonical") is False]

        print(f"1. Total physical records in Annotator 1 tasks: {len(all_t1_records)}")
        print(f"   - Canonical: {len(t1_canonical)}")
        print(f"   - Duplicates: {len(t1_duplicates)}")
        print(f"2. Total physical records in Annotator 2 tasks: {len(all_t2_records)}")
        print(f"   - Canonical: {len(t2_canonical)}")
        print(f"   - Duplicates: {len(t2_duplicates)}")

        # How many times is each canonical message assigned?
        canon_t1_ids = {r["message_id"] for r in t1_canonical}
        canon_t2_ids = {r["message_id"] for r in t2_canonical}

        canon_two_annotators = canon_t1_ids.intersection(canon_t2_ids)
        canon_one_annotator = canon_t1_ids.difference(canon_t2_ids)

        # Check if any canonical message has zero annotators
        all_interim_lang = kn_records if "Kannada" in lang else hi_records
        all_canon_ids = {r["message_id"] for r in all_interim_lang if r.get("is_canonical") is True}
        canon_zero_annotators = all_canon_ids.difference(canon_t1_ids.union(canon_t2_ids))

        print(f"3. Canonical messages receiving exactly 2 annotations: {len(canon_two_annotators)}")
        print(f"4. Canonical messages receiving exactly 1 annotation:  {len(canon_one_annotator)}")
        print(f"5. Canonical messages receiving exactly 0 annotations: {len(canon_zero_annotators)}")
        print(f"   Total canonical messages: {len(canon_two_annotators) + len(canon_one_annotator) + len(canon_zero_annotators)} (Expected: {len(all_canon_ids)})")
        assert len(canon_two_annotators) + len(canon_one_annotator) + len(canon_zero_annotators) == len(all_canon_ids)

        # Investigate the 97-record discrepancy
        print(f"\nBreakdown of Annotator 1 tasks for {lang}:")
        print(f"   Canonical (one annotator only): {len(canon_one_annotator)}")
        print(f"   Canonical (overlap, two annotators): {len(canon_two_annotators)}")
        print(f"   Non-canonical duplicates in Annotator 1 tasks: {len(t1_duplicates)}")
        print(f"   Sum = {len(canon_one_annotator)} + {len(canon_two_annotators)} + {len(t1_duplicates)} = {len(canon_one_annotator) + len(canon_two_annotators) + len(t1_duplicates)}")
        print(f"   Overlap duplicates in Annotator 2 tasks: {len(t2_duplicates)}")
        print(f"   Non-overlap duplicates in Annotator 1 tasks: {len(t1_duplicates) - len(t2_duplicates)}")


if __name__ == "__main__":
    main()
