"""Script to Disambiguate and Enrich Interim Corpora with Globally Unique IDs.

Applies DuplicateManager to both interim datasets, ensuring 100% collision-free
primary message_ids, source_message_id provenance, and duplicate group linkage.
"""

from __future__ import annotations

import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data_collection.dataset_loader import DatasetLoader
from data_collection.duplicate_manager import DuplicateManager
from data_validation.schema_validator import SchemaValidator

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def main():
    loader = DatasetLoader()
    manager = DuplicateManager()
    validator = SchemaValidator()

    kn_path = PROJECT_ROOT / "data" / "interim" / "kannada_english_real_interim.jsonl"
    hi_path = PROJECT_ROOT / "data" / "interim" / "hindi_english_real_interim.jsonl"

    print("=== Loading Existing Interim Records ===")
    kn_records = loader.load_file(kn_path)
    hi_records = loader.load_file(hi_path)

    print(f"Loaded {len(kn_records)} Kannada-English records.")
    print(f"Loaded {len(hi_records)} Hindi-English records.")

    print("\n=== Disambiguating IDs and Linking Duplicate Groups ===")
    enriched_kn = manager.disambiguate_and_enrich_records(kn_records, lang_prefix="kn", start_sequence=1)
    enriched_hi = manager.disambiguate_and_enrich_records(hi_records, lang_prefix="hi", start_sequence=1)

    # Verifications
    all_enriched = enriched_kn + enriched_hi
    kn_ids = [r["message_id"] for r in enriched_kn]
    hi_ids = [r["message_id"] for r in enriched_hi]
    all_ids = [r["message_id"] for r in all_enriched]

    assert len(kn_ids) == len(set(kn_ids)) == 3504, f"Kannada IDs not unique: {len(kn_ids)} vs {len(set(kn_ids))}"
    assert len(hi_ids) == len(set(hi_ids)) == 3504, f"Hindi IDs not unique: {len(hi_ids)} vs {len(set(hi_ids))}"
    assert len(all_ids) == len(set(all_ids)) == 7008, f"Combined IDs not globally unique: {len(all_ids)} vs {len(set(all_ids))}"

    print(f"Verified Kannada Unique Primary IDs: {len(set(kn_ids))} / {len(kn_ids)}")
    print(f"Verified Hindi Unique Primary IDs:   {len(set(hi_ids))} / {len(hi_ids)}")
    print(f"Verified Global Unique Primary IDs:  {len(set(all_ids))} / {len(all_ids)}")

    # Check duplicate group linkage
    kn_dup_groups = {}
    for r in enriched_kn:
        kn_dup_groups.setdefault(r["duplicate_group_id"], []).append(r)
    multi_groups = {k: v for k, v in kn_dup_groups.items() if len(v) > 1}
    print(f"Exact Duplicate Clusters in Kannada: {len(multi_groups)}")
    for g_id, recs in list(multi_groups.items())[:3]:
        print(f"  Group {g_id}: {len(recs)} records | Canonical ID: {recs[0]['canonical_record_id']} | Text: '{recs[0]['original_text'][:40]}'")

    # Validate Schema Conformance
    valid_recs, invalid_recs = validator.validate_dataset(all_enriched)
    assert len(invalid_recs) == 0, f"Schema validation failed: {invalid_recs[:3]}"
    assert len(valid_recs) == 7008, f"Valid records mismatch: {len(valid_recs)}"
    print(f"Schema Validation Passed: {len(valid_recs)} / 7008 (100.00%)")

    # Save enriched records back to interim storage
    loader.save_file(enriched_kn, kn_path)
    loader.save_file(enriched_hi, hi_path)
    print(f"Saved {len(enriched_kn)} enriched records to {kn_path.name}")
    print(f"Saved {len(enriched_hi)} enriched records to {hi_path.name}")
    print("=== Successfully completed ID disambiguation and duplicate grouping! ===")


if __name__ == "__main__":
    main()
