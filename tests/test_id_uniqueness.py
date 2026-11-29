"""Unit tests for Phase 2 ID uniqueness, provenance preservation, and duplicate linkage."""

from collections import Counter
import json
from pathlib import Path
import pytest

from data_collection.dataset_loader import DatasetLoader
from data_validation.schema_validator import SchemaValidator


@pytest.fixture
def project_root():
    return Path(__file__).resolve().parent.parent


def _require_interim(kn_path: Path, hi_path: Path | None = None) -> None:
    if not kn_path.exists() or (hi_path is not None and not hi_path.exists()):
        pytest.skip("Local gitignored interim corpus files not present on disk.")


def test_unique_primary_ids_and_counts(project_root):
    loader = DatasetLoader()
    kn_path = project_root / "data" / "interim" / "kannada_english_real_interim.jsonl"
    hi_path = project_root / "data" / "interim" / "hindi_english_real_interim.jsonl"
    _require_interim(kn_path, hi_path)

    kn_records = loader.load_file(kn_path)
    hi_records = loader.load_file(hi_path)

    assert len(kn_records) == 3504, f"Expected 3504 Kannada records, got {len(kn_records)}"
    assert len(hi_records) == 3504, f"Expected 3504 Hindi records, got {len(hi_records)}"

    kn_ids = [r["message_id"] for r in kn_records]
    hi_ids = [r["message_id"] for r in hi_records]
    all_ids = kn_ids + hi_ids

    # Uniqueness checks
    assert len(kn_ids) == len(set(kn_ids)), "Kannada interim has duplicate message IDs!"
    assert len(hi_ids) == len(set(hi_ids)), "Hindi interim has duplicate message IDs!"
    assert len(all_ids) == len(set(all_ids)), "Global collision detected between Kannada and Hindi IDs!"
    assert len(all_ids) == 7008, "Total records should be exactly 7008."


def test_source_message_id_and_provenance_preserved(project_root):
    loader = DatasetLoader()
    kn_path = project_root / "data" / "interim" / "kannada_english_real_interim.jsonl"
    hi_path = project_root / "data" / "interim" / "hindi_english_real_interim.jsonl"
    _require_interim(kn_path, hi_path)

    for path in [kn_path, hi_path]:
        records = loader.load_file(path)
        for r in records:
            assert "source_message_id" in r and r["source_message_id"], "Missing source_message_id"
            assert "duplicate_group_id" in r and r["duplicate_group_id"], "Missing duplicate_group_id"
            assert "canonical_record_id" in r and r["canonical_record_id"], "Missing canonical_record_id"
            assert "is_canonical" in r and isinstance(r["is_canonical"], bool), "Missing is_canonical flag"


def test_duplicate_group_integrity(project_root):
    loader = DatasetLoader()
    kn_path = project_root / "data" / "interim" / "kannada_english_real_interim.jsonl"
    _require_interim(kn_path)
    records = loader.load_file(kn_path)

    # Group by duplicate_group_id
    groups = {}
    for r in records:
        groups.setdefault(r["duplicate_group_id"], []).append(r)

    # Check multi-record clusters
    multi_record_clusters = {gid: recs for gid, recs in groups.items() if len(recs) > 1}
    assert len(multi_record_clusters) > 0, "Expected exact duplicate clusters in Kannada interim."

    for gid, cluster in multi_record_clusters.items():
        # All members must have identical cleaned text
        first_text = cluster[0]["original_text"].strip()
        for r in cluster:
            assert r["original_text"].strip() == first_text, "Duplicate group contains mismatched text!"

        # Exactly one canonical primary record
        canonicals = [r for r in cluster if r["is_canonical"] is True]
        assert len(canonicals) == 1, f"Group {gid} has {len(canonicals)} canonical records, expected 1."

        # All records in the cluster reference this canonical record
        canon_id = canonicals[0]["message_id"]
        for r in cluster:
            assert r["canonical_record_id"] == canon_id, f"Record {r['message_id']} does not point to canonical {canon_id}"


def test_schema_compliance_of_enriched_interim(project_root):
    loader = DatasetLoader()
    validator = SchemaValidator()

    kn_path = project_root / "data" / "interim" / "kannada_english_real_interim.jsonl"
    hi_path = project_root / "data" / "interim" / "hindi_english_real_interim.jsonl"
    _require_interim(kn_path, hi_path)

    all_records = loader.load_file(kn_path) + loader.load_file(hi_path)
    valid_recs, invalid_recs = validator.validate_dataset(all_records)

    assert len(invalid_recs) == 0, f"Found schema violations in enriched interim: {invalid_recs[:3]}"
    assert len(valid_recs) == 7008
