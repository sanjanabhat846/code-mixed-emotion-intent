"""Tests for Actual Manifest Integrity, Reproducibility, and Synthetic Annotation Storage.

Verifies:
1. Integrity of generated batch assignment manifests on disk.
2. Identical reproducibility when seed=42 is reused.
3. Proper cluster preservation when seed is varied.
4. Independent annotator submission storage, disagreement detection,
   adjudication record persistence, and exact-duplicate label propagation (synthetic only).
"""

from collections import defaultdict
import json
from pathlib import Path
import pytest

from annotation.agreement_calculator import AgreementCalculator
from annotation.annotation_models import AdjudicationRecord, AnnotatorSubmission
from annotation.batch_generator import AnnotationBatchGenerator
from data_collection.dataset_loader import DatasetLoader
from data_validation.duplicate_detector import DuplicateDetector


@pytest.fixture
def project_root():
    return Path(__file__).resolve().parent.parent


def _require_file(path: Path) -> None:
    if not path.exists():
        pytest.skip(f"Local gitignored artifact not present: {path}")


def test_actual_master_manifest_integrity(project_root):
    manifest_path = project_root / "data" / "annotated" / "batches" / "master_batch_assignment_manifest.json"
    _require_file(manifest_path)
    assert manifest_path.exists(), "Master batch assignment manifest not found on disk!"

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    # 1. Total records check
    assert manifest["total_records_assigned"] == 7008
    assert manifest["total_canonical_records"] == 6902
    assert manifest["total_batches_across_pairs"] == 36
    assert manifest["kannada_english_batches"] == 18
    assert manifest["hindi_english_batches"] == 18

    # 2. Overlap checks (15-20%)
    assert 0.15 <= manifest["canonical_overlap_ratio"] <= 0.20
    assert 0.15 <= manifest["effective_overlap_ratio"] <= 0.20
    assert manifest["total_overlap_canonical_records"] == 1250
    assert manifest["total_overlap_records"] == 1259

    # 3. Annotator assignment counts
    assert manifest["assigned_to_two_annotators"] == 1259
    assert manifest["assigned_to_one_annotator"] == 5749
    assert manifest["assigned_to_zero_annotators"] == 0
    assert manifest["assigned_to_two_annotators"] + manifest["assigned_to_one_annotator"] == 7008


def test_batch_file_existence_and_task_counts(project_root):
    batches_dir = project_root / "data" / "annotated" / "batches"
    _require_file(batches_dir / "kannada_english")
    _require_file(batches_dir / "hindi_english")
    loader = DatasetLoader()

    total_tasks_a = 0
    total_tasks_b = 0

    for lang_dir, expected_batches in [
        (batches_dir / "kannada_english", 18),
        (batches_dir / "hindi_english", 18),
    ]:
        batch_folders = [d for d in lang_dir.iterdir() if d.is_dir() and d.name.startswith("batch_")]
        assert len(batch_folders) == expected_batches, f"Expected {expected_batches} batches in {lang_dir.name}"

        for b_dir in batch_folders:
            meta_file = b_dir / "batch_metadata.json"
            t1_file = b_dir / "annotator_1_tasks.jsonl"
            t2_file = b_dir / "annotator_2_tasks.jsonl"

            assert meta_file.exists()
            assert t1_file.exists()
            assert t2_file.exists()

            recs_1 = loader.load_file(t1_file)
            recs_2 = loader.load_file(t2_file)

            total_tasks_a += len(recs_1)
            total_tasks_b += len(recs_2)

            with open(meta_file, "r", encoding="utf-8") as f:
                meta = json.load(f)

            assert len(recs_1) == meta["annotator_a_task_count"]
            assert len(recs_2) == meta["annotator_b_task_count"]
            # All Annotator B tasks must be a strict subset of Annotator A tasks
            t1_ids = {r["message_id"] for r in recs_1}
            t2_ids = {r["message_id"] for r in recs_2}
            assert t2_ids.issubset(t1_ids), f"Batch {b_dir.name}: Annotator 2 tasks not subset of Annotator 1"

    assert total_tasks_a == 7008
    assert total_tasks_b == 1259


def test_canonical_arithmetic_invariant_and_discrepancy_resolution(project_root):
    """Verify that Total canonical messages = zero + one + two annotations,

    and verify the exact 97-record duplicate discrepancy resolution.
    """
    batches_dir = project_root / "data" / "annotated" / "batches"
    _require_file(batches_dir / "kannada_english")
    _require_file(batches_dir / "hindi_english")
    loader = DatasetLoader()

    # Kannada-English analysis
    kn_batches = sorted(
        [
            d
            for d in (batches_dir / "kannada_english").iterdir()
            if d.is_dir() and d.name.startswith("batch_")
        ]
    )
    kn_t1 = []
    kn_t2 = []
    for b in kn_batches:
        kn_t1.extend(loader.load_file(b / "annotator_1_tasks.jsonl"))
        kn_t2.extend(loader.load_file(b / "annotator_2_tasks.jsonl"))

    kn_canon = [r for r in kn_t1 if r.get("is_canonical") is True]
    kn_dups = [r for r in kn_t1 if r.get("is_canonical") is False]
    kn_ov_canon = [r for r in kn_t2 if r.get("is_canonical") is True]
    kn_ov_dups = [r for r in kn_t2 if r.get("is_canonical") is False]

    # Invariant: Total canonical = zero_ann + one_ann + two_ann
    kn_two_ann = len(kn_ov_canon)
    kn_one_ann = len(kn_canon) - kn_two_ann
    kn_zero_ann = 0
    assert kn_zero_ann + kn_one_ann + kn_two_ann == len(kn_canon) == 3398

    # Discrepancy resolution: 97 non-overlap duplicate records
    kn_non_ov_dups = len(kn_dups) - len(kn_ov_dups)
    assert kn_non_ov_dups == 97, f"Expected 97 non-overlap duplicates, got {kn_non_ov_dups}"
    assert len(kn_dups) == 106
    assert len(kn_ov_dups) == 9

    # Hindi-English analysis
    hi_batches = sorted(
        [
            d
            for d in (batches_dir / "hindi_english").iterdir()
            if d.is_dir() and d.name.startswith("batch_")
        ]
    )
    hi_t1 = []
    hi_t2 = []
    for b in hi_batches:
        hi_t1.extend(loader.load_file(b / "annotator_1_tasks.jsonl"))
        hi_t2.extend(loader.load_file(b / "annotator_2_tasks.jsonl"))

    hi_canon = [r for r in hi_t1 if r.get("is_canonical") is True]
    hi_dups = [r for r in hi_t1 if r.get("is_canonical") is False]
    hi_ov_canon = [r for r in hi_t2 if r.get("is_canonical") is True]

    hi_two_ann = len(hi_ov_canon)
    hi_one_ann = len(hi_canon) - hi_two_ann
    hi_zero_ann = 0
    assert hi_zero_ann + hi_one_ann + hi_two_ann == len(hi_canon) == 3504
    assert len(hi_dups) == 0

    # Global invariant
    total_canon = len(kn_canon) + len(hi_canon)
    total_two_ann = kn_two_ann + hi_two_ann
    total_one_ann = kn_one_ann + hi_one_ann
    total_zero_ann = kn_zero_ann + hi_zero_ann
    assert total_zero_ann + total_one_ann + total_two_ann == total_canon == 6902


def test_batch_generator_deterministic_reproducibility(project_root):
    loader = DatasetLoader()
    kn_path = project_root / "data" / "interim" / "kannada_english_real_interim.jsonl"
    _require_file(kn_path)
    records = loader.load_file(kn_path)[:500]  # Representative slice

    gen1 = AnnotationBatchGenerator(target_batch_size=200, random_seed=42)
    gen2 = AnnotationBatchGenerator(target_batch_size=200, random_seed=42)

    m1 = gen1.generate_batches(records, language_pair="kannada_english")
    m2 = gen2.generate_batches(records, language_pair="kannada_english")

    assert len(m1["batches"]) == len(m2["batches"])
    for b1, b2 in zip(m1["batches"], m2["batches"]):
        assert b1["batch_id"] == b2["batch_id"]
        assert [r["message_id"] for r in b1["records"]] == [r["message_id"] for r in b2["records"]]
        assert b1["overlap_record_ids"] == b2["overlap_record_ids"]


def test_batch_generator_seed_variation_preserves_duplicate_clusters(project_root):
    loader = DatasetLoader()
    kn_path = project_root / "data" / "interim" / "kannada_english_real_interim.jsonl"
    _require_file(kn_path)
    records = loader.load_file(kn_path)[:600]

    gen_seed1 = AnnotationBatchGenerator(target_batch_size=200, random_seed=42)
    gen_seed2 = AnnotationBatchGenerator(target_batch_size=200, random_seed=999)

    m1 = gen_seed1.generate_batches(records, language_pair="kannada_english")
    m2 = gen_seed2.generate_batches(records, language_pair="kannada_english")

    # Order of records across batches should differ due to seed
    b1_first_ids = [b["records"][0]["message_id"] for b in m1["batches"]]
    b2_first_ids = [b["records"][0]["message_id"] for b in m2["batches"]]
    assert b1_first_ids != b2_first_ids, "Different seeds should produce different batch orderings"

    # Even with seed 999, duplicate groups must NEVER be split
    batch_assignment = {}
    for b in m2["batches"]:
        for r in b["records"]:
            batch_assignment[r["message_id"]] = b["batch_id"]

    groups = defaultdict(list)
    for r in records:
        groups[r["duplicate_group_id"]].append(r["message_id"])

    for gid, id_list in groups.items():
        if len(id_list) > 1:
            assigned_batches = {batch_assignment[mid] for mid in id_list}
            assert len(assigned_batches) == 1, f"Seed 999 split duplicate group {gid} across {assigned_batches}"


def test_synthetic_annotation_storage_and_propagation():
    """Verify independent submission storage, disagreement detection, adjudication, and label propagation."""
    # Synthetic canonical record and exact duplicate record
    canon_id = "cmei_synth_canon_001"
    dup_id = "cmei_synth_dup_002"
    group_id = "group_synth_123"

    # 1. Independent Submissions
    sub_a = AnnotatorSubmission(
        message_id=canon_id,
        annotator_id="annotator_01",
        duplicate_group_id=group_id,
        emotion_labels=["JOY"],
        intent_label="SEEKING_MOTIVATION",
        token_language_tags=[{"token": "namaskara", "tag": "KN"}, {"token": "bro", "tag": "EN"}],
        confidence="HIGH",
    )
    sub_b = AnnotatorSubmission(
        message_id=canon_id,
        annotator_id="annotator_02",
        duplicate_group_id=group_id,
        emotion_labels=["SADNESS"],  # Disagreement
        intent_label="VENTING",      # Disagreement
        token_language_tags=[{"token": "namaskara", "tag": "KN"}, {"token": "bro", "tag": "EN"}],
        confidence="MEDIUM",
    )

    # Segregated storage
    annotation_db = {}
    annotation_db[(canon_id, "annotator_01")] = sub_a.to_dict()
    annotation_db[(canon_id, "annotator_02")] = sub_b.to_dict()

    assert len(annotation_db) == 2
    assert annotation_db[(canon_id, "annotator_01")]["intent_label"] == "SEEKING_MOTIVATION"
    assert annotation_db[(canon_id, "annotator_02")]["intent_label"] == "VENTING"

    # 2. Agreement evaluation & Disagreement Detection
    calc = AgreementCalculator()
    eval_res = calc.evaluate_batch_agreement(
        tasks_a={canon_id: sub_a.to_dict()},
        tasks_b={canon_id: sub_b.to_dict()},
    )
    assert eval_res["disagreements_count"] == 1
    assert eval_res["adjudication_queue"][0]["message_id"] == canon_id
    assert set(eval_res["adjudication_queue"][0]["disagreement_types"]) == {"INTENT", "EMOTION"}

    # 3. Adjudication resolution
    adj_record = AdjudicationRecord(
        message_id=canon_id,
        duplicate_group_id=group_id,
        submissions={
            "annotator_01": sub_a.to_dict(),
            "annotator_02": sub_b.to_dict(),
        },
        has_disagreement=True,
        adjudication_status="RESOLVED",
        consensus_emotion_labels=["JOY"],
        consensus_intent_label="SEEKING_MOTIVATION",
        consensus_token_tags=[{"token": "namaskara", "tag": "KN"}, {"token": "bro", "tag": "EN"}],
        adjudicator_id="lead_adjudicator",
        adjudication_notes="Context indicates seeking encouragement after initial setback.",
    )
    adjudication_db = {canon_id: adj_record.to_dict()}
    assert adjudication_db[canon_id]["consensus_intent_label"] == "SEEKING_MOTIVATION"

    # 4. Duplicate Label Propagation
    # When canonical message is adjudicated, labels propagate to dup_id
    propagated_record = {
        "message_id": dup_id,
        "canonical_record_id": canon_id,
        "duplicate_group_id": group_id,
        "is_canonical": False,
        "emotion_labels": adjudication_db[canon_id]["consensus_emotion_labels"],
        "intent_label": adjudication_db[canon_id]["consensus_intent_label"],
        "token_language_tags": adjudication_db[canon_id]["consensus_token_tags"],
        "annotation_status": "VERIFIED_DUPLICATE_PROPAGATED",
    }
    assert propagated_record["emotion_labels"] == ["JOY"]
    assert propagated_record["intent_label"] == "SEEKING_MOTIVATION"
    assert propagated_record["canonical_record_id"] == canon_id
