"""Annotation Batch Generator and Stratified Assignment Module.

Generates reproducible annotation batches of ~200 records with 15-20% double-annotation
overlap, keeping exact duplicate groups and near-duplicates indivisibly co-located.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import logging
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Set, Tuple

from data_validation.duplicate_detector import DuplicateDetector

logger = logging.getLogger(__name__)


class DisjointSetUnion:
    """Disjoint Set Union (Union-Find) with path compression for clustering duplicates."""

    def __init__(self, elements: List[str]) -> None:
        self.parent = {elem: elem for elem in elements}

    def find(self, i: str) -> str:
        if self.parent[i] == i:
            return i
        self.parent[i] = self.find(self.parent[i])
        return self.parent[i]

    def union(self, i: str, j: str) -> None:
        root_i = self.find(i)
        root_j = self.find(j)
        if root_i != root_j:
            self.parent[root_i] = root_j


class AnnotationBatchGenerator:
    """Partitions interim code-mixed corpora into balanced annotation batches."""

    def __init__(
        self,
        target_batch_size: int = 200,
        min_batch_size: int = 160,
        max_batch_size: int = 240,
        overlap_ratio: float = 0.18,  # 18% target double-annotation overlap
        random_seed: int = 42,
    ) -> None:
        self.target_batch_size = target_batch_size
        self.min_batch_size = min_batch_size
        self.max_batch_size = max_batch_size
        self.overlap_ratio = overlap_ratio
        self.random_seed = random_seed
        self.duplicate_detector = DuplicateDetector()

    def build_indivisible_clusters(
        self, records: List[Dict[str, Any]]
    ) -> List[List[Dict[str, Any]]]:
        """Cluster records such that exact duplicates and near duplicates are never separated."""
        rec_by_id = {r["message_id"]: r for r in records}
        all_ids = list(rec_by_id.keys())
        dsu = DisjointSetUnion(all_ids)

        # 1. Union exact duplicates by duplicate_group_id
        exact_groups: Dict[str, List[str]] = defaultdict(list)
        for r in records:
            gid = r.get("duplicate_group_id", r["message_id"])
            exact_groups[gid].append(r["message_id"])

        for gid, id_list in exact_groups.items():
            first = id_list[0]
            for other in id_list[1:]:
                dsu.union(first, other)

        # 2. Union near-duplicates using character 3-gram index
        near_pairs = self.duplicate_detector.find_near_duplicates(records)
        for i, j, _ in near_pairs:
            id_i = records[i]["message_id"]
            id_j = records[j]["message_id"]
            dsu.union(id_i, id_j)

        # Collect final connected clusters
        cluster_map: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for rec_id in all_ids:
            root = dsu.find(rec_id)
            cluster_map[root].append(rec_by_id[rec_id])

        clusters = list(cluster_map.values())
        logger.info(
            "Formed %d indivisible clusters from %d records (largest cluster: %d records)",
            len(clusters),
            len(records),
            max(len(c) for c in clusters) if clusters else 0,
        )
        return clusters

    def generate_batches(
        self,
        records: List[Dict[str, Any]],
        language_pair: str,
        annotator_pair: Tuple[str, str] = ("annotator_01", "annotator_02"),
    ) -> Dict[str, Any]:
        """Partition records into reproducible batches with designated overlap."""
        clusters = self.build_indivisible_clusters(records)

        # Deterministic shuffle using seed
        rng = random.Random(self.random_seed)
        # Sort by deterministic key before shuffle for absolute cross-platform reproducibility
        clusters.sort(key=lambda c: (len(c), c[0]["message_id"]))
        rng.shuffle(clusters)

        batches: List[Dict[str, Any]] = []
        current_batch_records: List[Dict[str, Any]] = []

        target_batch_count = max(1, round(len(records) / self.target_batch_size))
        nominal_batch_size = len(records) / target_batch_count

        for cluster in clusters:
            if (
                len(current_batch_records) >= nominal_batch_size
                and len(batches) < target_batch_count - 1
            ):
                batches.append(self._package_batch(current_batch_records, len(batches) + 1, language_pair, annotator_pair, rng))
                current_batch_records = []

            current_batch_records.extend(cluster)

        # Handle remaining records
        if current_batch_records:
            batches.append(
                self._package_batch(
                    current_batch_records, len(batches) + 1, language_pair, annotator_pair, rng
                )
            )

        # Build assignment manifest
        total_assigned = sum(len(b["records"]) for b in batches)
        total_overlap = sum(b["overlap_count"] for b in batches)
        effective_overlap_ratio = round(total_overlap / total_assigned, 4) if total_assigned > 0 else 0.0

        total_canonical = sum(b["total_canonical_count"] for b in batches)
        total_overlap_canonical = sum(b["overlap_canonical_count"] for b in batches)
        canonical_overlap_ratio = (
            round(total_overlap_canonical / total_canonical, 4) if total_canonical > 0 else 0.0
        )

        manifest = {
            "language_pair": language_pair,
            "random_seed": self.random_seed,
            "target_batch_size": self.target_batch_size,
            "total_records": total_assigned,
            "total_canonical_records": total_canonical,
            "total_batches": len(batches),
            "annotator_pair": list(annotator_pair),
            "target_overlap_ratio": self.overlap_ratio,
            "effective_overlap_ratio": effective_overlap_ratio,
            "total_overlap_records": total_overlap,
            "total_overlap_canonical_records": total_overlap_canonical,
            "canonical_overlap_ratio": canonical_overlap_ratio,
            "assigned_two_annotators_count": total_overlap,
            "assigned_one_annotator_count": total_assigned - total_overlap,
            "assigned_zero_annotators_count": 0,
            "batches_summary": [
                {
                    "batch_id": b["batch_id"],
                    "record_count": len(b["records"]),
                    "canonical_record_count": b["total_canonical_count"],
                    "overlap_count": b["overlap_count"],
                    "overlap_canonical_count": b["overlap_canonical_count"],
                    "annotator_a_tasks": len(b["annotator_a_records"]),
                    "annotator_b_tasks": len(b["annotator_b_records"]),
                }
                for b in batches
            ],
            "batches": batches,
        }
        return manifest

    def _package_batch(
        self,
        batch_records: List[Dict[str, Any]],
        batch_num: int,
        language_pair: str,
        annotator_pair: Tuple[str, str],
        rng: random.Random,
    ) -> Dict[str, Any]:
        """Package records into a batch and designate the overlap subset."""
        batch_id = f"batch_{language_pair}_{batch_num:03d}"
        ann_a, ann_b = annotator_pair

        # Group by duplicate_group_id so duplicates are treated as single unit for overlap
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in batch_records:
            gid = r.get("duplicate_group_id", r["message_id"])
            groups[gid].append(r)

        group_keys = list(groups.keys())
        rng.shuffle(group_keys)

        target_overlap_count = int(round(len(batch_records) * self.overlap_ratio))
        overlap_records: List[Dict[str, Any]] = []
        non_overlap_records: List[Dict[str, Any]] = []
        accumulated_overlap = 0

        for gid in group_keys:
            cluster = groups[gid]
            if accumulated_overlap < target_overlap_count:
                overlap_records.extend(cluster)
                accumulated_overlap += len(cluster)
            else:
                non_overlap_records.extend(cluster)

        # Both annotators receive overlap records
        # Non-overlap records are assigned to primary annotator (Ann A)
        ann_a_records = [dict(r, batch_id=batch_id, assigned_annotator_id=ann_a) for r in (overlap_records + non_overlap_records)]
        ann_b_records = [dict(r, batch_id=batch_id, assigned_annotator_id=ann_b) for r in overlap_records]

        total_canonical = sum(1 for r in batch_records if r.get("is_canonical") is True)
        overlap_canonical = [r["message_id"] for r in overlap_records if r.get("is_canonical") is True]

        return {
            "batch_id": batch_id,
            "batch_number": batch_num,
            "language_pair": language_pair,
            "total_records": len(batch_records),
            "total_canonical_count": total_canonical,
            "overlap_count": len(overlap_records),
            "overlap_canonical_count": len(overlap_canonical),
            "overlap_record_ids": [r["message_id"] for r in overlap_records],
            "overlap_canonical_ids": overlap_canonical,
            "assigned_to_two_annotators": len(overlap_records),
            "assigned_to_one_annotator": len(non_overlap_records),
            "assigned_to_zero_annotators": 0,
            "records": batch_records,
            "annotator_a_id": ann_a,
            "annotator_b_id": ann_b,
            "annotator_a_records": ann_a_records,
            "annotator_b_records": ann_b_records,
        }
