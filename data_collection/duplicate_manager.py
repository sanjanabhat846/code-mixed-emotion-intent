"""Duplicate and Record Identity Management Module.

Provides deterministic record disambiguation, globally unique primary key generation,
duplicate group tracking, and canonical instance identification for code-mixed corpora.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import logging
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)


class DuplicateManager:
    """Manages unique message IDs, exact-duplicate grouping, and canonical reference linkage."""

    @staticmethod
    def compute_text_hash(text: str) -> str:
        """Produce a deterministic SHA-256 hash of stripped text."""
        clean_text = str(text).strip() if text is not None else ""
        return hashlib.sha256(clean_text.encode("utf-8")).hexdigest()

    def disambiguate_and_enrich_records(
        self,
        records: List[Dict[str, Any]],
        lang_prefix: str = "kn",
        start_sequence: int = 1,
    ) -> List[Dict[str, Any]]:
        """Assign deterministic, globally unique IDs and link exact duplicate groups.

        Guarantees:
        1. Every record receives a unique primary `message_id`.
        2. The previous ID is preserved in `source_message_id`.
        3. Records with identical text share the same `duplicate_group_id`.
        4. All records in a duplicate group reference the primary canonical `canonical_record_id`.
        5. `is_canonical` is True for the first record in each duplicate cluster and False for subsequent duplicates.
        6. No records are deleted, dropped, or merged.
        """
        # Group records by verbatim text
        text_clusters: Dict[str, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
        for orig_idx, rec in enumerate(records):
            clean_text = str(rec.get("original_text", "")).strip()
            text_clusters[clean_text].append((orig_idx, rec))

        # Prepare enriched record list in original sequence order
        enriched_records: List[Dict[str, Any]] = [dict() for _ in range(len(records))]
        current_seq = start_sequence

        # Sort clusters deterministically by first occurrence index
        sorted_clusters = sorted(text_clusters.values(), key=lambda cluster: cluster[0][0])

        for cluster in sorted_clusters:
            first_idx, first_rec = cluster[0]
            clean_text = str(first_rec.get("original_text", "")).strip()
            text_hash = self.compute_text_hash(clean_text)
            dup_group_id = f"group_{lang_prefix}_{text_hash[:12]}"
            cluster_size = len(cluster)

            # Assign primary canonical ID
            canonical_seq = current_seq
            canonical_id = f"cmei_{lang_prefix}_{text_hash[:10]}_{canonical_seq:05d}"

            for pos, (orig_idx, rec) in enumerate(cluster):
                rec_seq = canonical_seq if pos == 0 else current_seq
                if pos > 0:
                    current_seq += 1
                else:
                    current_seq += 1

                new_primary_id = f"cmei_{lang_prefix}_{text_hash[:10]}_{rec_seq:05d}"
                orig_source_id = rec.get("source_message_id") or rec.get("message_id", "")

                enriched = dict(rec)
                enriched["message_id"] = new_primary_id
                enriched["source_message_id"] = orig_source_id
                enriched["duplicate_group_id"] = dup_group_id
                enriched["canonical_record_id"] = canonical_id
                enriched["is_canonical"] = (pos == 0)

                # Quality flags maintenance
                flags = list(enriched.get("quality_flags", []))
                # Remove stale duplicate flags if any
                flags = [f for f in flags if not f.startswith("EXACT_DUPLICATE_OF_RECORD_") and f != "HAS_EXACT_DUPLICATES"]
                if cluster_size > 1:
                    if pos == 0:
                        flags.append("HAS_EXACT_DUPLICATES")
                        flags.append(f"EXACT_DUPLICATE_GROUP_SIZE:{cluster_size}")
                    else:
                        flags.append(f"EXACT_DUPLICATE_OF_{canonical_id}")
                enriched["quality_flags"] = sorted(list(set(flags)))

                enriched_records[orig_idx] = enriched

        logger.info(
            "Disambiguated %d records for '%s' (clusters=%d, unique_ids=%d)",
            len(enriched_records),
            lang_prefix,
            len(sorted_clusters),
            len({r["message_id"] for r in enriched_records}),
        )
        return enriched_records
