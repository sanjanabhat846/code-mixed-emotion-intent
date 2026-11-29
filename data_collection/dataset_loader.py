"""Dataset Loader Module.

Handles robust loading, serialization, and tier separation across raw,
interim, annotated, and processed data without permitting unintended raw overwrites.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd

logger = logging.getLogger(__name__)


class DatasetLoader:
    """Robust file loader and saver with format detection and data tier integrity checks."""

    ALLOWED_FORMATS = {".jsonl", ".csv", ".json", ".tsv"}
    DATA_TIERS = {"raw", "interim", "annotated", "processed", "splits", "external"}

    def __init__(self, base_data_dir: Path | str = "data") -> None:
        self.base_data_dir = Path(base_data_dir)

    def load_file(self, file_path: Path | str) -> List[Dict[str, Any]]:
        """Load records from a JSONL or CSV file with validation of malformed lines."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file does not exist: {path}")

        records: List[Dict[str, Any]] = []
        suffix = path.suffix.lower()

        if suffix == ".jsonl":
            records = self._load_jsonl(path)
        elif suffix == ".csv":
            records = self._load_csv(path)
        elif suffix == ".tsv":
            records = self._load_csv(path, sep="\t")
        elif suffix == ".json":
            records = self._load_json(path)
        else:
            raise ValueError(
                f"Unsupported format '{suffix}'. Supported formats: {self.ALLOWED_FORMATS}"
            )

        logger.info("Successfully loaded %d records from %s", len(records), path)
        return records

    def _load_jsonl(self, path: Path) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                clean_line = line.strip()
                if not clean_line:
                    continue
                try:
                    record = json.loads(clean_line)
                    if not isinstance(record, dict):
                        logger.warning("Line %d in %s is not a JSON object. Skipping.", line_no, path)
                        continue
                    records.append(record)
                except json.JSONDecodeError as e:
                    logger.error(
                        "Malformed JSON on line %d in %s: %s", line_no, path, str(e)
                    )
        return records

    def _load_csv(self, path: Path, sep: str = ",") -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        try:
            df = pd.read_csv(path, sep=sep, encoding="utf-8", dtype=object)
            df = df.where(pd.notnull(df), None)
            records = df.to_dict(orient="records")
            # Parse serialized JSON fields if present in CSV columns
            for r in records:
                for list_field in ["emotion_labels", "annotator_ids", "quality_flags", "token_language_tags"]:
                    if r.get(list_field) and isinstance(r[list_field], str):
                        try:
                            r[list_field] = json.loads(r[list_field])
                        except Exception:
                            r[list_field] = [x.strip() for x in r[list_field].split(",") if x.strip()]
        except Exception as e:
            logger.error("Failed to read CSV %s: %s", path, str(e))
            raise
        return records

    def _load_json(self, path: Path) -> List[Dict[str, Any]]:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
            elif isinstance(data, dict):
                return [data]
            raise ValueError(f"Top-level JSON structure in {path} must be a list or dict.")

    def save_file(
        self,
        records: List[Dict[str, Any]],
        file_path: Path | str,
        allow_raw_overwrite: bool = False,
    ) -> None:
        """Save records to file while protecting raw directory immutability."""
        path = Path(file_path)

        # Immutability safeguard: Never overwrite raw data unless explicitly instructed
        norm_path_str = str(path.resolve()).replace("\\", "/")
        if "data/raw" in norm_path_str and not allow_raw_overwrite:
            if path.exists():
                raise PermissionError(
                    f"Immutability safeguard triggered: Cannot overwrite existing raw dataset at {path}. "
                    "Save to data/interim or data/processed instead."
                )

        path.parent.mkdir(parents=True, exist_ok=True)
        suffix = path.suffix.lower()

        if suffix == ".jsonl":
            with open(path, "w", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        elif suffix == ".csv":
            df = pd.DataFrame(records)
            # Serialize nested structures to JSON strings for CSV compatibility
            for col in df.columns:
                df[col] = df[col].apply(
                    lambda v: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                )
            df.to_csv(path, index=False, encoding="utf-8")
        elif suffix == ".json":
            with open(path, "w", encoding="utf-8") as f:
                json.dump(records, f, ensure_ascii=False, indent=2)
        elif suffix == ".tsv":
            df = pd.DataFrame(records)
            df.to_csv(path, sep="\t", index=False, encoding="utf-8")
        else:
            raise ValueError(f"Unsupported format '{suffix}' for saving records.")

        logger.info("Saved %d records to %s", len(records), path)

    def load_tier(
        self, tier: str, language_pair: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Load all dataset files from a specified tier."""
        if tier not in self.DATA_TIERS:
            raise ValueError(f"Unknown tier: {tier}. Must be one of {self.DATA_TIERS}")

        tier_path = self.base_data_dir / tier
        if language_pair:
            tier_path = tier_path / language_pair

        if not tier_path.exists():
            logger.warning("Tier directory does not exist: %s", tier_path)
            return []

        all_records: List[Dict[str, Any]] = []
        for file in tier_path.rglob("*"):
            if file.is_file() and file.suffix.lower() in self.ALLOWED_FORMATS:
                all_records.extend(self.load_file(file))

        return all_records
