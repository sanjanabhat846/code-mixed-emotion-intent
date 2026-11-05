"""Dataset Registry Module.

Maintains metadata, licensing, permitted usage, provenance, and label mapping
specifications for external and internal datasets.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
import json
import yaml

logger = logging.getLogger(__name__)


@dataclass
class DatasetMetadata:
    """Metadata specification for an ingested or registered dataset."""

    dataset_id: str
    name: str
    source_url: str
    language_pair: str
    license: str
    permitted_usage: str
    original_label_schema: Dict[str, Any]
    emotion_mapping: Dict[str, str] = field(default_factory=dict)
    intent_mapping: Dict[str, str] = field(default_factory=dict)
    download_status: str = "not_downloaded"
    processing_status: str = "raw"
    notes: str = ""

    def validate_licensing(self) -> bool:
        """Check whether the dataset license allows research or processing."""
        restricted_keywords = ["proprietary", "all rights reserved", "confidential"]
        license_lower = self.license.lower()
        for kw in restricted_keywords:
            if kw in license_lower:
                logger.warning(
                    "Dataset %s has restricted license: %s", self.dataset_id, self.license
                )
                return False
        return True


class DatasetRegistry:
    """Registry maintaining registered data sources, licensing, and schema mappings."""

    def __init__(self, registry_file: Optional[Path | str] = None) -> None:
        self.registry: Dict[str, DatasetMetadata] = {}
        self.registry_file = Path(registry_file) if registry_file else None
        if self.registry_file and self.registry_file.exists():
            self.load_registry(self.registry_file)
        else:
            self._register_default_sources()

    def _register_default_sources(self) -> None:
        """Initialize registry with documented public benchmark sources and schema mapping templates."""
        self.register(
            DatasetMetadata(
                dataset_id="dravidian_codemix_kn_en",
                name="DravidianCodeMix Kannada-English Benchmark",
                source_url="https://github.com/sharduls/DravidianCodeMix",
                language_pair="kannada_english",
                license="Creative Commons Attribution 4.0 International (CC-BY 4.0)",
                permitted_usage="academic_research",
                original_label_schema={
                    "task": "sentiment_analysis",
                    "labels": ["Positive", "Negative", "Neutral", "Mixed_feelings", "not-Kannada"]
                },
                emotion_mapping={
                    # Explicit mapping rule: sentiment is NOT equal to emotion.
                    # Only map after manual review or validation.
                    "Positive": "JOY",
                    "Neutral": "NEUTRAL"
                },
                intent_mapping={},
                download_status="not_downloaded",
                processing_status="raw",
                notes="Sentiment annotations cannot be blindly treated as emotion. Negative covers SADNESS/ANGER."
            )
        )
        self.register(
            DatasetMetadata(
                dataset_id="hindi_english_multimodal_emotion",
                name="Hindi-English Code-Mixed Conversation Benchmark",
                source_url="https://github.com/sentimix/hindi-english-emotion",
                language_pair="hindi_english",
                license="CC-BY-NC 4.0",
                permitted_usage="non_commercial_research",
                original_label_schema={
                    "task": "emotion_classification",
                    "labels": ["joy", "sadness", "anger", "fear", "neutral", "disgust"]
                },
                emotion_mapping={
                    "joy": "JOY",
                    "sadness": "SADNESS",
                    "anger": "ANGER",
                    "fear": "FEAR",
                    "neutral": "NEUTRAL"
                },
                intent_mapping={},
                download_status="not_downloaded",
                processing_status="raw",
                notes="Disgust should be mapped to STRESS_FRUSTRATION or reviewed by annotators."
            )
        )
        self.register(
            DatasetMetadata(
                dataset_id="internal_synthetic_fixtures",
                name="Internal Synthetic Validation Fixtures",
                source_url="local://tests/fixtures/synthetic_samples.jsonl",
                language_pair="kannada_english",
                license="Apache-2.0",
                permitted_usage="testing_and_benchmarking",
                original_label_schema={
                    "task": "multi_task_emotion_intent",
                    "labels": ["JOY", "SADNESS", "ANGER", "FEAR", "STRESS_FRUSTRATION", "NEUTRAL"]
                },
                emotion_mapping={k: k for k in ["JOY", "SADNESS", "ANGER", "FEAR", "STRESS_FRUSTRATION", "NEUTRAL"]},
                intent_mapping={k: k for k in ["SEEKING_HELP", "SEEKING_MOTIVATION", "VENTING", "ASKING_INFORMATION", "MAKING_REQUEST", "GRATITUDE", "UNRESOLVED_AMBIGUOUS"]},
                download_status="verified",
                processing_status="processed",
                notes="Gold standard deterministic synthetic fixtures for CI/CD test verification."
            )
        )

    def register(self, metadata: DatasetMetadata) -> None:
        """Register a new dataset entry."""
        if metadata.dataset_id in self.registry:
            logger.info("Updating existing registry entry: %s", metadata.dataset_id)
        else:
            logger.info("Registering new dataset entry: %s", metadata.dataset_id)
        self.registry[metadata.dataset_id] = metadata

    def get(self, dataset_id: str) -> Optional[DatasetMetadata]:
        """Retrieve dataset metadata by identifier."""
        return self.registry.get(dataset_id)

    def list_datasets(self, language_pair: Optional[str] = None) -> List[DatasetMetadata]:
        """List all registered datasets, optionally filtered by language pair."""
        if language_pair:
            return [d for d in self.registry.values() if d.language_pair == language_pair]
        return list(self.registry.values())

    def update_status(
        self, dataset_id: str, download_status: Optional[str] = None, processing_status: Optional[str] = None
    ) -> None:
        """Update download and processing states of a dataset."""
        if dataset_id not in self.registry:
            raise KeyError(f"Dataset {dataset_id} not registered.")
        if download_status:
            self.registry[dataset_id].download_status = download_status
        if processing_status:
            self.registry[dataset_id].processing_status = processing_status

    def save_registry(self, file_path: Path | str) -> None:
        """Serialize dataset registry to YAML or JSON."""
        path = Path(file_path)
        data = {k: asdict(v) for k, v in self.registry.items()}
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix in [".yaml", ".yml"]:
            with open(path, "w", encoding="utf-8") as f:
                yaml.safe_dump(data, f, sort_keys=False)
        else:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        logger.info("Saved registry with %d entries to %s", len(self.registry), path)

    def load_registry(self, file_path: Path | str) -> None:
        """Load registry from YAML or JSON."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Registry file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            if path.suffix in [".yaml", ".yml"]:
                raw_data = yaml.safe_load(f)
            else:
                raw_data = json.load(f)
        self.registry = {k: DatasetMetadata(**v) for k, v in raw_data.items()}
        logger.info("Loaded registry with %d entries from %s", len(self.registry), path)
