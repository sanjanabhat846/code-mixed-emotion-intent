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
                dataset_id="semeval_2020_task9_hi_en",
                name="SemEval-2020 Task 9 SentiMix Hindi-English",
                source_url="https://github.com/Prashant-Patwa/SentiMix",
                language_pair="hindi_english",
                license="Creative Commons Attribution 4.0 International (CC-BY 4.0)",
                permitted_usage="academic_research",
                original_label_schema={
                    "task": "sentiment_and_token_lid",
                    "sentence_labels": ["positive", "negative", "neutral"],
                    "token_labels": ["hin", "eng", "EMT", "O", "mixed"],
                },
                emotion_mapping={},
                intent_mapping={},
                download_status="not_downloaded",
                processing_status="raw",
                notes="Sentence sentiment is not emotion; token tags align with HI/EN/EMOJI/OTHER.",
            )
        )
        self.register(
            DatasetMetadata(
                dataset_id="gluecos_hi_en",
                name="GLUECoS Hindi-English Benchmark",
                source_url="https://github.com/microsoft/GLUECoS",
                language_pair="hindi_english",
                license="MIT (Code) / Upstream Academic",
                permitted_usage="non_commercial_research",
                original_label_schema={
                    "task": "code_switched_multitask",
                    "tasks": ["LID", "POS", "NER", "Sentiment"],
                },
                emotion_mapping={},
                intent_mapping={},
                download_status="not_downloaded",
                processing_status="raw",
                notes="Centralized benchmark suite with automated setup scripts.",
            )
        )
        self.register(
            DatasetMetadata(
                dataset_id="lince_hi_en",
                name="LinCE Linguistic Code-Switching Evaluation (Hindi-English)",
                source_url="https://ritual.uh.edu/lince/",
                language_pair="hindi_english",
                license="Research Only",
                permitted_usage="academic_research",
                original_label_schema={
                    "task": "lid_and_sentiment",
                    "labels": ["lang1", "lang2", "mixed", "other", "positive", "negative", "neutral"],
                },
                emotion_mapping={},
                intent_mapping={},
                download_status="not_downloaded",
                processing_status="raw",
                notes="Accessible via Hugging Face datasets library.",
            )
        )
        self.register(
            DatasetMetadata(
                dataset_id="volunteer_study_kn_hi",
                name="Ethical Consent-Based Volunteer Study",
                source_url="local://data_collection/templates/volunteer_submission_template.csv",
                language_pair="kannada_english",
                license="CC-BY 4.0 / Explicit Opt-In",
                permitted_usage="open_source_research",
                original_label_schema={
                    "task": "multi_task_emotion_intent_lid",
                    "consent": "EXPLICIT_OPT_IN",
                },
                emotion_mapping={},
                intent_mapping={},
                download_status="verified",
                processing_status="raw",
                notes="Direct volunteer submissions with verified participant consent.",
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
