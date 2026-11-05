"""Quality Report Generator Module.

Aggregates statistics and validation summaries into structured dictionaries,
JSON files, and readable Markdown reports.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
from datetime import datetime, timezone

from .duplicate_detector import DuplicateDetector
from .schema_validator import SchemaValidator
from .label_validator import LabelValidator
from .language_pair_validator import LanguagePairValidator
from .cmi_calculator import CodeMixingIndexCalculator

logger = logging.getLogger(__name__)


class QualityReporter:
    """Generates comprehensive diagnostic and statistical data quality reports."""

    def __init__(self) -> None:
        self.schema_validator = SchemaValidator()
        self.duplicate_detector = DuplicateDetector()
        self.label_validator = LabelValidator()
        self.language_pair_validator = LanguagePairValidator()
        self.cmi_calculator = CodeMixingIndexCalculator()

    def generate_report(
        self, records: List[Dict[str, Any]], dataset_name: str = "Dataset Batch"
    ) -> Dict[str, Any]:
        """Produce an extensive quality audit dictionary from a collection of records."""
        total_records = len(records)
        if total_records == 0:
            return {
                "dataset_name": dataset_name,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "total_records": 0,
                "status": "EMPTY_DATASET",
            }

        # 1. Language Pair Distribution
        lang_pair_counts = Counter(r.get("language_pair", "MISSING") for r in records)

        # 2. Source and Provenance Distribution
        source_counts = Counter(r.get("source", "UNKNOWN") for r in records)
        dataset_counts = Counter(r.get("source_dataset", "UNKNOWN") for r in records)

        # 3. Synthetic vs Human Data
        synthetic_count = sum(1 for r in records if r.get("is_synthetic") is True)
        synthetic_proportion = round(synthetic_count / total_records, 4)

        # 4. Consent Status Distribution
        consent_counts = Counter(r.get("consent_status", "UNKNOWN") for r in records)

        # 5. Annotation Status
        annotation_status_counts = Counter(
            r.get("annotation_status", "UNANNOTATED") for r in records
        )

        # 6. Emotion Label Distribution (Multi-Label)
        emotion_counter: Counter[str] = Counter()
        emotion_cooccurrence: Counter[str] = Counter()
        for r in records:
            emotions = sorted(r.get("emotion_labels", []))
            for em in emotions:
                emotion_counter[em] += 1
            if len(emotions) > 1:
                emotion_cooccurrence[" + ".join(emotions)] += 1

        # 7. Intent Label Distribution (Single-Label)
        intent_counter = Counter(r.get("intent_label", "UNANNOTATED") for r in records)

        # 8. Schema Validation & Missing Fields
        valid_records, invalid_records = self.schema_validator.validate_dataset(records)
        missing_fields_counter: Counter[str] = Counter()
        for _, rec, errors in invalid_records:
            for err in errors:
                if "Missing required field" in err:
                    missing_fields_counter[err] += 1

        # 9. Duplicates
        exact_dups = self.duplicate_detector.find_exact_duplicates(records)
        exact_dup_count = sum(len(indices) - 1 for indices in exact_dups.values())
        near_dups = self.duplicate_detector.find_near_duplicates(records)

        # 10. Privacy and Quality Flags
        privacy_issues = 0
        all_quality_flags: Counter[str] = Counter()
        for r in records:
            flags = r.get("quality_flags", [])
            for f in flags:
                all_quality_flags[f] += 1
                if "PII_" in f or "REDACTED" in f:
                    privacy_issues += 1

        # 11. Code-Mixing Index (CMI) and Script Profiling
        cmi_scores = []
        verified_cm_count = 0
        dominant_lang_counter: Counter[str] = Counter()
        aggregate_script_counter: Counter[str] = Counter()

        for r in records:
            _, metrics = self.cmi_calculator.calculate_record_cmi(r)
            cmi_scores.append(metrics.cmi_score)
            if metrics.is_code_mixed:
                verified_cm_count += 1
            dominant_lang_counter[metrics.dominant_language] += 1
            for script_name, ratio in metrics.script_distribution.items():
                if ratio > 0:
                    aggregate_script_counter[script_name] += 1

        avg_cmi = round(float(sum(cmi_scores) / total_records), 2) if total_records > 0 else 0.0

        report: Dict[str, Any] = {
            "dataset_name": dataset_name,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "total_records": total_records,
            "schema_conformance": {
                "valid_records_count": len(valid_records),
                "invalid_records_count": len(invalid_records),
                "conformance_rate": round(len(valid_records) / total_records, 4),
                "missing_fields_summary": dict(missing_fields_counter),
            },
            "code_mixing_metrics": {
                "mean_cmi": avg_cmi,
                "verified_code_mixed_count": verified_cm_count,
                "code_mixed_ratio": round(verified_cm_count / total_records, 4) if total_records > 0 else 0.0,
                "dominant_language_distribution": dict(dominant_lang_counter),
                "scripts_detected": dict(aggregate_script_counter),
            },
            "language_pair_distribution": dict(lang_pair_counts),
            "provenance": {
                "sources": dict(source_counts),
                "source_datasets": dict(dataset_counts),
                "consent_statuses": dict(consent_counts),
            },
            "synthetic_data": {
                "synthetic_count": synthetic_count,
                "human_count": total_records - synthetic_count,
                "synthetic_ratio": synthetic_proportion,
            },
            "annotation_lifecycle": {
                "status_counts": dict(annotation_status_counts),
                "completion_rate": round(
                    (annotation_status_counts.get("ANNOTATED", 0) + annotation_status_counts.get("VERIFIED", 0))
                    / total_records,
                    4,
                ),
            },
            "label_distributions": {
                "emotions": dict(emotion_counter),
                "emotion_cooccurrences": dict(emotion_cooccurrence.most_common(10)),
                "intents": dict(intent_counter),
                "ambiguous_intents_count": intent_counter.get("UNRESOLVED_AMBIGUOUS", 0),
            },
            "duplicates": {
                "exact_duplicate_clusters": len(exact_dups),
                "exact_duplicate_excess_records": exact_dup_count,
                "near_duplicate_pairs_count": len(near_dups),
            },
            "privacy_and_flags": {
                "records_with_privacy_concerns": privacy_issues,
                "quality_flags_summary": dict(all_quality_flags),
            },
        }

        return report

    def format_markdown_report(self, report: Dict[str, Any]) -> str:
        """Render the structured report as a GitHub-flavored Markdown document."""
        md = []
        md.append(f"# Quality Audit Report: {report.get('dataset_name')}")
        md.append(f"**Generated:** {report.get('timestamp')}")
        md.append(f"**Total Records:** {report.get('total_records')}\n")

        # Schema & Conformance
        schema = report.get("schema_conformance", {})
        md.append("## 1. Schema Conformance")
        md.append(f"- **Valid Records:** {schema.get('valid_records_count')}")
        md.append(f"- **Invalid Records:** {schema.get('invalid_records_count')}")
        md.append(f"- **Conformance Rate:** {schema.get('conformance_rate') * 100:.2f}%\n")

        # Language Pairs
        md.append("## 2. Language Pair Distribution")
        for pair, count in report.get("language_pair_distribution", {}).items():
            md.append(f"- `{pair}`: {count}")
        md.append("")

        # Synthetic vs Human
        synth = report.get("synthetic_data", {})
        md.append("## 3. Data Authenticity")
        md.append(f"- **Human-Written:** {synth.get('human_count')}")
        md.append(f"- **Synthetic Fixtures:** {synth.get('synthetic_count')} ({synth.get('synthetic_ratio') * 100:.2f}%)\n")

        # Duplicates
        dups = report.get("duplicates", {})
        md.append("## 4. Duplicate Assessment")
        md.append(f"- **Exact Duplicate Clusters:** {dups.get('exact_duplicate_clusters')}")
        md.append(f"- **Excess Duplicate Records:** {dups.get('exact_duplicate_excess_records')}")
        md.append(f"- **Near-Duplicate Pairs:** {dups.get('near_duplicate_pairs_count')}\n")

        # Labels
        labels = report.get("label_distributions", {})
        md.append("## 5. Label Distributions")
        md.append("### Emotion Frequencies (Multi-Label)")
        for em, cnt in labels.get("emotions", {}).items():
            md.append(f"- **{em}**: {cnt}")
        md.append("\n### Intent Frequencies (Single-Label)")
        for intn, cnt in labels.get("intents", {}).items():
            md.append(f"- **{intn}**: {cnt}")
        md.append("")

        # Privacy
        priv = report.get("privacy_and_flags", {})
        md.append("## 6. Privacy & Diagnostic Flags")
        md.append(f"- **Records with PII Concerns:** {priv.get('records_with_privacy_concerns')}")
        for flag, cnt in priv.get("quality_flags_summary", {}).items():
            md.append(f"- `{flag}`: {cnt}")
        md.append("")

        # Code-Mixing Index (CMI)
        cmi_data = report.get("code_mixing_metrics", {})
        md.append("## 7. Code-Mixing Index (CMI) & Script Distribution")
        md.append(f"- **Mean CMI Score:** {cmi_data.get('mean_cmi', 0.0):.2f}")
        md.append(f"- **Verified Code-Mixed Utterances:** {cmi_data.get('verified_code_mixed_count', 0)} ({cmi_data.get('code_mixed_ratio', 0.0) * 100:.2f}%)")
        md.append(f"- **Dominant Language Breakdown:** {cmi_data.get('dominant_language_distribution', {})}")
        md.append(f"- **Scripts Present:** {cmi_data.get('scripts_detected', {})}")
        md.append("")

        return "\n".join(md)

    def save_report(
        self, report: Dict[str, Any], output_path: Path | str, as_markdown: bool = True
    ) -> None:
        """Export report to JSON or Markdown."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if as_markdown or path.suffix == ".md":
            md_content = self.format_markdown_report(report)
            with open(path, "w", encoding="utf-8") as f:
                f.write(md_content)
        else:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
        logger.info("Saved data quality report to %s", path)
