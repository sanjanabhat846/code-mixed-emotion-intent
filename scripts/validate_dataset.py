"""Dataset Validation and Quality Auditing CLI Script.

Executes schema checks, duplicate detection, label taxonomy enforcement,
and PII compliance auditing across dataset files.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from rich.console import Console
from rich.panel import Panel

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_collection.dataset_loader import DatasetLoader
from data_validation.quality_report import QualityReporter

console = Console()


def validate_file(file_path: Path, output_report_dir: Path) -> bool:
    console.print(f"[bold cyan]Auditing dataset file:[/bold cyan] {file_path}")
    loader = DatasetLoader()

    try:
        records = loader.load_file(file_path)
    except Exception as e:
        console.print(f"[bold red]Load failure:[/bold red] {e}")
        return False

    reporter = QualityReporter()
    report = reporter.generate_report(records, dataset_name=file_path.name)

    # Save Markdown report
    output_report_dir.mkdir(parents=True, exist_ok=True)
    report_md_path = output_report_dir / f"audit_{file_path.stem}.md"
    reporter.save_report(report, report_md_path, as_markdown=True)

    report_json_path = output_report_dir / f"audit_{file_path.stem}.json"
    reporter.save_report(report, report_json_path, as_markdown=False)

    schema_info = report["schema_conformance"]
    console.print(
        Panel(
            f"[bold]Validation Audit Summary for {file_path.name}[/bold]\n"
            f"• Total Records: {report['total_records']}\n"
            f"• Conformance Rate: {schema_info['conformance_rate'] * 100:.2f}%\n"
            f"• Exact Duplicate Clusters: {report['duplicates']['exact_duplicate_clusters']}\n"
            f"• Near-Duplicate Pairs: {report['duplicates']['near_duplicate_pairs_count']}\n"
            f"• PII Flagged Records: {report['privacy_and_flags']['records_with_privacy_concerns']}\n"
            f"• Full Markdown Report saved: {report_md_path}",
            title="Quality Audit Results",
            border_style="green" if schema_info["invalid_records_count"] == 0 else "yellow",
        )
    )

    return schema_info["invalid_records_count"] == 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and audit a code-mixed dataset.")
    parser.add_argument(
        "--file",
        "-f",
        type=str,
        default="tests/fixtures/synthetic_samples.jsonl",
        help="Path to JSONL/CSV file to validate.",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default="reports",
        help="Directory to save audit reports.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    target_file = Path(args.file)
    if not target_file.is_absolute():
        target_file = project_root / target_file

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = project_root / out_dir

    success = validate_file(target_file, out_dir)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
