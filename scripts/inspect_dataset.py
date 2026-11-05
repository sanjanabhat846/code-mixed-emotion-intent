"""Dataset Inspection Utility Script.

Inspects, previews, and summarizes records in a code-mixed dataset file (JSONL/CSV).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from rich.console import Console
from rich.table import Table

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_collection.dataset_loader import DatasetLoader

console = Console()


def inspect_file(file_path: Path, sample_size: int = 5) -> None:
    console.print(f"[bold blue]Inspecting dataset file: {file_path}[/bold blue]")
    loader = DatasetLoader()

    try:
        records = loader.load_file(file_path)
    except Exception as e:
        console.print(f"[bold red]Failed to load file:[/bold red] {e}")
        return

    total = len(records)
    console.print(f"Total Records: [bold green]{total}[/bold green]\n")

    if total == 0:
        console.print("[yellow]Dataset is empty.[/yellow]")
        return

    # Sample preview table
    table = Table(title=f"Sample Preview (First {min(sample_size, total)} records)")
    table.add_column("Message ID", style="cyan", no_wrap=True)
    table.add_column("Language Pair", style="magenta")
    table.add_column("Original Text", style="white", max_width=40)
    table.add_column("Emotions", style="yellow")
    table.add_column("Intent", style="green")
    table.add_column("Synthetic?", style="red")

    for rec in records[:sample_size]:
        emotions = ", ".join(rec.get("emotion_labels", []))
        table.add_row(
            str(rec.get("message_id", "N/A")),
            str(rec.get("language_pair", "N/A")),
            str(rec.get("original_text", "N/A")),
            emotions if emotions else "None",
            str(rec.get("intent_label", "N/A")),
            str(rec.get("is_synthetic", "N/A")),
        )

    console.print(table)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a code-mixed dataset file.")
    parser.add_argument(
        "--file",
        "-f",
        type=str,
        default="tests/fixtures/synthetic_samples.jsonl",
        help="Path to JSONL or CSV dataset file.",
    )
    parser.add_argument(
        "--samples", "-n", type=int, default=5, help="Number of records to sample."
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    target_file = Path(args.file)
    if not target_file.is_absolute():
        target_file = project_root / target_file

    inspect_file(target_file, sample_size=args.samples)


if __name__ == "__main__":
    main()
