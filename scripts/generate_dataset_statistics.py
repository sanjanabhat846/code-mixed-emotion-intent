"""Dataset Statistical Profiling Script.

Computes class balance, token length metrics, vocabulary size, and code-mixing
proportions across dataset files.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys
import numpy as np

from rich.console import Console
from rich.table import Table

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_collection.dataset_loader import DatasetLoader
from preprocessing.tokenization import CodeMixedTokenizer
from preprocessing.language_identifier import LanguageIdentifier

console = Console()


def generate_statistics(file_path: Path) -> None:
    console.print(f"[bold cyan]Generating Statistics for:[/bold cyan] {file_path}")
    loader = DatasetLoader()
    tokenizer = CodeMixedTokenizer()
    lang_id = LanguageIdentifier()

    try:
        records = loader.load_file(file_path)
    except Exception as e:
        console.print(f"[bold red]Error loading dataset:[/bold red] {e}")
        return

    total_records = len(records)
    if total_records == 0:
        console.print("[yellow]No records to analyze.[/yellow]")
        return

    # 1. Token Length Statistics & Token-Level Language Distribution
    token_lengths = []
    token_tag_counter: Counter[str] = Counter()

    for r in records:
        text = r.get("original_text", "")
        spans = tokenizer.tokenize(text)
        token_lengths.append(len(spans))

        annotated_tags = r.get("token_language_tags", [])
        if annotated_tags:
            for t in annotated_tags:
                token_tag_counter[t.get("tag", "OTHER")] += 1
        else:
            tagged_spans = lang_id.tag_tokens(spans, language_pair_hint=r.get("language_pair"))
            for s in tagged_spans:
                token_tag_counter[s.language_tag] += 1

    token_lengths_arr = np.array(token_lengths)

    # Print Token Length Stats Table
    stats_table = Table(title="Sequence Length Statistics (Tokens per Utterance)")
    stats_table.add_column("Metric", style="cyan")
    stats_table.add_column("Value", style="green")
    stats_table.add_row("Total Messages", str(total_records))
    stats_table.add_row("Total Tokens", str(int(np.sum(token_lengths_arr))))
    stats_table.add_row("Mean Token Length", f"{np.mean(token_lengths_arr):.2f}")
    stats_table.add_row("Median Token Length", f"{np.median(token_lengths_arr):.1f}")
    stats_table.add_row("Min Token Length", str(int(np.min(token_lengths_arr))))
    stats_table.add_row("Max Token Length", str(int(np.max(token_lengths_arr))))
    stats_table.add_row("Std Dev", f"{np.std(token_lengths_arr):.2f}")
    console.print(stats_table)

    # 2. Emotion Class Breakdown Table
    emotion_counter: Counter[str] = Counter()
    for r in records:
        for em in r.get("emotion_labels", []):
            emotion_counter[em] += 1

    em_table = Table(title="Emotion Class Distribution (Multi-Label)")
    em_table.add_column("Emotion Label", style="yellow")
    em_table.add_column("Frequency", style="green")
    em_table.add_column("Prevalence (%)", style="cyan")

    for em, cnt in emotion_counter.most_common():
        pct = (cnt / total_records) * 100
        em_table.add_row(em, str(cnt), f"{pct:.1f}%")
    console.print(em_table)

    # 3. Intent Class Breakdown Table
    intent_counter = Counter(r.get("intent_label", "UNANNOTATED") for r in records)
    int_table = Table(title="Intent Class Distribution (Single-Label)")
    int_table.add_column("Intent Label", style="magenta")
    int_table.add_column("Count", style="green")
    int_table.add_column("Proportion (%)", style="cyan")

    for intent, cnt in intent_counter.most_common():
        pct = (cnt / total_records) * 100
        int_table.add_row(intent, str(cnt), f"{pct:.1f}%")
    console.print(int_table)

    # 4. Token-Level Language Distribution
    tok_table = Table(title="Token-Level Language Tag Distribution")
    tok_table.add_column("Language Tag", style="blue")
    tok_table.add_column("Total Tokens", style="green")
    tok_table.add_column("Share (%)", style="cyan")

    total_tokens = sum(token_tag_counter.values())
    for tag, cnt in token_tag_counter.most_common():
        pct = (cnt / total_tokens) * 100 if total_tokens > 0 else 0.0
        tok_table.add_row(tag, str(cnt), f"{pct:.1f}%")
    console.print(tok_table)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate statistical summary of dataset.")
    parser.add_argument(
        "--file",
        "-f",
        type=str,
        default="tests/fixtures/synthetic_samples.jsonl",
        help="Path to JSONL/CSV dataset file.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    target_file = Path(args.file)
    if not target_file.is_absolute():
        target_file = project_root / target_file

    generate_statistics(target_file)


if __name__ == "__main__":
    main()
