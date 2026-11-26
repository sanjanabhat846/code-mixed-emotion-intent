"""
scripts/run_classical_baseline.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CLI script: TF-IDF character n-gram + LR / LinearSVC baseline.

Runs all combinations of:
  • language pairs  × tasks  × classifiers  × seeds
Saves results to reports/baselines/ and updates the master table.

Usage
-----
    python scripts/run_classical_baseline.py
    python scripts/run_classical_baseline.py --language-pair kannada_english --task emotion
    python scripts/run_classical_baseline.py --seeds 42 123 456 --max-train 500
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# ── make project root importable ──────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from rich.console import Console
from rich.table import Table

from baselines.classical.tfidf_classifier import TFIDFBaseline
from baselines.common.data_loader import BaselineDataLoader, EMOTION_LABELS, INTENT_LABELS
from baselines.common.evaluator import Evaluator
from baselines.common.result_store import ResultStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("classical_baseline")
console = Console()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="TF-IDF char n-gram + LR/SVC baseline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--language-pair", nargs="+",
                   default=["kannada_english", "hindi_english"],
                   help="Language pairs to evaluate.")
    p.add_argument("--task", nargs="+",
                   default=["emotion", "intent"],
                   choices=["emotion", "intent"],
                   help="Tasks to evaluate.")
    p.add_argument("--classifier", nargs="+",
                   default=["logistic_regression", "linear_svc"],
                   choices=["logistic_regression", "linear_svc"])
    p.add_argument("--seeds", nargs="+", type=int,
                   default=[42, 123, 456])
    p.add_argument("--max-train", type=int, default=None,
                   help="Cap training set size (useful for quick smoke tests).")
    p.add_argument("--save-checkpoints", action="store_true",
                   help="Persist pickled pipelines to baselines/checkpoints/classical/.")
    p.add_argument("--no-save-results", action="store_true",
                   help="Skip writing JSON results to disk.")
    return p.parse_args()


def run_one(
    loader: BaselineDataLoader,
    evaluator: Evaluator,
    store: ResultStore,
    language_pair: str,
    task: str,
    clf_name: str,
    seeds: list[int],
    max_train: int | None,
    save_checkpoints: bool,
    save_results: bool,
) -> dict:
    label_names = EMOTION_LABELS if task == "emotion" else INTENT_LABELS
    model_name  = f"tfidf_{clf_name}"

    seed_results = []
    for seed in seeds:
        splits = loader.load(language_pair, task, seed=seed)
        X_train, y_train = splits["train"]
        X_val,   y_val   = splits["val"]
        X_test,  y_test  = splits["test"]

        if max_train and len(X_train) > max_train:
            X_train = X_train[:max_train]
            y_train = y_train[:max_train] if task == "intent" else y_train[:max_train]

        baseline = TFIDFBaseline(clf_name=clf_name)
        baseline.fit(X_train, y_train, task=task, label_names=label_names)
        y_pred = baseline.predict(X_test)

        result = evaluator.evaluate(
            y_true=y_test,
            y_pred=y_pred,
            task=task,
            label_names=label_names,
            language_pair=language_pair,
            model_name=model_name,
            seed=seed,
        )
        result["data_source"] = splits["meta"]["data_source"]
        seed_results.append(result)

        if save_checkpoints:
            ckpt_dir = Path("baselines/checkpoints/classical") / language_pair / task
            baseline.save(ckpt_dir)

    aggregated = evaluator.aggregate(seed_results)

    if save_results:
        store.save(aggregated)

    console.print(evaluator.format_summary_row(aggregated))
    return aggregated


def main() -> None:
    args = parse_args()
    loader    = BaselineDataLoader()
    evaluator = Evaluator()
    store     = ResultStore()
    save_res  = not args.no_save_results

    console.rule("[bold cyan]Classical Baseline — TF-IDF + LR/SVC")

    all_results = []
    for lp in args.language_pair:
        for task in args.task:
            for clf in args.classifier:
                result = run_one(
                    loader, evaluator, store,
                    language_pair=lp,
                    task=task,
                    clf_name=clf,
                    seeds=args.seeds,
                    max_train=args.max_train,
                    save_checkpoints=args.save_checkpoints,
                    save_results=save_res,
                )
                all_results.append(result)

    if save_res:
        store.write_master_table()
        console.print("\n[green]Results saved to reports/baselines/[/green]")

    # Rich summary table
    table = Table(title="Classical Baseline Summary", show_lines=True)
    table.add_column("Model",         style="cyan")
    table.add_column("Task",          style="magenta")
    table.add_column("Language Pair", style="yellow")
    table.add_column("Macro-F1 ↑",   justify="right")
    table.add_column("Weighted-F1 ↑", justify="right")
    table.add_column("Accuracy ↑",   justify="right")

    for r in all_results:
        table.add_row(
            r["model"], r["task"], r["language_pair"],
            f"{r.get('mean_macro_f1', 0):.4f}±{r.get('std_macro_f1', 0):.4f}",
            f"{r.get('mean_weighted_f1', 0):.4f}±{r.get('std_weighted_f1', 0):.4f}",
            f"{r.get('mean_accuracy', 0):.4f}±{r.get('std_accuracy', 0):.4f}",
        )

    console.print(table)


if __name__ == "__main__":
    main()
