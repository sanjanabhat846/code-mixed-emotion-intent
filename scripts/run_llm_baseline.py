"""
scripts/run_llm_baseline.py
━━━━━━━━━━━━━━━━━━━━━━━━━━
CLI script: LLM zero-shot / few-shot baseline with cost tracking.

Requires API key in .env:
  GOOGLE_API_KEY=...   (for Gemini)
  OPENAI_API_KEY=...   (for OpenAI)

Usage
-----
    python scripts/run_llm_baseline.py
    python scripts/run_llm_baseline.py --provider gemini --mode few_shot --k 3
    python scripts/run_llm_baseline.py --provider openai --max-samples 50
    python scripts/run_llm_baseline.py --mode zero_shot --max-samples 10 --no-save-results
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from rich.console import Console
from rich.table import Table

from baselines.llm.zero_few_shot import LLMBaseline
from baselines.common.data_loader import BaselineDataLoader, EMOTION_LABELS, INTENT_LABELS, get_emotion_binarizer
from baselines.common.evaluator import Evaluator
from baselines.common.result_store import ResultStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("llm_baseline")
console = Console()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="LLM zero/few-shot baseline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--provider", choices=["gemini", "openai"], default="gemini")
    p.add_argument("--mode", nargs="+",
                   default=["zero_shot", "few_shot"],
                   choices=["zero_shot", "few_shot"])
    p.add_argument("--k", type=int, default=3,
                   help="Few-shot examples per class.")
    p.add_argument("--language-pair", nargs="+",
                   default=["kannada_english", "hindi_english"])
    p.add_argument("--seed", type=int, default=42,
                   help="Single seed for LLM evaluation (cost reasons).")
    p.add_argument("--max-samples", type=int, default=200,
                   help="Max test samples to evaluate (cost cap).")
    p.add_argument("--no-save-results", action="store_true")
    return p.parse_args()


def run_one(
    loader: BaselineDataLoader,
    evaluator: Evaluator,
    store: ResultStore,
    provider: str,
    mode: str,
    k: int,
    language_pair: str,
    seed: int,
    max_samples: int,
    save_results: bool,
) -> tuple[dict, dict]:
    """Run LLM baseline for one (mode × language_pair) combo. Returns (aggregated, cost)."""
    splits = loader.load(language_pair, "emotion", seed=seed)
    X_train, y_em_train = splits["train"]
    X_test,  y_em_test  = splits["test"]

    # Also get intent labels (use same seed split)
    splits_int = loader.load(language_pair, "intent", seed=seed)
    _, y_int_train  = splits_int["train"]
    _, y_int_test   = splits_int["test"]

    model_name = f"llm_{provider}_{mode}"

    baseline = LLMBaseline(provider=provider, mode=mode, k=k, max_samples=max_samples)

    preds, cost_report = baseline.evaluate(
        X_test=X_test,
        y_emotion_test=y_em_test,
        y_intent_test=y_int_test,
        X_train=X_train if mode == "few_shot" else None,
        y_emotion_train=y_em_train if mode == "few_shot" else None,
        y_intent_train=y_int_train if mode == "few_shot" else None,
        label_names_emotion=EMOTION_LABELS,
        label_names_intent=INTENT_LABELS,
        language_pair=language_pair,
    )

    n = min(len(X_test), max_samples) if max_samples is not None else len(X_test)
    y_em_true  = np.asarray(y_em_test)[:n]
    y_int_true = y_int_test[:n]

    # Evaluate emotion
    em_result = evaluator.evaluate(
        y_true=y_em_true,
        y_pred=preds["emotion_pred"],
        task="emotion",
        label_names=EMOTION_LABELS,
        language_pair=language_pair,
        model_name=model_name,
        seed=seed,
    )
    em_agg = evaluator.aggregate([em_result])

    # Evaluate intent
    int_result = evaluator.evaluate(
        y_true=y_int_true,
        y_pred=preds["intent_pred"],
        task="intent",
        label_names=INTENT_LABELS,
        language_pair=language_pair,
        model_name=model_name,
        seed=seed,
    )
    int_agg = evaluator.aggregate([int_result])

    if save_results:
        store.save(em_agg)
        store.save(int_agg)
        store.save_llm_cost_report(cost_report)

    console.print(evaluator.format_summary_row(em_agg))
    console.print(evaluator.format_summary_row(int_agg))

    return [em_agg, int_agg], cost_report


def main() -> None:
    args = parse_args()
    loader    = BaselineDataLoader()
    evaluator = Evaluator()
    store     = ResultStore()
    save_res  = not args.no_save_results

    console.rule("[bold cyan]LLM Zero/Few-Shot Baseline")
    console.print(
        f"[yellow]Provider:[/yellow] {args.provider}  "
        f"[yellow]Modes:[/yellow] {args.mode}  "
        f"[yellow]Max samples:[/yellow] {args.max_samples} per language-pair"
    )

    all_results  = []
    total_costs  = []

    for lp in args.language_pair:
        for mode in args.mode:
            console.print(f"\n[bold]▶ {args.provider} | {mode} | {lp}[/bold]")
            agg_list, cost = run_one(
                loader, evaluator, store,
                provider=args.provider,
                mode=mode,
                k=args.k,
                language_pair=lp,
                seed=args.seed,
                max_samples=args.max_samples,
                save_results=save_res,
            )
            all_results.extend(agg_list)
            total_costs.append(cost)

    if save_res:
        store.write_master_table()

    # Cost summary
    console.rule("[bold yellow]Cost Summary")
    for c in total_costs:
        console.print(
            f"[cyan]{c['mode']} | {c['language_pair']}[/cyan]  "
            f"→  [yellow]${c['estimated_cost_usd']:.4f}[/yellow]  "
            f"({c['n_samples']} samples, "
            f"{c['total_input_tokens']:,} in + {c['total_output_tokens']:,} out tokens)"
        )
    grand_total = sum(c["estimated_cost_usd"] for c in total_costs)
    console.print(f"\n[bold]Grand total estimated cost: [green]${grand_total:.4f}[/green][/bold]")

    # Results table
    table = Table(title="LLM Baseline Summary", show_lines=True)
    table.add_column("Model",         style="cyan")
    table.add_column("Task",          style="magenta")
    table.add_column("Language Pair", style="yellow")
    table.add_column("Macro-F1 ↑",   justify="right")
    table.add_column("Weighted-F1 ↑", justify="right")
    table.add_column("Accuracy ↑",   justify="right")

    for r in all_results:
        table.add_row(
            r["model"], r["task"], r["language_pair"],
            f"{r.get('mean_macro_f1', 0):.4f}",
            f"{r.get('mean_weighted_f1', 0):.4f}",
            f"{r.get('mean_accuracy', 0):.4f}",
        )
    console.print(table)


if __name__ == "__main__":
    main()
