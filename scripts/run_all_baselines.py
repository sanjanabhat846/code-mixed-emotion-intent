"""
scripts/run_all_baselines.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━
Orchestrator: runs all four baseline families in sequence and compiles the
master results table (reports/phase4_baseline_results.md).

Usage
-----
    python scripts/run_all_baselines.py
    python scripts/run_all_baselines.py --skip-transformer --skip-llm
    python scripts/run_all_baselines.py --max-train 100 --seeds 42 --epochs 1
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rich.console import Console
from rich.rule import Rule

from baselines.common.result_store import ResultStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_all_baselines")
console = Console()

_SCRIPTS_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run all Phase 4 baselines and compile master results table.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    p.add_argument("--max-train", type=int, default=None,
                   help="Subsample training set across all baselines.")
    p.add_argument("--epochs", type=int, default=None,
                   help="Override epoch count for BiLSTM and transformer.")
    p.add_argument("--device", choices=["cpu", "cuda", "mps"], default=None,
                   help="Device for neural / transformer baselines.")
    p.add_argument("--skip-classical",   action="store_true")
    p.add_argument("--skip-bilstm",      action="store_true")
    p.add_argument("--skip-transformer", action="store_true")
    p.add_argument("--skip-llm",         action="store_true")
    p.add_argument("--llm-max-samples",  type=int, default=200)
    p.add_argument("--llm-provider",     default="gemini")
    return p.parse_args()


def _run(cmd: list[str], label: str) -> int:
    """Run a subprocess, stream output, return returncode."""
    console.print(Rule(f"[bold cyan]{label}"))
    start = time.time()
    result = subprocess.run(cmd, check=False)
    elapsed = time.time() - start
    status_color = "green" if result.returncode == 0 else "red"
    console.print(
        f"[{status_color}]{label} finished in {elapsed:.1f}s "
        f"(exit code {result.returncode})[/{status_color}]"
    )
    return result.returncode


def main() -> None:
    args = parse_args()
    console.rule("[bold magenta]Phase 4 — Run All Baselines")
    overall_start = time.time()
    failures: list[str] = []

    seeds_str = [str(s) for s in args.seeds]

    # ── 1. Classical ──────────────────────────────────────────────────────────
    if not args.skip_classical:
        cmd = [sys.executable, str(_SCRIPTS_DIR / "run_classical_baseline.py"),
               "--seeds", *seeds_str]
        if args.max_train:
            cmd += ["--max-train", str(args.max_train)]
        rc = _run(cmd, "Classical (TF-IDF + LR/SVC)")
        if rc != 0:
            failures.append("classical")

    # ── 2. BiLSTM ─────────────────────────────────────────────────────────────
    if not args.skip_bilstm:
        cmd = [sys.executable, str(_SCRIPTS_DIR / "run_bilstm_baseline.py"),
               "--seeds", *seeds_str]
        if args.max_train:
            cmd += ["--max-train", str(args.max_train)]
        if args.epochs:
            cmd += ["--epochs", str(args.epochs)]
        if args.device:
            cmd += ["--device", args.device]
        rc = _run(cmd, "Neural (fastText + BiLSTM)")
        if rc != 0:
            failures.append("bilstm")

    # ── 3. Transformer ────────────────────────────────────────────────────────
    if not args.skip_transformer:
        cmd = [sys.executable, str(_SCRIPTS_DIR / "run_transformer_baseline.py"),
               "--seeds", *seeds_str]
        if args.max_train:
            cmd += ["--max-train", str(args.max_train)]
        if args.epochs:
            cmd += ["--epochs", str(args.epochs)]
        if args.device:
            cmd += ["--device", args.device]
        rc = _run(cmd, "Transformer (XLM-RoBERTa-base & mBERT)")
        if rc != 0:
            failures.append("transformer")

    # ── 4. LLM ────────────────────────────────────────────────────────────────
    if not args.skip_llm:
        cmd = [sys.executable, str(_SCRIPTS_DIR / "run_llm_baseline.py"),
               "--provider", args.llm_provider,
               "--max-samples", str(args.llm_max_samples),
               "--seed", str(args.seeds[0])]   # single seed for cost control
        rc = _run(cmd, "LLM Zero/Few-Shot")
        if rc != 0:
            failures.append("llm")

    # ── Compile master table ──────────────────────────────────────────────────
    console.rule("[bold green]Compiling master results table")
    store = ResultStore()
    report_path = store.write_master_table()
    console.print(f"[green]Master report: {report_path}[/green]")

    # ── Final summary ─────────────────────────────────────────────────────────
    total_time = time.time() - overall_start
    console.rule("[bold magenta]Done")
    console.print(f"Total time: {total_time:.1f}s")

    if failures:
        console.print(
            f"[red]The following baselines encountered errors: {failures}[/red]\n"
            "Check the logs above for details."
        )
        sys.exit(1)
    else:
        console.print("[bold green]All baselines completed successfully.[/bold green]")


if __name__ == "__main__":
    main()
