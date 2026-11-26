"""
baselines/common/result_store.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Serialises baseline evaluation results to:
  • JSON files in reports/baselines/ (machine-readable, full provenance)
  • Markdown tables in reports/baselines/ (human-readable)
  • A master reports/phase4_baseline_results.md (auto-updated summary)

Usage
-----
    from baselines.common.result_store import ResultStore
    store = ResultStore()
    store.save(aggregated_results)        # list of dicts from Evaluator.aggregate()
    store.write_master_table(all_results) # overwrites phase4_baseline_results.md
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ─── Paths ────────────────────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_RESULTS_DIR  = _PROJECT_ROOT / "reports" / "baselines"
_MASTER_REPORT = _PROJECT_ROOT / "reports" / "phase4_baseline_results.md"


class ResultStore:
    """Persist and retrieve baseline evaluation results."""

    def __init__(self, results_dir: Path | None = None) -> None:
        self.results_dir = results_dir or _RESULTS_DIR
        self.results_dir.mkdir(parents=True, exist_ok=True)

    # ── Public API ────────────────────────────────────────────────────────────

    def save(
        self,
        aggregated: dict[str, Any],
        *,
        overwrite: bool = True,
    ) -> Path:
        """
        Save a single aggregated result dict to a JSON file.

        File is named: ``{model}__{task}__{language_pair}.json``
        """
        fname = (
            f"{aggregated['model']}__{aggregated['task']}"
            f"__{aggregated['language_pair']}.json"
        )
        path = self.results_dir / fname
        payload = {
            "saved_at": datetime.utcnow().isoformat(),
            **aggregated,
        }
        mode = "w" if overwrite else "x"
        with path.open(mode, encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        logger.info("Saved results to %s", path)
        return path

    def save_many(self, aggregated_results: list[dict[str, Any]]) -> list[Path]:
        """Save a list of aggregated results, return list of written paths."""
        return [self.save(r) for r in aggregated_results]

    def load_all(self) -> list[dict[str, Any]]:
        """Load all JSON result files from the results directory."""
        results = []
        for p in sorted(self.results_dir.glob("*.json")):
            with p.open("r", encoding="utf-8") as f:
                results.append(json.load(f))
        return results

    def write_master_table(
        self,
        aggregated_results: list[dict[str, Any]] | None = None,
    ) -> Path:
        """
        Write (or overwrite) the master Phase 4 results Markdown report.

        If ``aggregated_results`` is None, all JSON files in results_dir are loaded.
        """
        if aggregated_results is None:
            aggregated_results = self.load_all()

        content = self._render_report(aggregated_results)
        _MASTER_REPORT.parent.mkdir(parents=True, exist_ok=True)
        _MASTER_REPORT.write_text(content, encoding="utf-8")
        logger.info("Master report written to %s", _MASTER_REPORT)
        return _MASTER_REPORT

    def save_llm_cost_report(self, cost_data: dict[str, Any]) -> Path:
        """Save the LLM baseline cost report as a JSON file."""
        path = self.results_dir / "llm_cost_report.json"
        cost_data["saved_at"] = datetime.utcnow().isoformat()
        with path.open("w", encoding="utf-8") as f:
            json.dump(cost_data, f, indent=2, ensure_ascii=False)
        logger.info("LLM cost report saved to %s", path)
        return path

    # ── Rendering ─────────────────────────────────────────────────────────────

    @staticmethod
    def _render_report(results: list[dict[str, Any]]) -> str:
        ts = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")

        lines: list[str] = [
            "# Phase 4: Baseline Results",
            "",
            f"**Generated:** {ts}  ",
            "**Project:** Indian Code-Mixed Emotion & Intent Detection  ",
            "**Language Pairs:** Kannada-English, Hindi-English  ",
            "**Seeds:** 3 (mean ± std reported)  ",
            "",
            "> [!NOTE]",
            "> Rows marked `[SCAFFOLD]` used synthetic scaffold data.",
            "> Replace with real processed data before reporting final numbers.",
            "",
        ]

        # Group by task
        for task in ("emotion", "intent"):
            task_results = [r for r in results if r.get("task") == task]
            if not task_results:
                continue

            task_label = "Emotion (multi-label)" if task == "emotion" else "Intent (single-label)"
            lines += [f"## {task_label}", ""]
            lines += [
                "| Model | Language Pair | Macro-F1 (↑) | Weighted-F1 (↑) | Accuracy (↑) | Seeds |",
                "|---|---|---|---|---|---|",
            ]

            for r in sorted(task_results, key=lambda x: (x.get("language_pair",""), x.get("model",""))):
                mf1 = f"{r.get('mean_macro_f1', 0):.4f} ± {r.get('std_macro_f1', 0):.4f}"
                wf1 = f"{r.get('mean_weighted_f1', 0):.4f} ± {r.get('std_weighted_f1', 0):.4f}"
                acc = f"{r.get('mean_accuracy', 0):.4f} ± {r.get('std_accuracy', 0):.4f}"
                n   = r.get("n_seeds", "?")
                scaf = " `[SCAFFOLD]`" if any(
                    s.get("data_source", "").startswith("synthetic")
                    for s in r.get("seed_results", [{}])
                ) else ""
                lines.append(
                    f"| {r.get('model','?')}{scaf} | {r.get('language_pair','?')} "
                    f"| {mf1} | {wf1} | {acc} | {n} |"
                )
            lines.append("")

            # Per-class F1 breakdown
            for r in task_results:
                per_class = r.get("per_class_f1", {})
                if not per_class:
                    continue
                lp  = r.get("language_pair", "")
                mdl = r.get("model", "")
                lines += [
                    f"<details><summary>Per-class F1: {mdl} | {lp}</summary>",
                    "",
                    "| Label | Mean F1 | Std |",
                    "|---|---|---|",
                ]
                for lbl, stats in per_class.items():
                    if isinstance(stats, dict):
                        lines.append(
                            f"| {lbl} | {stats.get('mean', 0):.4f} | {stats.get('std', 0):.4f} |"
                        )
                    else:
                        lines.append(f"| {lbl} | {stats:.4f} | — |")
                lines += ["", "</details>", ""]

        if not results:
            lines += [
                "*(No results yet — run baselines first.)*",
                "",
            ]

        lines += [
            "---",
            "",
            "## Reproduction",
            "",
            "```bash",
            "# Classical (fastest)",
            "python scripts/run_classical_baseline.py --seeds 42 123 456",
            "",
            "# BiLSTM",
            "python scripts/run_bilstm_baseline.py --seeds 42 123 456",
            "",
            "# Transformer",
            "python scripts/run_transformer_baseline.py --model xlm-roberta-base mbert --seeds 42 123 456",
            "",
            "# LLM zero/few-shot (requires API key in .env)",
            "python scripts/run_llm_baseline.py --mode few_shot --k 3",
            "",
            "# All at once",
            "python scripts/run_all_baselines.py",
            "```",
        ]
        return "\n".join(lines) + "\n"
