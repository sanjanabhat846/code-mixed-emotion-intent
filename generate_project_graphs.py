"""Generate report figures from metrics documented in this project's reports.

Source files:
- reports/phase3_completion_report.md
- reports/phase6_ablation_results.md
- reports/phase6_latency_benchmark.md
- reports/phase6_calibration_report.md

These are report-derived figures, not newly measured experiments.
Run from the project root: python generate_project_graphs.py
"""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("reports/graphs")
OUT.mkdir(parents=True, exist_ok=True)
DPI = 220

# 1. Records by language pair (Phase 3 report)
labels = ["Kannada–English", "Hindi–English"]
records = [3504, 3504]
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(labels, records)
ax.set_title("Interim Dataset Records by Language Pair", pad=14, weight="bold")
ax.set_ylabel("Number of records")
ax.set_ylim(0, 4000)
ax.grid(axis="y", alpha=.25)
for b, v in zip(bars, records):
    ax.text(b.get_x()+b.get_width()/2, v+70, f"{v:,}", ha="center", weight="bold")
fig.tight_layout(); fig.savefig(OUT/"01_dataset_records.png", dpi=DPI); plt.close(fig)

# 2. Tokens by language pair (Phase 3 report)
tokens = [31789, 100844]
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(labels, tokens)
ax.set_title("Processed Token Count by Language Pair", pad=14, weight="bold")
ax.set_ylabel("Number of tokens")
ax.grid(axis="y", alpha=.25)
for b, v in zip(bars, tokens):
    ax.text(b.get_x()+b.get_width()/2, v+max(tokens)*.025, f"{v:,}", ha="center", weight="bold")
fig.tight_layout(); fig.savefig(OUT/"02_token_counts.png", dpi=DPI); plt.close(fig)

# 3. Hindi-English token LID class F1 (Phase 3 report; valid classes)
classes = ["EMOJI", "EN", "HI", "OTHER"]
f1 = [0.9927, 0.7189, 0.8175, 0.9218]
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(classes, f1)
ax.set_title("Hindi–English Token Language Identification: Class F1", pad=14, weight="bold")
ax.set_ylabel("F1 score")
ax.set_ylim(0, 1.08)
ax.grid(axis="y", alpha=.25)
for b, v in zip(bars, f1):
    ax.text(b.get_x()+b.get_width()/2, v+.025, f"{v:.4f}", ha="center", weight="bold")
ax.text(.99, .03, "Overall token accuracy: 79.98%\nEvaluation support: 80,813 aligned tokens",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
        bbox=dict(boxstyle="round,pad=.4", facecolor="white", alpha=.85))
fig.tight_layout(); fig.savefig(OUT/"03_hindi_lid_class_f1.png", dpi=DPI); plt.close(fig)

# 4. Ablation comparison: mean macro-F1 (Phase 6 report)
models = ["Phase 5\nbaseline", "+ DAPT", "+ Data\naugmentation", "Best Model\nv2", "PEFT /\nLoRA", "Distilled\nstudent"]
mean_f1 = [0.598, 0.615, 0.630, 0.649, 0.624, 0.631]
fig, ax = plt.subplots(figsize=(10, 5.5))
bars = ax.bar(models, mean_f1)
ax.set_title("Phase 6 Ablation Study: Mean Macro-F1", pad=14, weight="bold")
ax.set_ylabel("Mean Macro-F1")
ax.set_ylim(0, .75)
ax.grid(axis="y", alpha=.25)
for b, v in zip(bars, mean_f1):
    ax.text(b.get_x()+b.get_width()/2, v+.012, f"{v:.3f}", ha="center", fontsize=9, weight="bold")
fig.tight_layout(); fig.savefig(OUT/"04_ablation_mean_macro_f1.png", dpi=DPI); plt.close(fig)

# 5. Teacher/student latency (Phase 6 benchmark report)
configs = ["Batch 1\nTeacher", "Batch 1\nStudent", "Batch 8\nTeacher", "Batch 8\nStudent"]
latency = [0.57, 0.05, 0.14, 0.04]
fig, ax = plt.subplots(figsize=(8.5, 5))
bars = ax.bar(configs, latency)
ax.set_title("CPU Inference Latency: Teacher vs Student", pad=14, weight="bold")
ax.set_ylabel("p50 latency (ms/sample)")
ax.grid(axis="y", alpha=.25)
for b, v in zip(bars, latency):
    ax.text(b.get_x()+b.get_width()/2, v+.012, f"{v:.2f} ms", ha="center", weight="bold")
ax.text(.98, .95, "Reported speedup: 10.59× (batch 1)\n3.99× (batch 8)", transform=ax.transAxes,
        ha="right", va="top", fontsize=9, bbox=dict(boxstyle="round,pad=.4", facecolor="white", alpha=.85))
fig.tight_layout(); fig.savefig(OUT/"05_teacher_student_latency.png", dpi=DPI); plt.close(fig)

# 6. Calibration ECE before/after (Phase 6 calibration report)
cal_labels = ["Before calibration", "After temperature scaling"]
ece = [0.4959, 0.3069]
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(cal_labels, ece)
ax.set_title("Expected Calibration Error Before and After Scaling", pad=14, weight="bold")
ax.set_ylabel("Expected Calibration Error (ECE)")
ax.set_ylim(0, .6)
ax.grid(axis="y", alpha=.25)
for b, v in zip(bars, ece):
    ax.text(b.get_x()+b.get_width()/2, v+.012, f"{v:.4f}", ha="center", weight="bold")
ax.text(.98, .95, "ECE reduction: 0.1890", transform=ax.transAxes, ha="right", va="top",
        fontsize=9, bbox=dict(boxstyle="round,pad=.4", facecolor="white", alpha=.85))
fig.tight_layout(); fig.savefig(OUT/"06_calibration_ece.png", dpi=DPI); plt.close(fig)

print("Generated 6 project figures in:", OUT.resolve())
for p in sorted(OUT.glob("*.png")):
    print(f" - {p.name}")
print("Note: figures use metrics transcribed from the project's Phase 3 and Phase 6 reports.")
