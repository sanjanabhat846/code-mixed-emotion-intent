"""
advanced/distillation/benchmark.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CPU latency and throughput benchmarking for Teacher vs Student models.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)


class LatencyBenchmark:
    """Profiles latency distributions (p50, p95, p99) and throughput on CPU."""

    def __init__(self, num_warmup: int = 20, num_runs: int = 100) -> None:
        self.num_warmup = num_warmup
        self.num_runs = num_runs

    def benchmark_model(
        self,
        model: torch.nn.Module,
        batch_sizes: list[int] = [1, 8, 32],
        seq_length: int = 128,
    ) -> dict[int, dict[str, float]]:
        model.eval()
        results: dict[int, dict[str, float]] = {}

        for bsz in batch_sizes:
            dummy_ids = torch.randint(1, 100, (bsz, seq_length))
            dummy_mask = torch.ones((bsz, seq_length), dtype=torch.long)

            # Warmup
            with torch.no_grad():
                for _ in range(self.num_warmup):
                    _ = model(input_ids=dummy_ids, attention_mask=dummy_mask)

            latencies = []
            with torch.no_grad():
                for _ in range(self.num_runs):
                    t0 = time.perf_counter()
                    _ = model(input_ids=dummy_ids, attention_mask=dummy_mask)
                    t1 = time.perf_counter()
                    latencies.append((t1 - t0) * 1000.0)  # ms per batch

            latencies_np = np.array(latencies)
            per_sample_latencies = latencies_np / bsz

            results[bsz] = {
                "p50_ms": float(np.percentile(per_sample_latencies, 50)),
                "p95_ms": float(np.percentile(per_sample_latencies, 95)),
                "p99_ms": float(np.percentile(per_sample_latencies, 99)),
                "mean_ms": float(np.mean(per_sample_latencies)),
                "throughput_samples_per_sec": float(1000.0 / np.mean(per_sample_latencies)),
            }

        return results

    def compare_teacher_student(
        self,
        teacher: torch.nn.Module,
        student: torch.nn.Module,
        batch_sizes: list[int] = [1, 8, 32],
    ) -> dict[str, Any]:
        t_res = self.benchmark_model(teacher, batch_sizes)
        s_res = self.benchmark_model(student, batch_sizes)

        speedups = {
            bsz: t_res[bsz]["p50_ms"] / max(s_res[bsz]["p50_ms"], 1e-4)
            for bsz in batch_sizes
        }

        return {
            "teacher": t_res,
            "student": s_res,
            "speedup_p50": speedups,
        }
