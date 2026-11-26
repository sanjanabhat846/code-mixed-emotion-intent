"""
tests/test_distillation_benchmark.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Unit tests for 4-layer student model, distillation loss, and latency benchmarking.
"""

from __future__ import annotations

import pytest
import torch

from advanced.distillation.benchmark import LatencyBenchmark
from advanced.distillation.distiller import distillation_loss_kl
from advanced.distillation.student_model import CompactMuRILStudent


def test_distillation_loss_kl():
    s_logits = torch.randn(4, 6, requires_grad=True)
    t_logits = torch.randn(4, 6)
    loss = distillation_loss_kl(s_logits, t_logits, temperature=3.0)
    assert loss.dim() == 0
    assert loss.item() >= 0
    loss.backward()
    assert s_logits.grad is not None


def test_compact_muril_student_forward():
    student = CompactMuRILStudent(num_layers=4, hidden_size=64)
    input_ids = torch.randn(2, 16, 64)  # 3d test input for dummy encoder
    mask = torch.ones(2, 16, dtype=torch.long)

    out = student(input_ids, mask)
    assert out.emotion_logits.shape == (2, 6)
    assert out.intent_logits.shape == (2, 6)
    assert out.lid_logits.shape == (2, 16, 5)


def test_latency_benchmark():
    class MiniModel(torch.nn.Module):
        def forward(self, input_ids, attention_mask):
            return input_ids.sum()

    bench = LatencyBenchmark(num_warmup=2, num_runs=5)
    res = bench.benchmark_model(MiniModel(), batch_sizes=[1])
    assert 1 in res
    assert "p50_ms" in res[1]
    assert "throughput_samples_per_sec" in res[1]
