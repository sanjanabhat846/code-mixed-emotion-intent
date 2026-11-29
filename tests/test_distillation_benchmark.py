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


def test_compact_muril_student_2d_and_hf_encoder(tmp_path):
    student = CompactMuRILStudent(num_layers=2, hidden_size=64)
    ids_2d = torch.randint(1, 50, (2, 10))
    mask = torch.ones(2, 10, dtype=torch.long)
    out_2d = student(ids_2d, mask)
    assert out_2d.emotion_logits.shape == (2, 6)

    class MockHFEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(100, 64)
        def forward(self, input_ids, attention_mask):
            class Out:
                pass
            o = Out()
            o.last_hidden_state = self.emb(input_ids)
            return o

    student.encoder = MockHFEncoder()
    student._is_hf_encoder = True
    out_hf = student(ids_2d, mask)
    assert out_hf.lid_logits.shape == (2, 10, 5)

    saved_dir = student.save_pretrained(tmp_path / "student_ckpt")
    assert (saved_dir / "student_state.pt").exists()


def test_latency_benchmark():
    class MiniModel(torch.nn.Module):
        def forward(self, input_ids, attention_mask):
            return input_ids.sum()

    bench = LatencyBenchmark(num_warmup=2, num_runs=5)
    res = bench.benchmark_model(MiniModel(), batch_sizes=[1])
    assert 1 in res
    assert "p50_ms" in res[1]
    assert "throughput_samples_per_sec" in res[1]
