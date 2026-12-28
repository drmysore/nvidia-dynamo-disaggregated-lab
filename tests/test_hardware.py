"""Unit tests for hardware roofline models and live PyTorch calibration."""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"

import pytest
import torch

from dynamo_lab.hardware import (
    GPU_SPECS,
    MODEL_SPECS,
    PyTorchRooflineCalibrator,
    RooflineModel,
)


def test_gpu_specs_and_ridge_points() -> None:
    for name in ("H100_SXM5", "H200_SXM", "A100_80GB", "B200_SXM"):
        assert name in GPU_SPECS
        spec = GPU_SPECS[name]
        rp = RooflineModel.ridge_point(spec, "fp8")
        assert rp > 50.0
    # Blackwell B200 NVFP4 delivers higher effective TFLOPS than FP8
    b200 = GPU_SPECS["B200_SXM"]
    assert b200.effective_tflops("nvfp4") > b200.effective_tflops("fp8")
    # Heterogeneous economic property: A100 is cheaper/hr than H100 while slower in prefill
    assert GPU_SPECS["A100_80GB"].hourly_cost_usd < GPU_SPECS["H100_SXM5"].hourly_cost_usd
    assert GPU_SPECS["A100_80GB"].effective_tflops("fp8") < GPU_SPECS["H100_SXM5"].effective_tflops("fp8")


def test_prefill_and_decode_roofline_monotonicity() -> None:
    roof = RooflineModel()
    h100 = GPU_SPECS["H100_SXM5"]
    a100 = GPU_SPECS["A100_80GB"]
    b200 = GPU_SPECS["B200_SXM"]
    model = MODEL_SPECS["Qwen2.5-32B-FP8"]

    # Longer prompt -> longer prefill latency
    t_512 = roof.prefill_time_s(h100, model, new_tokens=512)
    t_2048 = roof.prefill_time_s(h100, model, new_tokens=2048)
    assert t_2048 > t_512 > 0.0

    # Prefix caching strictly reduces prefill latency
    t_cached = roof.prefill_time_s(h100, model, new_tokens=512, cached_prefix_tokens=1536)
    assert t_cached < t_2048

    # Hardware speed ordering for FP8 prefill: B200 < H100 < A100 latency
    t_b200 = roof.prefill_time_s(b200, model, new_tokens=2048)
    t_a100 = roof.prefill_time_s(a100, model, new_tokens=2048)
    assert t_b200 < t_2048 < t_a100

    # Larger decode batch -> higher step latency, and monolithic merged step > pure decode
    d_b4 = roof.decode_step_time_s(h100, model, batch_size=4, avg_context_len=2048)
    d_b32 = roof.decode_step_time_s(h100, model, batch_size=32, avg_context_len=2048)
    assert d_b32 > d_b4 > 0.0

    merged = roof.monolithic_merged_step_time_s(
        h100, model, prefill_new_tokens=1024, prefill_cached_tokens=0, decode_batch_size=8, avg_decode_ctx=2048
    )
    pure_d = roof.decode_step_time_s(h100, model, batch_size=8, avg_context_len=2048)
    assert merged > pure_d * 2.0


def test_kv_capacity_positive_on_80gb_gpus() -> None:
    model = MODEL_SPECS["Qwen2.5-32B-FP8"]
    for gpu_name in ("A100_80GB", "H100_SXM5", "H200_SXM", "B200_SXM"):
        blocks = model.kv_cache_capacity_blocks(GPU_SPECS[gpu_name])
        assert blocks > 5000


def test_pytorch_roofline_calibrator() -> None:
    torch.set_num_threads(1)
    cal = PyTorchRooflineCalibrator(hidden_dim=256, num_kv_heads=4, head_dim=32)
    res = cal.run_calibration(repeats=2)
    assert res["num_threads"] == 1
    assert res["empirical_peak_gflops"] > 0.0
    assert res["empirical_peak_gbps"] > 0.0
    assert 0.5 <= res["roofline_r_squared"] <= 1.0
    assert len(res["prefill_sweep"]) == 5
    assert len(res["decode_sweep"]) == 6
