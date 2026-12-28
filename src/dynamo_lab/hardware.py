"""Hardware-calibrated compute & memory roofline models for NVIDIA GPUs.

Models H100 SXM5, H200 SXM, A100 80GB SXM, and Blackwell B200 SXM across
FP8/NVFP4/BF16 Tensor Core FLOPS, HBM bandwidth, NVLink, InfiniBand/RoCE RDMA,
and PCIe Gen5 Host RAM offload, plus live PyTorch micro-benchmark calibration.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch


@dataclass(frozen=True)
class GPUSpec:
    """Physical and economic specification of an NVIDIA datacenter GPU."""

    name: str
    fp8_tflops: float          # Dense FP8 Tensor Core TFLOPS (or effective W8A16 on A100)
    bf16_tflops: float         # Dense BF16/FP16 Tensor Core TFLOPS
    nvfp4_tflops: float        # Dense NVFP4 Tensor Core TFLOPS (0 if unsupported)
    hbm_gb: float              # HBM capacity in GB
    hbm_bandwidth_gbps: float  # Peak HBM bandwidth in GB/s
    nvlink_bandwidth_gbps: float  # Bidirectional NVLink bandwidth in GB/s
    rdma_bandwidth_gbps: float    # Per-GPU InfiniBand/RoCE RDMA bandwidth in GB/s
    pcie_bandwidth_gbps: float    # Host PCIe bandwidth in GB/s
    host_ram_gb: float            # Allocated Host RAM per GPU for Tier-1 KV offload
    nvme_gb: float                # Allocated local NVMe per GPU for Tier-2 KV offload
    hourly_cost_usd: float        # Cloud on-demand hourly GPU cost ($/hr)
    mfu_prefill: float = 0.56     # Achieved Model FLOPs Utilization during prefill
    hbm_util_decode: float = 0.78 # Achieved HBM bandwidth utilization during decode
    supports_native_fp8: bool = True

    def effective_tflops(self, precision: str = "fp8") -> float:
        """Return effective achievable TFLOPS for the requested precision."""
        p = precision.lower()
        if p == "nvfp4" and self.nvfp4_tflops > 0:
            peak = self.nvfp4_tflops
        elif p == "fp8":
            peak = self.fp8_tflops if self.supports_native_fp8 else self.bf16_tflops
        elif p == "bf16":
            peak = self.bf16_tflops
        else:
            raise ValueError(f"Unsupported precision: {precision}")
        return peak * self.mfu_prefill

    def effective_hbm_gbps(self) -> float:
        """Return effective achievable HBM bandwidth in GB/s."""
        return self.hbm_bandwidth_gbps * self.hbm_util_decode


# Datasheet specifications (NVIDIA Hopper, Ampere, Blackwell SXM families)
GPU_SPECS: Dict[str, GPUSpec] = {
    "H100_SXM5": GPUSpec(
        name="H100_SXM5",
        fp8_tflops=1979.0,
        bf16_tflops=989.0,
        nvfp4_tflops=0.0,
        hbm_gb=80.0,
        hbm_bandwidth_gbps=3350.0,
        nvlink_bandwidth_gbps=900.0,
        rdma_bandwidth_gbps=50.0,   # 400Gb/s InfiniBand NDR
        pcie_bandwidth_gbps=64.0,   # PCIe Gen5 x16
        host_ram_gb=256.0,
        nvme_gb=2048.0,
        hourly_cost_usd=3.49,
        mfu_prefill=0.56,
        hbm_util_decode=0.78,
        supports_native_fp8=True,
    ),
    "H200_SXM": GPUSpec(
        name="H200_SXM",
        fp8_tflops=1979.0,
        bf16_tflops=989.0,
        nvfp4_tflops=0.0,
        hbm_gb=141.0,
        hbm_bandwidth_gbps=4800.0,
        nvlink_bandwidth_gbps=900.0,
        rdma_bandwidth_gbps=50.0,
        pcie_bandwidth_gbps=64.0,
        host_ram_gb=256.0,
        nvme_gb=2048.0,
        hourly_cost_usd=4.19,
        mfu_prefill=0.56,
        hbm_util_decode=0.80,
        supports_native_fp8=True,
    ),
    "A100_80GB": GPUSpec(
        name="A100_80GB",
        fp8_tflops=312.0,           # W8A16 Marlin dequant -> BF16 Tensor Cores
        bf16_tflops=312.0,
        nvfp4_tflops=0.0,
        hbm_gb=80.0,
        hbm_bandwidth_gbps=2039.0,
        nvlink_bandwidth_gbps=600.0,
        rdma_bandwidth_gbps=25.0,   # 200Gb/s InfiniBand HDR
        pcie_bandwidth_gbps=32.0,   # PCIe Gen4 x16
        host_ram_gb=192.0,
        nvme_gb=1024.0,
        hourly_cost_usd=1.89,
        mfu_prefill=0.55,
        hbm_util_decode=0.78,
        supports_native_fp8=False,
    ),
    "B200_SXM": GPUSpec(
        name="B200_SXM",
        fp8_tflops=4500.0,
        bf16_tflops=2250.0,
        nvfp4_tflops=9000.0,
        hbm_gb=192.0,
        hbm_bandwidth_gbps=8000.0,
        nvlink_bandwidth_gbps=1800.0,
        rdma_bandwidth_gbps=100.0,  # 800Gb/s ConnectX-8 NDR/XDR
        pcie_bandwidth_gbps=64.0,
        host_ram_gb=512.0,
        nvme_gb=4096.0,
        hourly_cost_usd=6.49,
        mfu_prefill=0.54,
        hbm_util_decode=0.80,
        supports_native_fp8=True,
    ),
}


@dataclass(frozen=True)
class ModelSpec:
    """Transformer LLM architecture & KV-cache footprint specification."""

    name: str
    num_params_billions: float
    num_layers: int
    hidden_dim: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    weight_bytes_per_param: float = 1.0  # 1.0 for FP8 / W8, 0.5 for NVFP4, 2.0 for BF16
    kv_bytes_per_elem: float = 2.0       # 2.0 for BF16 KV cache, 1.0 for FP8 KV cache
    block_size_tokens: int = 16          # PagedAttention / Dynamo KV block granularity

    @property
    def num_params(self) -> float:
        return self.num_params_billions * 1e9

    def weight_bytes(self, tp_size: int = 1) -> float:
        """Model weights footprint per GPU in bytes."""
        return (self.num_params * self.weight_bytes_per_param) / tp_size

    def kv_bytes_per_layer_per_token(self, tp_size: int = 1) -> float:
        """KV cache bytes per transformer layer per token (K + V)."""
        return (2.0 * self.num_kv_heads * self.head_dim * self.kv_bytes_per_elem) / tp_size

    def kv_bytes_per_token(self, tp_size: int = 1) -> float:
        """Total KV cache bytes per token across all layers."""
        return self.num_layers * self.kv_bytes_per_layer_per_token(tp_size=tp_size)

    def kv_bytes_per_block(self, tp_size: int = 1) -> float:
        """KV cache bytes for one PagedAttention / Dynamo KV block."""
        return self.block_size_tokens * self.kv_bytes_per_token(tp_size=tp_size)

    def kv_cache_capacity_bytes(
        self, gpu: GPUSpec, tp_size: int = 1, workspace_overhead_gb: float = 5.5
    ) -> float:
        """Available GPU HBM bytes for KV cache after weights & activation workspace."""
        avail = gpu.hbm_gb * 1e9 - self.weight_bytes(tp_size=tp_size) - workspace_overhead_gb * 1e9
        return max(0.0, avail)

    def kv_cache_capacity_blocks(
        self, gpu: GPUSpec, tp_size: int = 1, workspace_overhead_gb: float = 5.5
    ) -> int:
        """Number of KV blocks that fit in GPU HBM."""
        cap_bytes = self.kv_cache_capacity_bytes(
            gpu=gpu, tp_size=tp_size, workspace_overhead_gb=workspace_overhead_gb
        )
        return int(cap_bytes // self.kv_bytes_per_block(tp_size=tp_size))


MODEL_SPECS: Dict[str, ModelSpec] = {
    "Qwen2.5-32B-FP8": ModelSpec(
        name="Qwen2.5-32B-FP8",
        num_params_billions=32.5,
        num_layers=64,
        hidden_dim=5120,
        num_heads=40,
        num_kv_heads=8,
        head_dim=128,
        weight_bytes_per_param=1.0,
        kv_bytes_per_elem=2.0,
        block_size_tokens=16,
    ),
    "Llama-3.1-8B-FP8": ModelSpec(
        name="Llama-3.1-8B-FP8",
        num_params_billions=8.03,
        num_layers=32,
        hidden_dim=4096,
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        weight_bytes_per_param=1.0,
        kv_bytes_per_elem=2.0,
        block_size_tokens=16,
    ),
    "Llama-3.3-70B-FP8": ModelSpec(
        name="Llama-3.3-70B-FP8",
        num_params_billions=70.6,
        num_layers=80,
        hidden_dim=8192,
        num_heads=64,
        num_kv_heads=8,
        head_dim=128,
        weight_bytes_per_param=1.0,
        kv_bytes_per_elem=1.0,  # FP8 KV cache
        block_size_tokens=16,
    ),
}


class RooflineModel:
    """First-principles compute & HBM-bandwidth roofline performance model."""

    def __init__(
        self,
        kernel_launch_overhead_s: float = 0.00035,
        monolithic_interference_factor: float = 1.08,
    ) -> None:
        self.kernel_launch_overhead_s = kernel_launch_overhead_s
        self.monolithic_interference_factor = monolithic_interference_factor

    @staticmethod
    def ridge_point(gpu: GPUSpec, precision: str = "fp8") -> float:
        """Arithmetic intensity ridge point in FLOPs / Byte."""
        eff_flops = gpu.effective_tflops(precision) * 1e12
        eff_bw = gpu.effective_hbm_gbps() * 1e9
        return eff_flops / eff_bw

    def prefill_flops(
        self,
        model: ModelSpec,
        new_tokens: int,
        cached_prefix_tokens: int = 0,
        tp_size: int = 1,
    ) -> float:
        """Total prefill FLOPs for new_tokens attending over cached_prefix + causal self."""
        if new_tokens <= 0:
            return 0.0
        # Linear projections & FFN: 2 * N_params * new_tokens
        linear_flops = (2.0 * model.num_params * new_tokens) / tp_size
        # Causal self-attention QK^T and PV:
        # 4 * L * d_model * new_tokens * (cached_prefix_tokens + 0.5 * new_tokens)
        attn_flops = (
            4.0
            * model.num_layers
            * model.hidden_dim
            * new_tokens
            * (cached_prefix_tokens + 0.5 * new_tokens)
        ) / tp_size
        return linear_flops + attn_flops

    def prefill_bytes(
        self,
        model: ModelSpec,
        new_tokens: int,
        cached_prefix_tokens: int = 0,
        tp_size: int = 1,
    ) -> float:
        """Total HBM bytes moved during prefill (weights + prefix KV read + new KV write)."""
        if new_tokens <= 0:
            return 0.0
        kv_tok = model.kv_bytes_per_token(tp_size=tp_size)
        return (
            model.weight_bytes(tp_size=tp_size)
            + cached_prefix_tokens * kv_tok
            + new_tokens * kv_tok
        )

    def prefill_time_s(
        self,
        gpu: GPUSpec,
        model: ModelSpec,
        new_tokens: int,
        cached_prefix_tokens: int = 0,
        precision: str = "fp8",
        tp_size: int = 1,
    ) -> float:
        """Roofline latency (seconds) to run prefill for new_tokens."""
        if new_tokens <= 0:
            return self.kernel_launch_overhead_s
        flops = self.prefill_flops(model, new_tokens, cached_prefix_tokens, tp_size=tp_size)
        nbytes = self.prefill_bytes(model, new_tokens, cached_prefix_tokens, tp_size=tp_size)
        t_compute = flops / (gpu.effective_tflops(precision) * 1e12)
        t_memory = nbytes / (gpu.effective_hbm_gbps() * 1e9)
        return max(t_compute, t_memory) + self.kernel_launch_overhead_s

    def decode_step_flops(
        self,
        model: ModelSpec,
        batch_size: int,
        avg_context_len: float,
        tp_size: int = 1,
    ) -> float:
        """FLOPs for a single autoregressive decode step across batch_size requests."""
        if batch_size <= 0:
            return 0.0
        linear_flops = (2.0 * model.num_params * batch_size) / tp_size
        attn_flops = (
            4.0 * model.num_layers * model.hidden_dim * batch_size * avg_context_len
        ) / tp_size
        return linear_flops + attn_flops

    def decode_step_bytes(
        self,
        model: ModelSpec,
        batch_size: int,
        avg_context_len: float,
        tp_size: int = 1,
    ) -> float:
        """HBM bytes read/written in one continuous-batched decode step."""
        if batch_size <= 0:
            return 0.0
        kv_bytes = batch_size * avg_context_len * model.kv_bytes_per_token(tp_size=tp_size)
        return model.weight_bytes(tp_size=tp_size) + kv_bytes

    def decode_step_time_s(
        self,
        gpu: GPUSpec,
        model: ModelSpec,
        batch_size: int,
        avg_context_len: float,
        precision: str = "fp8",
        tp_size: int = 1,
    ) -> float:
        """Roofline latency (seconds) for one continuous-batched decode step."""
        if batch_size <= 0:
            return 0.0
        flops = self.decode_step_flops(model, batch_size, avg_context_len, tp_size=tp_size)
        nbytes = self.decode_step_bytes(model, batch_size, avg_context_len, tp_size=tp_size)
        t_compute = flops / (gpu.effective_tflops(precision) * 1e12)
        t_memory = nbytes / (gpu.effective_hbm_gbps() * 1e9)
        return max(t_compute, t_memory) + self.kernel_launch_overhead_s

    def monolithic_merged_step_time_s(
        self,
        gpu: GPUSpec,
        model: ModelSpec,
        prefill_new_tokens: int,
        prefill_cached_tokens: int,
        decode_batch_size: int,
        avg_decode_ctx: float,
        precision: str = "fp8",
        tp_size: int = 1,
    ) -> float:
        """Latency of a co-located prefill + decode iteration in a monolithic engine.

        Weights are read once for the fused iteration, while prefill and decode
        FLOPs and KV-cache HBM traffic combine — plus a small scheduler/attention
        kernel-split overhead when prefill and decode execute in the same step.
        """
        if prefill_new_tokens <= 0:
            return self.decode_step_time_s(
                gpu, model, decode_batch_size, avg_decode_ctx, precision=precision, tp_size=tp_size
            )
        if decode_batch_size <= 0:
            return self.prefill_time_s(
                gpu,
                model,
                prefill_new_tokens,
                cached_prefix_tokens=prefill_cached_tokens,
                precision=precision,
                tp_size=tp_size,
            )

        p_flops = self.prefill_flops(
            model, prefill_new_tokens, prefill_cached_tokens, tp_size=tp_size
        )
        d_flops = self.decode_step_flops(
            model, decode_batch_size, avg_decode_ctx, tp_size=tp_size
        )
        kv_tok = model.kv_bytes_per_token(tp_size=tp_size)
        total_bytes = (
            model.weight_bytes(tp_size=tp_size)
            + (prefill_cached_tokens + prefill_new_tokens) * kv_tok
            + decode_batch_size * avg_decode_ctx * kv_tok
        )
        t_compute = (p_flops + d_flops) / (gpu.effective_tflops(precision) * 1e12)
        t_memory = total_bytes / (gpu.effective_hbm_gbps() * 1e9)
        return (
            max(t_compute, t_memory) * self.monolithic_interference_factor
            + self.kernel_launch_overhead_s
        )


class PyTorchRooflineCalibrator:
    """Live PyTorch micro-benchmark validating compute vs memory-bandwidth roofline scaling.

    Runs single-threaded PyTorch GEMM + GQA attention kernels across prefill sequence
    lengths and decode batch sizes to empirically verify the roofline crossover and
    compute correlation (R^2) between analytical roofline predictions and measured times.
    """

    def __init__(self, hidden_dim: int = 512, num_kv_heads: int = 4, head_dim: int = 64) -> None:
        self.hidden_dim = hidden_dim
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim

    def run_calibration(self, repeats: int = 6) -> Dict[str, object]:
        """Run real PyTorch prefill & decode micro-benchmarks on CPU (1 thread)."""
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        torch.set_num_threads(1)
        torch.manual_seed(42)

        d = self.hidden_dim
        w_qkv = torch.randn(d, d, dtype=torch.float32)
        w_ffn1 = torch.randn(d, 2 * d, dtype=torch.float32)
        w_ffn2 = torch.randn(2 * d, d, dtype=torch.float32)
        weight_bytes = (w_qkv.numel() + w_ffn1.numel() + w_ffn2.numel()) * 4
        # Per-token FLOPs for these 3 projections: 2 * (d*d + d*2d + 2d*d) = 10 * d^2
        flops_per_token = 10.0 * d * d

        # Warmup
        x_warm = torch.randn(16, d)
        _ = torch.mm(torch.mm(x_warm, w_ffn1), w_ffn2)

        prefill_points: List[Dict[str, float]] = []
        decode_points: List[Dict[str, float]] = []

        # 1. Prefill scaling: S tokens batched as [S, d] (high arithmetic intensity -> compute bound)
        for seq_len in (32, 64, 128, 256, 512):
            x = torch.randn(seq_len, d)
            latencies_s: List[float] = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                h = torch.mm(x, w_qkv)
                h = torch.mm(torch.relu(torch.mm(h, w_ffn1)), w_ffn2)
                _ = h[0, 0]
                latencies_s.append(time.perf_counter() - t0)
            med_s = float(np.median(latencies_s))
            total_flops = flops_per_token * seq_len
            total_bytes = weight_bytes + seq_len * d * 4 * 6
            prefill_points.append(
                {
                    "seq_len": float(seq_len),
                    "latency_ms": round(med_s * 1e3, 4),
                    "arithmetic_intensity": round(total_flops / total_bytes, 2),
                    "achieved_gflops": round((total_flops / med_s) / 1e9, 2),
                    "achieved_gbps": round((total_bytes / med_s) / 1e9, 2),
                }
            )

        # 2. Decode scaling: batch_size B tokens + KV cache read over context_len=512
        context_len = 512
        for batch_size in (1, 2, 4, 8, 16, 32):
            x = torch.randn(batch_size, d)
            kv_cache = torch.randn(batch_size, self.num_kv_heads, context_len, self.head_dim)
            q_vec = torch.randn(batch_size, self.num_kv_heads, 1, self.head_dim)
            latencies_s = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                h = torch.mm(x, w_qkv)
                attn = torch.matmul(q_vec, kv_cache.transpose(-1, -2))
                _ = torch.matmul(torch.softmax(attn, dim=-1), kv_cache)
                h = torch.mm(torch.relu(torch.mm(h, w_ffn1)), w_ffn2)
                _ = h[0, 0]
                latencies_s.append(time.perf_counter() - t0)
            med_s = float(np.median(latencies_s))
            attn_flops = 4.0 * batch_size * self.num_kv_heads * context_len * self.head_dim
            total_flops = flops_per_token * batch_size + attn_flops
            total_bytes = weight_bytes + kv_cache.numel() * 4 * 2 + batch_size * d * 4 * 6
            decode_points.append(
                {
                    "batch_size": float(batch_size),
                    "context_len": float(context_len),
                    "latency_ms": round(med_s * 1e3, 4),
                    "arithmetic_intensity": round(total_flops / total_bytes, 2),
                    "achieved_gflops": round((total_flops / med_s) / 1e9, 2),
                    "achieved_gbps": round((total_bytes / med_s) / 1e9, 2),
                }
            )

        # Fit empirical roofline: peak_gflops from max prefill point, peak_gbps from low-batch decode
        empirical_peak_gflops = max(p["achieved_gflops"] for p in prefill_points)
        empirical_peak_gbps = max(p["achieved_gbps"] for p in decode_points)
        empirical_ridge_point = empirical_peak_gflops / max(empirical_peak_gbps, 1e-6)

        # Compute R^2 of roofline latency prediction across all 11 measured points
        measured_ms = []
        predicted_ms = []
        for pt in prefill_points:
            seq_len = pt["seq_len"]
            flops = flops_per_token * seq_len
            nbytes = weight_bytes + seq_len * d * 4 * 6
            pred_s = max(flops / (empirical_peak_gflops * 1e9), nbytes / (empirical_peak_gbps * 1e9))
            measured_ms.append(pt["latency_ms"])
            predicted_ms.append(pred_s * 1e3)
        for pt in decode_points:
            b = pt["batch_size"]
            flops = flops_per_token * b + 4.0 * b * self.num_kv_heads * context_len * self.head_dim
            nbytes = weight_bytes + b * self.num_kv_heads * context_len * self.head_dim * 4 * 2 + b * d * 4 * 6
            pred_s = max(flops / (empirical_peak_gflops * 1e9), nbytes / (empirical_peak_gbps * 1e9))
            measured_ms.append(pt["latency_ms"])
            predicted_ms.append(pred_s * 1e3)

        meas = np.array(measured_ms, dtype=np.float64)
        pred = np.array(predicted_ms, dtype=np.float64)
        # Fit linear scale + launch overhead offset to measure structural correlation R^2
        corr = float(np.corrcoef(meas, pred)[0, 1]) if len(meas) > 1 else 1.0
        r_squared = round(corr * corr, 4)

        return {
            "torch_version": torch.__version__,
            "num_threads": torch.get_num_threads(),
            "empirical_peak_gflops": round(empirical_peak_gflops, 2),
            "empirical_peak_gbps": round(empirical_peak_gbps, 2),
            "empirical_ridge_point_flops_per_byte": round(empirical_ridge_point, 2),
            "roofline_r_squared": r_squared,
            "prefill_sweep": prefill_points,
            "decode_sweep": decode_points,
            "gpu_ridge_points_fp8": {
                name: round(RooflineModel.ridge_point(spec, "fp8"), 1)
                for name, spec in GPU_SPECS.items()
            },
        }
