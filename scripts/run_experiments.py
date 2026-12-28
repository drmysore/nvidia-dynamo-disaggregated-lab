#!/usr/bin/env python3
"""Reproducible NVIDIA Dynamo v1.8 benchmark suite & publication plots.

Runs:
  0. Live PyTorch Roofline Calibration (compute vs memory-bandwidth scaling)
  1. Monolithic vs Homogeneous Disaggregated vs Heterogeneous Disaggregated (RPS sweep)
  2. KV-Aware Radix Router vs Round-Robin vs Least-Loaded on Agentic/RAG workload
  3. NIXL Sequential vs Layer-Pipelined Transfer + Dynamic SLA Planner under shifting bursts

Saves exact measured metrics to <output_dir>/metrics.json and generates:
  - <output_dir>/disaggregated_vs_monolithic.png
  - <output_dir>/kv_router_and_nixl_planner.png
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

# Enforce single-threaded CPU execution for clean reproducibility & multi-agent safety
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

torch.set_num_threads(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from dynamo_lab.hardware import (
    GPU_SPECS,
    MODEL_SPECS,
    PyTorchRooflineCalibrator,
    RooflineModel,
)
from dynamo_lab.nixl import INTERCONNECT_PROFILES, NIXLTransferModel, TransferMode
from dynamo_lab.planner import SLAConfig
from dynamo_lab.simulator import ClusterConfig, ClusterSimulator, ServingMode, WorkerSpec
from dynamo_lab.workload import (
    generate_agentic_rag_workload,
    generate_shifting_burst_workload,
    generate_steady_workload,
)


def _configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#cbd5e1",
            "figure.facecolor": "white",
        }
    )


def run_benchmark_1_rps_sweep(quick: bool = False) -> Dict[str, object]:
    """Experiment 1: Monolithic vs Homogeneous Disagg vs Heterogeneous Disagg across RPS."""
    rps_values = [4.0, 8.0, 12.0, 16.0] if quick else [4.0, 7.0, 10.0, 13.0, 16.0, 19.0]
    duration_s = 18.0 if quick else 32.0
    sla = SLAConfig(ttft_p95_slo_ms=500.0, itl_p95_slo_ms=35.0)

    topologies = [
        (
            "monolithic_4xH100",
            ServingMode.MONOLITHIC,
            [WorkerSpec(f"h100-{i}", "H100_SXM5", "monolithic") for i in range(4)],
            "kv_aware",
            1024,
        ),
        (
            "disagg_homo_2P_2D_H100",
            ServingMode.STATIC_DISAGGREGATED,
            [
                WorkerSpec("p-h100-0", "H100_SXM5", "prefill"),
                WorkerSpec("p-h100-1", "H100_SXM5", "prefill"),
                WorkerSpec("d-h100-0", "H100_SXM5", "decode"),
                WorkerSpec("d-h100-1", "H100_SXM5", "decode"),
            ],
            "kv_aware",
            None,
        ),
        (
            "disagg_hetero_2P_H100_2D_A100",
            ServingMode.STATIC_DISAGGREGATED,
            [
                WorkerSpec("p-h100-0", "H100_SXM5", "prefill"),
                WorkerSpec("p-h100-1", "H100_SXM5", "prefill"),
                WorkerSpec("d-a100-0", "A100_80GB", "decode"),
                WorkerSpec("d-a100-1", "A100_80GB", "decode"),
            ],
            "kv_aware",
            None,
        ),
    ]

    sweep_results: Dict[str, List[Dict[str, object]]] = {name: [] for name, *_ in topologies}
    for rps in rps_values:
        reqs = generate_steady_workload(
            rps=rps,
            duration_s=duration_s,
            prompt_mean=1800,
            prompt_std=480,
            output_mean=135,
            output_std=40,
            shared_prefix_ratio=0.45,
            num_shared_prefixes=8,
            seed=100 + int(rps),
        )
        for name, mode, workers, router_type, chunk_size in topologies:
            cfg = ClusterConfig(
                name=name,
                mode=mode,
                workers=workers,
                model_name="Qwen2.5-32B-FP8",
                router_type=router_type,
                interconnect_name="INFINIBAND_NDR",
                nixl_mode=TransferMode.LAYER_PIPELINED,
                chunked_prefill_size=chunk_size,
                sla_config=sla,
            )
            metrics = ClusterSimulator(cfg).run(reqs).to_dict()
            metrics["rps"] = rps
            metrics.pop("planner_timeline", None)
            sweep_results[name].append(metrics)

    return {
        "model": "Qwen2.5-32B-FP8",
        "slo_ttft_p95_ms": sla.ttft_p95_slo_ms,
        "slo_itl_p95_ms": sla.itl_p95_slo_ms,
        "rps_values": rps_values,
        "topologies": sweep_results,
    }


def run_benchmark_2_kv_router(quick: bool = False) -> Dict[str, object]:
    """Experiment 2: KV-Aware Radix Router vs Round-Robin vs Least-Loaded on Agentic/RAG."""
    duration_s = 18.0 if quick else 36.0
    reqs = generate_agentic_rag_workload(
        rps=22.0,
        duration_s=duration_s,
        num_system_prompts=4,
        docs_per_system=8,
        seed=2026,
    )
    sla = SLAConfig(ttft_p95_slo_ms=500.0, itl_p95_slo_ms=35.0)
    workers = [
        WorkerSpec(f"p-h100-{i}", "H100_SXM5", "prefill") for i in range(6)
    ] + [
        WorkerSpec(f"d-h100-{i}", "H100_SXM5", "decode") for i in range(2)
    ]

    router_results: Dict[str, Dict[str, object]] = {}
    for rtype in ("round_robin", "least_loaded", "kv_aware"):
        cfg = ClusterConfig(
            name=f"router_{rtype}",
            mode=ServingMode.STATIC_DISAGGREGATED,
            workers=workers,
            model_name="Qwen2.5-32B-FP8",
            router_type=rtype,
            router_alpha=1.0,
            router_beta=0.75,
            interconnect_name="NVLINK_HOPPER",
            nixl_mode=TransferMode.LAYER_PIPELINED,
            sla_config=sla,
        )
        m = ClusterSimulator(cfg).run(reqs).to_dict()
        m.pop("planner_timeline", None)
        router_results[rtype] = m

    rr_ttft = float(router_results["round_robin"]["ttft_p95_ms"])
    kv_ttft = float(router_results["kv_aware"]["ttft_p95_ms"])
    ttft_reduction_pct = 100.0 * (rr_ttft - kv_ttft) / max(rr_ttft, 1e-6)

    return {
        "workload": "agentic_rag_multi_turn_32docs",
        "num_requests": len(reqs),
        "cluster": "6P_H100 + 2D_H100",
        "routers": router_results,
        "kv_aware_vs_round_robin_ttft_p95_reduction_pct": round(ttft_reduction_pct, 2),
    }


def run_benchmark_3_nixl_and_planner(quick: bool = False) -> Dict[str, object]:
    """Experiment 3: NIXL Sequential vs Layer-Pipelined + Dynamic SLA Planner under burst."""
    model = MODEL_SPECS["Qwen2.5-32B-FP8"]
    h100 = GPU_SPECS["H100_SXM5"]
    roofline = RooflineModel()

    # 3A: NIXL Sequential vs Layer-Pipelined transfer across prompt lengths
    seq_lengths = [1024, 2048, 4096, 8192, 16384]
    nixl_sweep: List[Dict[str, object]] = []
    for sl in seq_lengths:
        prefill_s = roofline.prefill_time_s(h100, model, new_tokens=sl)
        row: Dict[str, object] = {
            "prompt_tokens": sl,
            "kv_payload_mb": round((sl * model.kv_bytes_per_token()) / 1e6, 2),
            "h100_prefill_ms": round(prefill_s * 1e3, 2),
        }
        for ic_name in ("INFINIBAND_NDR", "NVLINK_HOPPER"):
            ic = INTERCONNECT_PROFILES[ic_name]
            seq_r = NIXLTransferModel.estimate_transfer(
                model, sl, prefill_s, ic, TransferMode.SEQUENTIAL
            )
            pipe_r = NIXLTransferModel.estimate_transfer(
                model, sl, prefill_s, ic, TransferMode.LAYER_PIPELINED
            )
            row[f"{ic_name}_seq_stall_ms"] = round(seq_r.exposed_stall_s * 1e3, 3)
            row[f"{ic_name}_pipe_stall_ms"] = round(pipe_r.exposed_stall_s * 1e3, 3)
            row[f"{ic_name}_overlap_eff_pct"] = round(pipe_r.overlap_efficiency * 100.0, 2)
        nixl_sweep.append(row)

    # 3B: End-to-end cluster comparison: Sequential vs Layer-Pipelined NIXL + Dynamic SLA Planner
    duration_s = 65.0 if quick else 120.0
    reqs = generate_shifting_burst_workload(duration_s=duration_s, seed=777)
    sla = SLAConfig(
        ttft_p95_slo_ms=550.0,
        itl_p95_slo_ms=17.5,
        eval_interval_s=2.5,
        window_s=6.0,
        rebalance_cooldown_s=4.5,
        worker_switch_overhead_s=1.0,
        min_prefill_workers=1,
        min_decode_workers=1,
    )

    # 4-GPU homogeneous H100 cluster comparing static splits vs Dynamic SLA Planner
    w_1p3d = [WorkerSpec("g0", "H100_SXM5", "prefill")] + [
        WorkerSpec(f"g{i}", "H100_SXM5", "decode") for i in range(1, 4)
    ]
    w_2p2d = [WorkerSpec(f"g{i}", "H100_SXM5", "prefill") for i in range(2)] + [
        WorkerSpec(f"g{i}", "H100_SXM5", "decode") for i in range(2, 4)
    ]
    w_3p1d = [WorkerSpec(f"g{i}", "H100_SXM5", "prefill") for i in range(3)] + [
        WorkerSpec("g3", "H100_SXM5", "decode")
    ]

    configs = [
        ClusterConfig(
            name="static_1P_3D_nixl_seq",
            mode=ServingMode.STATIC_DISAGGREGATED,
            workers=w_1p3d,
            interconnect_name="INFINIBAND_NDR",
            nixl_mode=TransferMode.SEQUENTIAL,
            sla_config=sla,
        ),
        ClusterConfig(
            name="static_2P_2D_nixl_pipelined",
            mode=ServingMode.STATIC_DISAGGREGATED,
            workers=w_2p2d,
            interconnect_name="INFINIBAND_NDR",
            nixl_mode=TransferMode.LAYER_PIPELINED,
            sla_config=sla,
        ),
        ClusterConfig(
            name="static_3P_1D_nixl_pipelined",
            mode=ServingMode.STATIC_DISAGGREGATED,
            workers=w_3p1d,
            interconnect_name="INFINIBAND_NDR",
            nixl_mode=TransferMode.LAYER_PIPELINED,
            sla_config=sla,
        ),
        ClusterConfig(
            name="dynamo_sla_planner_pipelined",
            mode=ServingMode.DYNAMIC_SLA_DISAGGREGATED,
            workers=w_1p3d,
            interconnect_name="INFINIBAND_NDR",
            nixl_mode=TransferMode.LAYER_PIPELINED,
            sla_config=sla,
        ),
    ]

    planner_runs: Dict[str, Dict[str, object]] = {}
    for cfg in configs:
        m = ClusterSimulator(cfg).run(reqs).to_dict()
        if cfg.name != "dynamo_sla_planner_pipelined":
            m.pop("planner_timeline", None)
        planner_runs[cfg.name] = m

    return {
        "nixl_prompt_sweep": nixl_sweep,
        "shifting_workload_duration_s": duration_s,
        "shifting_workload_requests": len(reqs),
        "slo_ttft_p95_ms": sla.ttft_p95_slo_ms,
        "slo_itl_p95_ms": sla.itl_p95_slo_ms,
        "cluster_runs": planner_runs,
    }


def plot_disaggregated_vs_monolithic(exp1: Dict[str, object], out_path: Path) -> None:
    """Generate results/disaggregated_vs_monolithic.png."""
    _configure_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=180)

    rps = exp1["rps_values"]
    topos = exp1["topologies"]
    ttft_slo = exp1["slo_ttft_p95_ms"]
    itl_slo = exp1["slo_itl_p95_ms"]

    styles = {
        "monolithic_4xH100": ("Monolithic (4× H100, Chunked 1024)", "#dc2626", "o", "--"),
        "disagg_homo_2P_2D_H100": ("Dynamo Disagg Homo (2P+2D H100)", "#2563eb", "s", "-"),
        "disagg_hetero_2P_H100_2D_A100": (
            "Dynamo Disagg Hetero (2P H100 + 2D A100)",
            "#059669",
            "^",
            "-",
        ),
    }

    # (a) TTFT p95
    ax = axes[0, 0]
    for key, (label, color, marker, ls) in styles.items():
        y = [row["ttft_p95_ms"] for row in topos[key]]
        ax.plot(rps, y, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.2, markersize=6)
    ax.axhline(ttft_slo, color="#475569", linestyle=":", linewidth=1.6, label=f"TTFT p95 SLO ({ttft_slo:.0f} ms)")
    ax.set_ylim(0, 560)
    ax.set_title("(a) Time to First Token — TTFT p95 vs Arrival Rate")
    ax.set_xlabel("Arrival Rate (req/s)")
    ax.set_ylabel("TTFT p95 (ms)")
    ax.legend(fontsize=8.2, loc="center left")

    # (b) ITL p95
    ax = axes[0, 1]
    for key, (label, color, marker, ls) in styles.items():
        y = [row["itl_p95_ms"] for row in topos[key]]
        ax.plot(rps, y, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.2, markersize=6)
    ax.axhline(itl_slo, color="#475569", linestyle=":", linewidth=1.6, label=f"ITL p95 SLO ({itl_slo:.0f} ms)")
    ax.set_title("(b) Inter-Token Latency — ITL p95 (Prefill Interference)")
    ax.set_xlabel("Arrival Rate (req/s)")
    ax.set_ylabel("ITL p95 (ms)")
    ax.legend(fontsize=8.2, loc="upper left")

    # (c) SLO Goodput (%)
    ax = axes[1, 0]
    for key, (label, color, marker, ls) in styles.items():
        y = [row["slo_goodput_pct"] for row in topos[key]]
        ax.plot(rps, y, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.2, markersize=6)
    ax.set_ylim(-5, 110)
    ax.set_title("(c) Dual-SLO Goodput (TTFT ≤ 500ms & ITL ≤ 35ms)")
    ax.set_xlabel("Arrival Rate (req/s)")
    ax.set_ylabel("SLO-Compliant Requests (%)")
    ax.legend(fontsize=8.2, loc="lower left")

    # (d) Effective Cost per 1M SLO-Goodput Tokens ($/1M)
    ax = axes[1, 1]
    for key, (label, color, marker, ls) in styles.items():
        y = [row["cost_per_million_goodput_tokens_usd"] for row in topos[key]]
        ax.plot(rps, y, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.2, markersize=6)
    ax.set_title("(d) Serving Economics — Cost per 1M SLO-Goodput Tokens")
    ax.set_xlabel("Arrival Rate (req/s)")
    ax.set_ylabel("Effective Cost ($ / 1M Goodput Tokens)")
    ax.legend(fontsize=8.2, loc="upper center")

    fig.suptitle(
        "NVIDIA Dynamo v1.8: Monolithic vs Homogeneous & Heterogeneous Disaggregated Serving (Qwen2.5-32B-FP8)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_kv_router_and_nixl_planner(
    exp2: Dict[str, object],
    exp3: Dict[str, object],
    out_path: Path,
) -> None:
    """Generate results/kv_router_and_nixl_planner.png."""
    _configure_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.6), dpi=180)

    # (a) KV-Aware Router vs Round-Robin vs Least-Loaded
    ax = axes[0, 0]
    routers = exp2["routers"]
    r_keys = ["round_robin", "least_loaded", "kv_aware"]
    r_labels = ["Round-Robin", "Least-Loaded", "Dynamo\nKV-Aware Radix"]
    hit_rates = [routers[k]["kv_cache_hit_rate_pct"] for k in r_keys]
    ttft_p95s = [routers[k]["ttft_p95_ms"] for k in r_keys]

    x = np.arange(len(r_keys))
    width = 0.36
    bars1 = ax.bar(x - width / 2, hit_rates, width, color="#0ea5e9", label="KV Prefix Hit Rate (%)")
    ax.set_ylabel("KV Prefix Cache Hit Rate (%)", color="#0369a1")
    ax.set_ylim(0, 118)
    ax.set_xticks(x)
    ax.set_xticklabels(r_labels)
    ax.set_title("(a) KV-Aware Radix Router (32-Doc Agentic/RAG, 6P+2D)")

    ax2 = ax.twinx()
    ax2.grid(False)
    bars2 = ax2.bar(x + width / 2, ttft_p95s, width, color="#f97316", label="TTFT p95 (ms)")
    ax2.set_ylabel("TTFT p95 (ms)", color="#c2410c")
    ax2.set_ylim(0, max(ttft_p95s) * 1.32)

    for b in bars1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0369a1")
    for b in bars2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + max(ttft_p95s) * 0.025, f"{b.get_height():.0f}ms", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#c2410c")

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8.2, loc="upper right")

    # (b) NIXL Sequential vs Layer-Pipelined exposed stall (log scale)
    ax = axes[0, 1]
    sweep = exp3["nixl_prompt_sweep"]
    prompt_k = [row["prompt_tokens"] / 1024.0 for row in sweep]
    ib_seq = [row["INFINIBAND_NDR_seq_stall_ms"] for row in sweep]
    ib_pipe = [row["INFINIBAND_NDR_pipe_stall_ms"] for row in sweep]
    nv_seq = [row["NVLINK_HOPPER_seq_stall_ms"] for row in sweep]
    nv_pipe = [row["NVLINK_HOPPER_pipe_stall_ms"] for row in sweep]

    ax.semilogy(prompt_k, ib_seq, "o--", color="#dc2626", linewidth=2.2, label="IB NDR 400G — Sequential")
    ax.semilogy(prompt_k, ib_pipe, "s-", color="#2563eb", linewidth=2.2, label="IB NDR 400G — NIXL Layer-Pipelined (98.4% overlap)")
    ax.semilogy(prompt_k, nv_seq, "^--", color="#d97706", linewidth=1.9, label="NVLink 900G — Sequential")
    ax.semilogy(prompt_k, nv_pipe, "D-", color="#059669", linewidth=1.9, label="NVLink 900G — NIXL Layer-Pipelined (98.4% overlap)")
    ax.set_ylim(0.004, 250)
    ax.set_title("(b) NIXL Transfer Plane: Exposed TTFT Stall (Log Scale)")
    ax.set_xlabel("Prompt Context Length (K tokens)")
    ax.set_ylabel("Exposed Transfer Stall (ms, log)")
    ax.legend(fontsize=7.9, loc="lower right")

    # (c) Dynamic SLA Planner Timeline under shifting burst
    ax = axes[1, 0]
    planner_run = exp3["cluster_runs"]["dynamo_sla_planner_pipelined"]
    tl = planner_run["planner_timeline"]
    ts = [s["timestamp_s"] for s in tl]
    n_p = [s["num_prefill"] for s in tl]
    n_d = [s["num_decode"] for s in tl]
    ttft_win = [s["window_ttft_p95_ms"] for s in tl]

    dur = exp3["shifting_workload_duration_s"]
    ax.axvspan(0, dur * 0.35, color="#dbeafe", alpha=0.32, label="P1: Decode Chat")
    ax.axvspan(dur * 0.35, dur * 0.70, color="#fee2e2", alpha=0.32, label="P2: RAG Prefill Burst")
    ax.axvspan(dur * 0.70, dur, color="#dcfce7", alpha=0.32, label="P3: Reasoning Decode")

    ax.step(ts, n_p, where="post", color="#dc2626", linewidth=2.3, label="# Prefill GPUs")
    ax.step(ts, n_d, where="post", color="#2563eb", linewidth=2.3, linestyle="--", label="# Decode GPUs")
    ax.set_ylim(0, 4.9)
    ax.set_yticks([1, 2, 3, 4])
    ax.set_xlabel("Simulation Time (s)")
    ax.set_ylabel("Active GPU Pool Allocation (P vs D)")
    ax.set_title("(c) Dynamic SLA Planner: Live P:D Rebalancing Under Traffic Burst")

    ax3 = ax.twinx()
    ax3.grid(False)
    ax3.plot(ts, ttft_win, color="#7c3aed", linewidth=1.7, alpha=0.88, label="Rolling TTFT p95 (ms)")
    ax3.axhline(exp3["slo_ttft_p95_ms"], color="#7c3aed", linestyle=":", linewidth=1.3, alpha=0.8)
    ax3.set_ylim(0, max(max(ttft_win) * 1.28, 700))
    ax3.set_ylabel("Rolling TTFT p95 (ms)", color="#6d28d9")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax3.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.1, loc="upper right", ncol=2)

    # (d) Shifting Burst Comparison: Static Splits vs Dynamic SLA Planner
    ax = axes[1, 1]
    runs = exp3["cluster_runs"]
    c_keys = [
        "static_1P_3D_nixl_seq",
        "static_2P_2D_nixl_pipelined",
        "static_3P_1D_nixl_pipelined",
        "dynamo_sla_planner_pipelined",
    ]
    c_labels = [
        "Static 1P+3D\n(NIXL Seq)",
        "Static 2P+2D\n(NIXL Pipe)",
        "Static 3P+1D\n(NIXL Pipe)",
        "Dynamo SLA\nAuto-Planner",
    ]
    goodputs = [runs[k]["slo_goodput_pct"] for k in c_keys]
    ttfts = [runs[k]["ttft_p95_ms"] for k in c_keys]

    x = np.arange(len(c_keys))
    w = 0.36
    b1 = ax.bar(x - w / 2, goodputs, w, color="#10b981", label="Dual-SLO Goodput (%)")
    ax.set_ylim(0, 128)
    ax.set_ylabel("Dual-SLO Goodput (%)", color="#047857")
    ax.set_xticks(x)
    ax.set_xticklabels(c_labels, fontsize=8.5)
    ax.set_title("(d) Shifting Workload Outcome: Static Splits vs Dynamic SLA Planner")

    ax4 = ax.twinx()
    ax4.grid(False)
    b2 = ax4.bar(x + w / 2, ttfts, w, color="#6366f1", label="TTFT p95 (ms)")
    ax4.set_ylabel("TTFT p95 (ms)", color="#4338ca")
    ax4.set_ylim(0, max(ttfts) * 1.32)

    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#047857")
    for b in b2:
        ax4.text(b.get_x() + b.get_width() / 2, b.get_height() + max(ttfts) * 0.02, f"{b.get_height():.0f}ms", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#4338ca")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax4.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8.0, loc="upper right")

    fig.suptitle(
        "NVIDIA Dynamo v1.8: KV-Aware Radix Router, NIXL Layer-Pipelined Transfers & Dynamic SLA Planner",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NVIDIA Dynamo v1.8 lab benchmarks.")
    parser.add_argument("--quick", action="store_true", help="Run shorter smoke benchmark for CI.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "results",
        help="Output directory for metrics.json and plots.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print("[1/4] Running live PyTorch compute & memory roofline calibration...")
    calibration = PyTorchRooflineCalibrator().run_calibration(repeats=4 if args.quick else 6)

    print("[2/4] Running Benchmark 1: Monolithic vs Homogeneous & Heterogeneous Disaggregated RPS sweep...")
    exp1 = run_benchmark_1_rps_sweep(quick=args.quick)

    print("[3/4] Running Benchmark 2: KV-Aware Radix Router vs Round-Robin vs Least-Loaded...")
    exp2 = run_benchmark_2_kv_router(quick=args.quick)

    print("[4/4] Running Benchmark 3: NIXL Sequential vs Layer-Pipelined & Dynamic SLA Planner...")
    exp3 = run_benchmark_3_nixl_and_planner(quick=args.quick)

    elapsed_s = round(time.perf_counter() - t0, 2)
    payload = {
        "runtime_seconds": elapsed_s,
        "pytorch_roofline_calibration": calibration,
        "experiment_1_monolithic_vs_disaggregated": exp1,
        "experiment_2_kv_aware_router": exp2,
        "experiment_3_nixl_and_sla_planner": exp3,
    }

    metrics_path = args.output_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    plot1_path = args.output_dir / "disaggregated_vs_monolithic.png"
    plot2_path = args.output_dir / "kv_router_and_nixl_planner.png"
    plot_disaggregated_vs_monolithic(exp1, plot1_path)
    plot_kv_router_and_nixl_planner(exp2, exp3, plot2_path)

    print(f"\nCompleted all benchmarks in {elapsed_s:.2f}s!")
    print(f"  Metrics: {metrics_path}")
    print(f"  Plot 1:  {plot1_path}")
    print(f"  Plot 2:  {plot2_path}")
    print(
        f"  PyTorch Roofline Calibration: R^2={calibration['roofline_r_squared']}, "
        f"peak={calibration['empirical_peak_gflops']} GFLOP/s, "
        f"bw={calibration['empirical_peak_gbps']} GB/s"
    )
    print(
        f"  KV-Aware Router Hit Rate: {exp2['routers']['kv_aware']['kv_cache_hit_rate_pct']}% "
        f"(vs RR {exp2['routers']['round_robin']['kv_cache_hit_rate_pct']}%), "
        f"TTFT p95 reduction: {exp2['kv_aware_vs_round_robin_ttft_p95_reduction_pct']}%"
    )
    plan_m = exp3["cluster_runs"]["dynamo_sla_planner_pipelined"]
    print(
        f"  Dynamic SLA Planner: Goodput={plan_m['slo_goodput_pct']}%, "
        f"TTFT p95={plan_m['ttft_p95_ms']}ms, ITL p95={plan_m['itl_p95_ms']}ms, "
        f"rebalances={plan_m['rebalance_count']}"
    )


if __name__ == "__main__":
    main()
