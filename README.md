# NVIDIA Dynamo v1.8 Architecture Lab: Disaggregated Prefill/Decode, KV-Aware Radix Router, NIXL Transfer Plane & Dynamic SLA Planner

[![CI](https://github.com/drmysore/nvidia-dynamo-disaggregated-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/drmysore/nvidia-dynamo-disaggregated-lab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![PyTorch Calibrated](https://img.shields.io/badge/Roofline-PyTorch%20Calibrated%20(R%C2%B2%3D0.9908)-ee4c2c.svg)](results/metrics.json)

A hardware-calibrated distributed LLM serving simulator, orchestration lab, and production Kubernetes deployment kit faithful to **NVIDIA Dynamo (`ai-dynamo/dynamo`, v1.8)** — modeling disaggregated prefill/decode pools (homogeneous & heterogeneous), global radix-tree KV-cache-aware routing, layer-wise pipelined **NIXL** zero-copy KV transfers + 3-tier KV offload, and closed-loop **Dynamic SLA Planning**.

Repository: <https://github.com/drmysore/nvidia-dynamo-disaggregated-lab>

---

## Architecture Overview

```text
                       Incoming Multi-Turn / RAG / Reasoning Requests
                                             │
                                             ▼
                 ┌───────────────────────────────────────────────────────┐
                 │        NVIDIA Dynamo Frontend & KV-Aware Router       │
                 │  Score(w, r) = α · UnmatchedTokens(w, r) + β · Load(w)│
                 │       ▲  Global Radix-Tree KV Block Hash Index        │
                 └───────┼───────────────────────────────────────────────┘
                         │ KVEventPublisher (insert / evict block hashes)
         ┌───────────────┴───────────────┐                   ┌──────────────────────────┐
         │   Prefill Pool (Compute-Opt)  │   NIXL Zero-Copy  │  Decode Pool (BW-Opt)    │
         │   e.g., H100 SXM5 / B200      │  Layer-Pipelined  │  e.g., H100 / A100 80GB  │
         │   • Tensor Core saturated     │ ════════════════► │  • HBM BW continuous     │
         │   • 3-Tier KV Offload:        │  NVLink / IB NDR  │    batching (zero P-stall)│
         │     HBM → Host RAM → NVMe     │  (98.4% overlap)  │  • Smooth ITL SLO        │
         └───────────────▲───────────────┘                   └────────────▲─────────────┘
                         │          Dynamic SLA Planner (Closed Loop)     │
                         └──── Monitors p95 TTFT & ITL → Warm P↔D Swap ───┘
```

### Key Subsystems

| Module | File | Description |
|---|---|---|
| **Hardware & Roofline Model** | `src/dynamo_lab/hardware.py` | FP8 / NVFP4 / BF16 Tensor Core & HBM roofline models for **H100 SXM5**, **H200 SXM**, **A100 80GB**, and **Blackwell B200**, validated against live PyTorch GEMM + GQA attention micro-benchmarks (`R² = 0.9908`). |
| **KV-Aware Radix Router** | `src/dynamo_lab/router.py` | Global chained-hash radix-tree KV block index (`GlobalRadixKVIndex`) driving Dynamo's joint-cost Smart Router (`KVAwareRadixRouter`) vs `RoundRobinRouter` and `LeastLoadedRouter`. |
| **NIXL Transfer & Offload Plane** | `src/dynamo_lab/nixl.py` | Layer-by-layer pipelined recurrence vs sequential KV-cache transfer across NVLink (900–1800 GB/s), InfiniBand NDR (50 GB/s), RoCEv2, plus 3-tier LRU KV offload (**GPU HBM → PCIe Gen5 Host RAM → NVMe GDS**). |
| **Dynamic SLA Planner** | `src/dynamo_lab/planner.py` | Closed-loop controller monitoring rolling p95 TTFT, p95 ITL, prefill queue depth, and decode batch utilization to dynamically shift workers between Prefill and Decode roles with warm-pool cooldown hysteresis. |
| **Discrete-Event Simulator** | `src/dynamo_lab/simulator.py` | Event-driven cluster engine supporting **Monolithic** (chunked/unchunked prefill), **Static Disaggregated** (homogeneous/heterogeneous), and **Dynamic SLA Disaggregated** modes with exact request conservation. |
| **Production Deployments** | `deploy/` | Kubernetes `DynamoGraphDeployment` manifests for TensorRT-LLM (`dynamo_disagg_trtllm.yaml`) and Heterogeneous H100+A100 vLLM (`dynamo_heterogeneous_vllm.yaml`), plus local launcher (`run_dynamo_local.sh`). |

---

## Measured Benchmark Results

All metrics below are **100% real measured outputs** from `scripts/run_experiments.py` (runtime `22.96s` on single-threaded CPU, saved in [`results/metrics.json`](results/metrics.json)) on **Qwen2.5-32B-FP8** (64 layers, GQA 40Q/8KV, 256 KB KV/token).

### 0. Live PyTorch Roofline Calibration

Before simulating datacenter GPUs, `PyTorchRooflineCalibrator` sweeps live PyTorch prefill sequence lengths (`S ∈ {32, 64, 128, 256, 512}`) and decode batch sizes (`B ∈ {1, 2, 4, 8, 16, 32}` at context `L=512`) on `OMP_NUM_THREADS=1`:

- **Empirical Peak Compute**: `52.68 GFLOP/s` | **Empirical Peak Bandwidth**: `13.43 GB/s` | **Empirical Ridge Point**: `3.92 FLOP/Byte`
- **Analytical Roofline Correlation**: **`R² = 0.9908`**
- **Modeled FP8 GPU Ridge Points (FLOP/Byte)**: `H100_SXM5 = 424.1`, `H200_SXM = 288.6`, `A100_80GB = 107.9`, `B200_SXM = 379.7`

---

### 1. Monolithic vs Homogeneous & Heterogeneous Disaggregated Serving

![Monolithic vs Homogeneous & Heterogeneous Disaggregated Serving](results/disaggregated_vs_monolithic.png)

SLO Targets: **TTFT p95 ≤ 500 ms** and **ITL p95 ≤ 35 ms**. Cluster hourly cost: `4× H100 = $13.96/hr`, `2× H100 + 2× A100 = $10.76/hr` (**22.9% cheaper hardware footprint**).

| Topology | RPS | TTFT p95 (ms) | ITL p95 (ms) | Dual-SLO Goodput (%) | Total Throughput (tok/s) | Cost / 1M Tokens | Effective Cost / 1M Goodput Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Monolithic** (4× H100, Chunked 1024) | 10.0 | 123.6 | 15.1 | 89.69% | 17,932.9 | \$0.2162 | \$0.2433 |
| **Monolithic** (4× H100, Chunked 1024) | 13.0 | 136.3 | 29.2 | 67.45% | 22,000.0 | \$0.1763 | \$0.2653 |
| **Monolithic** (4× H100, Chunked 1024) | 16.0 | 134.1 | **48.2** | **28.17%** | 28,369.5 | \$0.1367 | **\$0.4952** |
| **Monolithic** (4× H100, Chunked 1024) | 19.0 | 137.4 | **58.0** | **16.55%** | 32,534.3 | \$0.1192 | **\$0.7156** |
| **Dynamo Disagg Homo** (2P+2D H100) | 10.0 | 114.2 | 15.4 | **100.00%** | 17,920.1 | \$0.2164 | \$0.2164 |
| **Dynamo Disagg Homo** (2P+2D H100) | 16.0 | 148.8 | **16.9** | **100.00%** | 28,281.7 | \$0.1371 | \$0.1371 |
| **Dynamo Disagg Homo** (2P+2D H100) | 19.0 | 161.0 | **17.6** | **100.00%** | 32,487.0 | \$0.1194 | **\$0.1194** |
| **Dynamo Disagg Hetero** (2P H100 + 2D A100) | 10.0 | 114.2 | 28.1 | **100.00%** | 17,188.2 | \$0.1739 | \$0.1739 |
| **Dynamo Disagg Hetero** (2P H100 + 2D A100) | 16.0 | 148.8 | **32.4** | **100.00%** | 26,562.0 | **\$0.1125** | **\$0.1125** |
| **Dynamo Disagg Hetero** (2P H100 + 2D A100) | 19.0 | 161.0 | 35.6 | 66.03% | 30,521.8 | \$0.0979 | \$0.1496 |

**Key Takeaways:**
- Even with chunked prefill (1024 tokens), co-located monolithic serving suffers severe prefill-induced ITL jitter at 16–19 req/s (`48.2–58.0 ms` ITL p95), collapsing Dual-SLO Goodput to `16.55%` and inflating effective cost to **\$0.7156 / 1M goodput tokens**.
- **Homogeneous Dynamo Disaggregation (2P+2D H100)** isolates decode batches completely, sustaining **100.00% Dual-SLO Goodput** up to 19 req/s (`17.6 ms` ITL p95, **6.0× lower cost per goodput token** than Monolithic).
- **Heterogeneous Dynamo Disaggregation (2P H100 + 2D A100)** pairs FP8 Tensor Core prefill GPUs with cost-efficient HBM2e decode GPUs, achieving **100.00% Goodput at 16 req/s for \$0.1125 / 1M tokens** — **17.9% cheaper** than Homogeneous H100 and **77.3% cheaper** per goodput token than Monolithic.

---

### 2. KV-Aware Radix Router, NIXL Transfer Plane & Dynamic SLA Planner

![KV-Aware Radix Router, NIXL Layer-Pipelined Transfer, and Dynamic SLA Planner](results/kv_router_and_nixl_planner.png)

#### 2A. KV-Aware Radix Router (`32-Doc Multi-Turn Agentic/RAG`, `6P + 2D H100`, `22 req/s`)

Routing cost function:

$$\text{Score}(w, r) = \alpha \cdot \text{UnmatchedPrefillTokens}(w, r) + \beta \cdot \text{ActiveLoad}(w)$$

| Router Policy | KV Prefix Hit Rate (%) | TTFT p50 (ms) | TTFT p95 (ms) | Total Throughput (tok/s) |
|---|---:|---:|---:|---:|
| `RoundRobinRouter` | 65.84% | 48.0 | 199.1 | 71,079.8 |
| `LeastLoadedRouter` | 73.53% | 34.0 | 175.9 | 71,110.8 |
| **`KVAwareRadixRouter` (Dynamo)** | **84.37%** | **21.4** | **146.2** | **71,136.1** |

- **+18.53 pp** higher KV prefix cache hit rate than Round-Robin (`84.37%` vs `65.84%`).
- **55.4% reduction in median TTFT** (`48.0 ms → 21.4 ms`) and **26.54% reduction in p95 TTFT** (`199.1 ms → 146.2 ms`).

#### 2B. NIXL Zero-Copy KV Transfer Plane (Sequential vs Layer-Wise Pipelined)

| Prompt Length | KV Payload | H100 Prefill | IB NDR Sequential Stall | IB NDR NIXL Pipelined Stall | NVLink Sequential Stall | NVLink NIXL Pipelined Stall | Overlap Efficiency |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 tok | 268.4 MB | 61.0 ms | 6.119 ms | **0.099 ms** | 0.381 ms | **0.007 ms** | 98.38% |
| 4,096 tok | 1,073.7 MB | 250.5 ms | 24.421 ms | **0.385 ms** | 1.499 ms | **0.025 ms** | 98.42% |
| 16,384 tok | 4,295.0 MB | 1,120.0 ms | **97.631 ms** | **1.529 ms** | 5.973 ms | **0.095 ms** | **98.43%** |

Layer-wise pipelining reduces exposed InfiniBand NDR transfer stall by **63.9×** on 16K-token prompts (`97.63 ms → 1.53 ms`).

#### 2C. Dynamic SLA Planner Under Shifting 3-Phase Traffic Burst (`120s`, `4× H100`)

Workload transitions dynamically across **Phase 1: Decode-Heavy Chat** → **Phase 2: Long-Context RAG Prefill Burst (4600 tok)** → **Phase 3: Decode-Heavy Reasoning** (SLO: `TTFT p95 ≤ 550 ms`, `ITL p95 ≤ 17.5 ms`):

| Configuration | TTFT p95 (ms) | ITL p95 (ms) | Avg NIXL Stall (ms) | Rebalances | Dual-SLO Goodput (%) |
|---|---:|---:|---:|---:|---:|
| Static `1P + 3D` (NIXL Sequential) | 38,250.14 | 15.89 | 10.88 | 0 | 38.00% |
| Static `2P + 2D` (NIXL Pipelined) | 1,465.07 | 15.56 | 0.17 | 0 | 78.46% |
| Static `3P + 1D` (NIXL Pipelined) | 352.14 | 19.34 | 0.17 | 0 | 21.32% |
| **Dynamo SLA Auto-Planner (NIXL Pipelined)** | **1,027.08** | **16.07** | **0.17** | **8** | **85.13%** |

No fixed static P:D split satisfies all three workload phases — **Dynamo's Dynamic SLA Planner** adapts `1P+3D ↔ 2P+2D ↔ 3P+1D` automatically to achieve the highest Dual-SLO Goodput (**85.13%**) across the entire traffic burst!

---

## Quickstart & Reproduction

```bash
# 1. Install in editable mode
pip install -e ".[dev]"

# 2. Run the full pytest verification suite (15 tests)
OMP_NUM_THREADS=1 pytest -v

# 3. Reproduce all benchmarks, metrics.json, and publication figures (~23s)
OMP_NUM_THREADS=1 python scripts/run_experiments.py
```

---

## Production NVIDIA Dynamo v1.8 Kubernetes Deployment Guide

Ready-to-apply Kubernetes manifests (requiring the NVIDIA Dynamo Kubernetes Operator & NIXL/UCX RDMA device plugin) are provided in [`deploy/`](deploy/):

```bash
# Homogeneous TensorRT-LLM Disaggregated Deployment (2P + 2D H100 + KV Router + SLA Planner)
kubectl apply -f deploy/dynamo_disagg_trtllm.yaml

# Heterogeneous vLLM Disaggregated Deployment (2P H100 SXM5 + 2D A100 80GB + NIXL IB NDR)
kubectl apply -f deploy/dynamo_heterogeneous_vllm.yaml

# Local launch (calibrated simulator or live 4-GPU Dynamo v1.8 stack)
./deploy/run_dynamo_local.sh --sim
./deploy/run_dynamo_local.sh --live-gpu
```

---

## License

MIT License — Copyright (c) 2026 `drmysore`. See [`LICENSE`](LICENSE).
