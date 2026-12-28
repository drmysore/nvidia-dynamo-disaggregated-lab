"""End-to-end discrete-event simulator & deployment manifest validation tests."""

from __future__ import annotations

from pathlib import Path

import yaml

from dynamo_lab.nixl import TransferMode
from dynamo_lab.planner import SLAConfig
from dynamo_lab.simulator import ClusterConfig, ClusterSimulator, ServingMode, WorkerSpec
from dynamo_lab.workload import (
    generate_agentic_rag_workload,
    generate_shifting_burst_workload,
    generate_steady_workload,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_simulator_conservation_and_disagg_eliminates_itl_stalls() -> None:
    reqs = generate_steady_workload(rps=15.0, duration_s=12.0, seed=42)
    sla = SLAConfig(ttft_p95_slo_ms=500.0, itl_p95_slo_ms=35.0)

    mono_cfg = ClusterConfig(
        name="mono_test",
        mode=ServingMode.MONOLITHIC,
        workers=[WorkerSpec(f"m{i}", "H100_SXM5", "monolithic") for i in range(4)],
        chunked_prefill_size=1024,
        sla_config=sla,
    )
    disagg_cfg = ClusterConfig(
        name="disagg_test",
        mode=ServingMode.STATIC_DISAGGREGATED,
        workers=[
            WorkerSpec("p0", "H100_SXM5", "prefill"),
            WorkerSpec("p1", "H100_SXM5", "prefill"),
            WorkerSpec("d0", "H100_SXM5", "decode"),
            WorkerSpec("d1", "H100_SXM5", "decode"),
        ],
        nixl_mode=TransferMode.LAYER_PIPELINED,
        sla_config=sla,
    )

    m_sim = ClusterSimulator(mono_cfg)
    m_res = m_sim.run(reqs)
    d_sim = ClusterSimulator(disagg_cfg)
    d_res = d_sim.run(reqs)

    # Strict request conservation & causal ordering
    assert m_res.completed_requests == len(reqs)
    assert d_res.completed_requests == len(reqs)
    for st in m_sim._completed + d_sim._completed:
        assert st.req.arrival_time_s <= st.first_token_time_s <= st.finish_time_s
        assert len(st.itl_samples_ms) == max(0, st.req.output_tokens - 1)

    # Disaggregation eliminates prefill-induced ITL interference
    assert d_res.itl_p95_ms < m_res.itl_p95_ms
    assert d_res.itl_p99_ms < m_res.itl_p99_ms
    assert d_res.slo_goodput_pct > m_res.slo_goodput_pct


def test_heterogeneous_cluster_lowers_hourly_and_token_cost() -> None:
    reqs = generate_steady_workload(rps=10.0, duration_s=12.0, seed=99)
    homo_cfg = ClusterConfig(
        name="homo",
        mode=ServingMode.STATIC_DISAGGREGATED,
        workers=[
            WorkerSpec("p0", "H100_SXM5", "prefill"),
            WorkerSpec("p1", "H100_SXM5", "prefill"),
            WorkerSpec("d0", "H100_SXM5", "decode"),
            WorkerSpec("d1", "H100_SXM5", "decode"),
        ],
    )
    hetero_cfg = ClusterConfig(
        name="hetero",
        mode=ServingMode.STATIC_DISAGGREGATED,
        workers=[
            WorkerSpec("p0", "H100_SXM5", "prefill"),
            WorkerSpec("p1", "H100_SXM5", "prefill"),
            WorkerSpec("d0", "A100_80GB", "decode"),
            WorkerSpec("d1", "A100_80GB", "decode"),
        ],
    )
    homo_m = ClusterSimulator(homo_cfg).run(reqs)
    hetero_m = ClusterSimulator(hetero_cfg).run(reqs)
    assert hetero_m.completed_requests == len(reqs)
    assert hetero_m.cluster_hourly_cost_usd < homo_m.cluster_hourly_cost_usd
    assert hetero_m.cost_per_million_tokens_usd < homo_m.cost_per_million_tokens_usd


def test_dynamic_sla_planner_rebalances_under_shifting_burst() -> None:
    reqs = generate_shifting_burst_workload(duration_s=70.0, seed=777)
    cfg = ClusterConfig(
        name="dyn_sla",
        mode=ServingMode.DYNAMIC_SLA_DISAGGREGATED,
        workers=[
            WorkerSpec("g0", "H100_SXM5", "prefill"),
            WorkerSpec("g1", "H100_SXM5", "decode"),
            WorkerSpec("g2", "H100_SXM5", "decode"),
            WorkerSpec("g3", "H100_SXM5", "decode"),
        ],
        sla_config=SLAConfig(
            ttft_p95_slo_ms=550.0,
            itl_p95_slo_ms=32.0,
            eval_interval_s=4.0,
            rebalance_cooldown_s=8.0,
        ),
    )
    res = ClusterSimulator(cfg).run(reqs)
    assert res.completed_requests == len(reqs)
    assert res.rebalance_count >= 1
    assert len(res.planner_timeline) > 5


def test_deploy_manifests_are_valid_kubernetes_yaml() -> None:
    for fname in ("dynamo_disagg_trtllm.yaml", "dynamo_heterogeneous_vllm.yaml"):
        path = REPO_ROOT / "deploy" / fname
        assert path.exists()
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert doc["apiVersion"] == "nvidia.com/v1alpha1"
        assert doc["kind"] == "DynamoGraphDeployment"
        assert "services" in doc["spec"]
        assert "Frontend" in doc["spec"]["services"]
