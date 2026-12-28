"""Unit tests for DynamicSLAPlanner closed-loop P:D ratio rebalancer."""

from __future__ import annotations

from dynamo_lab.planner import DynamicSLAPlanner, SLAConfig


def test_planner_shifts_decode_to_prefill_on_ttft_spike() -> None:
    cfg = SLAConfig(
        ttft_p95_slo_ms=450.0,
        itl_p95_slo_ms=35.0,
        rebalance_cooldown_s=10.0,
        min_prefill_workers=1,
        min_decode_workers=1,
    )
    planner = DynamicSLAPlanner(cfg)
    for t in (1.0, 2.0, 3.0, 4.0):
        planner.record_ttft(t, 620.0)
        planner.record_itl(t, 18.0)

    snap = planner.evaluate(
        now_s=5.0,
        num_prefill=1,
        num_decode=3,
        prefill_queue_depth=5,
        decode_active_reqs=8,
        prefill_queued_tokens=12000.0,
    )
    assert snap.action == "shift_d_to_p"

    # Cooldown prevents immediate thrashing
    snap_cd = planner.evaluate(
        now_s=8.0,
        num_prefill=2,
        num_decode=2,
        prefill_queue_depth=4,
        decode_active_reqs=8,
        prefill_queued_tokens=8000.0,
    )
    assert snap_cd.action == "hold"
    assert snap_cd.reason == "cooldown"


def test_planner_shifts_prefill_to_decode_on_itl_spike_and_respects_min() -> None:
    cfg = SLAConfig(
        ttft_p95_slo_ms=450.0,
        itl_p95_slo_ms=35.0,
        rebalance_cooldown_s=6.0,
        min_prefill_workers=1,
        min_decode_workers=1,
    )
    planner = DynamicSLAPlanner(cfg)
    for t in (1.0, 2.0, 3.0, 4.0):
        planner.record_ttft(t, 140.0)
        planner.record_itl(t, 42.0)

    snap = planner.evaluate(
        now_s=5.0,
        num_prefill=3,
        num_decode=1,
        prefill_queue_depth=0,
        decode_active_reqs=36,
    )
    assert snap.action == "shift_p_to_d"

    # Respects min_prefill_workers=1 floor
    snap_min = planner.evaluate(
        now_s=15.0,
        num_prefill=1,
        num_decode=3,
        prefill_queue_depth=0,
        decode_active_reqs=36,
    )
    assert snap_min.action == "hold"
