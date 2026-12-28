"""NVIDIA Dynamo Dynamic SLA-Driven Disaggregated Planner.

Monitors rolling-window p95 TTFT, p95 ITL, prefill backlog, and decode batch
pressure to dynamically rebalance the Prefill:Decode (P:D) worker ratio under
shifting workload regimes (e.g., short chat -> long-context RAG burst -> reasoning).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class SLAConfig:
    """Target latency SLOs and planner control-loop parameters."""

    ttft_p95_slo_ms: float = 450.0
    itl_p95_slo_ms: float = 35.0
    eval_interval_s: float = 4.0
    window_s: float = 10.0
    rebalance_cooldown_s: float = 8.0
    worker_switch_overhead_s: float = 1.2  # Warm-pool drain + role flip (weights stay in HBM)
    min_prefill_workers: int = 1
    min_decode_workers: int = 1
    ttft_scale_up_ratio: float = 0.90      # Trigger P scale-up at 90% of TTFT SLO
    itl_scale_up_ratio: float = 0.88       # Trigger D scale-up at 88% of ITL SLO
    headroom_ratio: float = 0.82           # Safe headroom threshold before donating a worker


@dataclass(frozen=True)
class PlannerSnapshot:
    """Single control-loop observation recorded by DynamicSLAPlanner."""

    timestamp_s: float
    num_prefill: int
    num_decode: int
    window_ttft_p95_ms: float
    window_itl_p95_ms: float
    prefill_queue_depth: int
    decode_active_reqs: int
    action: str  # "hold", "shift_d_to_p", "shift_p_to_d"
    reason: str


class DynamicSLAPlanner:
    """Closed-loop SLA controller for Dynamo disaggregated P:D pool rebalancing."""

    def __init__(self, config: SLAConfig) -> None:
        self.config = config
        self.last_rebalance_time_s: float = -1e9
        self.history: List[PlannerSnapshot] = []
        self._ttft_samples: List[Tuple[float, float]] = []  # (timestamp_s, ttft_ms)
        self._itl_samples: List[Tuple[float, float]] = []   # (timestamp_s, itl_ms)

    def record_ttft(self, timestamp_s: float, ttft_ms: float) -> None:
        self._ttft_samples.append((timestamp_s, ttft_ms))

    def record_itl(self, timestamp_s: float, itl_ms: float) -> None:
        self._itl_samples.append((timestamp_s, itl_ms))

    def _window_p95(self, samples: List[Tuple[float, float]], now_s: float) -> float:
        cutoff = now_s - self.config.window_s
        recent = [v for t, v in samples if t >= cutoff]
        if not recent:
            return 0.0
        return float(np.percentile(recent, 95))

    def _prune_old_samples(self, now_s: float) -> None:
        cutoff = now_s - max(self.config.window_s * 2.0, 20.0)
        if self._ttft_samples and self._ttft_samples[0][0] < cutoff:
            self._ttft_samples = [(t, v) for t, v in self._ttft_samples if t >= cutoff]
        if self._itl_samples and self._itl_samples[0][0] < cutoff:
            self._itl_samples = [(t, v) for t, v in self._itl_samples if t >= cutoff]

    def evaluate(
        self,
        now_s: float,
        num_prefill: int,
        num_decode: int,
        prefill_queue_depth: int,
        decode_active_reqs: int,
        prefill_queued_tokens: float = 0.0,
    ) -> PlannerSnapshot:
        """Evaluate rolling SLA metrics and decide whether to shift a worker's role."""
        self._prune_old_samples(now_s)
        ttft_p95 = self._window_p95(self._ttft_samples, now_s)
        itl_p95 = self._window_p95(self._itl_samples, now_s)

        cfg = self.config
        in_cooldown = (now_s - self.last_rebalance_time_s) < cfg.rebalance_cooldown_s

        ttft_pressure = (ttft_p95 >= cfg.ttft_p95_slo_ms * cfg.ttft_scale_up_ratio) or (
            prefill_queue_depth >= max(3, num_prefill * 2) and prefill_queued_tokens >= 4096
        )
        itl_pressure = (itl_p95 >= cfg.itl_p95_slo_ms * cfg.itl_scale_up_ratio) or (
            decode_active_reqs >= max(16, num_decode * 24)
        )
        ttft_ratio = ttft_p95 / max(cfg.ttft_p95_slo_ms, 1e-6)
        itl_ratio = itl_p95 / max(cfg.itl_p95_slo_ms, 1e-6)

        action = "hold"
        reason = "within_slo"

        if in_cooldown:
            reason = "cooldown"
        elif ttft_pressure and num_decode > cfg.min_decode_workers:
            # Shift Decode -> Prefill if decode has headroom or TTFT violation is much more severe
            if (itl_p95 <= cfg.itl_p95_slo_ms * cfg.headroom_ratio) or (
                ttft_ratio > itl_ratio * 1.25
            ):
                action = "shift_d_to_p"
                reason = (
                    f"ttft_p95={ttft_p95:.1f}ms (q={prefill_queue_depth}) > target, "
                    f"itl_p95={itl_p95:.1f}ms"
                )
                self.last_rebalance_time_s = now_s
        elif itl_pressure and num_prefill > cfg.min_prefill_workers:
            # Shift Prefill -> Decode if prefill has headroom or ITL violation is more severe
            if (ttft_p95 <= cfg.ttft_p95_slo_ms * cfg.headroom_ratio and prefill_queue_depth <= 1) or (
                itl_ratio > ttft_ratio * 1.25
            ):
                action = "shift_p_to_d"
                reason = (
                    f"itl_p95={itl_p95:.1f}ms (active_d={decode_active_reqs}) > target, "
                    f"ttft_p95={ttft_p95:.1f}ms"
                )
                self.last_rebalance_time_s = now_s
        elif (
            num_prefill > cfg.min_prefill_workers
            and ttft_p95 < cfg.ttft_p95_slo_ms * 0.25
            and prefill_queue_depth == 0
            and decode_active_reqs >= num_decode * 12
            and itl_p95 >= cfg.itl_p95_slo_ms * 0.72
        ):
            # Proactive reclamation: prefill is genuinely idle while decode pressure rises
            action = "shift_p_to_d"
            reason = (
                f"reclaim_idle_prefill (ttft_p95={ttft_p95:.1f}ms, "
                f"itl_p95={itl_p95:.1f}ms, active_d={decode_active_reqs})"
            )
            self.last_rebalance_time_s = now_s

        snap = PlannerSnapshot(
            timestamp_s=round(now_s, 3),
            num_prefill=num_prefill,
            num_decode=num_decode,
            window_ttft_p95_ms=round(ttft_p95, 2),
            window_itl_p95_ms=round(itl_p95, 2),
            prefill_queue_depth=prefill_queue_depth,
            decode_active_reqs=decode_active_reqs,
            action=action,
            reason=reason,
        )
        self.history.append(snap)
        return snap
