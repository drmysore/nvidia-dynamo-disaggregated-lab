"""Discrete-event distributed LLM serving simulator for NVIDIA Dynamo v1.8.

Compares:
  1. Monolithic Serving (shared prefill + decode pool, with chunked or unchunked prefill)
  2. Static Disaggregated Serving (fixed P:D pools, homogeneous or heterogeneous GPUs)
  3. Dynamo SLA-Driven Auto-Disaggregated Serving (dynamic P:D ratio rebalancer)

Integrates the hardware roofline model, global radix-tree KV-aware router,
NIXL transfer plane (sequential vs layer-wise pipelined + 3-tier KV offload),
and closed-loop SLA planner.
"""

from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .hardware import GPU_SPECS, MODEL_SPECS, GPUSpec, ModelSpec, RooflineModel
from .nixl import (
    INTERCONNECT_PROFILES,
    InterconnectProfile,
    MultiTierKVOffloadManager,
    NIXLTransferModel,
    TransferMode,
)
from .planner import DynamicSLAPlanner, PlannerSnapshot, SLAConfig
from .router import (
    BaseRouter,
    GlobalRadixKVIndex,
    KVAwareRadixRouter,
    LeastLoadedRouter,
    RoundRobinRouter,
    WorkerLoadState,
)
from .workload import Request


class ServingMode(str, Enum):
    MONOLITHIC = "monolithic"
    STATIC_DISAGGREGATED = "static_disaggregated"
    DYNAMIC_SLA_DISAGGREGATED = "dynamic_sla_disaggregated"


@dataclass(frozen=True)
class WorkerSpec:
    """Configuration for a single GPU worker in the cluster."""

    worker_id: str
    gpu_name: str
    initial_role: str  # "monolithic", "prefill", or "decode"


@dataclass
class ClusterConfig:
    """Complete cluster and serving-engine configuration."""

    name: str
    mode: ServingMode
    workers: List[WorkerSpec]
    model_name: str = "Qwen2.5-32B-FP8"
    precision: str = "fp8"
    router_type: str = "kv_aware"  # "kv_aware", "round_robin", "least_loaded"
    router_alpha: float = 1.0
    router_beta: float = 0.85
    interconnect_name: str = "INFINIBAND_NDR"
    nixl_mode: TransferMode = TransferMode.LAYER_PIPELINED
    enable_kv_offload: bool = True
    chunked_prefill_size: Optional[int] = 1024  # Only used in MONOLITHIC mode
    sla_config: SLAConfig = field(default_factory=SLAConfig)
    tp_size: int = 1


@dataclass
class _ActiveRequestState:
    """Mutable per-request simulation state."""

    req: Request
    matched_hbm_tokens: int = 0
    matched_offload_tokens: int = 0
    remaining_prefill_tokens: int = 0
    prefill_done_tokens: int = 0
    generated_tokens: int = 0
    first_token_time_s: float = 0.0
    finish_time_s: float = 0.0
    last_token_time_s: float = 0.0
    nixl_exposed_stall_s: float = 0.0
    offload_reload_s: float = 0.0
    itl_samples_ms: List[float] = field(default_factory=list)


class _SimWorker:
    """Mutable runtime state for one GPU worker inside ClusterSimulator."""

    def __init__(
        self,
        spec: WorkerSpec,
        gpu: GPUSpec,
        model: ModelSpec,
        enable_kv_offload: bool,
        tp_size: int = 1,
    ) -> None:
        self.worker_id = spec.worker_id
        self.gpu = gpu
        self.role = spec.initial_role
        self.draining: bool = False
        self.switching_to: Optional[str] = None
        self.busy: bool = False
        self.busy_until_s: float = 0.0

        hbm_blocks = max(64, model.kv_cache_capacity_blocks(gpu, tp_size=tp_size))
        kv_block_bytes = model.kv_bytes_per_block(tp_size=tp_size)
        host_blocks = int((gpu.host_ram_gb * 1e9 * 0.5) // kv_block_bytes)
        nvme_blocks = int((gpu.nvme_gb * 1e9 * 0.25) // kv_block_bytes)

        self.kv_capacity_blocks = hbm_blocks
        self.kv_capacity_tokens = hbm_blocks * model.block_size_tokens
        self.offload_mgr = MultiTierKVOffloadManager(
            worker_id=spec.worker_id,
            hbm_capacity_blocks=hbm_blocks,
            host_capacity_blocks=host_blocks,
            nvme_capacity_blocks=nvme_blocks,
            kv_bytes_per_block=kv_block_bytes,
            enable_offload=enable_kv_offload,
        )

        # Queues & active batches
        self.prefill_queue: Deque[_ActiveRequestState] = deque()
        self.current_prefill: Optional[_ActiveRequestState] = None
        self.waiting_decode: Deque[_ActiveRequestState] = deque()
        self.active_decode: List[_ActiveRequestState] = []

        # Speed relative to H100_SXM5 FP8 for heterogeneous load normalization
        h100_ref = GPU_SPECS["H100_SXM5"].effective_tflops("fp8")
        self.prefill_speed_scale = gpu.effective_tflops("fp8") / h100_ref

    @property
    def active_decode_kv_tokens(self) -> int:
        return sum(st.req.prompt_tokens + st.generated_tokens for st in self.active_decode)

    @property
    def queued_prefill_tokens(self) -> float:
        total = sum(st.remaining_prefill_tokens for st in self.prefill_queue)
        if self.current_prefill is not None:
            total += self.current_prefill.remaining_prefill_tokens
        return float(total)

    def load_state(self) -> WorkerLoadState:
        return WorkerLoadState(
            worker_id=self.worker_id,
            queued_prefill_tokens=self.queued_prefill_tokens,
            active_requests=len(self.prefill_queue)
            + (1 if self.current_prefill is not None else 0)
            + len(self.active_decode),
            kv_used_blocks=self.offload_mgr.used_hbm_blocks,
            kv_capacity_blocks=self.kv_capacity_blocks,
            prefill_speed_scale=self.prefill_speed_scale,
        )


@dataclass
class SimulationMetrics:
    """Aggregated serving performance, SLO goodput, cache, and cost metrics."""

    config_name: str
    mode: str
    router_type: str
    nixl_mode: str
    num_requests: int
    completed_requests: int
    makespan_s: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    ttft_mean_ms: float
    itl_p50_ms: float
    itl_p95_ms: float
    itl_p99_ms: float
    itl_mean_ms: float
    total_throughput_tok_s: float
    output_throughput_tok_s: float
    slo_goodput_pct: float
    kv_cache_hit_rate_pct: float
    host_offload_hit_rate_pct: float
    avg_nixl_exposed_stall_ms: float
    cluster_hourly_cost_usd: float
    cost_per_million_tokens_usd: float
    cost_per_million_goodput_tokens_usd: float
    rebalance_count: int
    planner_timeline: List[Dict[str, object]]

    def to_dict(self) -> Dict[str, object]:
        return {
            "config_name": self.config_name,
            "mode": self.mode,
            "router_type": self.router_type,
            "nixl_mode": self.nixl_mode,
            "num_requests": self.num_requests,
            "completed_requests": self.completed_requests,
            "makespan_s": round(self.makespan_s, 3),
            "ttft_p50_ms": round(self.ttft_p50_ms, 2),
            "ttft_p95_ms": round(self.ttft_p95_ms, 2),
            "ttft_p99_ms": round(self.ttft_p99_ms, 2),
            "ttft_mean_ms": round(self.ttft_mean_ms, 2),
            "itl_p50_ms": round(self.itl_p50_ms, 2),
            "itl_p95_ms": round(self.itl_p95_ms, 2),
            "itl_p99_ms": round(self.itl_p99_ms, 2),
            "itl_mean_ms": round(self.itl_mean_ms, 2),
            "total_throughput_tok_s": round(self.total_throughput_tok_s, 1),
            "output_throughput_tok_s": round(self.output_throughput_tok_s, 1),
            "slo_goodput_pct": round(self.slo_goodput_pct, 2),
            "kv_cache_hit_rate_pct": round(self.kv_cache_hit_rate_pct, 2),
            "host_offload_hit_rate_pct": round(self.host_offload_hit_rate_pct, 2),
            "avg_nixl_exposed_stall_ms": round(self.avg_nixl_exposed_stall_ms, 3),
            "cluster_hourly_cost_usd": round(self.cluster_hourly_cost_usd, 2),
            "cost_per_million_tokens_usd": round(self.cost_per_million_tokens_usd, 4),
            "cost_per_million_goodput_tokens_usd": round(
                self.cost_per_million_goodput_tokens_usd, 4
            ),
            "rebalance_count": self.rebalance_count,
            "planner_timeline": self.planner_timeline,
        }


class ClusterSimulator:
    """Discrete-event simulator for Monolithic, Static Disaggregated, and Dynamo SLA Serving."""

    def __init__(
        self,
        config: ClusterConfig,
        roofline: Optional[RooflineModel] = None,
    ) -> None:
        self.config = config
        self.model: ModelSpec = MODEL_SPECS[config.model_name]
        self.interconnect: InterconnectProfile = INTERCONNECT_PROFILES[config.interconnect_name]
        self.roofline = roofline or RooflineModel()
        self.kv_index = GlobalRadixKVIndex()
        self.router: BaseRouter = self._build_router()
        self.planner = DynamicSLAPlanner(config.sla_config)

        self.workers: Dict[str, _SimWorker] = {}
        self.worker_order: List[str] = []
        for ws in config.workers:
            gpu = GPU_SPECS[ws.gpu_name]
            w = _SimWorker(
                spec=ws,
                gpu=gpu,
                model=self.model,
                enable_kv_offload=config.enable_kv_offload,
                tp_size=config.tp_size,
            )
            self.workers[ws.worker_id] = w
            self.worker_order.append(ws.worker_id)

        self._event_heap: List[Tuple[float, int, str, object]] = []
        self._event_seq: int = 0
        self._completed: List[_ActiveRequestState] = []
        self._active_nixl_transfers: int = 0
        self._rebalance_count: int = 0

    def _build_router(self) -> BaseRouter:
        rt = self.config.router_type.lower()
        if rt == "kv_aware":
            return KVAwareRadixRouter(
                self.kv_index,
                alpha=self.config.router_alpha,
                beta=self.config.router_beta,
            )
        if rt == "round_robin":
            return RoundRobinRouter(self.kv_index)
        if rt == "least_loaded":
            return LeastLoadedRouter(self.kv_index)
        raise ValueError(f"Unsupported router_type: {self.config.router_type}")

    def _push_event(self, time_s: float, event_type: str, payload: object) -> None:
        self._event_seq += 1
        heapq.heappush(self._event_heap, (time_s, self._event_seq, event_type, payload))

    def _workers_by_role(self, role: str, include_draining: bool = False) -> List[_SimWorker]:
        return [
            self.workers[wid]
            for wid in self.worker_order
            if self.workers[wid].role == role and (include_draining or not self.workers[wid].draining)
        ]

    def run(self, requests: Sequence[Request]) -> SimulationMetrics:
        """Execute discrete-event simulation for all requests and compute metrics."""
        if not requests:
            raise ValueError("requests must be non-empty")

        sorted_reqs = sorted(requests, key=lambda r: (r.arrival_time_s, r.req_id))
        last_arrival_s = sorted_reqs[-1].arrival_time_s

        for req in sorted_reqs:
            self._push_event(req.arrival_time_s, "ARRIVAL", req)

        if self.config.mode == ServingMode.DYNAMIC_SLA_DISAGGREGATED:
            self._push_event(self.config.sla_config.eval_interval_s, "PLANNER_TICK", None)

        while self._event_heap:
            now_s, _, etype, payload = heapq.heappop(self._event_heap)
            if etype == "ARRIVAL":
                self._handle_arrival(now_s, payload)  # type: ignore[arg-type]
            elif etype == "PREFILL_DONE":
                self._handle_prefill_done(now_s, payload)  # type: ignore[arg-type]
            elif etype == "DECODE_HANDOFF":
                self._handle_decode_handoff(now_s, payload)  # type: ignore[arg-type]
            elif etype == "DECODE_STEP_DONE":
                self._handle_decode_step_done(now_s, payload)  # type: ignore[arg-type]
            elif etype == "MONO_STEP_DONE":
                self._handle_mono_step_done(now_s, payload)  # type: ignore[arg-type]
            elif etype == "PLANNER_TICK":
                self._handle_planner_tick(now_s, last_arrival_s, len(sorted_reqs))
            elif etype == "ROLE_SWITCH_DONE":
                self._handle_role_switch_done(now_s, payload)  # type: ignore[arg-type]

        return self._compute_metrics(sorted_reqs)

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------

    def _handle_arrival(self, now_s: float, req: Request) -> None:
        st = _ActiveRequestState(
            req=req,
            remaining_prefill_tokens=req.prompt_tokens,
        )
        if self.config.mode == ServingMode.MONOLITHIC:
            candidates = self._workers_by_role("monolithic")
            decision = self.router.select_worker(
                block_hashes=req.prefix_block_hashes,
                prompt_tokens=req.prompt_tokens,
                block_size=self.model.block_size_tokens,
                worker_states=[w.load_state() for w in candidates],
            )
            worker = self.workers[decision.worker_id]
            worker.prefill_queue.append(st)
            if not worker.busy:
                self._start_monolithic_step(worker, now_s)
        else:
            candidates = self._workers_by_role("prefill")
            if not candidates:
                candidates = self._workers_by_role("prefill", include_draining=True)
            decision = self.router.select_worker(
                block_hashes=req.prefix_block_hashes,
                prompt_tokens=req.prompt_tokens,
                block_size=self.model.block_size_tokens,
                worker_states=[w.load_state() for w in candidates],
            )
            worker = self.workers[decision.worker_id]
            worker.prefill_queue.append(st)
            if not worker.busy:
                self._start_disagg_prefill(worker, now_s)

    def _start_disagg_prefill(self, worker: _SimWorker, now_s: float) -> None:
        if not worker.prefill_queue:
            worker.busy = False
            if worker.draining and worker.switching_to is not None:
                self._schedule_role_switch(worker, now_s)
            return

        st = worker.prefill_queue.popleft()
        worker.current_prefill = st
        worker.busy = True

        lookup = worker.offload_mgr.lookup_prefix(st.req.prefix_block_hashes)
        hbm_tokens = min(
            st.req.prompt_tokens, lookup.hbm_hit_blocks * self.model.block_size_tokens
        )
        offload_tokens = min(
            st.req.prompt_tokens - hbm_tokens,
            (lookup.host_hit_blocks + lookup.nvme_hit_blocks) * self.model.block_size_tokens,
        )
        total_matched = hbm_tokens + offload_tokens
        unmatched_tokens = max(0, st.req.prompt_tokens - total_matched)

        # Only use offload reload if faster than recomputing those blocks on this GPU
        recompute_offload_s = (
            self.roofline.prefill_time_s(
                worker.gpu,
                self.model,
                new_tokens=offload_tokens,
                cached_prefix_tokens=hbm_tokens,
                precision=self.config.precision,
                tp_size=self.config.tp_size,
            )
            if offload_tokens > 0
            else 0.0
        )
        if offload_tokens > 0 and lookup.reload_latency_s < recompute_offload_s:
            st.matched_hbm_tokens = hbm_tokens
            st.matched_offload_tokens = offload_tokens
            st.offload_reload_s = lookup.reload_latency_s
            effective_cached = total_matched
            effective_new = unmatched_tokens
        else:
            st.matched_hbm_tokens = hbm_tokens
            st.matched_offload_tokens = 0
            st.offload_reload_s = 0.0
            effective_cached = hbm_tokens
            effective_new = max(0, st.req.prompt_tokens - hbm_tokens)

        prefill_compute_s = self.roofline.prefill_time_s(
            worker.gpu,
            self.model,
            new_tokens=effective_new,
            cached_prefix_tokens=effective_cached,
            precision=self.config.precision,
            tp_size=self.config.tp_size,
        )
        total_prefill_s = prefill_compute_s + st.offload_reload_s
        worker.busy_until_s = now_s + total_prefill_s
        self._push_event(
            now_s + total_prefill_s,
            "PREFILL_DONE",
            (worker.worker_id, st, prefill_compute_s),
        )

    def _handle_prefill_done(
        self, now_s: float, payload: Tuple[str, _ActiveRequestState, float]
    ) -> None:
        worker_id, st, prefill_compute_s = payload
        worker = self.workers[worker_id]
        worker.current_prefill = None
        st.remaining_prefill_tokens = 0
        st.prefill_done_tokens = st.req.prompt_tokens

        # Insert KV blocks into prefill worker cache & update global radix index
        evicted = worker.offload_mgr.insert_prefix(st.req.prefix_block_hashes)
        self.kv_index.insert_prefix(worker.worker_id, st.req.prefix_block_hashes)
        if evicted:
            self.kv_index.evict_blocks(worker.worker_id, evicted)

        # Model NIXL KV-cache transfer to Decode worker
        congestion = 1.0 + 0.12 * max(0, self._active_nixl_transfers)
        nixl_res = NIXLTransferModel.estimate_transfer(
            model=self.model,
            seq_len_tokens=st.req.prompt_tokens,
            prefill_time_s=prefill_compute_s,
            interconnect=self.interconnect,
            mode=self.config.nixl_mode,
            tp_size=self.config.tp_size,
            congestion_factor=congestion,
        )
        st.nixl_exposed_stall_s = nixl_res.exposed_stall_s
        handoff_time_s = now_s + nixl_res.exposed_stall_s

        # First token is emitted once KV transfer completes on Decode worker
        st.first_token_time_s = handoff_time_s
        st.last_token_time_s = handoff_time_s
        st.generated_tokens = 1
        ttft_ms = (st.first_token_time_s - st.req.arrival_time_s) * 1e3
        self.planner.record_ttft(handoff_time_s, ttft_ms)

        target_decode = self._select_decode_worker()
        self._active_nixl_transfers += 1
        self._push_event(
            handoff_time_s,
            "DECODE_HANDOFF",
            (target_decode.worker_id, st),
        )

        # Continue prefilling or switch role if draining
        if worker.draining and worker.switching_to is not None:
            # Re-route any remaining queued prefills to active prefill workers
            other_p = self._workers_by_role("prefill")
            if other_p:
                while worker.prefill_queue:
                    q_st = worker.prefill_queue.popleft()
                    best_p = min(other_p, key=lambda w: w.queued_prefill_tokens)
                    best_p.prefill_queue.append(q_st)
                    if not best_p.busy:
                        self._start_disagg_prefill(best_p, now_s)
            worker.busy = False
            self._schedule_role_switch(worker, now_s)
        else:
            self._start_disagg_prefill(worker, now_s)

    def _select_decode_worker(self) -> _SimWorker:
        decode_workers = self._workers_by_role("decode")
        if not decode_workers:
            decode_workers = self._workers_by_role("decode", include_draining=True)
        # Weight by effective HBM bandwidth so faster decode GPUs absorb proportionally more load
        return min(
            decode_workers,
            key=lambda w: (
                (len(w.active_decode) + len(w.waiting_decode) + 0.25)
                / max(w.gpu.effective_hbm_gbps(), 1.0),
                w.active_decode_kv_tokens / max(w.kv_capacity_tokens, 1),
                w.worker_id,
            ),
        )

    def _handle_decode_handoff(
        self, now_s: float, payload: Tuple[str, _ActiveRequestState]
    ) -> None:
        self._active_nixl_transfers = max(0, self._active_nixl_transfers - 1)
        worker_id, st = payload
        if st.req.output_tokens <= 1:
            st.finish_time_s = now_s
            self._completed.append(st)
            return

        worker = self.workers[worker_id]
        if worker.role != "decode" or worker.draining:
            worker = self._select_decode_worker()

        worker.waiting_decode.append(st)
        if not worker.busy:
            self._start_decode_step(worker, now_s)

    def _admit_decode_batch(self, worker: _SimWorker) -> None:
        while worker.waiting_decode:
            nxt = worker.waiting_decode[0]
            needed = nxt.req.prompt_tokens + nxt.req.output_tokens
            if (
                not worker.active_decode
                or (worker.active_decode_kv_tokens + needed <= worker.kv_capacity_tokens)
            ):
                worker.active_decode.append(worker.waiting_decode.popleft())
            else:
                break

    def _start_decode_step(self, worker: _SimWorker, now_s: float) -> None:
        self._admit_decode_batch(worker)
        if not worker.active_decode:
            worker.busy = False
            if worker.draining and worker.switching_to is not None:
                self._schedule_role_switch(worker, now_s)
            return

        worker.busy = True
        batch_size = len(worker.active_decode)
        avg_ctx = float(
            np.mean([st.req.prompt_tokens + st.generated_tokens for st in worker.active_decode])
        )
        step_dt = self.roofline.decode_step_time_s(
            worker.gpu,
            self.model,
            batch_size=batch_size,
            avg_context_len=avg_ctx,
            precision=self.config.precision,
            tp_size=self.config.tp_size,
        )
        worker.busy_until_s = now_s + step_dt
        self._push_event(now_s + step_dt, "DECODE_STEP_DONE", (worker.worker_id, step_dt))

    def _handle_decode_step_done(self, now_s: float, payload: Tuple[str, float]) -> None:
        worker_id, step_dt = payload
        worker = self.workers[worker_id]

        still_active: List[_ActiveRequestState] = []
        for st in worker.active_decode:
            itl_ms = (now_s - st.last_token_time_s) * 1e3
            st.itl_samples_ms.append(itl_ms)
            self.planner.record_itl(now_s, itl_ms)
            st.last_token_time_s = now_s
            st.generated_tokens += 1
            if st.generated_tokens >= st.req.output_tokens:
                st.finish_time_s = now_s
                self._completed.append(st)
            else:
                still_active.append(st)

        worker.active_decode = still_active

        if worker.draining and worker.switching_to is not None:
            # Live-migrate active decode requests via NIXL to other decode workers if available
            other_d = self._workers_by_role("decode")
            if other_d:
                for st in list(worker.active_decode):
                    tgt = min(other_d, key=lambda w: len(w.active_decode) + len(w.waiting_decode))
                    tgt.waiting_decode.append(st)
                    if not tgt.busy:
                        self._start_decode_step(tgt, now_s)
                worker.active_decode.clear()
                while worker.waiting_decode:
                    st = worker.waiting_decode.popleft()
                    tgt = min(other_d, key=lambda w: len(w.active_decode) + len(w.waiting_decode))
                    tgt.waiting_decode.append(st)
                    if not tgt.busy:
                        self._start_decode_step(tgt, now_s)
                worker.busy = False
                self._schedule_role_switch(worker, now_s)
                return

        self._start_decode_step(worker, now_s)

    # ------------------------------------------------------------------
    # Monolithic continuous batching (prefill + decode on shared GPU)
    # ------------------------------------------------------------------

    def _start_monolithic_step(self, worker: _SimWorker, now_s: float) -> None:
        # Select next prefill item if none is currently mid-chunk
        if worker.current_prefill is None and worker.prefill_queue:
            nxt = worker.prefill_queue[0]
            needed = nxt.req.prompt_tokens + nxt.req.output_tokens
            if (
                not worker.active_decode
                or (worker.active_decode_kv_tokens + needed <= worker.kv_capacity_tokens)
            ):
                st = worker.prefill_queue.popleft()
                lookup = worker.offload_mgr.lookup_prefix(st.req.prefix_block_hashes)
                hbm_tok = min(
                    st.req.prompt_tokens, lookup.hbm_hit_blocks * self.model.block_size_tokens
                )
                offload_tok = min(
                    st.req.prompt_tokens - hbm_tok,
                    (lookup.host_hit_blocks + lookup.nvme_hit_blocks)
                    * self.model.block_size_tokens,
                )
                st.matched_hbm_tokens = hbm_tok
                st.matched_offload_tokens = offload_tok
                st.offload_reload_s = lookup.reload_latency_s if offload_tok > 0 else 0.0
                st.prefill_done_tokens = hbm_tok + offload_tok
                st.remaining_prefill_tokens = max(0, st.req.prompt_tokens - st.prefill_done_tokens)
                worker.current_prefill = st

        has_prefill = worker.current_prefill is not None
        has_decode = len(worker.active_decode) > 0

        if not has_prefill and not has_decode:
            worker.busy = False
            return

        worker.busy = True
        chunk_limit = self.config.chunked_prefill_size

        if has_prefill:
            p_st = worker.current_prefill
            assert p_st is not None
            reload_overhead = p_st.offload_reload_s
            p_st.offload_reload_s = 0.0

            if chunk_limit is None:
                # Unchunked prefill-first monolithic step: stalls co-located decode batch!
                chunk_tok = p_st.remaining_prefill_tokens
                dt = (
                    self.roofline.prefill_time_s(
                        worker.gpu,
                        self.model,
                        new_tokens=chunk_tok,
                        cached_prefix_tokens=p_st.prefill_done_tokens,
                        precision=self.config.precision,
                        tp_size=self.config.tp_size,
                    )
                    + reload_overhead
                )
                advance_decode = False
            else:
                # Chunked prefill merged with active decode batch
                chunk_tok = min(chunk_limit, p_st.remaining_prefill_tokens)
                avg_d_ctx = (
                    float(
                        np.mean(
                            [
                                s.req.prompt_tokens + s.generated_tokens
                                for s in worker.active_decode
                            ]
                        )
                    )
                    if has_decode
                    else 0.0
                )
                dt = (
                    self.roofline.monolithic_merged_step_time_s(
                        worker.gpu,
                        self.model,
                        prefill_new_tokens=chunk_tok,
                        prefill_cached_tokens=p_st.prefill_done_tokens,
                        decode_batch_size=len(worker.active_decode),
                        avg_decode_ctx=avg_d_ctx,
                        precision=self.config.precision,
                        tp_size=self.config.tp_size,
                    )
                    + reload_overhead
                )
                advance_decode = has_decode
        else:
            chunk_tok = 0
            avg_d_ctx = float(
                np.mean([s.req.prompt_tokens + s.generated_tokens for s in worker.active_decode])
            )
            dt = self.roofline.decode_step_time_s(
                worker.gpu,
                self.model,
                batch_size=len(worker.active_decode),
                avg_context_len=avg_d_ctx,
                precision=self.config.precision,
                tp_size=self.config.tp_size,
            )
            advance_decode = True

        worker.busy_until_s = now_s + dt
        self._push_event(
            now_s + dt,
            "MONO_STEP_DONE",
            (worker.worker_id, chunk_tok, advance_decode),
        )

    def _handle_mono_step_done(
        self, now_s: float, payload: Tuple[str, int, bool]
    ) -> None:
        worker_id, chunk_tok, advance_decode = payload
        worker = self.workers[worker_id]

        # 1. Advance existing decode batch if this step included decode
        if advance_decode and worker.active_decode:
            still_active: List[_ActiveRequestState] = []
            for st in worker.active_decode:
                itl_ms = (now_s - st.last_token_time_s) * 1e3
                st.itl_samples_ms.append(itl_ms)
                st.last_token_time_s = now_s
                st.generated_tokens += 1
                if st.generated_tokens >= st.req.output_tokens:
                    st.finish_time_s = now_s
                    self._completed.append(st)
                else:
                    still_active.append(st)
            worker.active_decode = still_active

        # 2. Advance active prefill chunk if any
        if worker.current_prefill is not None:
            p_st = worker.current_prefill
            p_st.prefill_done_tokens += chunk_tok
            p_st.remaining_prefill_tokens = max(0, p_st.remaining_prefill_tokens - chunk_tok)
            if p_st.remaining_prefill_tokens <= 0:
                worker.current_prefill = None
                evicted = worker.offload_mgr.insert_prefix(p_st.req.prefix_block_hashes)
                self.kv_index.insert_prefix(worker.worker_id, p_st.req.prefix_block_hashes)
                if evicted:
                    self.kv_index.evict_blocks(worker.worker_id, evicted)

                p_st.first_token_time_s = now_s
                p_st.last_token_time_s = now_s
                p_st.generated_tokens = 1
                if p_st.req.output_tokens <= 1:
                    p_st.finish_time_s = now_s
                    self._completed.append(p_st)
                else:
                    worker.active_decode.append(p_st)

        self._start_monolithic_step(worker, now_s)

    # ------------------------------------------------------------------
    # Dynamic SLA Planner role-switching loop
    # ------------------------------------------------------------------

    def _handle_planner_tick(
        self, now_s: float, last_arrival_s: float, total_reqs: int
    ) -> None:
        if len(self._completed) >= total_reqs:
            return

        p_workers = self._workers_by_role("prefill")
        d_workers = self._workers_by_role("decode")
        p_queue_depth = sum(
            len(w.prefill_queue) + (1 if w.current_prefill is not None else 0)
            for w in p_workers
        )
        p_queued_tokens = sum(w.queued_prefill_tokens for w in p_workers)
        d_active_reqs = sum(len(w.active_decode) + len(w.waiting_decode) for w in d_workers)

        snap = self.planner.evaluate(
            now_s=now_s,
            num_prefill=len(p_workers),
            num_decode=len(d_workers),
            prefill_queue_depth=p_queue_depth,
            decode_active_reqs=d_active_reqs,
            prefill_queued_tokens=p_queued_tokens,
        )

        if snap.action == "shift_d_to_p" and len(d_workers) > self.config.sla_config.min_decode_workers:
            # Pick decode worker with highest prefill capability & lowest active decode load
            donor = min(
                d_workers,
                key=lambda w: (
                    -w.prefill_speed_scale,
                    len(w.active_decode) + len(w.waiting_decode),
                    w.worker_id,
                ),
            )
            donor.draining = True
            donor.switching_to = "prefill"
            self._rebalance_count += 1
            if not donor.busy:
                self._schedule_role_switch(donor, now_s)

        elif snap.action == "shift_p_to_d" and len(p_workers) > self.config.sla_config.min_prefill_workers:
            # Pick prefill worker with lowest queue depth
            donor = min(
                p_workers,
                key=lambda w: (w.queued_prefill_tokens, w.worker_id),
            )
            donor.draining = True
            donor.switching_to = "decode"
            self._rebalance_count += 1
            if not donor.busy:
                self._schedule_role_switch(donor, now_s)

        if now_s <= last_arrival_s + 25.0 and len(self._completed) < total_reqs:
            self._push_event(
                now_s + self.config.sla_config.eval_interval_s,
                "PLANNER_TICK",
                None,
            )

    def _schedule_role_switch(self, worker: _SimWorker, now_s: float) -> None:
        if worker.switching_to is None:
            return
        target_role = worker.switching_to
        self._push_event(
            now_s + self.config.sla_config.worker_switch_overhead_s,
            "ROLE_SWITCH_DONE",
            (worker.worker_id, target_role),
        )

    def _handle_role_switch_done(self, now_s: float, payload: Tuple[str, str]) -> None:
        worker_id, target_role = payload
        worker = self.workers[worker_id]
        if worker.role == "prefill" and target_role == "decode":
            worker.offload_mgr.clear()
            self.kv_index.clear_worker(worker.worker_id)
        worker.role = target_role
        worker.draining = False
        worker.switching_to = None
        worker.busy = False

        # Immediately help absorb waiting queues in the new role
        if target_role == "prefill":
            other_p = [w for w in self._workers_by_role("prefill") if w.worker_id != worker.worker_id]
            for op in other_p:
                if len(op.prefill_queue) > 1:
                    worker.prefill_queue.append(op.prefill_queue.pop())
            if worker.prefill_queue:
                self._start_disagg_prefill(worker, now_s)
        elif target_role == "decode":
            other_d = [w for w in self._workers_by_role("decode") if w.worker_id != worker.worker_id]
            for od in other_d:
                if len(od.waiting_decode) > 1:
                    worker.waiting_decode.append(od.waiting_decode.pop())
            if worker.waiting_decode:
                self._start_decode_step(worker, now_s)

    # ------------------------------------------------------------------
    # Metrics aggregation
    # ------------------------------------------------------------------

    def _compute_metrics(self, requests: Sequence[Request]) -> SimulationMetrics:
        ttfts_ms = np.array(
            [(st.first_token_time_s - st.req.arrival_time_s) * 1e3 for st in self._completed],
            dtype=np.float64,
        )
        all_itls_ms = np.array(
            [v for st in self._completed for v in st.itl_samples_ms],
            dtype=np.float64,
        )
        if len(all_itls_ms) == 0:
            all_itls_ms = np.array([0.0], dtype=np.float64)

        first_arrival = min(r.arrival_time_s for r in requests)
        last_finish = max(st.finish_time_s for st in self._completed)
        makespan_s = max(1e-6, last_finish - first_arrival)

        total_prompt_tokens = sum(st.req.prompt_tokens for st in self._completed)
        total_output_tokens = sum(st.req.output_tokens for st in self._completed)
        total_tokens = total_prompt_tokens + total_output_tokens

        total_matched_tokens = sum(
            st.matched_hbm_tokens + st.matched_offload_tokens for st in self._completed
        )
        total_offload_tokens = sum(st.matched_offload_tokens for st in self._completed)
        kv_hit_rate_pct = (
            100.0 * total_matched_tokens / total_prompt_tokens if total_prompt_tokens > 0 else 0.0
        )
        offload_hit_rate_pct = (
            100.0 * total_offload_tokens / total_prompt_tokens if total_prompt_tokens > 0 else 0.0
        )

        # SLO Goodput: fraction of requests meeting BOTH TTFT SLO and per-request p95 ITL SLO
        ttft_slo = self.config.sla_config.ttft_p95_slo_ms
        itl_slo = self.config.sla_config.itl_p95_slo_ms
        good_reqs = 0
        good_tokens = 0
        for st in self._completed:
            req_ttft_ms = (st.first_token_time_s - st.req.arrival_time_s) * 1e3
            req_itl_p95_ms = float(np.percentile(st.itl_samples_ms, 95)) if st.itl_samples_ms else 0.0
            if req_ttft_ms <= ttft_slo and req_itl_p95_ms <= itl_slo:
                good_reqs += 1
                good_tokens += st.req.prompt_tokens + st.req.output_tokens

        slo_goodput_pct = 100.0 * good_reqs / max(1, len(self._completed))
        avg_nixl_stall_ms = float(
            np.mean([st.nixl_exposed_stall_s * 1e3 for st in self._completed])
        )

        hourly_cost = sum(self.workers[wid].gpu.hourly_cost_usd for wid in self.worker_order)
        run_cost_usd = hourly_cost * (makespan_s / 3600.0)
        cost_per_m_tok = run_cost_usd / max(total_tokens / 1e6, 1e-9)
        cost_per_m_good_tok = (
            run_cost_usd / (good_tokens / 1e6) if good_tokens > 0 else float("inf")
        )

        timeline = [
            {
                "timestamp_s": s.timestamp_s,
                "num_prefill": s.num_prefill,
                "num_decode": s.num_decode,
                "window_ttft_p95_ms": s.window_ttft_p95_ms,
                "window_itl_p95_ms": s.window_itl_p95_ms,
                "prefill_queue_depth": s.prefill_queue_depth,
                "decode_active_reqs": s.decode_active_reqs,
                "action": s.action,
                "reason": s.reason,
            }
            for s in self.planner.history
        ]

        return SimulationMetrics(
            config_name=self.config.name,
            mode=self.config.mode.value,
            router_type=self.config.router_type,
            nixl_mode=self.config.nixl_mode.value,
            num_requests=len(requests),
            completed_requests=len(self._completed),
            makespan_s=makespan_s,
            ttft_p50_ms=float(np.percentile(ttfts_ms, 50)),
            ttft_p95_ms=float(np.percentile(ttfts_ms, 95)),
            ttft_p99_ms=float(np.percentile(ttfts_ms, 99)),
            ttft_mean_ms=float(np.mean(ttfts_ms)),
            itl_p50_ms=float(np.percentile(all_itls_ms, 50)),
            itl_p95_ms=float(np.percentile(all_itls_ms, 95)),
            itl_p99_ms=float(np.percentile(all_itls_ms, 99)),
            itl_mean_ms=float(np.mean(all_itls_ms)),
            total_throughput_tok_s=total_tokens / makespan_s,
            output_throughput_tok_s=total_output_tokens / makespan_s,
            slo_goodput_pct=slo_goodput_pct,
            kv_cache_hit_rate_pct=kv_hit_rate_pct,
            host_offload_hit_rate_pct=offload_hit_rate_pct,
            avg_nixl_exposed_stall_ms=avg_nixl_stall_ms,
            cluster_hourly_cost_usd=hourly_cost,
            cost_per_million_tokens_usd=cost_per_m_tok,
            cost_per_million_goodput_tokens_usd=cost_per_m_good_tok
            if np.isfinite(cost_per_m_good_tok)
            else 999.0,
            rebalance_count=self._rebalance_count,
            planner_timeline=timeline,
        )
