"""NIXL (NVIDIA Inference Xfer Library) zero-copy KV transfer plane & multi-tier offload.

Models asynchronous Prefill -> Decode KV-cache block transfers over NVLink and
InfiniBand/RoCE RDMA comparing:
  - Sequential (wait-for-full-KV) transfer
  - Layer-Wise Pipelined NIXL transfer (overlapping layer l RDMA/NVLink write with layer l+1 compute)
and a 3-tier KV-cache offload hierarchy (GPU HBM -> Host RAM -> Local NVMe).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

from .hardware import ModelSpec


class TransferMode(str, Enum):
    SEQUENTIAL = "sequential"
    LAYER_PIPELINED = "layer_pipelined"


@dataclass(frozen=True)
class InterconnectProfile:
    """Physical bandwidth and setup latency profile of a NIXL transport fabric."""

    name: str
    raw_bandwidth_gbps: float
    effective_bandwidth_gbps: float
    handshake_latency_us: float        # Control-plane metadata + descriptor setup
    per_layer_descriptor_us: float     # Async NIXL descriptor post overhead per layer


INTERCONNECT_PROFILES: Dict[str, InterconnectProfile] = {
    "NVLINK_HOPPER": InterconnectProfile(
        name="NVLINK_HOPPER",
        raw_bandwidth_gbps=900.0,
        effective_bandwidth_gbps=720.0,
        handshake_latency_us=8.0,
        per_layer_descriptor_us=1.5,
    ),
    "NVLINK_BLACKWELL": InterconnectProfile(
        name="NVLINK_BLACKWELL",
        raw_bandwidth_gbps=1800.0,
        effective_bandwidth_gbps=1440.0,
        handshake_latency_us=6.0,
        per_layer_descriptor_us=1.0,
    ),
    "INFINIBAND_NDR": InterconnectProfile(
        name="INFINIBAND_NDR",
        raw_bandwidth_gbps=50.0,       # 400 Gb/s per GPU port
        effective_bandwidth_gbps=44.0,
        handshake_latency_us=18.0,
        per_layer_descriptor_us=3.5,
    ),
    "ROCE_V2": InterconnectProfile(
        name="ROCE_V2",
        raw_bandwidth_gbps=50.0,
        effective_bandwidth_gbps=38.0,
        handshake_latency_us=25.0,
        per_layer_descriptor_us=4.5,
    ),
    "PCIE_GEN5_HOST": InterconnectProfile(
        name="PCIE_GEN5_HOST",
        raw_bandwidth_gbps=64.0,
        effective_bandwidth_gbps=50.0,
        handshake_latency_us=12.0,
        per_layer_descriptor_us=2.0,
    ),
    "NVME_GDS": InterconnectProfile(
        name="NVME_GDS",
        raw_bandwidth_gbps=16.0,
        effective_bandwidth_gbps=14.0,
        handshake_latency_us=80.0,
        per_layer_descriptor_us=8.0,
    ),
}


@dataclass(frozen=True)
class NIXLTransferResult:
    """Result of transferring a request's KV cache from Prefill to Decode via NIXL."""

    total_kv_bytes: float
    raw_transfer_time_s: float
    exposed_stall_s: float
    overlapped_time_s: float
    overlap_efficiency: float
    mode: TransferMode
    interconnect: str


class NIXLTransferModel:
    """Analytical + event-level model of NVIDIA NIXL KV-cache transfers."""

    @staticmethod
    def estimate_transfer(
        model: ModelSpec,
        seq_len_tokens: int,
        prefill_time_s: float,
        interconnect: InterconnectProfile,
        mode: TransferMode = TransferMode.LAYER_PIPELINED,
        tp_size: int = 1,
        congestion_factor: float = 1.0,
    ) -> NIXLTransferResult:
        """Compute raw KV transfer duration and exposed TTFT stall after prefill.

        In SEQUENTIAL mode, the full KV payload begins transferring only after all
        transformer layers finish prefill, exposing 100% of transfer time as TTFT stall.

        In LAYER_PIPELINED mode, NIXL posts an asynchronous zero-copy transfer for
        layer l's KV slice immediately upon layer l finishing prefill attention,
        overlapping layer l transfer with layers l+1..L-1 compute on a serialized
        NIC/NVLink copy queue.
        """
        if seq_len_tokens <= 0:
            return NIXLTransferResult(
                total_kv_bytes=0.0,
                raw_transfer_time_s=0.0,
                exposed_stall_s=0.0,
                overlapped_time_s=0.0,
                overlap_efficiency=1.0,
                mode=mode,
                interconnect=interconnect.name,
            )

        total_kv_bytes = seq_len_tokens * model.kv_bytes_per_token(tp_size=tp_size)
        eff_bw_bps = (interconnect.effective_bandwidth_gbps * 1e9) / max(congestion_factor, 1.0)
        handshake_s = interconnect.handshake_latency_us * 1e-6
        raw_transfer_s = handshake_s + total_kv_bytes / eff_bw_bps

        if mode == TransferMode.SEQUENTIAL:
            return NIXLTransferResult(
                total_kv_bytes=total_kv_bytes,
                raw_transfer_time_s=raw_transfer_s,
                exposed_stall_s=raw_transfer_s,
                overlapped_time_s=0.0,
                overlap_efficiency=0.0,
                mode=mode,
                interconnect=interconnect.name,
            )

        # Layer-wise pipelined recurrence across all transformer layers
        num_layers = model.num_layers
        layer_compute_s = prefill_time_s / num_layers
        layer_kv_bytes = total_kv_bytes / num_layers
        layer_xfer_s = (
            interconnect.per_layer_descriptor_us * 1e-6 + layer_kv_bytes / eff_bw_bps
        )

        xfer_end = handshake_s
        for layer_idx in range(num_layers):
            compute_end = (layer_idx + 1) * layer_compute_s
            xfer_start = max(compute_end, xfer_end)
            xfer_end = xfer_start + layer_xfer_s

        exposed_stall_s = max(0.0, xfer_end - prefill_time_s)
        overlapped_s = max(0.0, raw_transfer_s - exposed_stall_s)
        overlap_eff = overlapped_s / raw_transfer_s if raw_transfer_s > 0 else 1.0

        return NIXLTransferResult(
            total_kv_bytes=total_kv_bytes,
            raw_transfer_time_s=raw_transfer_s,
            exposed_stall_s=exposed_stall_s,
            overlapped_time_s=overlapped_s,
            overlap_efficiency=min(1.0, max(0.0, overlap_eff)),
            mode=mode,
            interconnect=interconnect.name,
        )


@dataclass
class OffloadLookupResult:
    """Breakdown of prefix block hits across HBM, Host DRAM, and NVMe tiers."""

    hbm_hit_blocks: int
    host_hit_blocks: int
    nvme_hit_blocks: int
    reload_latency_s: float

    @property
    def total_hit_blocks(self) -> int:
        return self.hbm_hit_blocks + self.host_hit_blocks + self.nvme_hit_blocks


class MultiTierKVOffloadManager:
    """Per-worker 3-tier LRU KV-cache manager (GPU HBM -> Host RAM -> NVMe).

    Tracks contiguous prefix hits across memory tiers and computes NIXL PCIe/GDS
    reload latency for offloaded blocks. Evicted blocks demote HBM -> Host -> NVMe.
    """

    def __init__(
        self,
        worker_id: str,
        hbm_capacity_blocks: int,
        host_capacity_blocks: int,
        nvme_capacity_blocks: int,
        kv_bytes_per_block: float,
        host_interconnect: InterconnectProfile = INTERCONNECT_PROFILES["PCIE_GEN5_HOST"],
        nvme_interconnect: InterconnectProfile = INTERCONNECT_PROFILES["NVME_GDS"],
        enable_offload: bool = True,
    ) -> None:
        self.worker_id = worker_id
        self.hbm_capacity_blocks = max(1, hbm_capacity_blocks)
        self.host_capacity_blocks = max(0, host_capacity_blocks) if enable_offload else 0
        self.nvme_capacity_blocks = max(0, nvme_capacity_blocks) if enable_offload else 0
        self.kv_bytes_per_block = kv_bytes_per_block
        self.host_interconnect = host_interconnect
        self.nvme_interconnect = nvme_interconnect
        self.enable_offload = enable_offload

        self.hbm_lru: OrderedDict[int, None] = OrderedDict()
        self.host_lru: OrderedDict[int, None] = OrderedDict()
        self.nvme_lru: OrderedDict[int, None] = OrderedDict()

        self.stats_hbm_hits: int = 0
        self.stats_host_hits: int = 0
        self.stats_nvme_hits: int = 0
        self.stats_misses: int = 0

    def lookup_prefix(self, block_hashes: Sequence[int]) -> OffloadLookupResult:
        """Check contiguous prefix hits across HBM, Host RAM, and NVMe tiers."""
        hbm_hits = 0
        host_hits = 0
        nvme_hits = 0

        for bh in block_hashes:
            if bh in self.hbm_lru:
                self.hbm_lru.move_to_end(bh)
                hbm_hits += 1
            elif self.enable_offload and bh in self.host_lru:
                self.host_lru.move_to_end(bh)
                host_hits += 1
            elif self.enable_offload and bh in self.nvme_lru:
                self.nvme_lru.move_to_end(bh)
                nvme_hits += 1
            else:
                break

        misses = max(0, len(block_hashes) - (hbm_hits + host_hits + nvme_hits))
        self.stats_hbm_hits += hbm_hits
        self.stats_host_hits += host_hits
        self.stats_nvme_hits += nvme_hits
        self.stats_misses += misses

        reload_s = 0.0
        if host_hits > 0:
            host_bytes = host_hits * self.kv_bytes_per_block
            reload_s += (
                self.host_interconnect.handshake_latency_us * 1e-6
                + host_bytes / (self.host_interconnect.effective_bandwidth_gbps * 1e9)
            )
        if nvme_hits > 0:
            nvme_bytes = nvme_hits * self.kv_bytes_per_block
            reload_s += (
                self.nvme_interconnect.handshake_latency_us * 1e-6
                + nvme_bytes / (self.nvme_interconnect.effective_bandwidth_gbps * 1e9)
            )

        return OffloadLookupResult(
            hbm_hit_blocks=hbm_hits,
            host_hit_blocks=host_hits,
            nvme_hit_blocks=nvme_hits,
            reload_latency_s=reload_s,
        )

    def insert_prefix(self, block_hashes: Sequence[int]) -> List[int]:
        """Insert/promote prefix blocks into HBM, returning blocks fully evicted from all cached tiers."""
        fully_evicted: List[int] = []
        for bh in block_hashes:
            if bh in self.hbm_lru:
                self.hbm_lru.move_to_end(bh)
                continue
            self.host_lru.pop(bh, None)
            self.nvme_lru.pop(bh, None)
            self.hbm_lru[bh] = None

            if len(self.hbm_lru) > self.hbm_capacity_blocks:
                victim, _ = self.hbm_lru.popitem(last=False)
                if self.host_capacity_blocks > 0:
                    self.host_lru[victim] = None
                    if len(self.host_lru) > self.host_capacity_blocks:
                        host_victim, _ = self.host_lru.popitem(last=False)
                        if self.nvme_capacity_blocks > 0:
                            self.nvme_lru[host_victim] = None
                            if len(self.nvme_lru) > self.nvme_capacity_blocks:
                                nvme_victim, _ = self.nvme_lru.popitem(last=False)
                                fully_evicted.append(nvme_victim)
                        else:
                            fully_evicted.append(host_victim)
                else:
                    fully_evicted.append(victim)
        return fully_evicted

    def clear(self) -> List[int]:
        """Clear all tiers (e.g., when a worker changes serving role)."""
        evicted = list(self.hbm_lru.keys()) + list(self.host_lru.keys()) + list(self.nvme_lru.keys())
        self.hbm_lru.clear()
        self.host_lru.clear()
        self.nvme_lru.clear()
        return evicted

    @property
    def used_hbm_blocks(self) -> int:
        return len(self.hbm_lru)
