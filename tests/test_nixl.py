"""Unit tests for NIXL transfer plane and 3-tier KV offload manager."""

from __future__ import annotations

from dynamo_lab.hardware import GPU_SPECS, MODEL_SPECS, RooflineModel
from dynamo_lab.nixl import (
    INTERCONNECT_PROFILES,
    MultiTierKVOffloadManager,
    NIXLTransferModel,
    TransferMode,
)
from dynamo_lab.workload import chain_prefix_hashes


def test_nixl_pipelined_strictly_improves_over_sequential() -> None:
    model = MODEL_SPECS["Qwen2.5-32B-FP8"]
    h100 = GPU_SPECS["H100_SXM5"]
    roof = RooflineModel()
    ib = INTERCONNECT_PROFILES["INFINIBAND_NDR"]
    nvlink = INTERCONNECT_PROFILES["NVLINK_HOPPER"]

    for seq_len in (1024, 4096, 16384):
        prefill_s = roof.prefill_time_s(h100, model, new_tokens=seq_len)
        seq_res = NIXLTransferModel.estimate_transfer(
            model, seq_len, prefill_s, ib, TransferMode.SEQUENTIAL
        )
        pipe_res = NIXLTransferModel.estimate_transfer(
            model, seq_len, prefill_s, ib, TransferMode.LAYER_PIPELINED
        )
        nv_pipe = NIXLTransferModel.estimate_transfer(
            model, seq_len, prefill_s, nvlink, TransferMode.LAYER_PIPELINED
        )
        assert seq_res.exposed_stall_s == seq_res.raw_transfer_time_s
        assert pipe_res.exposed_stall_s < seq_res.exposed_stall_s * 0.25
        assert 0.8 <= pipe_res.overlap_efficiency <= 1.0
        assert nv_pipe.exposed_stall_s < pipe_res.exposed_stall_s


def test_multi_tier_kv_offload_demotion_and_reload() -> None:
    mgr = MultiTierKVOffloadManager(
        worker_id="w0",
        hbm_capacity_blocks=4,
        host_capacity_blocks=4,
        nvme_capacity_blocks=4,
        kv_bytes_per_block=4_194_304.0,  # 4 MB/block
        enable_offload=True,
    )
    p1 = chain_prefix_hashes("p1", 4)
    p2 = chain_prefix_hashes("p2", 4)
    p3 = chain_prefix_hashes("p3", 4)
    p4 = chain_prefix_hashes("p4", 4)

    assert mgr.insert_prefix(p1) == []
    # Inserting p2 demotes p1 from HBM -> Host RAM
    assert mgr.insert_prefix(p2) == []
    res_p1_host = mgr.lookup_prefix(p1)
    assert res_p1_host.hbm_hit_blocks == 0
    assert res_p1_host.host_hit_blocks == 4
    assert res_p1_host.reload_latency_s > 0.0

    # Inserting p3 demotes p1 from Host RAM -> NVMe
    assert mgr.insert_prefix(p3) == []
    res_p1_nvme = mgr.lookup_prefix(p1)
    assert res_p1_nvme.nvme_hit_blocks == 4
    assert res_p1_nvme.reload_latency_s > res_p1_host.reload_latency_s

    # Inserting p4 evicts p1 completely from NVMe
    evicted = mgr.insert_prefix(p4)
    assert len(evicted) == 4
    assert set(evicted) == set(p1)
