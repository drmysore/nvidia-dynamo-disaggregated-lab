"""Unit tests for GlobalRadixKVIndex and KV-Aware Radix Router."""

from __future__ import annotations

from dynamo_lab.router import (
    GlobalRadixKVIndex,
    KVAwareRadixRouter,
    LeastLoadedRouter,
    RoundRobinRouter,
    WorkerLoadState,
)
from dynamo_lab.workload import chain_prefix_hashes


def test_radix_index_insert_match_and_eviction() -> None:
    idx = GlobalRadixKVIndex()
    sys_h = chain_prefix_hashes("sys", 10)
    doc_a = sys_h + chain_prefix_hashes("doc_a", 20, parent_hash=sys_h[-1])
    doc_b = sys_h + chain_prefix_hashes("doc_b", 20, parent_hash=sys_h[-1])

    idx.insert_prefix("w0", doc_a)
    idx.insert_prefix("w1", doc_b)

    # Query sharing doc_a matches 30 blocks on w0 and 10 shared sys blocks on w1
    query = doc_a + chain_prefix_hashes("turn1", 5, parent_hash=doc_a[-1])
    matches = idx.match_prefix_counts if hasattr(idx, "match_prefix_counts") else idx.match_prefix_blocks
    res = matches(query, ["w0", "w1", "w2"])
    assert res["w0"] == 30
    assert res["w1"] == 10
    assert res["w2"] == 0

    # Evicting tail block of sys on w0 breaks contiguous prefix at block 9
    idx.evict_blocks("w0", [sys_h[-1]])
    res_after = idx.match_prefix_blocks(query, ["w0", "w1"])
    assert res_after["w0"] == 9
    assert res_after["w1"] == 10

    idx.clear_worker("w1")
    res_cleared = idx.match_prefix_blocks(query, ["w0", "w1"])
    assert res_cleared["w1"] == 0


def test_kv_aware_router_joint_cost_and_load_balance() -> None:
    idx = GlobalRadixKVIndex()
    prefix = chain_prefix_hashes("rag_doc", 64)  # 1024 tokens at block_size=16
    query = prefix + chain_prefix_hashes("user_q", 16, parent_hash=prefix[-1])  # 1280 tokens
    idx.insert_prefix("w0", prefix)

    router = KVAwareRadixRouter(idx, alpha=1.0, beta=0.85, active_req_weight=0.0)

    # Case 1: Light load on w0 -> KV-aware router prefers w0 for 1024-token cache hit
    states_light = [
        WorkerLoadState("w0", queued_prefill_tokens=200.0, active_requests=1, kv_used_blocks=64, kv_capacity_blocks=1000),
        WorkerLoadState("w1", queued_prefill_tokens=0.0, active_requests=0, kv_used_blocks=0, kv_capacity_blocks=1000),
    ]
    dec1 = router.select_worker(query, prompt_tokens=1280, block_size=16, worker_states=states_light)
    assert dec1.worker_id == "w0"
    assert dec1.matched_prefix_tokens == 1024
    assert dec1.unmatched_tokens == 256

    # Case 2: Severe queue hot-spot on w0 -> joint cost function shifts request to idle w1
    states_hot = [
        WorkerLoadState("w0", queued_prefill_tokens=4000.0, active_requests=4, kv_used_blocks=64, kv_capacity_blocks=1000),
        WorkerLoadState("w1", queued_prefill_tokens=0.0, active_requests=0, kv_used_blocks=0, kv_capacity_blocks=1000),
    ]
    dec2 = router.select_worker(query, prompt_tokens=1280, block_size=16, worker_states=states_hot)
    assert dec2.worker_id == "w1"
    assert dec2.matched_prefix_tokens == 0


def test_kv_router_outperforms_baselines_on_repeated_prefixes() -> None:
    docs = [chain_prefix_hashes(f"doc_{i}", 40) for i in range(7)]
    states = [
        WorkerLoadState(f"w{i}", queued_prefill_tokens=0.0, active_requests=0, kv_used_blocks=0, kv_capacity_blocks=500)
        for i in range(4)
    ]

    hit_rates = {}
    for cls in (RoundRobinRouter, LeastLoadedRouter, KVAwareRadixRouter):
        idx = GlobalRadixKVIndex()
        router = cls(idx)
        for step in range(56):
            doc = docs[step % 7]
            q = doc + chain_prefix_hashes(f"q_{step}", 8, parent_hash=doc[-1])
            dec = router.select_worker(q, prompt_tokens=48 * 16, block_size=16, worker_states=states)
            idx.insert_prefix(dec.worker_id, q)
        hit_rates[router.name] = router.hit_rate_pct

    assert hit_rates["kv_aware_radix"] > hit_rates["round_robin"]
    assert hit_rates["kv_aware_radix"] > 70.0
