"""Realistic LLM serving workload generators (steady, agentic RAG, and shifting bursts).

Generates deterministic request streams with chained KV-cache prefix block hashes
for benchmarking disaggregated serving, KV-aware radix routing, and SLA planning.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


def chain_prefix_hashes(
    tag: str,
    num_blocks: int,
    parent_hash: int = 0,
) -> Tuple[int, ...]:
    """Deterministically build chained 64-bit KV block hashes for a prefix segment."""
    hashes: List[int] = []
    prev = parent_hash
    for idx in range(num_blocks):
        payload = f"{prev}:{tag}:{idx}".encode("utf-8")
        digest = hashlib.blake2b(payload, digest_size=8).digest()
        prev = int.from_bytes(digest, "little")
        hashes.append(prev)
    return tuple(hashes)


@dataclass(frozen=True)
class Request:
    """Single incoming inference request."""

    req_id: int
    arrival_time_s: float
    prompt_tokens: int
    output_tokens: int
    prefix_block_hashes: Tuple[int, ...]
    workload_phase: str = "steady"
    session_id: int = 0


def generate_steady_workload(
    rps: float,
    duration_s: float = 35.0,
    prompt_mean: int = 1800,
    prompt_std: int = 500,
    output_mean: int = 140,
    output_std: int = 45,
    shared_prefix_ratio: float = 0.45,
    num_shared_prefixes: int = 8,
    block_size: int = 16,
    seed: int = 42,
) -> List[Request]:
    """Generate a Poisson-arrival steady-state mixed chat/RAG workload."""
    rng = np.random.default_rng(seed)

    # Pre-build Zipf-sampled shared system/document prefixes
    prefix_blocks_len = max(1, int((prompt_mean * shared_prefix_ratio) // block_size))
    shared_pool = [
        chain_prefix_hashes(f"steady_doc_{i}", prefix_blocks_len)
        for i in range(num_shared_prefixes)
    ]
    zipf_weights = np.array([1.0 / ((i + 1) ** 1.1) for i in range(num_shared_prefixes)])
    zipf_weights /= zipf_weights.sum()

    requests: List[Request] = []
    t = 0.0
    req_id = 0
    while True:
        t += float(rng.exponential(1.0 / max(rps, 1e-6)))
        if t > duration_s:
            break
        prompt_tok = int(np.clip(rng.normal(prompt_mean, prompt_std), 256, 8192))
        output_tok = int(np.clip(rng.normal(output_mean, output_std), 24, 512))
        total_blocks = max(1, prompt_tok // block_size)

        doc_idx = int(rng.choice(num_shared_prefixes, p=zipf_weights))
        shared_prefix = shared_pool[doc_idx][: min(len(shared_pool[doc_idx]), total_blocks)]
        rem_blocks = total_blocks - len(shared_prefix)
        parent_h = shared_prefix[-1] if shared_prefix else 0
        tail = chain_prefix_hashes(f"req_{req_id}", rem_blocks, parent_hash=parent_h)

        requests.append(
            Request(
                req_id=req_id,
                arrival_time_s=t,
                prompt_tokens=prompt_tok,
                output_tokens=output_tok,
                prefix_block_hashes=shared_prefix + tail,
                workload_phase="steady",
                session_id=doc_idx,
            )
        )
        req_id += 1
    return requests


def generate_agentic_rag_workload(
    rps: float = 9.0,
    duration_s: float = 35.0,
    num_system_prompts: int = 3,
    docs_per_system: int = 4,
    block_size: int = 16,
    seed: int = 123,
) -> List[Request]:
    """Generate a multi-turn agentic / RAG workload with deep shared prefix trees.

    Hierarchy:
      System prompt (512 tok) -> RAG corpus doc (1536–2560 tok) -> Multi-turn history -> New user turn (192–384 tok)
    """
    rng = np.random.default_rng(seed)

    sys_blocks = 512 // block_size
    sys_prefixes = [
        chain_prefix_hashes(f"agent_sys_{s}", sys_blocks)
        for s in range(num_system_prompts)
    ]

    # Build (system -> document) shared prefix trees
    doc_prefixes: List[Tuple[int, ...]] = []
    for s_idx, sp in enumerate(sys_prefixes):
        for d_idx in range(docs_per_system):
            doc_len_blocks = int(rng.integers(96, 160))  # 1536..2560 tokens
            dp = chain_prefix_hashes(
                f"rag_doc_{s_idx}_{d_idx}", doc_len_blocks, parent_hash=sp[-1]
            )
            doc_prefixes.append(sp + dp)

    num_docs = len(doc_prefixes)
    doc_weights = np.array([1.0 / ((i + 1) ** 0.9) for i in range(num_docs)])
    doc_weights /= doc_weights.sum()

    # Maintain multi-turn sessions referencing a document prefix
    num_sessions = num_docs * 2
    session_prefixes: List[Tuple[int, ...]] = [
        doc_prefixes[i % num_docs] for i in range(num_sessions)
    ]
    session_turns: List[int] = [0] * num_sessions
    sess_weights = np.array([1.0 / ((i + 1) ** 0.85) for i in range(num_sessions)])
    sess_weights /= sess_weights.sum()

    requests: List[Request] = []
    t = 0.0
    req_id = 0
    while True:
        t += float(rng.exponential(1.0 / max(rps, 1e-6)))
        if t > duration_s:
            break
        sess_id = int(rng.choice(num_sessions, p=sess_weights))
        base_prefix = session_prefixes[sess_id]
        turn_idx = session_turns[sess_id]
        new_turn_blocks = int(rng.integers(12, 28))  # 192..448 new prompt tokens
        new_turn_hashes = chain_prefix_hashes(
            f"sess_{sess_id}_turn_{turn_idx}_{req_id}",
            new_turn_blocks,
            parent_hash=base_prefix[-1],
        )
        full_hashes = base_prefix + new_turn_hashes

        # Grow session history up to 4 turns before resetting to its RAG doc root
        if turn_idx < 3:
            session_prefixes[sess_id] = full_hashes
            session_turns[sess_id] = turn_idx + 1
        else:
            session_prefixes[sess_id] = doc_prefixes[sess_id % num_docs]
            session_turns[sess_id] = 0

        prompt_tokens = len(full_hashes) * block_size
        output_tokens = int(np.clip(rng.normal(96, 28), 24, 240))
        requests.append(
            Request(
                req_id=req_id,
                arrival_time_s=t,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                prefix_block_hashes=full_hashes,
                workload_phase="agentic_rag",
                session_id=sess_id,
            )
        )
        req_id += 1
    return requests


def generate_shifting_burst_workload(
    duration_s: float = 120.0,
    block_size: int = 16,
    seed: int = 777,
) -> List[Request]:
    """Generate a 3-phase shifting workload to benchmark Dynamic SLA Planning.

    Phase 1 (0 .. 35%):   Decode-heavy interactive reasoning (short prompts ~420 tok, long outputs ~220 tok)
    Phase 2 (35% .. 70%): Prefill-heavy long-context RAG burst (long prompts ~4200 tok, short outputs ~44 tok)
    Phase 3 (70% .. 100%): Return to decode-heavy chain-of-thought reasoning (prompts ~500 tok, outputs ~230 tok)
    """
    rng = np.random.default_rng(seed)
    p1_end = duration_s * 0.35
    p2_end = duration_s * 0.70

    # Shared prefixes for Phase 2 RAG burst
    rag_roots = [
        chain_prefix_hashes(f"burst_rag_{i}", 80) for i in range(6)  # 1280 tok shared root
    ]

    requests: List[Request] = []
    t = 0.0
    req_id = 0

    while t < duration_s:
        if t < p1_end:
            phase = "decode_heavy_chat"
            rps = 12.5
            t += float(rng.exponential(1.0 / rps))
            if t >= p1_end:
                t = p1_end + 0.05
                continue
            prompt_tok = int(np.clip(rng.normal(700, 140), 256, 1280))
            output_tok = int(np.clip(rng.normal(280, 50), 140, 420))
            n_blocks = max(1, prompt_tok // block_size)
            hashes = chain_prefix_hashes(f"p1_{req_id}", n_blocks)
        elif t < p2_end:
            phase = "prefill_burst_rag"
            rps = 10.2
            t += float(rng.exponential(1.0 / rps))
            if t >= p2_end:
                t = p2_end + 0.05
                continue
            prompt_tok = int(np.clip(rng.normal(4600, 650), 2800, 6800))
            output_tok = int(np.clip(rng.normal(40, 12), 16, 88))
            n_blocks = max(1, prompt_tok // block_size)
            root = rag_roots[req_id % len(rag_roots)]
            rem = max(0, n_blocks - len(root))
            tail = chain_prefix_hashes(f"p2_{req_id}", rem, parent_hash=root[-1])
            hashes = root[:n_blocks] + tail
        else:
            phase = "decode_heavy_reasoning"
            rps = 12.5
            t += float(rng.exponential(1.0 / rps))
            if t > duration_s:
                break
            prompt_tok = int(np.clip(rng.normal(720, 140), 256, 1280))
            output_tok = int(np.clip(rng.normal(285, 50), 140, 440))
            n_blocks = max(1, prompt_tok // block_size)
            hashes = chain_prefix_hashes(f"p3_{req_id}", n_blocks)

        requests.append(
            Request(
                req_id=req_id,
                arrival_time_s=t,
                prompt_tokens=prompt_tok,
                output_tokens=output_tok,
                prefix_block_hashes=hashes,
                workload_phase=phase,
                session_id=req_id % 12,
            )
        )
        req_id += 1
    return requests
