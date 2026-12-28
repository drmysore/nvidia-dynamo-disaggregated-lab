"""NVIDIA Dynamo KV-Cache-Aware Prefix Router and baseline routers.

Implements a global radix-tree KV block index (tracking cached prefix blocks
across workers via block-hash events) and Dynamo's joint-cost Smart Router:
    Score(w, r) = alpha * UnmatchedPrefillTokens(w, r) + beta * ActiveLoad(w)
alongside RoundRobinRouter and LeastLoadedRouter baselines.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


@dataclass
class WorkerLoadState:
    """Instantaneous load snapshot for a candidate prefill/monolithic worker."""

    worker_id: str
    queued_prefill_tokens: float
    active_requests: int
    kv_used_blocks: int
    kv_capacity_blocks: int
    prefill_speed_scale: float = 1.0  # Relative prefill speed (1.0 = H100)


class RadixNode:
    """Single node in the global KV-cache radix tree."""

    __slots__ = ("block_hash", "parent", "children", "workers")

    def __init__(self, block_hash: int, parent: Optional["RadixNode"] = None) -> None:
        self.block_hash: int = block_hash
        self.parent: Optional[RadixNode] = parent
        self.children: Dict[int, RadixNode] = {}
        self.workers: Set[str] = set()


class GlobalRadixKVIndex:
    """Global prefix-tree index of cached KV block hashes across cluster workers.

    Each KV block hash is a chained prefix hash H_i = hash(H_{i-1}, block_tokens_i),
    matching NVIDIA Dynamo's KVEventPublisher block-hash semantics.
    """

    def __init__(self) -> None:
        self.root = RadixNode(block_hash=0, parent=None)
        self._node_by_hash: Dict[int, RadixNode] = {}
        self._worker_blocks: Dict[str, Set[int]] = {}

    def insert_prefix(self, worker_id: str, block_hashes: Sequence[int]) -> None:
        """Record that worker_id now holds the KV blocks along block_hashes."""
        if not block_hashes:
            return
        w_blocks = self._worker_blocks.setdefault(worker_id, set())
        node = self.root
        for bh in block_hashes:
            child = node.children.get(bh)
            if child is None:
                child = RadixNode(block_hash=bh, parent=node)
                node.children[bh] = child
                self._node_by_hash[bh] = child
            child.workers.add(worker_id)
            w_blocks.add(bh)
            node = child

    def evict_blocks(self, worker_id: str, block_hashes: Iterable[int]) -> None:
        """Remove evicted block hashes for worker_id from the global radix index."""
        w_blocks = self._worker_blocks.get(worker_id)
        if not w_blocks:
            return
        for bh in block_hashes:
            w_blocks.discard(bh)
            node = self._node_by_hash.get(bh)
            if node is not None:
                node.workers.discard(worker_id)
                self._prune_if_empty(node)

    def clear_worker(self, worker_id: str) -> None:
        """Remove all block entries associated with worker_id (e.g., on role switch)."""
        w_blocks = self._worker_blocks.pop(worker_id, None)
        if not w_blocks:
            return
        for bh in list(w_blocks):
            node = self._node_by_hash.get(bh)
            if node is not None:
                node.workers.discard(worker_id)
                self._prune_if_empty(node)

    def _prune_if_empty(self, node: RadixNode) -> None:
        """Prune leaf nodes that hold no workers and no children."""
        curr: Optional[RadixNode] = node
        while curr is not None and curr is not self.root:
            if curr.workers or curr.children:
                break
            parent = curr.parent
            if parent is not None:
                parent.children.pop(curr.block_hash, None)
            self._node_by_hash.pop(curr.block_hash, None)
            curr = parent

    def match_prefix_blocks(
        self,
        block_hashes: Sequence[int],
        candidate_workers: Sequence[str],
    ) -> Dict[str, int]:
        """Compute longest contiguous matched KV prefix length (in blocks) per worker."""
        matched: Dict[str, int] = {w: 0 for w in candidate_workers}
        if not block_hashes or not candidate_workers:
            return matched

        active = set(candidate_workers)
        node = self.root
        for depth, bh in enumerate(block_hashes, start=1):
            child = node.children.get(bh)
            if child is None:
                break
            still_matching = active.intersection(child.workers)
            if not still_matching:
                break
            for w in still_matching:
                matched[w] = depth
            active = still_matching
            node = child
        return matched

    def total_indexed_entries(self) -> int:
        """Total (worker, block) entries currently indexed."""
        return sum(len(s) for s in self._worker_blocks.values())


@dataclass
class RoutingDecision:
    """Diagnostics for a single routing decision."""

    worker_id: str
    matched_prefix_tokens: int
    unmatched_tokens: int
    score: float


class BaseRouter:
    """Abstract router interface for prefill / monolithic worker selection."""

    name: str = "base"

    def __init__(self, kv_index: GlobalRadixKVIndex) -> None:
        self.kv_index = kv_index
        self.total_routed: int = 0
        self.total_matched_tokens: int = 0
        self.total_prompt_tokens: int = 0

    def select_worker(
        self,
        block_hashes: Sequence[int],
        prompt_tokens: int,
        block_size: int,
        worker_states: Sequence[WorkerLoadState],
    ) -> RoutingDecision:
        raise NotImplementedError

    def _record_stats(self, prompt_tokens: int, matched_tokens: int) -> None:
        self.total_routed += 1
        self.total_prompt_tokens += prompt_tokens
        self.total_matched_tokens += matched_tokens

    @property
    def hit_rate_pct(self) -> float:
        if self.total_prompt_tokens <= 0:
            return 0.0
        return 100.0 * self.total_matched_tokens / self.total_prompt_tokens


class RoundRobinRouter(BaseRouter):
    """Baseline stateless round-robin router."""

    name = "round_robin"

    def __init__(self, kv_index: GlobalRadixKVIndex) -> None:
        super().__init__(kv_index)
        self._cursor: int = 0

    def select_worker(
        self,
        block_hashes: Sequence[int],
        prompt_tokens: int,
        block_size: int,
        worker_states: Sequence[WorkerLoadState],
    ) -> RoutingDecision:
        if not worker_states:
            raise ValueError("No candidate workers available for routing")
        chosen = worker_states[self._cursor % len(worker_states)]
        self._cursor += 1
        matched_map = self.kv_index.match_prefix_blocks(block_hashes, [chosen.worker_id])
        matched_tokens = min(prompt_tokens, matched_map[chosen.worker_id] * block_size)
        unmatched = max(0, prompt_tokens - matched_tokens)
        self._record_stats(prompt_tokens, matched_tokens)
        return RoutingDecision(
            worker_id=chosen.worker_id,
            matched_prefix_tokens=matched_tokens,
            unmatched_tokens=unmatched,
            score=float(unmatched),
        )


class LeastLoadedRouter(BaseRouter):
    """Baseline load-aware router ignoring KV prefix locality."""

    name = "least_loaded"

    def select_worker(
        self,
        block_hashes: Sequence[int],
        prompt_tokens: int,
        block_size: int,
        worker_states: Sequence[WorkerLoadState],
    ) -> RoutingDecision:
        if not worker_states:
            raise ValueError("No candidate workers available for routing")
        chosen = min(
            worker_states,
            key=lambda w: (
                w.queued_prefill_tokens / max(w.prefill_speed_scale, 1e-6),
                w.active_requests,
                w.worker_id,
            ),
        )
        matched_map = self.kv_index.match_prefix_blocks(block_hashes, [chosen.worker_id])
        matched_tokens = min(prompt_tokens, matched_map[chosen.worker_id] * block_size)
        unmatched = max(0, prompt_tokens - matched_tokens)
        self._record_stats(prompt_tokens, matched_tokens)
        return RoutingDecision(
            worker_id=chosen.worker_id,
            matched_prefix_tokens=matched_tokens,
            unmatched_tokens=unmatched,
            score=chosen.queued_prefill_tokens,
        )


class KVAwareRadixRouter(BaseRouter):
    """NVIDIA Dynamo KV-Cache-Aware Smart Router.

    Minimizes the joint cost function across candidate workers:
        Score(w, r) = alpha * UnmatchedPrefillTokens(w, r) + beta * ActiveLoad(w)

    where ActiveLoad(w) reflects queued prefill tokens normalized by worker speed
    plus active request pressure, naturally balancing prefix cache reuse against
    queue buildup and hot-spotting.
    """

    name = "kv_aware_radix"

    def __init__(
        self,
        kv_index: GlobalRadixKVIndex,
        alpha: float = 1.0,
        beta: float = 0.85,
        active_req_weight: float = 64.0,
    ) -> None:
        super().__init__(kv_index)
        self.alpha = alpha
        self.beta = beta
        self.active_req_weight = active_req_weight

    def score_worker(
        self,
        state: WorkerLoadState,
        prompt_tokens: int,
        matched_tokens: int,
    ) -> float:
        """Compute Dynamo joint routing cost Score(w, r)."""
        unmatched_tokens = max(0, prompt_tokens - matched_tokens)
        active_load = (
            state.queued_prefill_tokens + state.active_requests * self.active_req_weight
        ) / max(state.prefill_speed_scale, 1e-6)
        return self.alpha * float(unmatched_tokens) + self.beta * active_load

    def select_worker(
        self,
        block_hashes: Sequence[int],
        prompt_tokens: int,
        block_size: int,
        worker_states: Sequence[WorkerLoadState],
    ) -> RoutingDecision:
        if not worker_states:
            raise ValueError("No candidate workers available for routing")
        worker_ids = [w.worker_id for w in worker_states]
        matched_blocks = self.kv_index.match_prefix_blocks(block_hashes, worker_ids)

        best_decision: Optional[RoutingDecision] = None
        for state in worker_states:
            m_tokens = min(prompt_tokens, matched_blocks[state.worker_id] * block_size)
            unmatched = max(0, prompt_tokens - m_tokens)
            score = self.score_worker(state, prompt_tokens, m_tokens)
            if best_decision is None or score < best_decision.score:
                best_decision = RoutingDecision(
                    worker_id=state.worker_id,
                    matched_prefix_tokens=m_tokens,
                    unmatched_tokens=unmatched,
                    score=score,
                )

        assert best_decision is not None
        self._record_stats(prompt_tokens, best_decision.matched_prefix_tokens)
        return best_decision
