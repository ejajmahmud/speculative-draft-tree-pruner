"""Speculative decoding draft tree validation, E[tau] computation, and pruning."""
import heapq
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


class DraftTreePrunerError(ValueError):
    """Raised when a draft token tree or pruning configuration is invalid."""


@dataclass(frozen=True)
class DraftNode:
    """Single node in a speculative decoding draft tree."""

    node_id: int
    parent_id: Optional[int]
    token_id: int
    token_text: str
    log_prob: float
    depth: int

    def __post_init__(self) -> None:
        if self.node_id < 0:
            raise DraftTreePrunerError("node_id must be non-negative.")
        if self.depth < 0:
            raise DraftTreePrunerError("depth must be non-negative.")
        if self.log_prob > 0.0:
            raise DraftTreePrunerError("log_prob must be <= 0.0.")
        if self.parent_id is None and self.depth != 0:
            raise DraftTreePrunerError("Root node (parent_id=None) must have depth=0.")


@dataclass(frozen=True)
class PrunerConfig:
    """Constraints governing speculative tree verification pruning."""

    max_verify_nodes: int = 16
    max_depth: int = 5
    min_cum_log_prob: float = -6.0
    max_children_per_node: int = 4
    draft_accept_calibration: float = 0.92

    def __post_init__(self) -> None:
        if self.max_verify_nodes < 1:
            raise DraftTreePrunerError("max_verify_nodes must be >= 1.")
        if self.max_depth < 1:
            raise DraftTreePrunerError("max_depth must be >= 1.")
        if self.min_cum_log_prob > 0.0:
            raise DraftTreePrunerError("min_cum_log_prob must be <= 0.0.")
        if self.max_children_per_node < 1:
            raise DraftTreePrunerError("max_children_per_node must be >= 1.")
        if not (0.0 < self.draft_accept_calibration <= 1.0):
            raise DraftTreePrunerError("draft_accept_calibration must be in (0, 1].")


@dataclass(frozen=True)
class PrunedNodeMetric:
    """Retained draft node along with its cumulative probability metadata."""

    node_id: int
    parent_id: Optional[int]
    depth: int
    token_text: str
    cum_log_prob: float
    cum_accept_prob: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "parent_id": self.parent_id,
            "depth": self.depth,
            "token_text": self.token_text,
            "cum_log_prob": round(self.cum_log_prob, 5),
            "cum_accept_prob": round(self.cum_accept_prob, 5),
        }


@dataclass(frozen=True)
class PrunedTreePlan:
    """Result of pruning a speculative draft tree for target-model verification."""

    root_id: int
    original_verify_nodes: int
    kept_verify_nodes: int
    kept_node_ids: Tuple[int, ...]
    pruned_node_ids: Tuple[int, ...]
    baseline_expected_tau: float
    pruned_expected_tau: float
    tau_retention_ratio: float
    verify_efficiency_gain: float
    kept_metrics: Tuple[PrunedNodeMetric, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "root_id": self.root_id,
            "original_verify_nodes": self.original_verify_nodes,
            "kept_verify_nodes": self.kept_verify_nodes,
            "kept_node_ids": list(self.kept_node_ids),
            "pruned_node_ids": list(self.pruned_node_ids),
            "baseline_expected_tau": round(self.baseline_expected_tau, 4),
            "pruned_expected_tau": round(self.pruned_expected_tau, 4),
            "tau_retention_ratio": round(self.tau_retention_ratio, 4),
            "verify_efficiency_gain": round(self.verify_efficiency_gain, 4),
            "kept_metrics": [m.to_dict() for m in self.kept_metrics],
        }


def _validate_and_index(
    nodes: Sequence[DraftNode],
) -> Tuple[int, Dict[int, DraftNode], Dict[int, List[int]]]:
    if not nodes:
        raise DraftTreePrunerError("Draft tree must contain at least a root node.")
    by_id: Dict[int, DraftNode] = {}
    roots: List[int] = []
    for n in nodes:
        if n.node_id in by_id:
            raise DraftTreePrunerError(f"Duplicate node_id: {n.node_id}")
        by_id[n.node_id] = n
        if n.parent_id is None:
            roots.append(n.node_id)

    if len(roots) != 1:
        raise DraftTreePrunerError(f"Expected exactly 1 root node, found {len(roots)}.")
    root_id = roots[0]

    children: Dict[int, List[int]] = {nid: [] for nid in by_id}
    for n in nodes:
        if n.parent_id is not None:
            if n.parent_id not in by_id:
                raise DraftTreePrunerError(f"Node {n.node_id} references missing parent {n.parent_id}.")
            parent = by_id[n.parent_id]
            if n.depth != parent.depth + 1:
                raise DraftTreePrunerError(
                    f"Node {n.node_id} depth {n.depth} != parent {parent.node_id} depth+1."
                )
            children[n.parent_id].append(n.node_id)

    # Verify all nodes are reachable from root (acyclic connected tree)
    visited: Set[int] = set()
    stack = [root_id]
    while stack:
        cur = stack.pop()
        if cur in visited:
            raise DraftTreePrunerError("Cycle detected in draft tree.")
        visited.add(cur)
        stack.extend(children[cur])
    if len(visited) != len(by_id):
        raise DraftTreePrunerError("Disconnected subgraph detected in draft tree.")

    return root_id, by_id, children


def _compute_cum_stats(
    root_id: int,
    by_id: Dict[int, DraftNode],
    children: Dict[int, List[int]],
    calibration: float,
) -> Dict[int, Tuple[float, float]]:
    """Compute (cum_log_prob, cum_accept_prob) for each non-root node."""
    stats: Dict[int, Tuple[float, float]] = {root_id: (0.0, 1.0)}
    queue: List[int] = [root_id]
    while queue:
        cur = queue.pop(0)
        cur_lp, cur_ap = stats[cur]
        for cid in children[cur]:
            cnode = by_id[cid]
            step_lp = cnode.log_prob
            cum_lp = cur_lp + step_lp
            # Calibrated probability that target agrees with draft at this step given parent accepted
            step_accept = min(1.0, math.exp(step_lp) * calibration)
            cum_ap = cur_ap * step_accept
            stats[cid] = (cum_lp, cum_ap)
            queue.append(cid)
    return stats


def compute_expected_tau(
    nodes: Sequence[DraftNode],
    active_ids: Optional[Set[int]] = None,
    calibration: float = 0.92,
) -> float:
    """Compute expected accepted draft token length E[tau] over active tree nodes."""
    root_id, by_id, children = _validate_and_index(nodes)
    stats = _compute_cum_stats(root_id, by_id, children, calibration)
    allowed = active_ids if active_ids is not None else set(by_id.keys())
    if root_id not in allowed:
        raise DraftTreePrunerError("active_ids must contain the root node.")
    # By linearity of expectation, E[accepted draft tokens] = sum_{v != root} P(path to v accepted).
    return sum(stats[nid][1] for nid in allowed if nid != root_id)


def prune_draft_tree(
    nodes: Sequence[DraftNode],
    config: Optional[PrunerConfig] = None,
) -> PrunedTreePlan:
    """Select the highest-E[tau] connected subtree respecting verify-width and depth caps."""
    cfg = config or PrunerConfig()
    root_id, by_id, children = _validate_and_index(nodes)
    stats = _compute_cum_stats(root_id, by_id, children, cfg.draft_accept_calibration)

    baseline_tau = sum(stats[nid][1] for nid in by_id if nid != root_id)
    original_verify_count = len(by_id) - 1

    # Best-first frontier expansion guarantees connectivity (a child enters frontier only when parent is kept)
    # and maximizes sum of cum_accept_prob == E[tau] for any budget k.
    kept_non_root: List[int] = []
    kept_set: Set[int] = {root_id}
    child_kept_counts: Dict[int, int] = {nid: 0 for nid in by_id}
    frontier: List[Tuple[float, int]] = []

    def push_children(parent_id: int) -> None:
        # Sort candidate children by highest cum_accept_prob so per-node cap keeps best children
        sorted_kids = sorted(
            children[parent_id],
            key=lambda cid: (-stats[cid][1], cid),
        )
        for cid in sorted_kids[: cfg.max_children_per_node]:
            cnode = by_id[cid]
            cum_lp, cum_ap = stats[cid]
            if cnode.depth <= cfg.max_depth and cum_lp >= cfg.min_cum_log_prob:
                heapq.heappush(frontier, (-cum_ap, cid))

    push_children(root_id)

    while frontier and len(kept_non_root) < cfg.max_verify_nodes:
        neg_ap, cid = heapq.heappop(frontier)
        parent_id = by_id[cid].parent_id
        assert parent_id is not None
        if child_kept_counts[parent_id] >= cfg.max_children_per_node:
            continue
        child_kept_counts[parent_id] += 1
        kept_non_root.append(cid)
        kept_set.add(cid)
        push_children(cid)

    kept_ordered = sorted(kept_non_root, key=lambda nid: (by_id[nid].depth, -stats[nid][1], nid))
    pruned_ids = tuple(sorted(nid for nid in by_id if nid not in kept_set))
    pruned_tau = sum(stats[nid][1] for nid in kept_ordered)
    tau_retention = (pruned_tau / baseline_tau) if baseline_tau > 1e-12 else 1.0

    base_eff = (baseline_tau / original_verify_count) if original_verify_count > 0 else 0.0
    new_eff = (pruned_tau / len(kept_ordered)) if kept_ordered else 0.0
    eff_gain = (new_eff / base_eff) if base_eff > 1e-12 else 1.0

    metrics = tuple(
        PrunedNodeMetric(
            node_id=nid,
            parent_id=by_id[nid].parent_id,
            depth=by_id[nid].depth,
            token_text=by_id[nid].token_text,
            cum_log_prob=stats[nid][0],
            cum_accept_prob=stats[nid][1],
        )
        for nid in kept_ordered
    )

    return PrunedTreePlan(
        root_id=root_id,
        original_verify_nodes=original_verify_count,
        kept_verify_nodes=len(kept_ordered),
        kept_node_ids=tuple(kept_ordered),
        pruned_node_ids=pruned_ids,
        baseline_expected_tau=baseline_tau,
        pruned_expected_tau=pruned_tau,
        tau_retention_ratio=tau_retention,
        verify_efficiency_gain=eff_gain,
        kept_metrics=metrics,
    )
