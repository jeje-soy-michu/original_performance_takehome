"""Lower bound computation for Branch-and-Bound pruning.

This module contains classes and functions for computing lower bounds
on schedule length, which are used to prune the search tree.

Classes:
    GraphInfo
        Precomputed dependency graph analysis including:
        - predecessors/successors lists
        - engine types for each instruction
        - depths (distance to sink in DAG)
        - engine counts for resource bounds

    BoundCalc
        Lower bound calculator using:
        - Critical path bound: longest remaining dependency chain
        - Resource bound: minimum cycles needed for remaining instructions
        - Combined bound: max of critical path and resource bounds

Functions:
    _compute_depths(successors) -> list[int]
        Compute depth (distance to sink) for each instruction.

    _build_graph_info(dep_nodes) -> GraphInfo
        Build precomputed graph analysis from dependency nodes.

The bounds are used for pruning: if lower_bound >= best_solution,
the current branch cannot improve on the best and is pruned.

Requirements addressed:
    11.1 - Code organized into separate modules by responsibility
    12.1 - Reuse existing data structures from compiler_types.py
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .types import DepNode
from .state import SLOT_LIMITS, SearchState


@dataclass
class GraphInfo:
    """Precomputed information about the dependency graph."""

    predecessors: list[list[int]]
    successors: list[list[int]]
    engines: list[str]
    depths: list[int]
    engine_counts: dict[str, int]


class BoundCalc:
    """Computes lower bounds for B&B pruning.

    Supports both O(n) fallback computation and O(1) incremental computation
    when SearchState has been initialized with init_incremental().
    """

    def __init__(self, graph_info: GraphInfo, slot_limits: dict[str, int] | None = None):
        """Initialize with precomputed graph information."""
        self.graph_info = graph_info
        self.slot_limits = slot_limits if slot_limits is not None else SLOT_LIMITS
        self.depths = graph_info.depths
        self.engines = graph_info.engines
        self.engine_counts = graph_info.engine_counts

    def critical_path_bound(self, state: SearchState) -> int:
        """Compute critical path lower bound.

        The critical path bound considers unscheduled instructions and their
        earliest possible start times based on scheduled predecessors.

        For each unscheduled instruction:
        - earliest_start = max(cycle_of[pred] + 1 for all scheduled predecessors)
        - completion_time = earliest_start + depth + 1

        The bound is the maximum completion time across all unscheduled instructions.

        Uses O(1) incremental computation when possible (simple depth-based),
        or O(n) tighter computation that considers predecessor constraints.
        """
        if not self.depths:
            return state.max_cycle

        # If nothing scheduled yet, use simple depth-based bound
        if not state.scheduled:
            if state.max_unscheduled_depth >= 0:
                return state.max_unscheduled_depth + 1
            return max(self.depths) + 1 if self.depths else 0

        # Tighter bound: consider earliest start times based on predecessors
        # This is O(n * avg_predecessors) but provides better pruning
        max_completion = state.max_cycle

        for idx in range(len(self.depths)):
            if idx in state.scheduled:
                continue

            # Compute earliest start based on scheduled predecessors
            predecessors = self.graph_info.predecessors[idx]
            earliest_start = 0
            for pred in predecessors:
                if pred in state.scheduled:
                    earliest_start = max(earliest_start, state.cycle_of[pred] + 1)

            # Completion time = earliest_start + remaining chain length
            # depth[idx] is the longest path from idx to any sink
            completion = earliest_start + self.depths[idx] + 1
            max_completion = max(max_completion, completion)

        return max_completion

    def resource_bound(self, state: SearchState) -> int:
        """Compute resource-based lower bound.

        The resource bound counts remaining unscheduled instructions per engine
        and computes the minimum cycles needed based on slot limits.

        This accounts for slots already used in existing cycles - we can only
        use the remaining slots in those cycles before needing new ones.

        Uses O(1) incremental computation if state.remaining_by_engine is set,
        otherwise falls back to O(n) computation.
        """
        # Use O(1) incremental computation if available
        if state.remaining_by_engine:
            remaining_by_engine = state.remaining_by_engine
        else:
            # Fallback: O(n) computation for states without incremental tracking
            remaining_by_engine = {e: 0 for e in self.slot_limits}
            for idx in range(len(self.engines)):
                if idx not in state.scheduled:
                    engine = self.engines[idx]
                    remaining_by_engine[engine] = remaining_by_engine.get(engine, 0) + 1

        # Compute minimum cycles needed for remaining instructions
        cycles_needed = state.max_cycle
        for engine, remaining in remaining_by_engine.items():
            if remaining > 0:
                limit = self.slot_limits.get(engine, 1)
                # Account for slots available in existing cycles (0 to max_cycle-1)
                available_in_existing = sum(
                    limit - state.slots_used.get(c, {}).get(engine, 0)
                    for c in range(state.max_cycle)
                )
                # How many instructions need new cycles beyond existing ones?
                need_new_cycles = max(0, remaining - available_in_existing)
                # Total cycles: existing + new cycles needed for this engine
                engine_cycles = state.max_cycle + math.ceil(need_new_cycles / limit)
                cycles_needed = max(cycles_needed, engine_cycles)

        return cycles_needed

    def lower_bound(self, state: SearchState) -> int:
        """Combined lower bound: max of critical path and resource bounds."""
        return max(self.critical_path_bound(state), self.resource_bound(state))


def _compute_depths(successors: list[list[int]], predecessors: list[list[int]]) -> list[int]:
    """Compute the depth of each node in the DAG.

    Depth is defined as the longest path from this node to any sink node.

    Args:
        successors: For each node, list of successor node indices.
        predecessors: For each node, list of predecessor node indices.
    """
    n = len(successors)

    if n == 0:
        return []

    depths: list[int] = [-1] * n
    remaining_successors = [len(successors[i]) for i in range(n)]

    ready: list[int] = []
    for i in range(n):
        if remaining_successors[i] == 0:
            depths[i] = 0
            ready.append(i)

    while ready:
        node = ready.pop()
        node_depth = depths[node]

        for pred in predecessors[node]:
            candidate_depth = 1 + node_depth
            if depths[pred] < candidate_depth:
                depths[pred] = candidate_depth

            remaining_successors[pred] -= 1

            if remaining_successors[pred] == 0:
                ready.append(pred)

    return depths


def _build_graph_info(dep_nodes: list[DepNode]) -> GraphInfo:
    """Build precomputed graph information from dependency nodes."""
    n = len(dep_nodes)

    if n == 0:
        return GraphInfo(
            predecessors=[],
            successors=[],
            engines=[],
            depths=[],
            engine_counts={engine: 0 for engine in SLOT_LIMITS},
        )

    node_to_idx: dict[int, int] = {id(node): idx for idx, node in enumerate(dep_nodes)}

    predecessors: list[list[int]] = []
    for node in dep_nodes:
        pred_indices = [node_to_idx[id(dep)] for dep in node.deps]
        predecessors.append(pred_indices)

    successors: list[list[int]] = [[] for _ in range(n)]
    for idx, preds in enumerate(predecessors):
        for pred_idx in preds:
            successors[pred_idx].append(idx)

    engines: list[str] = [node.ir_node.engine for node in dep_nodes]

    engine_counts: dict[str, int] = {engine: 0 for engine in SLOT_LIMITS}
    for engine in engines:
        if engine in engine_counts:
            engine_counts[engine] += 1
        else:
            engine_counts[engine] = 1

    depths = _compute_depths(successors, predecessors)

    return GraphInfo(
        predecessors=predecessors,
        successors=successors,
        engines=engines,
        depths=depths,
        engine_counts=engine_counts,
    )
