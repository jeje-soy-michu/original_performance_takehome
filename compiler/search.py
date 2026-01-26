"""Main Branch-and-Bound search loop.

This module contains the BBScheduler class and the main search algorithm
for finding optimal instruction schedules.

Classes:
    BBScheduler
        Branch-and-Bound optimal instruction scheduler.

    ScheduleResult
        Dataclass containing:
        - cycle_assignments: list[int] - cycle for each instruction
        - num_cycles: int - total schedule length
        - is_optimal: bool - True if proven optimal
        - nodes_explored: int - search tree nodes visited

Functions:
    bb_schedule(dep_nodes) -> list[dict[str, list[tuple]]]
        Main entry point for scheduling a dependency graph.

    should_branch(classes, state, graph_info) -> bool
        Determine if branching is necessary for optimality.

    _has_slot_contention(classes, state, graph_info) -> bool
        Check if multiple classes compete for slots at the same cycle.

Requirements addressed:
    4.1, 4.2, 4.3, 4.4 - Simplify search logic
    7.1, 7.2, 7.3, 7.4 - Correct inter-class branching
    9.1, 9.2, 9.3, 9.4 - Remove ineffective optimizations
    11.1 - Code organized into separate modules by responsibility
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TYPE_CHECKING

from .types import DepNode
from .state import SearchState, SLOT_LIMITS
from .bounds import BoundCalc, GraphInfo, _build_graph_info
from .equivalence import EquivalenceClass, EquivalenceCache

if TYPE_CHECKING:
    from .scheduler import AllocationState


# Engine type literal for type hints
EngineType = Literal["alu", "valu", "load", "store", "flow"]

# Vector length constant
VLEN = 8

# Node limit for safety - fall back to best found if we explore too many nodes
NODE_LIMIT = 1_000_000


@dataclass
class ScheduleResult:
    """Result of B&B scheduling."""

    cycle_assignments: list[int]
    num_cycles: int
    is_optimal: bool
    nodes_explored: int


def _find_earliest_feasible_cycle(
    idx: int,
    state: SearchState,
    graph_info: GraphInfo,
) -> int:
    """Find the earliest cycle where instruction idx can be scheduled."""
    engine = graph_info.engines[idx]
    predecessors = graph_info.predecessors[idx]

    earliest = state.earliest_cycle(idx, predecessors)

    cycle = earliest
    while not state.can_schedule_at(idx, cycle, engine):
        cycle += 1

    return cycle


def _has_slot_contention(
    classes: list[EquivalenceClass],
    state: SearchState,
    graph_info: GraphInfo,
) -> bool:
    """Check if multiple classes compete for slots at the same cycle."""
    by_engine: dict[str, list[EquivalenceClass]] = {}
    for eq_class in classes:
        if eq_class.engine not in by_engine:
            by_engine[eq_class.engine] = []
        by_engine[eq_class.engine].append(eq_class)

    for engine, engine_classes in by_engine.items():
        if len(engine_classes) <= 1:
            continue

        cycle_demand: dict[int, int] = {}
        for eq_class in engine_classes:
            idx = eq_class.representative
            cycle = _find_earliest_feasible_cycle(idx, state, graph_info)
            cycle_demand[cycle] = cycle_demand.get(cycle, 0) + eq_class.size

        slot_limit = SLOT_LIMITS[engine]
        for cycle, demand in cycle_demand.items():
            current = state.slots_used.get(cycle, {}).get(engine, 0)
            if current + demand > slot_limit:
                return True

    return False


def should_branch(
    classes: list[EquivalenceClass],
    state: SearchState,
    graph_info: GraphInfo,
) -> bool:
    """Determine if branching is necessary for optimality.

    Branching is needed when the order of scheduling classes matters for
    finding the optimal solution. This happens when:
    1. Some instructions are delayed (can't schedule at their earliest
       dependency-allowed cycle due to slot contention), AND
    2. There exist non-delayed instructions in other classes that could
       potentially use those slots instead.

    We check ALL members of ALL classes, not just representatives, because
    members within a class may have different delay status.
    """
    if len(classes) <= 1:
        return False

    # Check all members of all classes for delay status
    # Track which classes have delayed members and which have non-delayed members
    classes_with_delayed: set[int] = set()
    classes_with_non_delayed: set[int] = set()

    for class_idx, eq_class in enumerate(classes):
        for idx in eq_class.members:
            earliest_dep = state.earliest_cycle(idx, graph_info.predecessors[idx])
            earliest_feasible = _find_earliest_feasible_cycle(idx, state, graph_info)
            if earliest_feasible > earliest_dep:
                classes_with_delayed.add(class_idx)
            else:
                classes_with_non_delayed.add(class_idx)

    # If no instructions are delayed anywhere, check for slot contention
    if not classes_with_delayed:
        return _has_slot_contention(classes, state, graph_info)

    # Branching is needed if:
    # - The first class has any delayed member, AND
    # - Any other class has a non-delayed member
    # This means scheduling a different class first might avoid the delay
    first_class_has_delayed = 0 in classes_with_delayed
    other_classes_have_non_delayed = bool(classes_with_non_delayed - {0})

    if first_class_has_delayed and other_classes_have_non_delayed:
        return True

    return False


def _select_instruction(
    ready: set[int],
    depths: list[int],
    state: SearchState | None = None,
    predecessors: list[list[int]] | None = None,
    engines: list[str] | None = None,
) -> int:
    """Select next instruction to schedule from ready set."""
    if not ready:
        raise ValueError("Cannot select from empty ready set")

    return max(ready, key=lambda idx: (depths[idx], -idx))


def _get_feasible_cycles(
    state: SearchState,
    idx: int,
    predecessors: list[int],
    engine: str,
) -> list[int]:
    """Get cycles where instruction idx can be scheduled."""
    earliest = state.earliest_cycle(idx, predecessors)

    feasible = []
    for cycle in range(earliest, state.max_cycle + 2):
        if state.can_schedule_at(idx, cycle, engine):
            feasible.append(cycle)

    return feasible


class BBScheduler:
    """Branch-and-Bound optimal instruction scheduler."""

    def __init__(self, dep_nodes: list[DepNode]):
        """Initialize scheduler with dependency graph."""
        self.dep_nodes = dep_nodes
        self.graph_info = _build_graph_info(dep_nodes)
        self.bound_calc = BoundCalc(self.graph_info)
        self.best_solution: ScheduleResult | None = None
        self.nodes_explored = 0
        self.global_lb = 0
        # Cached greedy result to avoid duplicate computation
        self._greedy_assignments: list[int] | None = None
        # Precomputed equivalence class cache for O(r) class construction
        self._eq_cache = EquivalenceCache(
            self.graph_info.depths, self.graph_info.engines
        ) if dep_nodes else None

    def schedule(self) -> ScheduleResult:
        """Find optimal schedule using B&B search."""
        if not self.dep_nodes:
            return ScheduleResult(
                cycle_assignments=[],
                num_cycles=0,
                is_optimal=True,
                nodes_explored=0,
            )

        # Compute greedy schedule once and cache
        initial_bound, greedy_assignments = self._compute_greedy_schedule()
        self._greedy_assignments = greedy_assignments

        state = SearchState()
        # Initialize incremental tracking for O(1) bound computation
        state.init_incremental(self.graph_info.engines, self.graph_info.depths)

        for idx, preds in enumerate(self.graph_info.predecessors):
            if not preds:
                state.ready.add(idx)

        global_lb = self.bound_calc.lower_bound(state)

        if initial_bound == global_lb:
            return ScheduleResult(
                cycle_assignments=greedy_assignments,
                num_cycles=initial_bound,
                is_optimal=True,
                nodes_explored=0,
            )

        self.global_lb = global_lb

        self.best_solution = ScheduleResult(
            cycle_assignments=[0] * len(self.dep_nodes),
            num_cycles=initial_bound + 1,
            is_optimal=False,
            nodes_explored=0,
        )

        self._search_iterative(state)

        self.best_solution.nodes_explored = self.nodes_explored
        # Only mark as optimal if we completed the search without hitting NODE_LIMIT
        self.best_solution.is_optimal = (self.nodes_explored <= NODE_LIMIT)

        return self.best_solution

    def _compute_greedy_schedule(self) -> tuple[int, list[int]]:
        """Compute greedy schedule and return (num_cycles, assignments)."""
        from .scheduler import schedule

        bundles = schedule(self.dep_nodes, debug=False)
        assignments = [dn.scheduled_index for dn in self.dep_nodes]

        # Reset state for B&B search
        for dn in self.dep_nodes:
            dn.scheduled_index = None

        return len(bundles), assignments

    def _update_best(self, state: SearchState) -> None:
        """Update best solution from current complete schedule."""
        cycle_assignments = [0] * len(self.dep_nodes)
        for idx, cycle in state.cycle_of.items():
            cycle_assignments[idx] = cycle

        self.best_solution = ScheduleResult(
            cycle_assignments=cycle_assignments,
            num_cycles=state.max_cycle,
            is_optimal=False,
            nodes_explored=self.nodes_explored,
        )

    def _update_ready_after_schedule(
        self, state: SearchState, scheduled_idx: int
    ) -> list[int]:
        """Update ready set after scheduling an instruction."""
        newly_ready = []
        for succ_idx in self.graph_info.successors[scheduled_idx]:
            if succ_idx not in state.scheduled and succ_idx not in state.ready:
                all_preds_scheduled = all(
                    pred_idx in state.scheduled
                    for pred_idx in self.graph_info.predecessors[succ_idx]
                )
                if all_preds_scheduled:
                    state.ready.add(succ_idx)
                    newly_ready.append(succ_idx)
        return newly_ready

    def _schedule_class(
        self,
        eq_class: EquivalenceClass,
        state: SearchState,
    ) -> list[tuple[int, int, list[int]]]:
        """Schedule all members of an equivalence class in canonical order."""
        scheduled = []
        engine = eq_class.engine

        for idx in sorted(eq_class.members):
            cycle = _find_earliest_feasible_cycle(idx, state, self.graph_info)
            state.schedule_instruction(idx, cycle, engine)
            newly_ready = self._update_ready_after_schedule(state, idx)
            scheduled.append((idx, cycle, newly_ready))

        return scheduled

    def _backtrack(
        self,
        stack: list[tuple[list[tuple[int, int, list[int]]], deque[EquivalenceClass]]],
        state: SearchState,
    ) -> bool:
        """Backtrack to find next unexplored branch."""
        while stack:
            scheduled_list, remaining_classes = stack.pop()

            for idx, cycle, newly_ready in reversed(scheduled_list):
                for succ_idx in newly_ready:
                    state.ready.discard(succ_idx)

                engine = self.graph_info.engines[idx]
                state.unschedule_instruction(idx, engine)

            while remaining_classes:
                next_class = remaining_classes.popleft()  # O(1) with deque
                new_scheduled = self._schedule_class(next_class, state)

                if new_scheduled:
                    stack.append((new_scheduled, remaining_classes))
                    return True

        return False

    def _search_iterative(self, initial_state: SearchState) -> None:
        """Iterative DFS with symmetry breaking via canonical ordering."""
        stack: list[tuple[list[tuple[int, int, list[int]]], deque[EquivalenceClass]]] = []
        state = initial_state

        while True:
            self.nodes_explored += 1

            if self.nodes_explored > NODE_LIMIT:
                return

            if len(state.scheduled) == len(self.dep_nodes):
                if state.max_cycle < self.best_solution.num_cycles:
                    self._update_best(state)

                    if self.best_solution.num_cycles == self.global_lb:
                        return

                if not self._backtrack(stack, state):
                    break
                continue

            lb = self.bound_calc.lower_bound(state)
            if lb >= self.best_solution.num_cycles:
                if not self._backtrack(stack, state):
                    break
                continue

            classes = self._eq_cache.get_classes(state.ready)

            if not classes:
                if not self._backtrack(stack, state):
                    break
                continue

            needs_branching = should_branch(classes, state, self.graph_info)

            scheduled_list = self._schedule_class(classes[0], state)

            if needs_branching and len(classes) > 1:
                stack.append((scheduled_list, deque(classes[1:])))
            else:
                stack.append((scheduled_list, deque()))


def bb_schedule(dep_nodes: list[DepNode], debug: bool = False) -> list[dict[str, list[tuple]]]:
    """Schedule instructions using Branch-and-Bound optimal scheduler.

    This is the main entry point for the B&B scheduler, matching the signature
    of the existing schedule() function in scheduler.py.
    """
    from problem import VLEN as PROBLEM_VLEN, Instruction
    from .scheduler import (
        AllocationState,
        _find_coalesced_scalars,
        _expire_allocations,
        _allocate_vreg,
        _rewrite_instruction,
    )

    IR_DUMP_DIR = Path("ir_dumps")

    if not dep_nodes:
        return []

    scheduler = BBScheduler(dep_nodes)
    result = scheduler.schedule()

    for idx, cycle in enumerate(result.cycle_assignments):
        dep_nodes[idx].scheduled_index = cycle

    nodes_by_cycle: dict[int, list[DepNode]] = {}
    for idx, dep_node in enumerate(dep_nodes):
        cycle = result.cycle_assignments[idx]
        if cycle not in nodes_by_cycle:
            nodes_by_cycle[cycle] = []
        nodes_by_cycle[cycle].append(dep_node)

    coalesced_scalars = _find_coalesced_scalars(dep_nodes)

    last_use_cycle: dict = {}
    for dep_node in dep_nodes:
        for vreg in dep_node.ir_node.uses:
            cycle = dep_node.scheduled_index
            if vreg not in last_use_cycle or last_use_cycle[vreg] < cycle:
                last_use_cycle[vreg] = cycle

    for vreg, (base_vreg, offset) in coalesced_scalars.items():
        if vreg in last_use_cycle:
            member_last_use = last_use_cycle[vreg]
            if base_vreg not in last_use_cycle or last_use_cycle[base_vreg] < member_last_use:
                last_use_cycle[base_vreg] = member_last_use

    state = AllocationState()
    state.last_use_cycle = last_use_cycle
    state.coalesced_scalars = coalesced_scalars

    num_cycles = result.num_cycles if result.num_cycles > 0 else (max(nodes_by_cycle.keys()) + 1 if nodes_by_cycle else 0)
    bundles: list[Instruction] = [{} for _ in range(num_cycles)]

    for cycle in sorted(nodes_by_cycle.keys()):
        _expire_allocations(state, cycle)

        for dep_node in nodes_by_cycle[cycle]:
            for vreg in dep_node.ir_node.uses:
                _allocate_vreg(state, vreg, cycle)

            if dep_node.ir_node.dest:
                _allocate_vreg(state, dep_node.ir_node.dest, cycle)

            new_args = _rewrite_instruction(state, dep_node.ir_node)

            engine = dep_node.ir_node.engine
            if engine not in bundles[cycle]:
                bundles[cycle][engine] = []
            bundles[cycle][engine].append(new_args)

    if debug:
        _dump_bb_schedule(scheduler, result, dep_nodes, IR_DUMP_DIR)
        _dump_allocation_bb(state, IR_DUMP_DIR)

    return bundles


def _dump_bb_schedule(
    scheduler: BBScheduler,
    result: ScheduleResult,
    dep_nodes: list[DepNode],
    ir_dump_dir: Path,
) -> None:
    """Write B&B search statistics and final schedule to debug file."""
    ir_dump_dir.mkdir(exist_ok=True)
    with open(ir_dump_dir / "06_bb_schedule.txt", "w") as f:
        f.write("# Branch-and-Bound Scheduler\n\n")
        f.write(f"Input: {len(dep_nodes)} instructions\n")
        f.write(f"Final schedule: {result.num_cycles} cycles\n")
        f.write(f"Optimal: {result.is_optimal}\n")
        f.write(f"Nodes explored: {result.nodes_explored}\n\n")

        f.write("## Schedule by Cycle\n\n")

        nodes_by_cycle: dict[int, list[tuple[int, DepNode]]] = {}
        for idx, cycle in enumerate(result.cycle_assignments):
            if cycle not in nodes_by_cycle:
                nodes_by_cycle[cycle] = []
            nodes_by_cycle[cycle].append((idx, dep_nodes[idx]))

        for cycle in sorted(nodes_by_cycle.keys()):
            f.write(f"Cycle {cycle}:\n")
            for idx, dep_node in nodes_by_cycle[cycle]:
                ir = dep_node.ir_node
                f.write(f"  [{idx}] {ir.engine}.{ir.op}\n")
            f.write("\n")

        f.write("## Lower Bound Analysis\n\n")
        f.write(f"Critical path length: {max(scheduler.graph_info.depths) + 1 if scheduler.graph_info.depths else 0}\n")
        f.write(f"Resource bounds by engine:\n")
        import math
        for engine, count in scheduler.graph_info.engine_counts.items():
            if count > 0:
                limit = SLOT_LIMITS.get(engine, 1)
                bound = math.ceil(count / limit)
                f.write(f"  {engine}: {bound} cycles ({count} instructions / {limit} slots)\n")


def _dump_allocation_bb(state: "AllocationState", ir_dump_dir: Path) -> None:
    """Write allocation debug info to file for B&B scheduler."""
    ir_dump_dir.mkdir(exist_ok=True)
    with open(ir_dump_dir / "05_allocation.txt", "w") as f:
        f.write("# Register Allocation (B&B Scheduler)\n\n")
        f.write("VReg Assignments:\n")
        for vreg, addr in sorted(state.vreg_to_phys.items(), key=lambda x: x[0].id):
            kind = "vector" if vreg.is_vector else "scalar"
            if vreg.is_vector:
                f.write(f"  v{vreg.id} ({kind}) → addr {addr}-{addr + VLEN - 1}\n")
            else:
                f.write(f"  v{vreg.id} ({kind}) → addr {addr}\n")

        f.write(f"\nPeak Usage:\n")
        f.write(f"  Scalars: {state.peak_scalars} addresses\n")
        f.write(f"  Vectors: {state.peak_vectors} addresses ({state.peak_vectors // VLEN} vectors)\n")
        from problem import SCRATCH_SIZE
        total = state.peak_scalars + state.peak_vectors
        f.write(f"  Total: {total} / {SCRATCH_SIZE} ({100 * total / SCRATCH_SIZE:.1f}%)\n")

        if state.reuse_events:
            f.write(f"\nReuse Events:\n")
            for idx, event_type, addr, vreg in state.reuse_events:
                if vreg:
                    f.write(f"  idx {idx}: {event_type} addr {addr} (v{vreg.id})\n")
                else:
                    f.write(f"  idx {idx}: {event_type} addr {addr}\n")
