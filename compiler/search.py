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
from .scheduler import can_expand_valu_to_alu, EXPANDABLE_VALU_OPS

if TYPE_CHECKING:
    from .scheduler import AllocationState


# Engine type literal for type hints
EngineType = Literal["alu", "valu", "load", "store", "flow"]

# Vector length constant
VLEN = 8

# Node limit for safety - fall back to best found if we explore too many nodes
NODE_LIMIT = 1_000_000


def _find_earliest_alu_completion_bb(
    state: SearchState, min_cycle: int, n_ops: int = 8
) -> tuple[int, list[tuple[int, int]]]:
    """Find earliest cycle when n_ops ALU operations could complete.

    Returns (completion_cycle, schedule) where schedule is list of (cycle, lane).
    This version works with SearchState instead of bundles.
    """
    alu_limit = SLOT_LIMITS["alu"]
    schedule = []
    remaining = n_ops
    current_cycle = min_cycle
    lane = 0

    while remaining > 0:
        current_count = state.slots_used.get(current_cycle, {}).get("alu", 0)
        available = alu_limit - current_count

        to_schedule = min(remaining, available)
        for _ in range(to_schedule):
            schedule.append((current_cycle, lane))
            lane += 1
            remaining -= 1

        if remaining > 0:
            current_cycle += 1

    completion_cycle = max(c for c, _ in schedule) if schedule else min_cycle
    return completion_cycle, schedule


def _find_earliest_valu_slot_bb(state: SearchState, min_cycle: int) -> int:
    """Find earliest cycle where a VALU slot is available.

    This version works with SearchState instead of bundles.
    """
    valu_limit = SLOT_LIMITS["valu"]
    cycle = min_cycle

    while True:
        valu_count = state.slots_used.get(cycle, {}).get("valu", 0)
        if valu_count < valu_limit:
            return cycle
        cycle += 1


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
        # Track which instructions were expanded to ALU in the best solution
        self._best_expanded_to_alu: dict[int, list[tuple[int, int]]] = {}
        # Internal timing stats
        self._timing: dict[str, float] = {
            "greedy": 0.0,
            "search": 0.0,
            "bound_calc": 0.0,
            "equiv_class": 0.0,
            "should_branch": 0.0,
            "schedule_class": 0.0,
            "backtrack": 0.0,
        }

    def schedule(self) -> ScheduleResult:
        """Find optimal schedule using B&B search."""
        import time

        if not self.dep_nodes:
            return ScheduleResult(
                cycle_assignments=[],
                num_cycles=0,
                is_optimal=True,
                nodes_explored=0,
            )

        # Compute greedy schedule once and cache
        t0 = time.perf_counter()
        initial_bound, greedy_assignments = self._compute_greedy_schedule()
        self._greedy_assignments = greedy_assignments
        self._timing["greedy"] = time.perf_counter() - t0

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

        t0 = time.perf_counter()
        self._search_iterative(state)
        self._timing["search"] = time.perf_counter() - t0

        self.best_solution.nodes_explored = self.nodes_explored
        # Only mark as optimal if we completed the search without hitting NODE_LIMIT
        self.best_solution.is_optimal = (self.nodes_explored <= NODE_LIMIT)

        return self.best_solution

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

        # Store expansion info for later use in bb_schedule
        self._best_expanded_to_alu = dict(state.expanded_to_alu)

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
        """Iterative DFS with symmetry breaking via canonical ordering.

        Enhanced to explore VALU-to-ALU expansion as a branching option.
        """
        import time

        # Stack entries now include expansion info:
        # (scheduled_list, remaining_classes, expansion_alternatives)
        # expansion_alternatives is a list of (idx, "valu") tuples for ops that were
        # expanded to ALU but could be tried as VALU
        stack: list[tuple[list[tuple[int, int, list[int], bool]], deque[EquivalenceClass], list[tuple[int, str]]]] = []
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

                t0 = time.perf_counter()
                if not self._backtrack_with_expansion(stack, state):
                    break
                self._timing["backtrack"] += time.perf_counter() - t0
                continue

            t0 = time.perf_counter()
            lb = self.bound_calc.lower_bound(state)
            self._timing["bound_calc"] += time.perf_counter() - t0

            if lb >= self.best_solution.num_cycles:
                t0 = time.perf_counter()
                if not self._backtrack_with_expansion(stack, state):
                    break
                self._timing["backtrack"] += time.perf_counter() - t0
                continue

            t0 = time.perf_counter()
            classes = self._eq_cache.get_classes(state.ready)
            self._timing["equiv_class"] += time.perf_counter() - t0

            if not classes:
                t0 = time.perf_counter()
                if not self._backtrack_with_expansion(stack, state):
                    break
                self._timing["backtrack"] += time.perf_counter() - t0
                continue

            t0 = time.perf_counter()
            needs_branching = should_branch(classes, state, self.graph_info)
            self._timing["should_branch"] += time.perf_counter() - t0

            # Schedule the first class, considering VALU expansion
            t0 = time.perf_counter()
            scheduled_list, expansion_alts = self._schedule_class_with_expansion(
                classes[0], state
            )
            self._timing["schedule_class"] += time.perf_counter() - t0

            if needs_branching and len(classes) > 1:
                stack.append((scheduled_list, deque(classes[1:]), expansion_alts))
            else:
                stack.append((scheduled_list, deque(), expansion_alts))

    def _schedule_class_with_expansion(
        self,
        eq_class: EquivalenceClass,
        state: SearchState,
    ) -> tuple[list[tuple[int, int, list[int], bool]], list[tuple[int, str]]]:
        """Schedule all members of an equivalence class, considering VALU expansion.

        Returns:
            (scheduled_list, expansion_alternatives)
            - scheduled_list: List of (idx, cycle, newly_ready, was_expanded) tuples
            - expansion_alternatives: List of (idx, "valu") for ops that were expanded
              but could be tried as VALU in backtracking
        """
        scheduled = []
        expansion_alts = []
        engine = eq_class.engine

        for idx in sorted(eq_class.members):
            dep_node = self.dep_nodes[idx]
            predecessors = self.graph_info.predecessors[idx]
            min_cycle = state.earliest_cycle(idx, predecessors)

            # Check if this is an expandable VALU op
            if engine == "valu" and can_expand_valu_to_alu(dep_node):
                # Compare VALU vs ALU completion
                valu_cycle = _find_earliest_valu_slot_bb(state, min_cycle)
                alu_completion, alu_schedule = _find_earliest_alu_completion_bb(
                    state, min_cycle, n_ops=8
                )

                # Expand if ALU completes strictly earlier
                if alu_completion < valu_cycle:
                    # Schedule as ALU expansion
                    state.schedule_as_alu_expansion(idx, alu_schedule, engine)
                    newly_ready = self._update_ready_after_schedule(state, idx)
                    scheduled.append((idx, alu_completion, newly_ready, True))
                    # Record that we could try VALU instead during backtracking
                    expansion_alts.append((idx, "valu"))
                    continue

            # Normal scheduling (VALU or non-expandable)
            cycle = _find_earliest_feasible_cycle(idx, state, self.graph_info)
            state.schedule_instruction(idx, cycle, engine)
            newly_ready = self._update_ready_after_schedule(state, idx)
            scheduled.append((idx, cycle, newly_ready, False))

        return scheduled, expansion_alts

    def _backtrack_with_expansion(
        self,
        stack: list[tuple[list[tuple[int, int, list[int], bool]], deque[EquivalenceClass], list[tuple[int, str]]]],
        state: SearchState,
    ) -> bool:
        """Backtrack to find next unexplored branch, handling VALU expansion."""
        while stack:
            scheduled_list, remaining_classes, expansion_alts = stack.pop()

            # Unschedule all instructions from this decision point
            for idx, cycle, newly_ready, was_expanded in reversed(scheduled_list):
                for succ_idx in newly_ready:
                    state.ready.discard(succ_idx)

                engine = self.graph_info.engines[idx]
                if was_expanded:
                    state.unschedule_alu_expansion(idx, engine)
                else:
                    state.unschedule_instruction(idx, engine)

            # First, try expansion alternatives (VALU instead of ALU)
            while expansion_alts:
                idx, alt_engine = expansion_alts.pop()
                # Try scheduling as VALU instead
                predecessors = self.graph_info.predecessors[idx]
                min_cycle = state.earliest_cycle(idx, predecessors)
                cycle = _find_earliest_valu_slot_bb(state, min_cycle)

                state.schedule_instruction(idx, cycle, "valu")
                newly_ready = self._update_ready_after_schedule(state, idx)

                # Push this single instruction as a new decision point
                new_scheduled = [(idx, cycle, newly_ready, False)]
                stack.append((new_scheduled, remaining_classes, expansion_alts))
                return True

            # Then try remaining equivalence classes
            while remaining_classes:
                next_class = remaining_classes.popleft()
                new_scheduled, new_expansion_alts = self._schedule_class_with_expansion(
                    next_class, state
                )

                if new_scheduled:
                    stack.append((new_scheduled, remaining_classes, new_expansion_alts))
                    return True

        return False


def bb_schedule(dep_nodes: list[DepNode], debug: bool = False) -> list[dict[str, list[tuple]]]:
    """Schedule instructions using Branch-and-Bound optimal scheduler.

    This is the main entry point for the B&B scheduler, matching the signature
    of the existing schedule() function in scheduler.py.

    Enhanced to support VALU-to-ALU expansion for optimal scheduling.
    """
    import time
    from problem import VLEN as PROBLEM_VLEN, Instruction
    from .scheduler import (
        AllocationState,
        _find_coalesced_scalars,
        _expire_allocations,
        _allocate_vreg,
        _rewrite_instruction,
        _record_timing,
        _dump_timing,
        schedule as greedy_schedule,
    )

    IR_DUMP_DIR = Path("ir_dumps")

    if not dep_nodes:
        return []

    start_time = time.perf_counter()

    scheduler = BBScheduler(dep_nodes)
    result = scheduler.schedule()

    # Get greedy cycle count for comparison (cached from B&B search)
    greedy_cycles = scheduler._greedy_assignments
    if greedy_cycles:
        greedy_num_cycles = max(greedy_cycles) + 1 if greedy_cycles else 0
    else:
        greedy_num_cycles = result.num_cycles

    # If the greedy schedule was optimal, use it directly (it already has VALU expansion)
    if result.is_optimal and result.nodes_explored == 0:
        # Reset scheduled_index and run greedy scheduler to get bundles
        for dn in dep_nodes:
            dn.scheduled_index = None
        bundles = greedy_schedule(dep_nodes, debug=debug)
        _record_timing("bb_schedule", time.perf_counter() - start_time)
        return bundles

    # Get expansion info from the scheduler
    expanded_to_alu = scheduler._best_expanded_to_alu

    for idx, cycle in enumerate(result.cycle_assignments):
        dep_nodes[idx].scheduled_index = cycle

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

    # Group ALL dep_nodes by their allocation cycle
    # For expanded nodes, use the first ALU cycle (when allocation happens)
    # For non-expanded nodes, use their scheduled cycle
    nodes_by_cycle: dict[int, list[tuple[int, DepNode, bool]]] = {}  # cycle -> [(idx, node, is_expanded)]
    for idx, dep_node in enumerate(dep_nodes):
        if idx in expanded_to_alu:
            # Expanded nodes: use first ALU cycle for allocation
            first_cycle = min(c for c, _ in expanded_to_alu[idx])
            if first_cycle not in nodes_by_cycle:
                nodes_by_cycle[first_cycle] = []
            nodes_by_cycle[first_cycle].append((idx, dep_node, True))
        else:
            cycle = result.cycle_assignments[idx]
            if cycle not in nodes_by_cycle:
                nodes_by_cycle[cycle] = []
            nodes_by_cycle[cycle].append((idx, dep_node, False))

    # Determine max cycle (including expanded ALU ops)
    # result.num_cycles is already 1-indexed (count of cycles)
    # nodes_by_cycle keys are 0-indexed cycle numbers
    max_cycle_idx = 0
    if nodes_by_cycle:
        max_cycle_idx = max(nodes_by_cycle.keys())
    for alu_schedule in expanded_to_alu.values():
        if alu_schedule:
            max_cycle_idx = max(max_cycle_idx, max(c for c, _ in alu_schedule))

    # Create bundles for cycles 0 to max_cycle_idx (inclusive)
    bundles: list[Instruction] = [{} for _ in range(max_cycle_idx + 1)]

    # Process all nodes in cycle order
    for cycle in sorted(nodes_by_cycle.keys()):
        _expire_allocations(state, cycle)

        for idx, dep_node, is_expanded in nodes_by_cycle[cycle]:
            ir = dep_node.ir_node

            # Allocate all source VRegs first
            for vreg in ir.uses:
                _allocate_vreg(state, vreg, cycle)

            # Then allocate destination VReg (if any)
            if ir.dest:
                _allocate_vreg(state, ir.dest, cycle)

            if is_expanded:
                # Generate 8 ALU ops for expanded VALU
                alu_schedule = expanded_to_alu[idx]
                dest_base = state.vreg_to_phys[ir.dest] if ir.dest else 0

                # Get source base addresses from operand_vregs
                src1_base = 0
                src2_base = 0
                if 2 in ir.operand_vregs:
                    src1_vregs = ir.operand_vregs[2]
                    if isinstance(src1_vregs, list) and src1_vregs:
                        src1_base = state.vreg_to_phys[src1_vregs[0]]
                    elif isinstance(src1_vregs, tuple):
                        vreg, offset = src1_vregs
                        src1_base = state.vreg_to_phys[vreg] + offset
                if 3 in ir.operand_vregs:
                    src2_vregs = ir.operand_vregs[3]
                    if isinstance(src2_vregs, list) and src2_vregs:
                        src2_base = state.vreg_to_phys[src2_vregs[0]]
                    elif isinstance(src2_vregs, tuple):
                        vreg, offset = src2_vregs
                        src2_base = state.vreg_to_phys[vreg] + offset

                # Generate 8 ALU ops
                op = ir.op
                for alu_cycle, lane in alu_schedule:
                    alu_args = (op, dest_base + lane, src1_base + lane, src2_base + lane)
                    if "alu" not in bundles[alu_cycle]:
                        bundles[alu_cycle]["alu"] = []
                    bundles[alu_cycle]["alu"].append(alu_args)
            else:
                # Normal instruction - rewrite with allocated addresses
                new_args = _rewrite_instruction(state, ir)

                # Add to bundle
                engine = ir.engine
                if engine not in bundles[cycle]:
                    bundles[cycle][engine] = []
                bundles[cycle][engine].append(new_args)

    _record_timing("bb_schedule", time.perf_counter() - start_time)

    if debug:
        _dump_bb_schedule(scheduler, result, dep_nodes, greedy_num_cycles, IR_DUMP_DIR)
        _dump_allocation_bb(state, IR_DUMP_DIR)
        _dump_timing()

    return bundles


def _dump_bb_schedule(
    scheduler: BBScheduler,
    result: ScheduleResult,
    dep_nodes: list[DepNode],
    greedy_num_cycles: int,
    ir_dump_dir: Path,
) -> None:
    """Write B&B search statistics and final schedule to debug file."""
    ir_dump_dir.mkdir(exist_ok=True)
    with open(ir_dump_dir / "06_bb_schedule.txt", "w") as f:
        f.write("# Branch-and-Bound Scheduler\n\n")
        f.write(f"Input: {len(dep_nodes)} instructions\n")
        f.write(f"Final schedule: {result.num_cycles} cycles\n")
        f.write(f"Greedy schedule: {greedy_num_cycles} cycles\n")
        improvement = greedy_num_cycles - result.num_cycles
        if greedy_num_cycles > 0:
            improvement_pct = 100.0 * improvement / greedy_num_cycles
            f.write(f"Improvement: {improvement} cycles ({improvement_pct:.1f}%)\n")
        f.write(f"Optimal: {result.is_optimal}\n")
        f.write(f"Nodes explored: {result.nodes_explored}\n")
        if result.nodes_explored > 0:
            f.write(f"Nodes/second: {result.nodes_explored / scheduler._timing['search']:.0f}\n")
        f.write("\n")

        # Internal timing breakdown
        f.write("## B&B Timing Breakdown\n\n")
        total_search = scheduler._timing["search"]
        f.write(f"Total search time: {total_search*1000:.1f} ms\n")
        f.write(f"Greedy schedule:   {scheduler._timing['greedy']*1000:.1f} ms\n\n")

        if total_search > 0:
            f.write(f"{'Component':<20} {'Time (ms)':>12} {'%':>8}\n")
            f.write("-" * 42 + "\n")
            components = [
                ("bound_calc", scheduler._timing["bound_calc"]),
                ("equiv_class", scheduler._timing["equiv_class"]),
                ("should_branch", scheduler._timing["should_branch"]),
                ("schedule_class", scheduler._timing["schedule_class"]),
                ("backtrack", scheduler._timing["backtrack"]),
            ]
            accounted = sum(t for _, t in components)
            other = total_search - accounted
            components.append(("other", other))

            for name, t in sorted(components, key=lambda x: -x[1]):
                pct = 100.0 * t / total_search
                f.write(f"{name:<20} {t*1000:>12.1f} {pct:>7.1f}%\n")
        f.write("\n")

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
