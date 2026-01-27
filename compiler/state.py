"""Search state management for Branch-and-Bound scheduler.

This module contains dataclasses for managing the mutable state during
B&B search, including partial schedules and the explicit search stack.

Classes:
    SearchState
        Mutable state for tracking partial schedules during search.
        Tracks: scheduled instructions, cycle assignments, slot usage,
        ready set, and maximum cycle reached.

    StackEntry
        Entry in the explicit search stack for iterative DFS.
        Tracks: scheduled instructions at this decision point,
        remaining equivalence classes to try as alternatives.

The state management is designed for efficient backtracking:
- schedule_instruction() adds an instruction to the partial schedule
- unschedule_instruction() removes it during backtracking
- Both operations are O(1) for efficient search

Requirements addressed:
    11.1 - Code organized into separate modules by responsibility
    12.1 - Reuse existing data structures from compiler_types.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from problem import SLOT_LIMITS

if TYPE_CHECKING:
    from .equivalence import EquivalenceClass


@dataclass
class StackEntry:
    """Entry in the explicit search stack.

    This dataclass represents a single decision point in the B&B search tree.
    Each entry captures the state needed to explore different cycle options
    for scheduling a particular instruction, and to backtrack when all
    options have been exhausted.

    The iterative DFS uses a stack of these entries instead of recursive
    function calls to avoid Python's recursion limit (typically ~1000).
    This is essential for scheduling large instruction sequences.

    Simplified from the original: tracks scheduled instructions
    and remaining alternatives at each decision point.

    Attributes:
        scheduled: List of (idx, cycle) pairs representing instructions
            scheduled at this decision point. Used for backtracking.

        remaining_classes: List of EquivalenceClass objects representing
            alternatives still to try at this decision point. When empty,
            all options have been exhausted and we backtrack further.

    Validates: Requirements 1.1, 1.2, 1.3, 1.4, 8.1, 8.2
    """

    scheduled: list[tuple[int, int]]  # (idx, cycle) pairs
    remaining_classes: list["EquivalenceClass"]  # Alternatives to try


@dataclass
class SearchState:
    """Mutable state for B&B search with efficient backtracking.

    This dataclass tracks the current partial schedule during Branch-and-Bound
    search. It maintains all information needed to:
    1. Determine which instructions have been scheduled and when
    2. Track resource usage (slot counts) per cycle per engine
    3. Identify which instructions are ready to be scheduled next
    4. Support efficient backtracking by allowing state restoration
    5. Provide O(1) incremental bound computation

    The state is designed for efficient incremental updates when scheduling
    or unscheduling instructions, avoiding full recomputation.

    Invariants:
        - idx in scheduled ⟺ idx in cycle_of
        - idx in ready ⟹ all predecessors in scheduled
        - sum(slots_used[c][e] for all e) == |{i : cycle_of[i] == c}|
        - max_cycle == max(cycle_of.values()) + 1 if cycle_of else 0
        - sum(remaining_by_engine.values()) == n - len(scheduled)
        - sum(depth_counts.values()) == n - len(scheduled)

    Attributes:
        scheduled: Set of DepNode indices that have been assigned to cycles.
            An instruction is in this set iff it has a valid entry in cycle_of.

        cycle_of: Mapping from DepNode index to its assigned cycle number.
            Only contains entries for scheduled instructions.
            cycle_of[idx] gives the cycle at which instruction idx executes.

        slots_used: Nested dict tracking slot usage per cycle per engine.
            slots_used[cycle][engine] = count of instructions of that engine
            type scheduled in that cycle. Used to enforce slot limits
            (ALU≤12, VALU≤6, Load≤2, Store≤2, Flow≤1).

        ready: Set of DepNode indices whose dependencies are all satisfied
            (all predecessors are in the scheduled set) but which have not
            yet been scheduled themselves. These are the candidates for
            the next scheduling decision.

        max_cycle: The current schedule length, defined as the maximum
            cycle number used plus one. If no instructions are scheduled,
            max_cycle is 0. This represents the total number of cycles
            in the current partial schedule.

        remaining_by_engine: Count of unscheduled instructions per engine.
            Updated incrementally for O(1) resource bound computation.

        depth_counts: Count of unscheduled instructions at each depth.
            Updated incrementally for O(1) critical path bound computation.

        max_unscheduled_depth: Maximum depth among unscheduled instructions.
            Updated incrementally when the max-depth instruction is scheduled.
    """

    # Which instructions are scheduled and their cycle assignments
    scheduled: set[int] = field(default_factory=set)  # Set of DepNode indices
    cycle_of: dict[int, int] = field(default_factory=dict)  # DepNode index -> assigned cycle

    # Slot usage per cycle per engine
    slots_used: dict[int, dict[str, int]] = field(
        default_factory=dict
    )  # cycle -> engine -> count

    # Ready set: instructions whose deps are all scheduled
    ready: set[int] = field(default_factory=set)  # Set of DepNode indices

    # Current schedule length (max cycle + 1)
    max_cycle: int = 0

    # Incremental tracking for O(1) bound computation
    remaining_by_engine: dict[str, int] = field(default_factory=dict)
    depth_counts: dict[int, int] = field(default_factory=dict)
    max_unscheduled_depth: int = -1

    # VALU-to-ALU expansion tracking
    # Maps instruction index -> list of (cycle, lane) for each of the 8 ALU ops
    expanded_to_alu: dict[int, list[tuple[int, int]]] = field(default_factory=dict)

    # Reference to graph info for incremental updates (set via init_incremental)
    _engines: list[str] | None = field(default=None, repr=False)
    _depths: list[int] | None = field(default=None, repr=False)

    def init_incremental(self, engines: list[str], depths: list[int]) -> None:
        """Initialize incremental tracking from graph info.

        Must be called before using schedule_instruction/unschedule_instruction
        if you want O(1) bound computation.

        Args:
            engines: List of engine types for each instruction index.
            depths: List of depths (distance to sink) for each instruction.
        """
        self._engines = engines
        self._depths = depths

        # Initialize remaining_by_engine
        self.remaining_by_engine = {e: 0 for e in SLOT_LIMITS}
        for engine in engines:
            self.remaining_by_engine[engine] = self.remaining_by_engine.get(engine, 0) + 1

        # Initialize depth_counts
        self.depth_counts = {}
        for depth in depths:
            self.depth_counts[depth] = self.depth_counts.get(depth, 0) + 1

        # Initialize max_unscheduled_depth
        self.max_unscheduled_depth = max(depths) if depths else -1

    def schedule_instruction(self, idx: int, cycle: int, engine: str) -> None:
        """Schedule instruction idx at given cycle. Updates all state."""
        # 1. Add idx to scheduled set
        self.scheduled.add(idx)

        # 2. Set cycle_of[idx] = cycle
        self.cycle_of[idx] = cycle

        # 3. Update slots_used[cycle][engine]
        if cycle not in self.slots_used:
            self.slots_used[cycle] = {}
        if engine not in self.slots_used[cycle]:
            self.slots_used[cycle][engine] = 0
        self.slots_used[cycle][engine] += 1

        # 4. Remove idx from ready set
        self.ready.discard(idx)

        # 5. Update max_cycle if cycle + 1 > max_cycle
        if cycle + 1 > self.max_cycle:
            self.max_cycle = cycle + 1

        # 6. Update incremental tracking (if initialized)
        if self._engines is not None:
            self.remaining_by_engine[engine] -= 1

        if self._depths is not None:
            depth = self._depths[idx]
            self.depth_counts[depth] -= 1
            if self.depth_counts[depth] == 0:
                del self.depth_counts[depth]
                # Update max_unscheduled_depth if we just removed the max
                if depth == self.max_unscheduled_depth:
                    if self.depth_counts:
                        self.max_unscheduled_depth = max(self.depth_counts.keys())
                    else:
                        self.max_unscheduled_depth = -1

    def unschedule_instruction(self, idx: int, engine: str) -> None:
        """Remove instruction from schedule. Restores previous state."""
        # 1. Get the cycle before removing
        cycle = self.cycle_of[idx]

        # 2. Remove idx from scheduled set
        self.scheduled.discard(idx)

        # 3. Remove cycle_of[idx] entry
        del self.cycle_of[idx]

        # 4. Decrement slots_used[cycle][engine] and clean up empty dicts
        self.slots_used[cycle][engine] -= 1

        if self.slots_used[cycle][engine] == 0:
            del self.slots_used[cycle][engine]

        if not self.slots_used[cycle]:
            del self.slots_used[cycle]

        # 5. Add idx back to ready set
        self.ready.add(idx)

        # 6. Recalculate max_cycle only if we removed an instruction at the max
        if cycle + 1 == self.max_cycle:
            if not self.cycle_of:
                self.max_cycle = 0
            else:
                self.max_cycle = max(self.cycle_of.values()) + 1

        # 7. Update incremental tracking (if initialized)
        if self._engines is not None:
            self.remaining_by_engine[engine] += 1

        if self._depths is not None:
            depth = self._depths[idx]
            self.depth_counts[depth] = self.depth_counts.get(depth, 0) + 1
            # Update max_unscheduled_depth if this depth is higher
            if depth > self.max_unscheduled_depth:
                self.max_unscheduled_depth = depth

    def can_schedule_at(self, idx: int, cycle: int, engine: str) -> bool:
        """Check if instruction can be scheduled at cycle (slot available)."""
        current_count = self.slots_used.get(cycle, {}).get(engine, 0)
        return current_count < SLOT_LIMITS[engine]

    def earliest_cycle(self, idx: int, predecessors: list[int]) -> int:
        """Compute earliest feasible cycle based on dependencies."""
        if not predecessors:
            return 0
        max_pred_cycle = max(self.cycle_of[pred] for pred in predecessors)
        return max_pred_cycle + 1

    def schedule_as_alu_expansion(
        self, idx: int, alu_schedule: list[tuple[int, int]], original_engine: str
    ) -> None:
        """Schedule a VALU instruction as 8 ALU ops.

        Args:
            idx: Instruction index
            alu_schedule: List of (cycle, lane) tuples for each ALU op
            original_engine: The original engine type (should be "valu")
        """
        # Track the expansion
        self.expanded_to_alu[idx] = alu_schedule

        # Add idx to scheduled set
        self.scheduled.add(idx)

        # The "completion cycle" is the last ALU op's cycle
        completion_cycle = max(c for c, _ in alu_schedule)
        self.cycle_of[idx] = completion_cycle

        # Update slots_used for each ALU op
        for cycle, lane in alu_schedule:
            if cycle not in self.slots_used:
                self.slots_used[cycle] = {}
            if "alu" not in self.slots_used[cycle]:
                self.slots_used[cycle]["alu"] = 0
            self.slots_used[cycle]["alu"] += 1

        # Remove idx from ready set
        self.ready.discard(idx)

        # Update max_cycle
        if completion_cycle + 1 > self.max_cycle:
            self.max_cycle = completion_cycle + 1

        # Update incremental tracking
        if self._engines is not None:
            # Decrement the original engine count (valu)
            self.remaining_by_engine[original_engine] -= 1

        if self._depths is not None:
            depth = self._depths[idx]
            self.depth_counts[depth] -= 1
            if self.depth_counts[depth] == 0:
                del self.depth_counts[depth]
                if depth == self.max_unscheduled_depth:
                    if self.depth_counts:
                        self.max_unscheduled_depth = max(self.depth_counts.keys())
                    else:
                        self.max_unscheduled_depth = -1

    def unschedule_alu_expansion(self, idx: int, original_engine: str) -> None:
        """Remove an ALU-expanded instruction from schedule."""
        if idx not in self.expanded_to_alu:
            return

        alu_schedule = self.expanded_to_alu[idx]

        # Remove from scheduled set
        self.scheduled.discard(idx)

        # Remove cycle_of entry
        del self.cycle_of[idx]

        # Decrement slots_used for each ALU op
        for cycle, lane in alu_schedule:
            self.slots_used[cycle]["alu"] -= 1
            if self.slots_used[cycle]["alu"] == 0:
                del self.slots_used[cycle]["alu"]
            if not self.slots_used[cycle]:
                del self.slots_used[cycle]

        # Remove expansion tracking
        del self.expanded_to_alu[idx]

        # Add idx back to ready set
        self.ready.add(idx)

        # Recalculate max_cycle
        if not self.cycle_of:
            self.max_cycle = 0
        else:
            self.max_cycle = max(self.cycle_of.values()) + 1

        # Update incremental tracking
        if self._engines is not None:
            self.remaining_by_engine[original_engine] += 1

        if self._depths is not None:
            depth = self._depths[idx]
            self.depth_counts[depth] = self.depth_counts.get(depth, 0) + 1
            if depth > self.max_unscheduled_depth:
                self.max_unscheduled_depth = depth
