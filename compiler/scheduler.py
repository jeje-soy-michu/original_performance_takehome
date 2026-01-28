"""Dependency graph building, dead code elimination, and VLIW scheduling with integrated register allocation.

This module handles the core compilation steps after SSA conversion:
1. Build dependency graph from IRNodes
2. Eliminate dead code (instructions not contributing to side effects)
3. Schedule into VLIW bundles respecting dependencies and slot limits
4. Allocate physical addresses to VRegs during scheduling
"""

import heapq
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from problem import SLOT_LIMITS, VLEN, SCRATCH_SIZE
from .types import VReg, IRNode, DepNode

IR_DUMP_DIR = Path("ir_dumps")


# Timing data for benchmarking
_timing_data: dict[str, list[float]] = defaultdict(list)


def _record_timing(phase: str, elapsed: float) -> None:
    """Record timing for a compilation phase."""
    _timing_data[phase].append(elapsed)


def get_timing_stats() -> dict[str, dict[str, float]]:
    """Get timing statistics for all phases.

    Returns dict of phase -> {count, total, avg, min, max}
    """
    stats = {}
    for phase, times in _timing_data.items():
        if times:
            stats[phase] = {
                "count": len(times),
                "total": sum(times),
                "avg": sum(times) / len(times),
                "min": min(times),
                "max": max(times),
            }
    return stats


def clear_timing_data() -> None:
    """Clear all timing data."""
    _timing_data.clear()


@dataclass
class OperationStats:
    """Statistics for a specific operation (engine.op combination)."""
    count: int = 0
    total_latency_contribution: int = 0  # Sum of cycles where this op appears
    first_cycle: int = -1
    last_cycle: int = -1
    cycles_used: list[int] = field(default_factory=list)

    @property
    def span(self) -> int:
        """Number of cycles from first to last occurrence."""
        if self.first_cycle < 0:
            return 0
        return self.last_cycle - self.first_cycle + 1

    @property
    def density(self) -> float:
        """How densely packed the operations are (count / span)."""
        if self.span == 0:
            return 0.0
        return self.count / self.span


@dataclass
class EngineStats:
    """Statistics for an engine."""
    total_slots_used: int = 0
    total_cycles_active: int = 0
    slot_limit: int = 0
    operations: dict[str, OperationStats] = field(default_factory=dict)

    @property
    def utilization(self) -> float:
        """Average slot utilization when active."""
        if self.total_cycles_active == 0:
            return 0.0
        return self.total_slots_used / (self.total_cycles_active * self.slot_limit)

    @property
    def theoretical_min_cycles(self) -> int:
        """Minimum cycles needed if perfectly packed."""
        if self.slot_limit == 0:
            return 0
        return (self.total_slots_used + self.slot_limit - 1) // self.slot_limit


@dataclass
class ScheduleStats:
    """Comprehensive statistics for a schedule."""
    total_cycles: int = 0
    total_instructions: int = 0
    engines: dict[str, EngineStats] = field(default_factory=dict)

    # Critical path analysis
    critical_path_length: int = 0
    critical_path_ops: list[str] = field(default_factory=list)

    # Bottleneck analysis
    bottleneck_engine: str = ""
    bottleneck_reason: str = ""

    def compute_bottlenecks(self) -> None:
        """Analyze and identify bottlenecks."""
        max_theoretical = 0
        bottleneck = ""

        for engine, stats in self.engines.items():
            theoretical = stats.theoretical_min_cycles
            if theoretical > max_theoretical:
                max_theoretical = theoretical
                bottleneck = engine

        self.bottleneck_engine = bottleneck
        if bottleneck:
            eng_stats = self.engines[bottleneck]
            self.bottleneck_reason = (
                f"{eng_stats.total_slots_used} ops / {eng_stats.slot_limit} slots = "
                f"{eng_stats.theoretical_min_cycles} min cycles"
            )


from .bounds import GraphInfo, _build_graph_info


def compute_load_path_score(dep_nodes: list[DepNode], target_node: DepNode) -> int:
    """Count scalar loads reachable from this instruction.

    This is used to prioritize scheduling instructions that lead to scalar loads,
    since scalar loads are often the bottleneck (only 2 slots/cycle).

    Args:
        dep_nodes: List of all DepNodes in the graph
        target_node: The node to compute the score for

    Returns:
        Number of scalar loads (load.load ops) reachable from target_node
    """
    if not dep_nodes:
        return 0

    # Build graph info (reuses existing infrastructure)
    graph_info = _build_graph_info(dep_nodes)

    # Find target index
    node_to_idx = {id(dn): i for i, dn in enumerate(dep_nodes)}
    target_idx = node_to_idx.get(id(target_node))
    if target_idx is None:
        return 0

    return _compute_load_path_score_from_graph(dep_nodes, graph_info, target_idx)


def _compute_load_path_score_from_graph(
    dep_nodes: list[DepNode],
    graph_info: GraphInfo,
    target_idx: int
) -> int:
    """Count scalar loads reachable from instruction at target_idx.

    Internal function that works with precomputed GraphInfo for efficiency.
    """
    # DFS to count reachable scalar loads
    score = 0
    visited: set[int] = set()
    stack = [target_idx]

    while stack:
        node_idx = stack.pop()
        if node_idx in visited:
            continue
        visited.add(node_idx)

        dn = dep_nodes[node_idx]
        # Check if this is a scalar load (engine=load, op=load)
        # Excludes const and vload
        if dn.ir_node.engine == "load" and dn.ir_node.op == "load":
            score += 1

        stack.extend(graph_info.successors[node_idx])

    return score


# =============================================================================
# VALU-to-ALU Expansion (Optimization 4)
# =============================================================================

# Operations that can be converted from VALU to ALU
EXPANDABLE_VALU_OPS = frozenset([
    "+", "-", "*", "//", "%",  # Arithmetic
    "&", "|", "^",              # Bitwise
    "<<", ">>",                 # Shifts
    "<", "==",                  # Comparisons
])


def can_expand_valu_to_alu(dep_node: DepNode) -> bool:
    """Check if a VALU operation can be expanded to ALU operations.

    Args:
        dep_node: The dependency node to check

    Returns:
        True if the operation can be expanded to 8 ALU ops
    """
    ir = dep_node.ir_node
    if ir.engine != "valu":
        return False
    return ir.op in EXPANDABLE_VALU_OPS


def find_earliest_valu_slot(bundles: list[dict], min_cycle: int) -> int:
    """Find the earliest cycle where a VALU slot is available.

    Args:
        bundles: Current schedule bundles
        min_cycle: Minimum cycle (from dependency constraints)

    Returns:
        Cycle number where VALU can be scheduled
    """
    valu_limit = SLOT_LIMITS["valu"]

    for cycle in range(min_cycle, len(bundles)):
        valu_count = len(bundles[cycle].get("valu", []))
        if valu_count < valu_limit:
            return cycle

    # Need a new cycle
    return max(min_cycle, len(bundles))


def find_earliest_alu_completion(bundles: list[dict], min_cycle: int, n_ops: int = 8) -> int:
    """Find the earliest cycle when n_ops ALU operations could all complete.

    The ALU ops can be spread across multiple cycles if needed.

    Args:
        bundles: Current schedule bundles
        min_cycle: Minimum cycle (from dependency constraints)
        n_ops: Number of ALU ops to schedule (default 8 for VALU expansion)

    Returns:
        Cycle number when the last ALU op would complete
    """
    alu_limit = SLOT_LIMITS["alu"]
    remaining = n_ops
    current_cycle = min_cycle

    while remaining > 0:
        if current_cycle < len(bundles):
            alu_count = len(bundles[current_cycle].get("alu", []))
            available = alu_limit - alu_count
        else:
            available = alu_limit

        scheduled_this_cycle = min(remaining, available)
        remaining -= scheduled_this_cycle

        if remaining > 0:
            current_cycle += 1

    return current_cycle


def _count_available_alu_slots(bundles: list[dict], start_cycle: int, end_cycle: int) -> int:
    """Count total available ALU slots in a range of cycles.

    Args:
        bundles: Current schedule bundles
        start_cycle: First cycle to check
        end_cycle: Last cycle to check (inclusive)

    Returns:
        Total available ALU slots
    """
    alu_limit = SLOT_LIMITS["alu"]
    total = 0

    for cycle in range(start_cycle, end_cycle + 1):
        if cycle < len(bundles):
            used = len(bundles[cycle].get("alu", []))
        else:
            used = 0
        total += alu_limit - used

    return total


class AllocationError(Exception):
    """Raised when register allocation fails due to resource exhaustion."""
    pass


@dataclass
class AllocationState:
    """Tracks allocation during scheduling.

    Uses min-heaps for active allocations to enable O(log n) expiration
    instead of O(n) linear scan. Heap entries are (last_use_cycle, vreg_id, vreg)
    where vreg_id is used for stable ordering when cycles are equal.
    """
    vreg_to_phys: dict[VReg, int] = field(default_factory=dict)
    last_use_idx: dict[VReg, int] = field(default_factory=dict)  # DepNode index of last use
    last_use_cycle: dict[VReg, int] = field(default_factory=dict)  # Scheduled cycle of last use

    # Active allocations as min-heaps: (last_use_cycle, vreg_id, vreg)
    # Using vreg_id for stable ordering when cycles are equal
    active_scalars: list[tuple[int, int, VReg]] = field(default_factory=list)
    active_vectors: list[tuple[int, int, VReg]] = field(default_factory=list)

    # Free pools for reuse
    free_scalars: list[int] = field(default_factory=list)
    free_vectors: list[int] = field(default_factory=list)

    # Next fresh addresses
    next_scalar: int = SCRATCH_SIZE - 1  # Scalars grow down
    next_vector: int = 0                  # Vectors grow up

    # Coalesced scalar groups: maps VReg -> (group_base_vreg, offset_in_group)
    # Scalars in a group must be allocated to contiguous addresses
    coalesced_scalars: dict[VReg, tuple[VReg, int]] = field(default_factory=dict)

    # Stats for debugging
    peak_scalars: int = 0
    peak_vectors: int = 0
    reuse_events: list[tuple[int, str, int, VReg]] = field(default_factory=list)


def build_dep_graph(ir_nodes: list[IRNode], debug: bool = False) -> list[DepNode]:
    """Build dependency graph from SSA IR.

    Creates DepNodes wrapping each IRNode and populates RAW dependencies
    based on the `uses` field of each IRNode.
    """
    start_time = time.perf_counter()

    if not ir_nodes:
        return []

    # Create DepNode for each IRNode
    dep_nodes: list[DepNode] = []
    ir_to_dep: dict[int, DepNode] = {}
    for ir_node in ir_nodes:
        dep_node = DepNode(ir_node=ir_node)
        dep_nodes.append(dep_node)
        ir_to_dep[id(ir_node)] = dep_node

    # Build map from VReg to its defining IRNode
    vreg_to_def: dict[VReg, IRNode] = {}
    for ir_node in ir_nodes:
        if ir_node.dest is not None:
            vreg_to_def[ir_node.dest] = ir_node

    # Populate dependencies from IRNode.uses
    for dep_node in dep_nodes:
        for vreg in dep_node.ir_node.uses:
            if vreg in vreg_to_def:
                def_ir = vreg_to_def[vreg]
                def_dep = ir_to_dep.get(id(def_ir))
                if def_dep is not None and def_dep is not dep_node:
                    dep_node.deps.append(def_dep)

    if debug:
        _dump_dep_graph(dep_nodes, "02_dep_graph.txt")

    _record_timing("build_dep_graph", time.perf_counter() - start_time)
    return dep_nodes


def eliminate_dead_code(dep_nodes: list[DepNode], debug: bool = False) -> list[DepNode]:
    """Remove dead instructions from the dependency graph.

    An instruction is live if:
    - It has side effects (store, trace_write), OR
    - It is depended upon by a live instruction

    Uses backward propagation from side-effect instructions.
    """
    start_time = time.perf_counter()

    if not dep_nodes:
        return []

    before_count = len(dep_nodes)

    # Build reverse dependency map: who depends on this node?
    dependents: dict[int, list[DepNode]] = {id(dn): [] for dn in dep_nodes}
    for dep_node in dep_nodes:
        for dep in dep_node.deps:
            dependents[id(dep)].append(dep_node)

    # Start from side-effect instructions
    live: set[int] = set()
    worklist: list[DepNode] = []

    for dep_node in dep_nodes:
        if dep_node.ir_node.has_side_effect():
            live.add(id(dep_node))
            worklist.append(dep_node)

    # Propagate liveness backwards through dependencies
    while worklist:
        dep_node = worklist.pop()
        for dep in dep_node.deps:
            if id(dep) not in live:
                live.add(id(dep))
                worklist.append(dep)

    # Filter to live nodes, preserving original order
    result = [dn for dn in dep_nodes if id(dn) in live]

    if debug:
        _dump_dce(before_count, len(result))

    _record_timing("eliminate_dead_code", time.perf_counter() - start_time)
    return result


def _compute_last_use_idx(dep_nodes: list[DepNode]) -> dict[VReg, int]:
    """Map each VReg to the DepNode index of its last use."""
    last_use: dict[VReg, int] = {}
    for idx, dep_node in enumerate(dep_nodes):
        for vreg in dep_node.ir_node.uses:
            last_use[vreg] = idx
    return last_use


def _find_coalesced_groups(dep_nodes: list[DepNode]) -> dict[VReg, tuple[VReg, int]]:
    """Find groups of VRegs that must be allocated contiguously.

    Uses operand_vregs to detect coalesced groups. When operand_vregs[pos]
    is a list of VRegs, those VRegs must be allocated to contiguous addresses.

    Returns a dict mapping each coalesced VReg to (base_vreg, offset).
    """
    coalesced: dict[VReg, tuple[VReg, int]] = {}
    seen_groups: set[int] = set()  # Track groups by first VReg ID

    for dep_node in dep_nodes:
        ir = dep_node.ir_node

        for pos, vreg_or_list in ir.operand_vregs.items():
            if isinstance(vreg_or_list, list) and len(vreg_or_list) > 1:
                # This is a coalesced group
                base_vreg = vreg_or_list[0]

                # Skip if we've already processed this group
                if base_vreg.id in seen_groups:
                    continue
                seen_groups.add(base_vreg.id)

                # Map each VReg in the group to (base, offset)
                for offset, vreg in enumerate(vreg_or_list):
                    if vreg not in coalesced:
                        coalesced[vreg] = (base_vreg, offset)

    return coalesced


# Keep old name for backward compatibility
_find_coalesced_scalars = _find_coalesced_groups


def _expire_allocations(state: AllocationState, current_cycle: int) -> None:
    """Free addresses from VRegs whose last use cycle has passed.

    Key insight: Due to read-before-write semantics, if a VReg's last use
    is at cycle N, its address can be reused for a NEW definition at cycle N+1.
    Within the same cycle, reads happen before writes, but two writes to the
    same address in the same cycle would conflict.

    We use < (not <=) because two instructions in the same cycle can't share
    an address if they're both writes.

    Uses heap-based expiration for O(k log n) where k = expired items,
    instead of O(n) linear scan.
    """
    # Expire scalars using heap - O(k log n) where k = expired items
    while state.active_scalars and state.active_scalars[0][0] < current_cycle:
        last_use_cycle, _, vreg = heapq.heappop(state.active_scalars)
        addr = state.vreg_to_phys[vreg]
        state.free_scalars.append(addr)
        state.reuse_events.append((current_cycle, "freed_scalar", addr, vreg))

    # Expire vectors using heap - same logic
    while state.active_vectors and state.active_vectors[0][0] < current_cycle:
        last_use_cycle, _, vreg = heapq.heappop(state.active_vectors)
        addr = state.vreg_to_phys[vreg]
        state.free_vectors.append(addr)
        state.reuse_events.append((current_cycle, "freed_vector", addr, vreg))


def _allocate_scalar(state: AllocationState, current_idx: int) -> int:
    """Allocate a single address for a scalar."""
    if state.free_scalars:
        addr = state.free_scalars.pop()
        state.reuse_events.append((current_idx, "reused_scalar", addr, None))
        return addr
    addr = state.next_scalar
    state.next_scalar -= 1
    if state.next_scalar < state.next_vector:
        raise AllocationError(
            f"Out of scratch space: scalars reached {addr}, vectors at {state.next_vector}. "
            f"Active: {len(state.active_scalars)} scalars, {len(state.active_vectors)} vectors."
        )
    return addr


def _allocate_vector(state: AllocationState, current_idx: int) -> int:
    """Allocate 8 contiguous addresses for a vector."""
    if state.free_vectors:
        base = state.free_vectors.pop()
        state.reuse_events.append((current_idx, "reused_vector", base, None))
        return base
    base = state.next_vector
    state.next_vector += VLEN
    if state.next_vector > state.next_scalar + 1:
        raise AllocationError(
            f"Out of scratch space: vectors reached {state.next_vector}, scalars at {state.next_scalar}. "
            f"Active: {len(state.active_scalars)} scalars, {len(state.active_vectors)} vectors."
        )
    return base


def _allocate_vreg(state: AllocationState, vreg: VReg, current_cycle: int) -> int:
    """Allocate physical address for a VReg."""
    if vreg in state.vreg_to_phys:
        return state.vreg_to_phys[vreg]  # Already allocated

    # Check if this is a coalesced scalar
    if vreg in state.coalesced_scalars:
        base_vreg, offset = state.coalesced_scalars[vreg]

        # Check if this IS the base vreg (offset == 0 and base_vreg == vreg)
        if base_vreg == vreg:
            # This IS the base vreg - allocate a vector-sized block for the group
            # Allocate contiguous addresses (use vector allocation for simplicity)
            base_addr = _allocate_vector(state, current_cycle)
            state.vreg_to_phys[vreg] = base_addr

            # Track as active vector for expiration (the whole group expires together)
            last_use_cycle = state.last_use_cycle.get(vreg, float('inf'))
            heapq.heappush(state.active_vectors, (last_use_cycle, vreg.id, vreg))
            current_vectors = len(state.active_vectors) * VLEN
            state.peak_vectors = max(state.peak_vectors, current_vectors)
            return base_addr

        # Non-base member: ensure base is allocated first
        if base_vreg not in state.vreg_to_phys:
            _allocate_vreg(state, base_vreg, current_cycle)

        # Now base is guaranteed to be allocated
        # Compute our address from the base
        addr = state.vreg_to_phys[base_vreg] + offset
        state.vreg_to_phys[vreg] = addr

        # IMPORTANT: Do NOT add non-base members to active_scalars!
        # The base VReg manages the entire contiguous block's lifetime.
        # Adding members individually would cause premature expiration
        # and fragmentation of the coalesced group.
        # (See CODE_REVIEW.md Issue #1 for details)

        return addr

    # Use the last_use_cycle if known, otherwise assume it lives forever
    last_use_cycle = state.last_use_cycle.get(vreg, float('inf'))

    if vreg.is_vector:
        addr = _allocate_vector(state, current_cycle)
        heapq.heappush(state.active_vectors, (last_use_cycle, vreg.id, vreg))
        # Track peak usage
        current_vectors = len(state.active_vectors) * VLEN
        state.peak_vectors = max(state.peak_vectors, current_vectors)
    else:
        addr = _allocate_scalar(state, current_cycle)
        heapq.heappush(state.active_scalars, (last_use_cycle, vreg.id, vreg))
        # Track peak usage
        state.peak_scalars = max(state.peak_scalars, len(state.active_scalars))

    state.vreg_to_phys[vreg] = addr
    return addr


def _rewrite_instruction(state: AllocationState, ir_node: IRNode) -> tuple:
    """Rewrite instruction with allocated physical addresses.

    Uses operand_vregs to directly look up allocated addresses.
    No more old_to_new mapping or physical_base hacking.

    The machine has read-execute-write semantics, so within a single instruction:
    - All reads happen first (from source addresses)
    - Then the operation executes
    - Then the write happens (to destination address)

    operand_vregs format (standardized):
    - Scalar operands: (VReg, offset) tuple - base address + offset
    - Vector operands: list[VReg] - use first VReg's base address
      - Single vector: [vreg]
      - Coalesced scalars: [vreg1, vreg2, ..., vreg8]
    """
    from .formats import get_format

    args = list(ir_node.original_args)
    engine = ir_node.engine
    op = args[0] if args else None

    # Get format definition
    fmt = get_format(engine, op)

    # Rewrite destination
    if fmt.dest_idx is not None and ir_node.dest:
        if ir_node.dest not in state.vreg_to_phys:
            raise AllocationError(f"Destination VReg v{ir_node.dest.id} not allocated")
        args[fmt.dest_idx] = state.vreg_to_phys[ir_node.dest]

    # Rewrite sources using operand_vregs
    # Format is now consistent:
    # - Scalar operands: (VReg, offset) tuple
    # - Vector operands: list[VReg] (single vector = [vreg], coalesced = [vreg1, vreg2, ...])
    for pos, vreg_or_list in ir_node.operand_vregs.items():
        if pos in fmt.has_immediate:
            continue  # Skip immediates

        if isinstance(vreg_or_list, tuple) and len(vreg_or_list) == 2:
            # (VReg, offset) tuple - scalar operand with offset
            vreg, offset = vreg_or_list
            if not isinstance(vreg, VReg):
                raise AllocationError(f"Expected VReg in tuple at position {pos}, got {type(vreg)}")
            if vreg not in state.vreg_to_phys:
                raise AllocationError(f"Source VReg v{vreg.id} at position {pos} not allocated")
            args[pos] = state.vreg_to_phys[vreg] + offset
        elif isinstance(vreg_or_list, list):
            # List of VRegs - vector operand (single vector or coalesced scalars)
            # Use the first VReg's address as the base
            if not vreg_or_list:
                raise AllocationError(f"Empty VReg list at position {pos}")
            base_vreg = vreg_or_list[0]
            if base_vreg not in state.vreg_to_phys:
                raise AllocationError(f"Base VReg v{base_vreg.id} at position {pos} not allocated")
            args[pos] = state.vreg_to_phys[base_vreg]
        elif isinstance(vreg_or_list, VReg):
            # Single VReg - legacy format, still supported for backward compatibility
            if vreg_or_list not in state.vreg_to_phys:
                raise AllocationError(f"Source VReg v{vreg_or_list.id} at position {pos} not allocated")
            args[pos] = state.vreg_to_phys[vreg_or_list]

    return tuple(args)


def schedule(dep_nodes: list[DepNode], debug: bool = False) -> list[dict]:
    """Schedule instructions into VLIW bundles with integrated register allocation.

    Uses a two-pass approach:
    Pass 1: Determine cycle for each instruction (list scheduling)
            - For expandable VALU ops, decide whether to expand to ALU
    Pass 2: Process in cycle order, allocating and expiring correctly
            - Generate ALU ops for expanded VALU instructions

    Args:
        dep_nodes: List of dependency nodes to schedule
        debug: If True, dump debug info to files
    """
    start_time = time.perf_counter()

    if not dep_nodes:
        return []

    # Pre-pass: Find coalesced scalar groups
    coalesced_scalars = _find_coalesced_groups(dep_nodes)

    # Track which VALU ops are expanded to ALU
    # Maps dep_node index -> list of (cycle, lane) for each of the 8 ALU ops
    expanded_valu: dict[int, list[tuple[int, int]]] = {}

    # Pass 1: Determine cycles for all instructions
    bundles: list[dict] = []
    for idx, dep_node in enumerate(dep_nodes):
        # Compute minimum schedulable cycle from dependencies
        min_cycle = 0
        for dep in dep_node.deps:
            if dep.scheduled_index is not None:
                # If the dependency was expanded, wait for all its ALU ops
                dep_idx = dep_nodes.index(dep)
                if dep_idx in expanded_valu:
                    # Last ALU op cycle
                    max_dep_cycle = max(c for c, _ in expanded_valu[dep_idx])
                    min_cycle = max(min_cycle, max_dep_cycle + 1)
                else:
                    min_cycle = max(min_cycle, dep.scheduled_index + 1)

        engine = dep_node.ir_node.engine

        # Check if this is an expandable VALU op
        if can_expand_valu_to_alu(dep_node):
            # Compare VALU slot availability vs ALU completion time
            valu_cycle = find_earliest_valu_slot(bundles, min_cycle)
            alu_completion = find_earliest_alu_completion(bundles, min_cycle, n_ops=8)

            # Expand if ALU completes earlier (strictly better)
            if alu_completion < valu_cycle:
                # Schedule as 8 ALU ops
                alu_schedule = _schedule_alu_expansion(bundles, min_cycle, n_ops=8)
                expanded_valu[idx] = alu_schedule

                # The "completion cycle" for dependencies is the last ALU op
                dep_node.scheduled_index = max(c for c, _ in alu_schedule)
                continue

        # Check if flow.add_imm can fall back to load.const
        if engine == "flow" and dep_node.ir_node.op == "add_imm":
            # Find earliest cycle for flow vs load
            flow_cycle = None
            for i in range(min_cycle, len(bundles)):
                if _can_pack(bundles[i], "flow"):
                    flow_cycle = i
                    break
            if flow_cycle is None:
                flow_cycle = len(bundles)
            
            load_cycle = None
            for i in range(min_cycle, len(bundles)):
                if _can_pack(bundles[i], "load"):
                    load_cycle = i
                    break
            if load_cycle is None:
                load_cycle = len(bundles)
            
            # Use load.const if it's available earlier
            if load_cycle < flow_cycle:
                engine = "load"
                ir = dep_node.ir_node
                # Convert: add_imm dest, zero, value -> const dest, value
                _, dest_addr, _, value = ir.original_args
                ir.engine = "load"
                ir.op = "const"
                ir.original_args = ("const", dest_addr, value)
                ir.operand_vregs = {}  # const has no VReg operands
                ir.uses = []  # const has no uses

        # Normal scheduling (VALU or non-expandable)
        actual_cycle = None
        for i in range(min_cycle, len(bundles)):
            if _can_pack(bundles[i], engine):
                actual_cycle = i
                break
        if actual_cycle is None:
            actual_cycle = len(bundles)
            bundles.append({})

        # Record cycle but don't add to bundle yet
        dep_node.scheduled_index = actual_cycle

        # Reserve slot in bundle
        if engine not in bundles[actual_cycle]:
            bundles[actual_cycle][engine] = []
        bundles[actual_cycle][engine].append(None)  # Placeholder

    # Compute last_use_cycle based on scheduled cycles
    last_use_cycle: dict[VReg, int] = {}
    for dep_node in dep_nodes:
        for vreg in dep_node.ir_node.uses:
            cycle = dep_node.scheduled_index
            if vreg not in last_use_cycle or last_use_cycle[vreg] < cycle:
                last_use_cycle[vreg] = cycle

    # For coalesced groups, the base vreg's last_use_cycle should be the max of all members
    # This ensures the whole group stays alive until all members are done being used
    for vreg, (base_vreg, offset) in coalesced_scalars.items():
        if vreg in last_use_cycle:
            member_last_use = last_use_cycle[vreg]
            if base_vreg not in last_use_cycle or last_use_cycle[base_vreg] < member_last_use:
                last_use_cycle[base_vreg] = member_last_use

    # Pass 2: Process in cycle order for allocation
    state = AllocationState()
    state.last_use_cycle = last_use_cycle
    state.coalesced_scalars = coalesced_scalars

    # Group ALL dep_nodes by their completion cycle
    # For expanded nodes, use the first cycle (when allocation happens)
    nodes_by_cycle: dict[int, list[tuple[int, DepNode, bool]]] = {}  # cycle -> [(idx, node, is_expanded)]
    for idx, dep_node in enumerate(dep_nodes):
        if idx in expanded_valu:
            # Expanded nodes: use first ALU cycle for allocation
            first_cycle = min(c for c, _ in expanded_valu[idx])
            if first_cycle not in nodes_by_cycle:
                nodes_by_cycle[first_cycle] = []
            nodes_by_cycle[first_cycle].append((idx, dep_node, True))
        else:
            cycle = dep_node.scheduled_index
            if cycle not in nodes_by_cycle:
                nodes_by_cycle[cycle] = []
            nodes_by_cycle[cycle].append((idx, dep_node, False))

    # Determine max cycle
    max_cycle = 0
    if nodes_by_cycle:
        max_cycle = max(nodes_by_cycle.keys())
    for alu_schedule in expanded_valu.values():
        max_cycle = max(max_cycle, max(c for c, _ in alu_schedule))

    # Clear bundles for pass 2
    bundles = [{} for _ in range(max_cycle + 1)]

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
                alu_schedule = expanded_valu[idx]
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

                engine = ir.engine

                # Add to bundle
                if engine not in bundles[cycle]:
                    bundles[cycle][engine] = []
                bundles[cycle][engine].append(new_args)

    _record_timing("schedule", time.perf_counter() - start_time)

    if debug:
        _dump_schedule(bundles, dep_nodes)
        _dump_allocation(state)
        _dump_timing()

    return bundles


def _schedule_alu_expansion(bundles: list[dict], min_cycle: int, n_ops: int = 8) -> list[tuple[int, int]]:
    """Schedule n_ops ALU operations, spreading across cycles as needed.

    Returns list of (cycle, lane) tuples indicating where each ALU op is scheduled.
    Also reserves the slots in the bundles.
    """
    alu_limit = SLOT_LIMITS["alu"]
    schedule = []
    remaining = n_ops
    current_cycle = min_cycle
    lane = 0

    while remaining > 0:
        # Ensure bundle exists
        while current_cycle >= len(bundles):
            bundles.append({})

        if "alu" not in bundles[current_cycle]:
            bundles[current_cycle]["alu"] = []

        available = alu_limit - len(bundles[current_cycle]["alu"])
        to_schedule = min(remaining, available)

        for _ in range(to_schedule):
            schedule.append((current_cycle, lane))
            bundles[current_cycle]["alu"].append(None)  # Placeholder
            lane += 1
            remaining -= 1

        if remaining > 0:
            current_cycle += 1

    return schedule


def _can_pack(bundle: dict, engine: str) -> bool:
    """Check if an instruction can be packed into a bundle."""
    slot_limit = SLOT_LIMITS[engine]
    if engine not in bundle:
        return True
    return len(bundle[engine]) < slot_limit



# Debug dump functions

def _dump_dep_graph(dep_nodes: list[DepNode], filename: str) -> None:
    IR_DUMP_DIR.mkdir(exist_ok=True)
    # Build index map once for O(1) lookups
    node_to_idx = {id(dn): i for i, dn in enumerate(dep_nodes)}
    with open(IR_DUMP_DIR / filename, "w") as f:
        f.write(f"# Dependency Graph: {len(dep_nodes)} nodes\n\n")
        for i, dn in enumerate(dep_nodes):
            ir = dn.ir_node
            dest = f"v{ir.dest.id}" if ir.dest else "None"
            dep_indices = [node_to_idx[id(d)] for d in dn.deps if id(d) in node_to_idx]
            f.write(f"[{i:3d}] {ir.engine}.{ir.op:12s} {dest:6s} deps={dep_indices}\n")


def _dump_dce(before: int, after: int) -> None:
    IR_DUMP_DIR.mkdir(exist_ok=True)
    with open(IR_DUMP_DIR / "03_dce_result.txt", "w") as f:
        f.write("# Dead Code Elimination\n\n")
        f.write(f"Before: {before} instructions\n")
        f.write(f"After:  {after} instructions\n")
        f.write(f"Removed: {before - after}\n")


def _collect_schedule_stats(bundles: list[dict], dep_nodes: list[DepNode]) -> ScheduleStats:
    """Collect comprehensive statistics from the schedule."""
    stats = ScheduleStats(total_cycles=len(bundles))

    # Initialize engine stats
    for engine, limit in SLOT_LIMITS.items():
        if engine != "debug":
            stats.engines[engine] = EngineStats(slot_limit=limit)

    # Collect per-cycle stats
    for cycle, bundle in enumerate(bundles):
        for engine, slots in bundle.items():
            if engine == "debug":
                continue

            eng_stats = stats.engines[engine]
            eng_stats.total_slots_used += len(slots)
            eng_stats.total_cycles_active += 1

            for slot in slots:
                stats.total_instructions += 1
                op = slot[0] if slot else "unknown"

                if op not in eng_stats.operations:
                    eng_stats.operations[op] = OperationStats()

                op_stats = eng_stats.operations[op]
                op_stats.count += 1
                op_stats.cycles_used.append(cycle)

                if op_stats.first_cycle < 0:
                    op_stats.first_cycle = cycle
                op_stats.last_cycle = cycle

    # Compute bottlenecks
    stats.compute_bottlenecks()

    return stats


def _dump_schedule(bundles: list[dict], dep_nodes: list[DepNode] = None) -> None:
    IR_DUMP_DIR.mkdir(exist_ok=True)

    # Collect stats
    stats = _collect_schedule_stats(bundles, dep_nodes)

    with open(IR_DUMP_DIR / "04_schedule.txt", "w") as f:
        # Header with summary
        f.write("=" * 70 + "\n")
        f.write("SCHEDULE SUMMARY\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Total Cycles: {stats.total_cycles}\n")
        f.write(f"Total Instructions: {stats.total_instructions}\n")
        f.write(f"IPC (Instructions Per Cycle): {stats.total_instructions / max(1, stats.total_cycles):.2f}\n\n")

        # Bottleneck analysis
        f.write("-" * 70 + "\n")
        f.write("BOTTLENECK ANALYSIS\n")
        f.write("-" * 70 + "\n")
        if stats.bottleneck_engine:
            f.write(f"Primary Bottleneck: {stats.bottleneck_engine.upper()}\n")
            f.write(f"Reason: {stats.bottleneck_reason}\n")
        f.write("\n")

        # Engine-level stats
        f.write("-" * 70 + "\n")
        f.write("ENGINE STATISTICS\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'Engine':<10} {'Slots':<8} {'Limit':<8} {'Min Cyc':<10} {'Active':<10} {'Util%':<10}\n")
        f.write("-" * 70 + "\n")

        for engine in ["alu", "valu", "load", "store", "flow"]:
            if engine in stats.engines:
                eng = stats.engines[engine]
                util_pct = eng.utilization * 100
                f.write(f"{engine:<10} {eng.total_slots_used:<8} {eng.slot_limit:<8} "
                       f"{eng.theoretical_min_cycles:<10} {eng.total_cycles_active:<10} {util_pct:<10.1f}\n")
        f.write("\n")

        # Operation-level stats (the key enhancement)
        f.write("-" * 70 + "\n")
        f.write("OPERATION-LEVEL STATISTICS\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'Engine.Op':<25} {'Count':<8} {'First':<8} {'Last':<8} {'Span':<8} {'Density':<10}\n")
        f.write("-" * 70 + "\n")

        # Sort by count descending to show most frequent ops first
        all_ops = []
        for engine, eng_stats in stats.engines.items():
            for op, op_stats in eng_stats.operations.items():
                all_ops.append((engine, op, op_stats))

        all_ops.sort(key=lambda x: x[2].count, reverse=True)

        for engine, op, op_stats in all_ops:
            op_name = f"{engine}.{op}"
            density_str = f"{op_stats.density:.2f}"
            f.write(f"{op_name:<25} {op_stats.count:<8} {op_stats.first_cycle:<8} "
                   f"{op_stats.last_cycle:<8} {op_stats.span:<8} {density_str:<10}\n")

        # Highlight potential bottleneck operations
        f.write("\n")
        f.write("-" * 70 + "\n")
        f.write("POTENTIAL BOTTLENECK OPERATIONS (ALU.multiply_add, LOAD.load)\n")
        f.write("-" * 70 + "\n")

        # Check for ALU multiply_add (actually in valu)
        for engine in ["valu", "alu"]:
            if engine in stats.engines:
                eng = stats.engines[engine]
                if "multiply_add" in eng.operations:
                    op_stats = eng.operations["multiply_add"]
                    min_cycles = (op_stats.count + eng.slot_limit - 1) // eng.slot_limit
                    f.write(f"\n{engine.upper()}.multiply_add:\n")
                    f.write(f"  Count: {op_stats.count}\n")
                    f.write(f"  Slot Limit: {eng.slot_limit}\n")
                    f.write(f"  Theoretical Min Cycles: {min_cycles}\n")
                    f.write(f"  Actual Span: {op_stats.span} cycles\n")
                    f.write(f"  Efficiency: {min_cycles / max(1, op_stats.span) * 100:.1f}%\n")

        # Check for LOAD.load
        if "load" in stats.engines:
            eng = stats.engines["load"]
            if "load" in eng.operations:
                op_stats = eng.operations["load"]
                min_cycles = (op_stats.count + eng.slot_limit - 1) // eng.slot_limit
                f.write(f"\nLOAD.load:\n")
                f.write(f"  Count: {op_stats.count}\n")
                f.write(f"  Slot Limit: {eng.slot_limit}\n")
                f.write(f"  Theoretical Min Cycles: {min_cycles}\n")
                f.write(f"  Actual Span: {op_stats.span} cycles\n")
                f.write(f"  Efficiency: {min_cycles / max(1, op_stats.span) * 100:.1f}%\n")

            if "vload" in eng.operations:
                op_stats = eng.operations["vload"]
                min_cycles = (op_stats.count + eng.slot_limit - 1) // eng.slot_limit
                f.write(f"\nLOAD.vload:\n")
                f.write(f"  Count: {op_stats.count}\n")
                f.write(f"  Slot Limit: {eng.slot_limit}\n")
                f.write(f"  Theoretical Min Cycles: {min_cycles}\n")
                f.write(f"  Actual Span: {op_stats.span} cycles\n")
                f.write(f"  Efficiency: {min_cycles / max(1, op_stats.span) * 100:.1f}%\n")

        # Cycle distribution for key operations
        f.write("\n")
        f.write("-" * 70 + "\n")
        f.write("CYCLE DISTRIBUTION FOR KEY OPERATIONS\n")
        f.write("-" * 70 + "\n")

        key_ops = [
            ("valu", "multiply_add"),
            ("load", "load"),
            ("load", "vload"),
        ]

        for engine, op in key_ops:
            if engine in stats.engines and op in stats.engines[engine].operations:
                op_stats = stats.engines[engine].operations[op]
                f.write(f"\n{engine.upper()}.{op} cycle histogram:\n")

                # Create histogram buckets (10 buckets)
                if op_stats.cycles_used:
                    min_c = min(op_stats.cycles_used)
                    max_c = max(op_stats.cycles_used)
                    bucket_size = max(1, (max_c - min_c + 1) // 10)
                    buckets = defaultdict(int)

                    for c in op_stats.cycles_used:
                        bucket = (c - min_c) // bucket_size
                        buckets[bucket] += 1

                    max_count = max(buckets.values()) if buckets else 1

                    for i in range(min(10, len(buckets) + 1)):
                        start = min_c + i * bucket_size
                        end = min(start + bucket_size - 1, max_c)
                        count = buckets.get(i, 0)
                        bar_len = int(40 * count / max_count)
                        bar = "█" * bar_len
                        f.write(f"  [{start:4d}-{end:4d}]: {count:4d} {bar}\n")

        # Detailed schedule
        f.write("\n")
        f.write("=" * 70 + "\n")
        f.write("DETAILED SCHEDULE\n")
        f.write("=" * 70 + "\n\n")

        for cycle, bundle in enumerate(bundles):
            f.write(f"Cycle {cycle}:\n")
            for engine, slots in bundle.items():
                for slot in slots:
                    f.write(f"  {engine}: {slot}\n")
            f.write("\n")


def _dump_allocation(state: AllocationState) -> None:
    """Write allocation debug info to file with enhanced summary."""
    IR_DUMP_DIR.mkdir(exist_ok=True)
    with open(IR_DUMP_DIR / "05_allocation.txt", "w") as f:
        # Summary header
        f.write("=" * 70 + "\n")
        f.write("REGISTER ALLOCATION SUMMARY\n")
        f.write("=" * 70 + "\n\n")

        # Count scalars and vectors
        scalar_count = sum(1 for v in state.vreg_to_phys if not v.is_vector)
        vector_count = sum(1 for v in state.vreg_to_phys if v.is_vector)

        f.write(f"Total VRegs Allocated: {len(state.vreg_to_phys)}\n")
        f.write(f"  Scalars: {scalar_count}\n")
        f.write(f"  Vectors: {vector_count}\n\n")

        f.write("-" * 70 + "\n")
        f.write("PEAK USAGE\n")
        f.write("-" * 70 + "\n")
        f.write(f"  Peak Scalars: {state.peak_scalars} addresses\n")
        f.write(f"  Peak Vectors: {state.peak_vectors} addresses ({state.peak_vectors // VLEN} vectors)\n")
        total = state.peak_scalars + state.peak_vectors
        f.write(f"  Total Peak: {total} / {SCRATCH_SIZE} ({100 * total / SCRATCH_SIZE:.1f}%)\n\n")

        # Address range analysis
        f.write("-" * 70 + "\n")
        f.write("ADDRESS RANGE ANALYSIS\n")
        f.write("-" * 70 + "\n")

        scalar_addrs = [addr for v, addr in state.vreg_to_phys.items() if not v.is_vector]
        vector_addrs = [addr for v, addr in state.vreg_to_phys.items() if v.is_vector]

        if scalar_addrs:
            f.write(f"  Scalar Address Range: {min(scalar_addrs)} - {max(scalar_addrs)}\n")
        if vector_addrs:
            f.write(f"  Vector Address Range: {min(vector_addrs)} - {max(vector_addrs) + VLEN - 1}\n")

        # Reuse statistics
        if state.reuse_events:
            reuse_count = sum(1 for e in state.reuse_events if "reused" in e[1])
            free_count = sum(1 for e in state.reuse_events if "freed" in e[1])
            f.write(f"\n  Address Reuse Events: {reuse_count}\n")
            f.write(f"  Address Free Events: {free_count}\n")

        f.write("\n")
        f.write("=" * 70 + "\n")
        f.write("DETAILED VREG ASSIGNMENTS\n")
        f.write("=" * 70 + "\n\n")

        for vreg, addr in sorted(state.vreg_to_phys.items(), key=lambda x: x[0].id):
            kind = "vector" if vreg.is_vector else "scalar"
            if vreg.is_vector:
                f.write(f"  v{vreg.id} ({kind}) → addr {addr}-{addr + VLEN - 1}\n")
            else:
                f.write(f"  v{vreg.id} ({kind}) → addr {addr}\n")

        if state.reuse_events:
            f.write(f"\n")
            f.write("=" * 70 + "\n")
            f.write("REUSE EVENTS LOG\n")
            f.write("=" * 70 + "\n\n")
            for idx, event_type, addr, vreg in state.reuse_events:
                if vreg:
                    f.write(f"  idx {idx}: {event_type} addr {addr} (v{vreg.id})\n")
                else:
                    f.write(f"  idx {idx}: {event_type} addr {addr}\n")


def _dump_timing() -> None:
    """Write timing statistics to debug file."""
    IR_DUMP_DIR.mkdir(exist_ok=True)
    stats = get_timing_stats()

    with open(IR_DUMP_DIR / "00_timing.txt", "w") as f:
        f.write("=" * 70 + "\n")
        f.write("COMPILATION TIMING STATISTICS\n")
        f.write("=" * 70 + "\n\n")

        if not stats:
            f.write("No timing data recorded.\n")
            return

        # Calculate total time
        total_time = sum(s["total"] for s in stats.values())

        f.write(f"Total compilation time: {total_time*1000:.3f} ms\n\n")

        f.write("-" * 70 + "\n")
        f.write(f"{'Phase':<25} {'Count':>8} {'Total (ms)':>12} {'Avg (ms)':>12} {'%':>8}\n")
        f.write("-" * 70 + "\n")

        # Sort by total time descending
        sorted_phases = sorted(stats.items(), key=lambda x: x[1]["total"], reverse=True)

        for phase, data in sorted_phases:
            pct = (data["total"] / total_time * 100) if total_time > 0 else 0
            f.write(f"{phase:<25} {data['count']:>8} {data['total']*1000:>12.3f} {data['avg']*1000:>12.3f} {pct:>7.1f}%\n")

        f.write("-" * 70 + "\n")
        f.write(f"{'TOTAL':<25} {'':<8} {total_time*1000:>12.3f}\n")

        # Add detailed breakdown if multiple calls
        f.write("\n")
        f.write("=" * 70 + "\n")
        f.write("DETAILED TIMING (min/max)\n")
        f.write("=" * 70 + "\n\n")

        for phase, data in sorted_phases:
            if data["count"] > 1:
                f.write(f"{phase}:\n")
                f.write(f"  min: {data['min']*1000:.3f} ms\n")
                f.write(f"  max: {data['max']*1000:.3f} ms\n")
                f.write(f"  avg: {data['avg']*1000:.3f} ms\n")
                f.write(f"  count: {data['count']}\n\n")
