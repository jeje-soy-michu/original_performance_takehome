"""Dependency graph building, dead code elimination, and VLIW scheduling with integrated register allocation.

This module handles the core compilation steps after SSA conversion:
1. Build dependency graph from IRNodes
2. Eliminate dead code (instructions not contributing to side effects)
3. Schedule into VLIW bundles respecting dependencies and slot limits
4. Allocate physical addresses to VRegs during scheduling
"""

import heapq
from dataclasses import dataclass, field
from pathlib import Path
from problem import SLOT_LIMITS, VLEN, SCRATCH_SIZE
from .types import VReg, IRNode, DepNode

IR_DUMP_DIR = Path("ir_dumps")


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

    return dep_nodes


def eliminate_dead_code(dep_nodes: list[DepNode], debug: bool = False) -> list[DepNode]:
    """Remove dead instructions from the dependency graph.

    An instruction is live if:
    - It has side effects (store, trace_write), OR
    - It is depended upon by a live instruction

    Uses backward propagation from side-effect instructions.
    """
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
    Pass 2: Process in cycle order, allocating and expiring correctly
    """
    if not dep_nodes:
        return []

    # Pre-pass: Find coalesced scalar groups
    coalesced_scalars = _find_coalesced_groups(dep_nodes)

    # Pass 1: Determine cycles for all instructions
    bundles: list[dict] = []
    for idx, dep_node in enumerate(dep_nodes):
        # Compute minimum schedulable cycle from dependencies
        min_cycle = 0
        for dep in dep_node.deps:
            if dep.scheduled_index is not None:
                min_cycle = max(min_cycle, dep.scheduled_index + 1)

        # Find actual cycle by trying to pack
        engine = dep_node.ir_node.engine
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

    # Group dep_nodes by cycle
    nodes_by_cycle: dict[int, list[DepNode]] = {}
    for dep_node in dep_nodes:
        cycle = dep_node.scheduled_index
        if cycle not in nodes_by_cycle:
            nodes_by_cycle[cycle] = []
        nodes_by_cycle[cycle].append(dep_node)

    # Clear bundles for pass 2
    bundles = [{} for _ in range(max(nodes_by_cycle.keys()) + 1)] if nodes_by_cycle else []

    # Pre-allocate all source VRegs before rewriting
    # This ensures sources are allocated before they're used
    for cycle in sorted(nodes_by_cycle.keys()):
        _expire_allocations(state, cycle)

        for dep_node in nodes_by_cycle[cycle]:
            # Allocate all source VRegs first
            for vreg in dep_node.ir_node.uses:
                _allocate_vreg(state, vreg, cycle)

            # Then allocate destination VReg (if any)
            if dep_node.ir_node.dest:
                _allocate_vreg(state, dep_node.ir_node.dest, cycle)

            # Rewrite instruction with new addresses
            new_args = _rewrite_instruction(state, dep_node.ir_node)

            # Add to bundle
            engine = dep_node.ir_node.engine
            if engine not in bundles[cycle]:
                bundles[cycle][engine] = []
            bundles[cycle][engine].append(new_args)

    if debug:
        _dump_schedule(bundles)
        _dump_allocation(state)

    return bundles


def _can_pack(bundle: dict, engine: str) -> bool:
    """Check if an instruction can be packed into a bundle."""
    slot_limit = SLOT_LIMITS[engine]
    if engine not in bundle:
        return True
    return len(bundle[engine]) < slot_limit



# Debug dump functions

def _dump_dep_graph(dep_nodes: list[DepNode], filename: str) -> None:
    IR_DUMP_DIR.mkdir(exist_ok=True)
    with open(IR_DUMP_DIR / filename, "w") as f:
        f.write(f"# Dependency Graph: {len(dep_nodes)} nodes\n\n")
        for i, dn in enumerate(dep_nodes):
            ir = dn.ir_node
            dest = f"v{ir.dest.id}" if ir.dest else "None"
            dep_indices = [dep_nodes.index(d) for d in dn.deps if d in dep_nodes]
            f.write(f"[{i:3d}] {ir.engine}.{ir.op:12s} {dest:6s} deps={dep_indices}\n")


def _dump_dce(before: int, after: int) -> None:
    IR_DUMP_DIR.mkdir(exist_ok=True)
    with open(IR_DUMP_DIR / "03_dce_result.txt", "w") as f:
        f.write("# Dead Code Elimination\n\n")
        f.write(f"Before: {before} instructions\n")
        f.write(f"After:  {after} instructions\n")
        f.write(f"Removed: {before - after}\n")


def _dump_schedule(bundles: list[dict]) -> None:
    IR_DUMP_DIR.mkdir(exist_ok=True)
    with open(IR_DUMP_DIR / "04_schedule.txt", "w") as f:
        f.write(f"# Schedule: {len(bundles)} cycles\n\n")
        for cycle, bundle in enumerate(bundles):
            f.write(f"Cycle {cycle}:\n")
            for engine, slots in bundle.items():
                for slot in slots:
                    f.write(f"  {engine}: {slot}\n")
            f.write("\n")


def _dump_allocation(state: AllocationState) -> None:
    """Write allocation debug info to file."""
    IR_DUMP_DIR.mkdir(exist_ok=True)
    with open(IR_DUMP_DIR / "05_allocation.txt", "w") as f:
        f.write("# Register Allocation\n\n")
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
        total = state.peak_scalars + state.peak_vectors
        f.write(f"  Total: {total} / {SCRATCH_SIZE} ({100 * total / SCRATCH_SIZE:.1f}%)\n")

        if state.reuse_events:
            f.write(f"\nReuse Events:\n")
            for idx, event_type, addr, vreg in state.reuse_events:
                if vreg:
                    f.write(f"  idx {idx}: {event_type} addr {addr} (v{vreg.id})\n")
                else:
                    f.write(f"  idx {idx}: {event_type} addr {addr}\n")
