"""Dependency graph building, dead code elimination, and VLIW scheduling with integrated register allocation.

This module handles the core compilation steps after SSA conversion:
1. Build dependency graph from IRNodes
2. Eliminate dead code (instructions not contributing to side effects)
3. Schedule into VLIW bundles respecting dependencies and slot limits
4. Allocate physical addresses to VRegs during scheduling
"""

from dataclasses import dataclass, field
from pathlib import Path
from problem import SLOT_LIMITS, VLEN, SCRATCH_SIZE, Instruction
from compiler_types import VReg, IRNode, DepNode

IR_DUMP_DIR = Path("ir_dumps")


class AllocationError(Exception):
    """Raised when register allocation fails due to resource exhaustion."""
    pass


@dataclass
class AllocationState:
    """Tracks allocation during scheduling."""
    vreg_to_phys: dict[VReg, int] = field(default_factory=dict)
    last_use_idx: dict[VReg, int] = field(default_factory=dict)  # DepNode index of last use
    last_use_cycle: dict[VReg, int] = field(default_factory=dict)  # Scheduled cycle of last use

    # Active allocations: (last_use_cycle, vreg)
    active_scalars: list[tuple[int, VReg]] = field(default_factory=list)
    active_vectors: list[tuple[int, VReg]] = field(default_factory=list)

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


def _find_coalesced_scalars(dep_nodes: list[DepNode]) -> dict[VReg, tuple[VReg, int]]:
    """Find scalar VRegs that must be allocated to contiguous addresses.

    This happens when multiple scalar VRegs are used together as a vector operand
    in a VALU instruction or vstore. The scalars must be placed at contiguous
    addresses so the instruction can read/write them as a vector.

    Returns a dict mapping each coalesced VReg to (base_vreg, offset).
    """
    coalesced: dict[VReg, tuple[VReg, int]] = {}

    for dep_node in dep_nodes:
        ir = dep_node.ir_node
        args = ir.original_args
        op = args[0] if args else None

        # Collect vector base addresses that need contiguous scalars
        vector_bases: list[int] = []

        if ir.engine == "valu":
            if op == "vbroadcast":
                # vbroadcast uses a single scalar, no coalescing needed
                continue
            elif op == "multiply_add":
                vector_bases = [args[2], args[3], args[4]]  # a, b, c
            else:
                # Binary ops: src1 and src2 are vector bases
                vector_bases = [args[2], args[3]]

        elif ir.engine == "store" and op == "vstore":
            # vstore src is a vector base
            vector_bases = [args[2]]

        elif ir.engine == "flow" and op == "vselect":
            # vselect: cond, a, b are vector bases
            vector_bases = [args[2], args[3], args[4]]

        # For each vector base, check if the uses contain multiple scalars
        # that originally came from contiguous addresses starting at that base
        for base_addr in vector_bases:
            # Find all scalar VRegs in uses that have physical_base in [base_addr, base_addr+VLEN)
            scalars_at_base: list[tuple[int, VReg]] = []
            for vreg in ir.uses:
                if not vreg.is_vector:
                    offset = vreg.physical_base - base_addr
                    if 0 <= offset < VLEN:
                        scalars_at_base.append((offset, vreg))

            # If we have multiple scalars forming a vector, they need to be coalesced
            if len(scalars_at_base) > 1:
                # Sort by offset to find the base vreg (offset 0)
                scalars_at_base.sort(key=lambda x: x[0])
                base_vreg = scalars_at_base[0][1]
                for offset, vreg in scalars_at_base:
                    if vreg not in coalesced:
                        coalesced[vreg] = (base_vreg, offset)

    return coalesced


def _expire_allocations(state: AllocationState, current_cycle: int) -> None:
    """Free addresses from VRegs whose last use cycle has passed.

    Key insight: Due to read-before-write semantics, if a VReg's last use
    is at cycle N, its address can be reused for a NEW definition at cycle N+1.
    Within the same cycle, reads happen before writes, but two writes to the
    same address in the same cycle would conflict.

    We use < (not <=) because two instructions in the same cycle can't share
    an address if they're both writes.
    """
    # Expire scalars - free if last_use_cycle < current_cycle
    still_active = []
    for last_use_cycle, vreg in state.active_scalars:
        if last_use_cycle < current_cycle:
            addr = state.vreg_to_phys[vreg]
            state.free_scalars.append(addr)
            state.reuse_events.append((current_cycle, "freed_scalar", addr, vreg))
        else:
            still_active.append((last_use_cycle, vreg))
    state.active_scalars = still_active

    # Expire vectors - same logic
    still_active = []
    for last_use_cycle, vreg in state.active_vectors:
        if last_use_cycle < current_cycle:
            addr = state.vreg_to_phys[vreg]
            state.free_vectors.append(addr)
            state.reuse_events.append((current_cycle, "freed_vector", addr, vreg))
        else:
            still_active.append((last_use_cycle, vreg))
    state.active_vectors = still_active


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
        if base_vreg in state.vreg_to_phys:
            # Base already allocated, compute our address from it
            addr = state.vreg_to_phys[base_vreg] + offset
            state.vreg_to_phys[vreg] = addr
            # Track as active scalar for expiration
            last_use_cycle = state.last_use_cycle.get(vreg, float('inf'))
            state.active_scalars.append((last_use_cycle, vreg))
            state.peak_scalars = max(state.peak_scalars, len(state.active_scalars))
            return addr
        elif base_vreg == vreg:
            # This IS the base vreg - allocate a vector-sized block for the group
            # Allocate contiguous addresses (use vector allocation for simplicity)
            base_addr = _allocate_vector(state, current_cycle)
            state.vreg_to_phys[vreg] = base_addr

            # Track as active vector for expiration (the whole group expires together)
            last_use_cycle = state.last_use_cycle.get(vreg, float('inf'))
            state.active_vectors.append((last_use_cycle, vreg))
            current_vectors = len(state.active_vectors) * VLEN
            state.peak_vectors = max(state.peak_vectors, current_vectors)
            return base_addr

    # Use the last_use_cycle if known, otherwise assume it lives forever
    last_use_cycle = state.last_use_cycle.get(vreg, float('inf'))

    if vreg.is_vector:
        addr = _allocate_vector(state, current_cycle)
        state.active_vectors.append((last_use_cycle, vreg))
        # Track peak usage
        current_vectors = len(state.active_vectors) * VLEN
        state.peak_vectors = max(state.peak_vectors, current_vectors)
    else:
        addr = _allocate_scalar(state, current_cycle)
        state.active_scalars.append((last_use_cycle, vreg))
        # Track peak usage
        state.peak_scalars = max(state.peak_scalars, len(state.active_scalars))

    state.vreg_to_phys[vreg] = addr
    return addr


def _rewrite_instruction(state: AllocationState, ir_node: IRNode) -> tuple:
    """Rewrite instruction with allocated physical addresses.

    Uses instruction_formats.py for format definitions to avoid duplicating
    format knowledge across the codebase.
    """
    from instruction_formats import get_format

    args = list(ir_node.original_args)
    engine = ir_node.engine
    op = args[0] if args else None

    # Get format definition
    fmt = get_format(engine, op)

    # Build old→new map for this instruction's uses
    old_to_new: dict[int, int] = {}
    for vreg in ir_node.uses:
        if vreg not in state.vreg_to_phys:
            continue
        old = vreg.physical_base
        new = state.vreg_to_phys[vreg]
        if vreg.is_vector:
            for i in range(VLEN):
                old_to_new[old + i] = new + i
        else:
            old_to_new[old] = new

    # Rewrite destination
    if fmt.dest_idx is not None and ir_node.dest and ir_node.dest in state.vreg_to_phys:
        args[fmt.dest_idx] = state.vreg_to_phys[ir_node.dest]

    # Rewrite source addresses (skip immediates)
    for src_idx in fmt.src_indices:
        if src_idx not in fmt.has_immediate:
            args[src_idx] = old_to_new.get(args[src_idx], args[src_idx])

    return tuple(args)


def schedule(dep_nodes: list[DepNode], debug: bool = False) -> list[Instruction]:
    """Schedule instructions into VLIW bundles with integrated register allocation.

    Uses a two-pass approach:
    Pass 1: Determine cycle for each instruction (list scheduling)
    Pass 2: Process in cycle order, allocating and expiring correctly
    """
    if not dep_nodes:
        return []

    # Pre-pass: Find coalesced scalar groups
    coalesced_scalars = _find_coalesced_scalars(dep_nodes)

    # Pass 1: Determine cycles for all instructions
    bundles: list[Instruction] = []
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

    # Process cycles in order
    for cycle in sorted(nodes_by_cycle.keys()):
        # Expire allocations at the start of this cycle
        _expire_allocations(state, cycle)

        # Process all instructions in this cycle
        for dep_node in nodes_by_cycle[cycle]:
            # Allocate destination VReg (if any)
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


def _can_pack(bundle: Instruction, engine: str) -> bool:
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


def _dump_schedule(bundles: list[Instruction]) -> None:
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
