"""Incremental batch scheduling for optimal resource utilization.

Strategy:
1. Identify independent batches by tracing backward from each vstore sink
2. Schedule batch_0 optimally first
3. Check resource utilization (especially load engines)
4. If underutilized, add more batches and interleave
"""

import pickle
from pathlib import Path

from .types import DepNode, IRNode
from .scheduler import (
    _find_coalesced_scalars,
    _expire_allocations,
    _allocate_vreg,
    _rewrite_instruction,
    _dump_schedule,
    AllocationState,
)
from problem import SLOT_LIMITS as _BASE_SLOT_LIMITS

IR_DUMP_DIR = Path("ir_dumps")

# Extended slot limits with pseudo-const engine
SLOT_LIMITS = {**_BASE_SLOT_LIMITS, "const": 3}

# VALU ops that can be expanded to ALU
EXPANDABLE_VALU_OPS = frozenset(["+", "-", "*", "//", "%", "&", "|", "^", "<<", ">>", "<", "=="])


def _is_expandable_valu(op: str) -> bool:
    """Check if a VALU op can be expanded to ALU."""
    return op in EXPANDABLE_VALU_OPS
def _find_alu_completion(
    slots_used: dict[int, dict[str, int]],
    min_cycle: int,
    n_ops: int = 8
) -> tuple[int, list[tuple[int, int]]]:
    """Find earliest cycle when n_ops ALU operations could complete.

    Returns (completion_cycle, schedule) where schedule is list of (cycle, lane).
    """
    alu_limit = SLOT_LIMITS["alu"]
    schedule = []
    remaining = n_ops
    current_cycle = min_cycle
    lane = 0

    while remaining > 0:
        current_count = slots_used.get(current_cycle, {}).get("alu", 0)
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


def _schedule_alu_expansion(
    node: DepNode,
    alu_schedule: list[tuple[int, int]],
    slots_used: dict[int, dict[str, int]],
    scheduled: set[int],
    cycle_of: dict[int, int],
    expanded_to_alu: dict[int, list[tuple[int, int]]],
) -> None:
    """Schedule a VALU op as expanded ALU ops."""
    node_id = id(node)
    scheduled.add(node_id)

    # Use completion cycle (last ALU op) as the node's cycle
    completion_cycle = max(c for c, _ in alu_schedule)
    cycle_of[node_id] = completion_cycle
    node.scheduled_index = completion_cycle

    # Track the expansion
    expanded_to_alu[node_id] = alu_schedule

    # Update slots_used for each ALU op
    for cycle, lane in alu_schedule:
        if cycle not in slots_used:
            slots_used[cycle] = {}
        slots_used[cycle]["alu"] = slots_used[cycle].get("alu", 0) + 1


def _build_bundles(
    nodes: list[DepNode],
    cycle_of: dict[int, int],
    expanded_to_alu: dict[int, list[tuple[int, int]]],
    const_encoding: dict[int, str],
) -> list[dict]:
    """Allocate registers and build VLIW bundles from scheduled nodes."""
    coalesced_scalars = _find_coalesced_scalars(nodes)

    # Compute last use cycle for each vreg
    last_use_cycle: dict = {}
    for node in nodes:
        cycle = node.scheduled_index
        for vreg in node.ir_node.uses:
            if vreg not in last_use_cycle or last_use_cycle[vreg] < cycle:
                last_use_cycle[vreg] = cycle

    # Propagate to coalesced bases
    for vreg, (base_vreg, offset) in coalesced_scalars.items():
        if vreg in last_use_cycle:
            if base_vreg not in last_use_cycle or last_use_cycle[base_vreg] < last_use_cycle[vreg]:
                last_use_cycle[base_vreg] = last_use_cycle[vreg]

    state = AllocationState()
    state.last_use_cycle = last_use_cycle
    state.coalesced_scalars = coalesced_scalars

    # Group nodes by cycle; expanded nodes use first ALU cycle for allocation
    nodes_by_cycle: dict[int, list[tuple[DepNode, bool]]] = {}
    for node in nodes:
        node_id = id(node)
        if node_id in expanded_to_alu:
            first_cycle = min(c for c, _ in expanded_to_alu[node_id])
            if first_cycle not in nodes_by_cycle:
                nodes_by_cycle[first_cycle] = []
            nodes_by_cycle[first_cycle].append((node, True))
        else:
            cycle = node.scheduled_index
            if cycle not in nodes_by_cycle:
                nodes_by_cycle[cycle] = []
            nodes_by_cycle[cycle].append((node, False))

    # Determine max cycle
    max_cycle = max(cycle_of.values()) if cycle_of else 0
    for alu_schedule in expanded_to_alu.values():
        if alu_schedule:
            max_cycle = max(max_cycle, max(c for c, _ in alu_schedule))

    bundles: list[dict] = [{} for _ in range(max_cycle + 1)]

    for cycle in sorted(nodes_by_cycle.keys()):
        _expire_allocations(state, cycle)

        for node, is_expanded in nodes_by_cycle[cycle]:
            ir = node.ir_node

            for vreg in ir.uses:
                _allocate_vreg(state, vreg, cycle)
            if ir.dest:
                _allocate_vreg(state, ir.dest, cycle)

            if is_expanded:
                _emit_expanded_alu(bundles, state, ir, expanded_to_alu[id(node)])
                continue

            engine = ir.engine
            if engine == "const":
                engine, new_args = _emit_const(state, ir, const_encoding.get(id(node), "flow"))
            else:
                new_args = _rewrite_instruction(state, ir)

            if engine not in bundles[cycle]:
                bundles[cycle][engine] = []
            bundles[cycle][engine].append(new_args)

    return bundles


def _emit_expanded_alu(
    bundles: list[dict],
    state: AllocationState,
    ir: IRNode,
    alu_schedule: list[tuple[int, int]],
) -> None:
    """Emit 8 ALU ops for an expanded VALU instruction."""
    dest_base = state.vreg_to_phys[ir.dest] if ir.dest else 0
    src1_base = _get_operand_base(state, ir.operand_vregs.get(2))
    src2_base = _get_operand_base(state, ir.operand_vregs.get(3))

    for alu_cycle, lane in alu_schedule:
        alu_args = (ir.op, dest_base + lane, src1_base + lane, src2_base + lane)
        if "alu" not in bundles[alu_cycle]:
            bundles[alu_cycle]["alu"] = []
        bundles[alu_cycle]["alu"].append(alu_args)


def _get_operand_base(state: AllocationState, operand_info) -> int:
    """Get base address for an operand."""
    if operand_info is None:
        return 0
    if isinstance(operand_info, list) and operand_info:
        return state.vreg_to_phys[operand_info[0]]
    if isinstance(operand_info, tuple):
        vreg, offset = operand_info
        return state.vreg_to_phys[vreg] + offset
    return 0


def _emit_const(
    state: AllocationState, ir: IRNode, chosen_engine: str
) -> tuple[str, tuple]:
    """Emit a constant instruction with chosen encoding."""
    dest_addr = state.vreg_to_phys[ir.dest]
    value = ir.constant_value
    if chosen_engine == "load":
        return "load", ("const", dest_addr, value)
    else:
        zero_addr = state.vreg_to_phys.get(ir.uses[0], 0) if ir.uses else 0
        return "flow", ("add_imm", dest_addr, zero_addr, value)


class IncrementalBatchScheduler:
    """Schedules instructions by identifying and processing batches incrementally."""

    def __init__(self, dep_nodes: list[DepNode]):
        self.dep_nodes = dep_nodes
        self.batches: list[list[DepNode]] = []
        self.node_to_batch: dict[int, int] = {}  # node_id -> batch_id
        self._identify_batches()

    def _identify_batches(self) -> None:
        """Identify independent batches by tracing from each vstore sink."""
        sinks = [dn for dn in self.dep_nodes if dn.ir_node.op == "vstore"]
        if not sinks:
            self.batches = [self.dep_nodes]
            for dn in self.dep_nodes:
                self.node_to_batch[id(dn)] = 0
            return

        # Trace each sink's dependencies
        batch_node_ids: list[set[int]] = []
        for sink in sinks:
            batch_node_ids.append(self._trace_deps(sink))

        # Find shared nodes (appear in multiple batches)
        from collections import Counter
        id_counts = Counter(nid for batch in batch_node_ids for nid in batch)
        shared_ids = {nid for nid, count in id_counts.items() if count > 1}

        # Remove shared from individual batches
        for batch in batch_node_ids:
            batch -= shared_ids

        # Tag shared nodes as batch 0
        for nid in shared_ids:
            self.node_to_batch[nid] = 0

        # Build result: shared goes into batch_0
        id_to_node = {id(dn): dn for dn in self.dep_nodes}
        # Sort shared_ids for deterministic order
        shared_nodes = [id_to_node[nid] for nid in sorted(shared_ids, key=lambda x: id_to_node[x].ir_node.dest.id if id_to_node[x].ir_node.dest else 0)]

        for i, batch_ids in enumerate(batch_node_ids):
            # Sort batch_ids for deterministic order
            batch_nodes = [id_to_node[nid] for nid in sorted(batch_ids, key=lambda x: id_to_node[x].ir_node.dest.id if id_to_node[x].ir_node.dest else 0)]
            for nid in batch_ids:
                self.node_to_batch[nid] = i
            if i == 0:
                batch_nodes = shared_nodes + batch_nodes
            self.batches.append(batch_nodes)

    def _trace_deps(self, sink: DepNode) -> set[int]:
        """Trace backward from sink, collecting all reachable node ids."""
        visited: set[int] = set()
        worklist = [sink]
        while worklist:
            node = worklist.pop()
            node_id = id(node)
            if node_id in visited:
                continue
            visited.add(node_id)
            worklist.extend(node.deps)
        return visited

    def _is_ready(self, node: DepNode, scheduled: set[int]) -> bool:
        """Check if a node is ready to be scheduled (all dependencies scheduled)."""
        return all(id(d) in scheduled for d in node.deps)

    def _get_earliest_cycle(self, node: DepNode, cycle_of: dict[int, int]) -> int:
        """Get the earliest cycle a node can be scheduled."""
        if not node.deps:
            return 0
        return max(cycle_of.get(id(d), -1) + 1 for d in node.deps)

    def _can_schedule_at(self, cycle: int, engine: str, slots_used: dict[int, dict[str, int]]) -> bool:
        """Check if an engine has available slots at a given cycle."""
        if cycle not in slots_used:
            return True
        return slots_used[cycle].get(engine, 0) < SLOT_LIMITS.get(engine, 1)

    def _get_load_utilization(self, slots_used: dict[int, dict[str, int]]) -> float:
        """Calculate load engine utilization percentage."""
        if not slots_used:
            return 0.0
        max_cycle = max(slots_used.keys())
        total = sum(slots_used.get(c, {}).get("load", 0) for c in range(max_cycle + 1))
        return total / ((max_cycle + 1) * SLOT_LIMITS["load"])

    def _has_pending_loads(self, active_batches: list[int], scheduled: set[int]) -> bool:
        """Check if any active batch has unscheduled loads."""
        for batch_idx in active_batches:
            if batch_idx >= len(self.batches):
                continue
            for node in self.batches[batch_idx]:
                if id(node) not in scheduled:
                    ir = node.ir_node
                    if ir.engine == "load" and ir.op in ("vload", "load"):
                        return True
        return False

    def _compute_batch_ready_counts(self, scheduled: set[int]) -> dict[int, int]:
        """Precompute ready counts for all batches. Called once per iteration."""
        counts: dict[int, int] = {}
        for batch_idx, batch in enumerate(self.batches):
            count = sum(1 for n in batch
                       if id(n) not in scheduled and self._is_ready(n, scheduled))
            counts[batch_idx] = count
        return counts

    def _build_reverse_deps(self) -> dict[int, list[int]]:
        """Build reverse dependency map: node_id -> list of dependent node_ids."""
        reverse_deps: dict[int, list[int]] = {id(n): [] for n in self.dep_nodes}
        for node in self.dep_nodes:
            for dep in node.deps:
                reverse_deps[id(dep)].append(id(node))
        return reverse_deps

    def _compute_successor_counts(self, scheduled: set[int]) -> dict[int, int]:
        """Count how many unscheduled nodes depend on each node."""
        if not hasattr(self, '_reverse_deps'):
            self._reverse_deps = self._build_reverse_deps()
        
        counts: dict[int, int] = {}
        for node in self.dep_nodes:
            nid = id(node)
            if nid in scheduled:
                continue
            count = sum(1 for succ_id in self._reverse_deps[nid] if succ_id not in scheduled)
            if count > 0:
                counts[nid] = count
        return counts

    def _get_priority_key(self, node: DepNode, depths: dict[int, int], batch_ready_counts: dict[int, int], successor_counts: dict[int, int] = None) -> tuple:
        """Get priority key for node scheduling order."""
        ir = node.ir_node
        is_vload = ir.engine == "load" and ir.op == "vload"
        is_real_load = ir.engine == "load" and not ir.is_constant
        batch_id = self.node_to_batch.get(id(node), 0)
        depth = depths.get(id(node), 0)
        ready_count = batch_ready_counts.get(batch_id, 0)
        succ_count = successor_counts.get(id(node), 0) if successor_counts else 0
        stable_id = ir.dest.id if ir.dest else 0
        return (not is_vload, not is_real_load, -succ_count, -ready_count, batch_id, -depth, stable_id)

    def _get_ready_nodes(self, active_batches: list[int], scheduled: set[int], batch_progress: dict[int, int]) -> list[DepNode]:
        """Get all nodes that are ready to be scheduled."""
        ready = []
        for batch_idx in active_batches:
            if batch_idx >= len(self.batches):
                continue
            for node in self.batches[batch_idx]:
                nid = id(node)
                if nid not in scheduled and self._is_ready(node, scheduled):
                    # Symmetry pruning: batch_N can't be too far ahead of batch_N-1
                    instr_idx = self.batch_instr_idx.get(nid, 0)
                    if batch_idx > 0 and (batch_idx - 1) in active_batches:
                        prev_progress = batch_progress.get(batch_idx - 1, -1)
                        if instr_idx > prev_progress + 5:  # Allow 5 instructions ahead
                            continue
                    ready.append(node)
        return ready

    def _schedule_node(self, node: DepNode, cycle: int, engine: str, scheduled: set[int],
                      cycle_of: dict[int, int], slots_used: dict[int, dict[str, int]],
                      batch_progress: dict[int, int]) -> None:
        """Schedule a node at the given cycle and engine."""
        nid = id(node)
        scheduled.add(nid)
        cycle_of[nid] = cycle
        node.scheduled_index = cycle
        if cycle not in slots_used:
            slots_used[cycle] = {}
        slots_used[cycle][engine] = slots_used[cycle].get(engine, 0) + 1
        # Update batch progress
        batch_idx = self.node_to_batch.get(nid, 0)
        instr_idx = self.batch_instr_idx.get(nid, 0)
        batch_progress[batch_idx] = max(batch_progress.get(batch_idx, -1), instr_idx)

    def _get_prefetchable_loads(self, active_batches: list[int], scheduled: set[int]) -> list[DepNode]:
        """Get loads from future batches that can be prefetched."""
        prefetchable = []
        next_batch = max(active_batches) + 1 if active_batches else 0
        # Look ahead up to 2 batches
        for batch_idx in range(next_batch, min(next_batch + 2, len(self.batches))):
            for node in self.batches[batch_idx]:
                ir = node.ir_node
                if ir.engine == "load" and ir.op in ("vload", "load") and not ir.is_constant:
                    # Can prefetch if all deps are scheduled (from shared batch_0)
                    if self._is_ready(node, scheduled) and id(node) not in scheduled:
                        prefetchable.append(node)
        return prefetchable

    def _try_add_batch(self, active_batches: list[int], batch_progress: dict[int, int],
                      slots_used: dict[int, dict[str, int]], scheduled: set[int],
                      debug: bool) -> bool:
        """Try to add next batch if load has capacity."""
        next_batch = max(active_batches) + 1 if active_batches else 0
        if next_batch >= len(self.batches):
            return False

        if self._get_load_utilization(slots_used) < 0.85:
            active_batches.append(next_batch)
            batch_progress[next_batch] = -1
            if debug:
                print(f"  Adding batch {next_batch}, load util: {self._get_load_utilization(slots_used):.1%}")
            return True
        return False

    def _schedule_main_loop(self, scheduled: set[int], cycle_of: dict[int, int],
                           slots_used: dict[int, dict[str, int]], const_encoding: dict[int, str],
                           expanded_to_alu: dict[int, list[tuple[int, int]]], batch_progress: dict[int, int],
                           active_batches: list[int], batch_sunk: set[int],
                           depths: dict[int, int], debug: bool) -> int:
        """Main scheduling loop."""
        iteration = 0
        max_iterations = 200000
        prefetched_batches: set[int] = set()

        while iteration < max_iterations:
            iteration += 1
            ready = self._get_ready_nodes(active_batches, scheduled, batch_progress)
            current_cycle = max(cycle_of.values()) if cycle_of else 0

            if not ready:
                # Try prefetching loads from future batches when load engine has capacity
                if self._can_schedule_at(current_cycle, "load", slots_used):
                    prefetchable = self._get_prefetchable_loads(active_batches, scheduled)
                    for pnode in prefetchable:
                        pbatch = self.node_to_batch.get(id(pnode), 0)
                        if pbatch not in prefetched_batches and self._can_schedule_at(current_cycle, "load", slots_used):
                            self._schedule_node(pnode, current_cycle, "load", scheduled, cycle_of, slots_used, batch_progress)
                            prefetched_batches.add(pbatch)
                            if pbatch not in active_batches:
                                active_batches.append(pbatch)
                                batch_progress[pbatch] = -1
                                if debug:
                                    print(f"  Prefetch activated batch {pbatch}")
                            break

                # No ready nodes - try adding batch or finish
                if self._try_add_batch(active_batches, batch_progress, slots_used, scheduled, debug):
                    continue
                if len(batch_sunk) == len(self.batches):
                    break
                break

            # Precompute batch ready counts and successor counts
            batch_ready_counts = self._compute_batch_ready_counts(scheduled)
            if iteration % 100 == 1 or not hasattr(self, '_cached_successor_counts'):
                self._cached_successor_counts = self._compute_successor_counts(scheduled)
            ready.sort(key=lambda n: self._get_priority_key(n, depths, batch_ready_counts, self._cached_successor_counts))

            # Check for load stall: load engine idle but we have pending loads
            if self._can_schedule_at(current_cycle, "load", slots_used) and self._has_pending_loads(active_batches, scheduled):
                if self._try_add_batch(active_batches, batch_progress, slots_used, scheduled, debug):
                    continue

            node = ready[0]
            ir = node.ir_node
            engine = ir.engine
            earliest = self._get_earliest_cycle(node, cycle_of)

            # Handle pseudo-const
            if engine == "const":
                flow_cycle = earliest
                while not self._can_schedule_at(flow_cycle, "flow", slots_used):
                    flow_cycle += 1
                load_cycle = earliest
                while not self._can_schedule_at(load_cycle, "load", slots_used):
                    load_cycle += 1
                if flow_cycle <= load_cycle:
                    engine, cycle = "flow", flow_cycle
                else:
                    engine, cycle = "load", load_cycle
                const_encoding[id(node)] = engine
            elif engine == "valu" and _is_expandable_valu(ir.op):
                valu_cycle = earliest
                while not self._can_schedule_at(valu_cycle, "valu", slots_used):
                    valu_cycle += 1
                # More aggressive expansion: expand if ALU can complete at same cycle or earlier
                alu_completion, alu_schedule = _find_alu_completion(slots_used, earliest, 8)
                if alu_completion <= valu_cycle:
                    _schedule_alu_expansion(node, alu_schedule, slots_used,
                                           scheduled, cycle_of, expanded_to_alu)
                    nid = id(node)
                    batch_idx = self.node_to_batch.get(nid, 0)
                    batch_progress[batch_idx] = max(
                        batch_progress.get(batch_idx, -1),
                        self.batch_instr_idx.get(nid, 0)
                    )
                    if ir.op == "vstore":
                        batch_sunk.add(batch_idx)
                        if debug:
                            print(f"  Checkpoint: batch {batch_idx} sunk at cycle {alu_completion}")
                    continue
                cycle = valu_cycle
            elif engine == "flow" and ir.op == "vselect":
                flow_cycle = earliest
                while not self._can_schedule_at(flow_cycle, "flow", slots_used):
                    flow_cycle += 1
                cycle = flow_cycle
            else:
                cycle = earliest
                while not self._can_schedule_at(cycle, engine, slots_used):
                    cycle += 1

            self._schedule_node(node, cycle, engine, scheduled, cycle_of, slots_used, batch_progress)

            if ir.op == "vstore":
                batch_idx = self.node_to_batch.get(id(node), 0)
                batch_sunk.add(batch_idx)
                if debug:
                    print(f"  Checkpoint: batch {batch_idx} sunk at cycle {cycle}")

        return iteration

    def schedule(self, debug: bool = False, return_extra: bool = False):
        """Schedule batches incrementally.

        Algorithm:
        1. Start with batch_0, add more batches when load has capacity
        2. Symmetry pruning: batch_N can't progress faster than batch_N-1
        3. Load stall: if load engine idle and we have pending loads, add batch
        """
        if not self.batches:
            return ([], {}, {}) if return_extra else []

        self._build_batch_instruction_indices()

        # Initialize state
        scheduled: set[int] = set()
        cycle_of: dict[int, int] = {}
        slots_used: dict[int, dict[str, int]] = {}
        const_encoding: dict[int, str] = {}
        expanded_to_alu: dict[int, list[tuple[int, int]]] = {}
        batch_progress: dict[int, int] = {}
        active_batches: list[int] = [0]
        batch_sunk: set[int] = set()

        all_nodes = [n for batch in self.batches for n in batch]
        depths = self._compute_depths(all_nodes)

        if debug:
            print(f"Starting incremental B&B with {len(self.batches)} batches")

        # Run main scheduling loop
        iteration = self._schedule_main_loop(
            scheduled, cycle_of, slots_used, const_encoding, expanded_to_alu,
            batch_progress, active_batches, batch_sunk, depths, debug
        )

        if debug:
            print(f"Scheduled {len(scheduled)} nodes in {iteration} iterations")
            print(f"Batches sunk: {sorted(batch_sunk)}")

        # Build final bundles
        scheduled_nodes = [n for n in all_nodes if id(n) in scheduled]
        bundles = _build_bundles(scheduled_nodes, cycle_of, expanded_to_alu, const_encoding)

        if debug:
            print(f"Scheduled into {len(bundles)} cycles")
            print(f"Expanded {len(expanded_to_alu)} VALU ops to ALU")
            _dump_schedule(bundles, scheduled_nodes)
            self._dump_batches()

        if return_extra:
            return bundles, const_encoding, expanded_to_alu
        return bundles

    def _build_batch_instruction_indices(self) -> None:
        """Build index of instruction position within each batch for symmetry."""
        self.batch_instr_idx: dict[int, int] = {}  # node_id -> index within batch
        for batch in self.batches:
            for idx, node in enumerate(batch):
                self.batch_instr_idx[id(node)] = idx

    def _dump_batches(self) -> None:
        """Write batch info to file."""
        IR_DUMP_DIR.mkdir(exist_ok=True)
        with open(IR_DUMP_DIR / "06_batches.txt", "w") as f:
            f.write("=" * 70 + "\n")
            f.write("BATCH ANALYSIS\n")
            f.write("=" * 70 + "\n\n")
            f.write(f"Total Batches: {len(self.batches)}\n\n")

            for i, batch in enumerate(self.batches):
                f.write(f"Batch {i}: {len(batch)} nodes\n")
                from collections import Counter
                engines = Counter(n.ir_node.engine for n in batch)
                for eng, cnt in sorted(engines.items()):
                    f.write(f"  {eng}: {cnt}\n")
                ops = Counter(n.ir_node.op for n in batch)
                f.write(f"  Top ops: {ops.most_common(5)}\n")
                f.write("\n")

    def _compute_depths(self, nodes: list[DepNode]) -> dict[int, int]:
        """Compute depth (longest path to sink) for each node."""
        depths: dict[int, int] = {}

        def dfs(node: DepNode) -> int:
            nid = id(node)
            if nid in depths:
                return depths[nid]
            max_succ_depth = -1
            for other in nodes:
                if nid in {id(d) for d in other.deps}:
                    max_succ_depth = max(max_succ_depth, dfs(other))
            depths[nid] = max_succ_depth + 1
            return depths[nid]

        for node in nodes:
            dfs(node)
        return depths


def compile(dep_nodes: list[DepNode], debug: bool = False) -> list[dict]:
    """Compile using incremental batch scheduling."""
    scheduler = IncrementalBatchScheduler(dep_nodes)

    if debug:
        print(f"Identified {len(scheduler.batches)} batches:")
        for i, batch in enumerate(scheduler.batches):
            print(f"  Batch {i}: {len(batch)} nodes")

    return scheduler.schedule(debug=debug)
