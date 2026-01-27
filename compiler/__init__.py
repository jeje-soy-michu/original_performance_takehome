"""Compiler Package: SSA conversion, optimization, and VLIW scheduling.

This package provides the complete compilation pipeline for the VLIW SIMD machine:
1. SSA conversion (physical addresses → virtual registers)
2. Dependency graph construction
3. Dead code elimination
4. Instruction scheduling (greedy or optimal B&B)
5. Register allocation

Public API:
    compile(instructions) -> list[dict[str, list[tuple]]]
        Main entry point for compiling instructions to VLIW bundles.

    IRCompiler
        Class wrapper for backward compatibility.

    bb_schedule(dep_nodes) -> list[dict[str, list[tuple]]]
        Optimal Branch-and-Bound scheduler.

Module Structure:
    types.py           - VReg, IRNode, DepNode, AddressState dataclasses
    formats.py         - Instruction format definitions
    ssa.py             - SSAConverter for physical → SSA conversion
    scheduler.py       - Greedy scheduler and register allocation
    state.py           - SearchState, StackEntry for B&B search
    bounds.py          - BoundCalc, GraphInfo for pruning
    equivalence.py     - EquivalenceClass for symmetry breaking
    search.py          - BBScheduler, main B&B search loop

Example:
    from compiler import compile
    bundles = compile(instructions)

    # Or use optimal scheduler directly:
    from compiler import bb_schedule
    bundles = bb_schedule(dep_nodes)
"""

from typing import Any
import os

# =============================================================================
# Machine Constants (from problem.py)
# =============================================================================
from problem import VLEN

# =============================================================================
# Core Types (from types.py)
# =============================================================================
from .types import VReg, IRNode, DepNode, AddressState

# =============================================================================
# Instruction Formats (from formats.py)
# =============================================================================
from .formats import InstructionFormat, get_format, INSTRUCTION_FORMATS

# =============================================================================
# SSA Converter (from ssa.py)
# =============================================================================
from .ssa import SSAConverter

# =============================================================================
# Greedy Scheduler and Register Allocation (from scheduler.py)
# =============================================================================
from .scheduler import (
    build_dep_graph,
    eliminate_dead_code,
    schedule,
    AllocationState,
    AllocationError,
    OperationStats,
    EngineStats,
    ScheduleStats,
    _compute_last_use_idx,
    _find_coalesced_groups,
    _find_coalesced_scalars,
    _expire_allocations,
    _allocate_scalar,
    _allocate_vector,
    _allocate_vreg,
    _rewrite_instruction,
    _can_pack,
    _collect_schedule_stats,
)

# =============================================================================
# B&B Scheduler Components
# =============================================================================

try:
    # State management classes
    from .state import SearchState, StackEntry, SLOT_LIMITS as BB_SLOT_LIMITS

    # Bounds computation classes
    from .bounds import BoundCalc, GraphInfo, _compute_depths, _build_graph_info

    # Equivalence class handling for symmetry breaking
    from .equivalence import EquivalenceClass

    # Search functions and classes
    from .search import (
        # Main public API
        bb_schedule,
        BBScheduler,
        ScheduleResult,
        # Search helper functions
        should_branch,
        _has_slot_contention,
        _find_earliest_feasible_cycle,
        # Helper functions used by tests
        _select_instruction,
        _get_feasible_cycles,
        _compute_initial_bound,
        # Constants
        EngineType,
        NODE_LIMIT,
    )

    # Re-export SLOT_LIMITS from state module
    SLOT_LIMITS = BB_SLOT_LIMITS
except ImportError:
    # B&B scheduler modules not yet available
    pass


# =============================================================================
# Main Compile Function
# =============================================================================

def compile(input_instructions: list[tuple[str, tuple[Any, ...]]]) -> list[dict]:
    """Compile instructions to VLIW bundles.

    Pipeline:
    1. Convert to SSA form
    2. Build dependency graph
    3. Eliminate dead code
    4. Schedule into VLIW bundles
    """
    if not input_instructions:
        return []

    debug = os.environ.get("IR_DEBUG", "").lower() in ("1", "true", "yes")

    # Step 1: Convert to SSA form
    ir_nodes = SSAConverter().convert(input_instructions, debug=debug)

    # Step 2: Build dependency graph
    dep_nodes = build_dep_graph(ir_nodes, debug=debug)

    # Step 3: Eliminate dead code
    dep_nodes = eliminate_dead_code(dep_nodes, debug=debug)

    # Step 4: Schedule into VLIW bundles
    return schedule(dep_nodes, debug=debug)


# Keep class for backward compatibility
class IRCompiler:
    @staticmethod
    def compile(input_instructions: list[tuple[str, tuple[Any, ...]]]) -> list[dict]:
        return compile(input_instructions)


# =============================================================================
# Public API
# =============================================================================

__all__ = [
    # Main compile function
    "compile",
    "IRCompiler",
    # Core types
    "VReg",
    "IRNode",
    "DepNode",
    "AddressState",
    # Instruction formats
    "InstructionFormat",
    "get_format",
    "INSTRUCTION_FORMATS",
    # SSA conversion
    "SSAConverter",
    # Greedy scheduler
    "build_dep_graph",
    "eliminate_dead_code",
    "schedule",
    "AllocationState",
    "AllocationError",
    # Stats classes
    "OperationStats",
    "EngineStats",
    "ScheduleStats",
    "_collect_schedule_stats",
    # B&B scheduler
    "bb_schedule",
    "BBScheduler",
    "ScheduleResult",
    # State management
    "SearchState",
    "StackEntry",
    # Bounds computation
    "BoundCalc",
    "GraphInfo",
    # Equivalence class handling
    "EquivalenceClass",
    # Constants
    "SLOT_LIMITS",
    "NODE_LIMIT",
    "VLEN",
]
