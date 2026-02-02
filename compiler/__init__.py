"""Compiler Package: SSA conversion, optimization, and VLIW scheduling.

This package provides the complete compilation pipeline for the VLIW SIMD machine:
1. SSA conversion (physical addresses → virtual registers)
2. Dependency graph construction
3. Dead code elimination
4. Instruction scheduling

Public API:
    compile(instructions) -> list[dict[str, list[tuple]]]
        Main entry point for compiling instructions to VLIW bundles.

Module Structure:
    types.py           - VReg, IRNode, DepNode, AddressState dataclasses
    formats.py         - Instruction format definitions
    ssa.py             - SSAConverter for physical → SSA conversion
    scheduler.py       - Greedy scheduler and register allocation

Example:
    from compiler import compile
    bundles = compile(instructions)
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
from .types import VReg, IRNode, DepNode

# =============================================================================
# Instruction Formats (from formats.py)
# =============================================================================
from .formats import InstructionFormat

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
)

# =============================================================================
# Main Compile Function
# =============================================================================

# Import the new incremental batch compiler
from .incremental_batch import compile as incremental_batch_compile

def compile(input_instructions: list[tuple[str, tuple[Any, ...]]]) -> list[dict]:
    """Compile instructions to VLIW bundles using incremental batch scheduling.

    Pipeline:
    1. Convert to SSA form
    2. Build dependency graph
    3. Eliminate dead code
    4. Schedule into VLIW bundles using incremental batch algorithm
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

    # Step 4: Schedule into VLIW bundles using incremental batch scheduling
    return incremental_batch_compile(dep_nodes, debug=debug)


# Keep class for backward compatibility
import json
import hashlib

CACHE_FILE = ".cache/ir_instructions.json"

class IRCompiler:
    @staticmethod
    def compile(input_instructions: list[tuple[str, tuple[Any, ...]]], use_cache: bool = False) -> list[dict]:
        if use_cache:
            # Generate cache key from input instructions
            cache_key = hashlib.md5(str(input_instructions).encode()).hexdigest()

            # Try to load from cache
            if os.path.exists(CACHE_FILE):
                try:
                    with open(CACHE_FILE, 'r') as f:
                        cache_data = json.load(f)
                    if cache_data.get("key") == cache_key:
                        return cache_data["instructions"]
                except (json.JSONDecodeError, KeyError):
                    pass  # Cache invalid, recompile

            # Compile and save to cache
            instructions = compile(input_instructions)
            os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
            with open(CACHE_FILE, 'w') as f:
                json.dump({"key": cache_key, "instructions": instructions}, f)
            return instructions

        return compile(input_instructions)


# =============================================================================
# Public API
# =============================================================================

__all__ = [
    # Main compile function
    "compile",
    # Core types
    "VReg",
    "IRNode",
    "DepNode",
    # Instruction formats
    "InstructionFormat",
    # SSA conversion
    "SSAConverter",
    # Scheduler functions
    "build_dep_graph",
    "eliminate_dead_code",
]