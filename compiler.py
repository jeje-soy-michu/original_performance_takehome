"""IR Compiler: SSA conversion, optimization, and VLIW scheduling."""

from typing import Any
import os

from problem import Engine, Instruction
from ssa_converter import SSAConverter
from scheduler import build_dep_graph, eliminate_dead_code, schedule


def compile(input_instructions: list[tuple[Engine, tuple[Any, ...]]]) -> list[Instruction]:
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
    def compile(input_instructions: list[tuple[Engine, tuple[Any, ...]]]) -> list[Instruction]:
        return compile(input_instructions)
