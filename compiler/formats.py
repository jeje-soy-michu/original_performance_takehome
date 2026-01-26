"""Instruction format definitions shared between SSA converter and scheduler.

This module defines the structure of each instruction type to avoid duplicating
format knowledge across the codebase. Each format specifies:
- dest_idx: Index of destination address in args (None if no dest)
- src_indices: Indices of source addresses in args
- is_vector_dest: Whether destination is a vector
- vector_src_indices: Which source indices are vector bases (read VLEN elements)

Note: Only instructions actually used in the kernel are fully specified.
Unused instructions (load_offset, select, trace_write, coreid, add_imm,
multiply_add, scalar store) have basic definitions but are not optimized.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class InstructionFormat:
    """Describes the address layout of an instruction."""
    dest_idx: int | None  # Index of dest in args, None if no dest
    src_indices: tuple[int, ...]  # Indices of source addresses
    is_vector_dest: bool = False
    vector_src_indices: tuple[int, ...] = ()  # Which src indices are vector bases
    has_immediate: tuple[int, ...] = ()  # Indices that are immediates, not addresses


# Instruction formats by (engine, op)
# For ops where op can be any binary operator, use None as the op key

INSTRUCTION_FORMATS: dict[tuple[str, str | None], InstructionFormat] = {
    # ALU: (op, dest, src1, src2)
    ("alu", None): InstructionFormat(
        dest_idx=1,
        src_indices=(2, 3),
    ),

    # VALU: vbroadcast (op, dest, src) - scalar src, vector dest
    ("valu", "vbroadcast"): InstructionFormat(
        dest_idx=1,
        src_indices=(2,),
        is_vector_dest=True,
    ),

    # VALU: binary ops (op, dest, src1, src2) - all vectors
    ("valu", None): InstructionFormat(
        dest_idx=1,
        src_indices=(2, 3),
        is_vector_dest=True,
        vector_src_indices=(2, 3),
    ),

    # VALU: multiply_add (op, dest, a, b, c) - all vectors
    ("valu", "multiply_add"): InstructionFormat(
        dest_idx=1,
        src_indices=(2, 3, 4),
        is_vector_dest=True,
        vector_src_indices=(2, 3, 4),
    ),

    # Load: const (op, dest, value) - value is immediate
    ("load", "const"): InstructionFormat(
        dest_idx=1,
        src_indices=(),
        has_immediate=(2,),
    ),

    # Load: load (op, dest, addr)
    ("load", "load"): InstructionFormat(
        dest_idx=1,
        src_indices=(2,),
    ),

    # Load: vload (op, dest, addr) - vector dest, scalar addr
    ("load", "vload"): InstructionFormat(
        dest_idx=1,
        src_indices=(2,),
        is_vector_dest=True,
    ),

    # Load: load_offset (op, dest, addr, offset) - not used in kernel
    ("load", "load_offset"): InstructionFormat(
        dest_idx=1,
        src_indices=(2,),
        has_immediate=(3,),
    ),

    # Store: store (op, addr, src) - not used in kernel
    ("store", "store"): InstructionFormat(
        dest_idx=None,
        src_indices=(1, 2),
    ),

    # Store: vstore (op, addr, src) - scalar addr, vector src
    ("store", "vstore"): InstructionFormat(
        dest_idx=None,
        src_indices=(1, 2),
        vector_src_indices=(2,),
    ),

    # Flow: select (op, dest, cond, a, b) - not used in kernel
    ("flow", "select"): InstructionFormat(
        dest_idx=1,
        src_indices=(2, 3, 4),
    ),

    # Flow: vselect (op, dest, cond, a, b) - all vectors
    ("flow", "vselect"): InstructionFormat(
        dest_idx=1,
        src_indices=(2, 3, 4),
        is_vector_dest=True,
        vector_src_indices=(2, 3, 4),
    ),

    # Flow: add_imm (op, dest, a, imm) - not used in kernel
    ("flow", "add_imm"): InstructionFormat(
        dest_idx=1,
        src_indices=(2,),
        has_immediate=(3,),
    ),

    # Flow: trace_write (op, val) - not used in kernel
    ("flow", "trace_write"): InstructionFormat(
        dest_idx=None,
        src_indices=(1,),
    ),

    # Flow: coreid (op, dest) - not used in kernel
    ("flow", "coreid"): InstructionFormat(
        dest_idx=1,
        src_indices=(),
    ),

    # Flow: pause (op,) - no addresses
    ("flow", "pause"): InstructionFormat(
        dest_idx=None,
        src_indices=(),
    ),
}

# Backward compatibility alias
FORMATS = INSTRUCTION_FORMATS


def get_format(engine: str, op: str) -> InstructionFormat:
    """Get the instruction format for a given engine and op.

    Falls back to (engine, None) for generic binary ops.
    """
    key = (engine, op)
    if key in INSTRUCTION_FORMATS:
        return INSTRUCTION_FORMATS[key]
    # Fall back to generic format for the engine (e.g., binary ALU/VALU ops)
    generic_key = (engine, None)
    if generic_key in INSTRUCTION_FORMATS:
        return INSTRUCTION_FORMATS[generic_key]
    raise KeyError(f"Unknown instruction format: {engine}.{op}")
