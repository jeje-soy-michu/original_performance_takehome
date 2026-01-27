"""VALU-to-ALU expansion pass (Optimization 4).

This module provides functionality to expand VALU (vector ALU) operations
into scalar ALU operations when beneficial for performance.

Key insight:
- VALU has 6 slots/cycle, ALU has 12 slots/cycle
- 1 VALU op on 8 elements → 8 ALU ops on individual elements
- When VALU is saturated and ALU has spare capacity, this trade is beneficial

Constraints:
- multiply_add cannot be converted (ALU doesn't support it)
- vbroadcast cannot be converted (scalar-to-vector operation)
- The 8 scalar results must be allocated to contiguous addresses

This pass operates at the instruction level (before SSA conversion) to
expand VALU operations into equivalent ALU operations.
"""

from problem import VLEN

# Operations that can be converted from VALU to ALU
# These are simple binary operations that work element-wise
CONVERTIBLE_OPS = frozenset([
    "+", "-", "*", "//", "%",  # Arithmetic
    "&", "|", "^",              # Bitwise
    "<<", ">>",                 # Shifts
    "<", "==",                  # Comparisons
])

# Operations that CANNOT be converted
NON_CONVERTIBLE_OPS = frozenset([
    "multiply_add",  # ALU doesn't support fused multiply-add
    "vbroadcast",    # Scalar-to-vector, not element-wise
])


def is_convertible_valu_op(engine: str, op: str) -> bool:
    """Check if a VALU operation can be converted to ALU operations.

    Args:
        engine: The engine type (must be "valu")
        op: The operation name

    Returns:
        True if the operation can be converted to ALU
    """
    if engine != "valu":
        return False
    return op in CONVERTIBLE_OPS


def expand_valu_to_alu(
    instructions: list[tuple[str, tuple]],
    expand_ops: set[str] | None = None
) -> list[tuple[str, tuple]]:
    """Expand VALU operations to ALU operations.

    This function takes a list of instructions and expands specified VALU
    operations into equivalent ALU operations. Each VALU binary op becomes
    8 ALU ops, one per vector lane.

    Args:
        instructions: List of (engine, args) tuples
        expand_ops: Set of operation names to expand. If None, expands all
                   convertible operations.

    Returns:
        New instruction list with VALU ops expanded to ALU ops

    Note:
        The expanded ALU operations write to the same addresses as the
        original VALU operation would have. This maintains the contiguous
        memory layout required for subsequent vector operations.
    """
    if expand_ops is None:
        expand_ops = CONVERTIBLE_OPS

    result = []

    for engine, args in instructions:
        if engine == "valu" and args[0] in expand_ops and args[0] in CONVERTIBLE_OPS:
            # Expand this VALU op to 8 ALU ops
            expanded = _expand_single_valu_op(args)
            result.extend(expanded)
        else:
            # Keep the instruction as-is
            result.append((engine, args))

    return result


def _expand_single_valu_op(args: tuple) -> list[tuple[str, tuple]]:
    """Expand a single VALU binary operation to 8 ALU operations.

    VALU binary format: (op, dest, src1, src2)
    - dest, src1, src2 are base addresses of 8-element vectors

    Expands to 8 ALU ops:
    - ALU format: (op, dest+i, src1+i, src2+i) for i in 0..7

    Args:
        args: The VALU instruction arguments (op, dest, src1, src2)

    Returns:
        List of 8 ALU instructions
    """
    op, dest_base, src1_base, src2_base = args

    expanded = []
    for i in range(VLEN):
        alu_args = (op, dest_base + i, src1_base + i, src2_base + i)
        expanded.append(("alu", alu_args))

    return expanded


def analyze_valu_utilization(instructions: list[tuple[str, tuple]]) -> dict:
    """Analyze VALU utilization to determine if expansion is beneficial.

    Args:
        instructions: List of (engine, args) tuples

    Returns:
        Dictionary with utilization statistics:
        - valu_count: Total VALU operations
        - alu_count: Total ALU operations
        - convertible_valu: VALU ops that could be converted
        - valu_slots_per_cycle: Estimated VALU slots needed per cycle
        - alu_slots_per_cycle: Estimated ALU slots needed per cycle
    """
    valu_count = 0
    alu_count = 0
    convertible_valu = 0

    for engine, args in instructions:
        if engine == "valu":
            valu_count += 1
            if is_convertible_valu_op(engine, args[0]):
                convertible_valu += 1
        elif engine == "alu":
            alu_count += 1

    # Rough estimates (actual depends on scheduling)
    # VALU: 6 slots/cycle, ALU: 12 slots/cycle
    valu_cycles = (valu_count + 5) // 6  # Ceiling division
    alu_cycles = (alu_count + 11) // 12

    return {
        "valu_count": valu_count,
        "alu_count": alu_count,
        "convertible_valu": convertible_valu,
        "estimated_valu_cycles": valu_cycles,
        "estimated_alu_cycles": alu_cycles,
        "valu_utilization": valu_count / max(1, valu_cycles * 6),
        "alu_utilization": alu_count / max(1, alu_cycles * 12),
    }


def should_expand_valu(
    instructions: list[tuple[str, tuple]],
    valu_threshold: float = 0.8,
    alu_threshold: float = 0.5
) -> bool:
    """Determine if VALU expansion would be beneficial.

    Expansion is beneficial when:
    - VALU utilization is high (>80% by default)
    - ALU utilization is low (<50% by default)

    Args:
        instructions: List of (engine, args) tuples
        valu_threshold: Minimum VALU utilization to consider expansion
        alu_threshold: Maximum ALU utilization to consider expansion

    Returns:
        True if expansion is likely beneficial
    """
    stats = analyze_valu_utilization(instructions)

    return (
        stats["valu_utilization"] >= valu_threshold and
        stats["alu_utilization"] <= alu_threshold and
        stats["convertible_valu"] > 0
    )


def selective_expand_valu(
    instructions: list[tuple[str, tuple]],
    max_expansions: int | None = None
) -> list[tuple[str, tuple]]:
    """Selectively expand VALU operations based on utilization analysis.

    This function analyzes the instruction mix and only expands VALU
    operations when it would be beneficial. It can also limit the number
    of expansions to avoid overwhelming the ALU.

    Args:
        instructions: List of (engine, args) tuples
        max_expansions: Maximum number of VALU ops to expand. If None,
                       expands all convertible ops when beneficial.

    Returns:
        New instruction list with selective VALU expansion
    """
    if not should_expand_valu(instructions):
        return instructions

    # Count how many we've expanded
    expanded_count = 0
    result = []

    for engine, args in instructions:
        should_expand = (
            engine == "valu" and
            is_convertible_valu_op(engine, args[0]) and
            (max_expansions is None or expanded_count < max_expansions)
        )

        if should_expand:
            expanded = _expand_single_valu_op(args)
            result.extend(expanded)
            expanded_count += 1
        else:
            result.append((engine, args))

    return result
