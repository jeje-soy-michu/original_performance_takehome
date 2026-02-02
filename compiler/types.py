"""Core data types for the compiler.

This module defines the fundamental data structures used throughout the compiler:
- VReg: Virtual register (SSA value identifier)
- AddressState: Tracks value sources during SSA conversion
- IRNode: Instruction in SSA IR form
- DepNode: Node in the dependency graph
"""

from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from problem import Engine


@dataclass(frozen=True, slots=True)
class VReg:
    """A virtual register representing a unique SSA value.

    VReg is a pure SSA value identifier with no address coupling.
    Address tracking is handled separately during register allocation.
    """
    id: int
    is_vector: bool = False
    # NO physical_base - VReg is pure SSA value identifier

    def __hash__(self) -> int:
        return self.id

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, VReg):
            return NotImplemented
        return self.id == other.id


@dataclass(frozen=True, slots=True)
class AddressState:
    """Tracks the current value source for a physical address during SSA conversion."""
    vreg: VReg
    element_offset: int = 0


@dataclass(slots=True)
class IRNode:
    """An instruction in SSA IR form with virtual register operands.

    The operand_vregs dict maps argument positions to VRegs:
    - For scalar operands: (VReg, element_offset) tuple
    - For vector operands (coalesced scalars): list[VReg]

    Examples:
    - ALU (op, dest, src1, src2): {2: (src1_vreg, 0), 3: (src2_vreg, 0)}
    - vstore (op, addr, src): {1: (addr_vreg, offset), 2: src_vregs_list}
    - Lists indicate coalesced scalars that must be contiguous
    """
    engine: str  # Engine type
    op: str
    dest: VReg | None
    operand_vregs: dict[int, "tuple[VReg, int] | list[VReg]"]  # position → (VReg, offset) or list[VReg]
    original_args: tuple[Any, ...]  # kept for debugging
    uses: list[VReg] = field(default_factory=list)
    is_constant: bool = False  # True if this produces a compile-time constant
    constant_value: int | None = None  # The constant value if known

    def has_side_effect(self) -> bool:
        """Returns True if this instruction has observable side effects."""
        if self.engine == "store":
            return True
        if self.engine == "flow":
            return self.op == "trace_write"
        return False


@dataclass(slots=True)
class DepNode:
    """Node in the dependency graph for instruction scheduling."""
    ir_node: IRNode
    deps: list["DepNode"] = field(default_factory=list)  # RAW dependencies only
    scheduled_index: int | None = None

    def __repr__(self) -> str:
        return f"DepNode({self.ir_node.engine}, {self.ir_node.op}, deps={len(self.deps)}, idx={self.scheduled_index})"
