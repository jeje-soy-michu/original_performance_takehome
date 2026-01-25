from dataclasses import dataclass, field
from typing import Any
from problem import Engine


@dataclass(frozen=True, slots=True)
class VReg:
    """A virtual register representing a unique SSA value."""
    id: int
    is_vector: bool = False
    physical_base: int = 0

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
    """An instruction in SSA IR form with virtual register operands."""
    engine: Engine
    op: str
    dest: VReg | None
    operands: list[VReg | int]
    original_args: tuple[Any, ...]
    uses: list[VReg] = field(default_factory=list)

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
