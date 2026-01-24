from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterator
from problem import SLOT_LIMITS, VLEN, Engine, Instruction


@dataclass(frozen=True, slots=True)
class AddressRange:
    """Represents a contiguous range of memory addresses.

    CRITICAL: All vector operations (VLEN=8) require operands in contiguous
    scratch memory. This class enforces that invariant by representing ranges
    as (start, length) rather than arbitrary address lists.

    Attributes:
        start: The first address in the range (inclusive)
        length: Number of contiguous addresses (must be positive)
    """

    start: int
    length: int = 1

    def __post_init__(self) -> None:
        if self.length <= 0:
            raise ValueError(f"length must be positive, got {self.length}")

    def __iter__(self) -> Iterator[int]:
        """Iterate over all addresses in the range."""
        return iter(range(self.start, self.start + self.length))

    def __contains__(self, addr: int) -> bool:
        """Check if an address is within this range."""
        return self.start <= addr < self.start + self.length

    def __len__(self) -> int:
        """Return the number of addresses in the range."""
        return self.length

    @property
    def end(self) -> int:
        """Return the exclusive end address."""
        return self.start + self.length

    def overlaps(self, other: "AddressRange") -> bool:
        """Check if this range overlaps with another."""
        return self.start < other.end and other.start < self.end

    @classmethod
    def single(cls, addr: int) -> "AddressRange":
        """Create a range for a single (scalar) address."""
        return cls(start=addr, length=1)

    @classmethod
    def vector(cls, base: int, vlen: int = VLEN) -> "AddressRange":
        """Create a range for a vector (VLEN addresses by default)."""
        return cls(start=base, length=vlen)


@dataclass(slots=True)
class Node:
    engine: Engine
    args: tuple[Any, ...]

    read_addresses: list[AddressRange] = field(default_factory=list)
    write_addresses: list[AddressRange] = field(default_factory=list)

    raw_deps: list["Node"] = field(default_factory=list)
    war_deps: list["Node"] = field(default_factory=list)
    waw_deps: list["Node"] = field(default_factory=list)

    scheduled_index: int | None = None

    def __post_init__(self) -> None:
        self.parse_addresses()

    def __repr__(self) -> str:
        deps = len(self.raw_deps) + len(self.war_deps) + len(self.waw_deps)
        op = self.args[0] if self.args else "?"
        return f"Node({self.engine}, {op}, deps={deps}, idx={self.scheduled_index})"

    def has_side_effect(self) -> bool:
        """Check if this instruction has observable side effects (store or control flow)."""
        if self.engine == "store":
            return True
        if self.engine == "flow":
            # trace_write has side effects, select/vselect/coreid don't
            match self.args:
                case ("trace_write", _):
                    return True
                case ("select", _, _, _, _) | ("vselect", _, _, _, _) | ("coreid", _) | ("add_imm", _, _, _):
                    return False
                case _:
                    # Other flow ops (jumps, halt, pause) have side effects
                    # but they're not supported by the compiler anyway
                    return True
        return False

    def parse_addresses(self):
        args = self.args
        if self.engine == "alu":
            self.read_addresses = [AddressRange.single(args[2]), AddressRange.single(args[3])]
            self.write_addresses = [AddressRange.single(args[1])]
        elif self.engine == "valu":
            if args[0] == "vbroadcast":
                self.read_addresses = [AddressRange.single(args[2])]
                self.write_addresses = [AddressRange.vector(args[1])]
            elif args[0] == "multiply_add":
                # multiply_add has 4 operands: dest, a, b, c
                self.read_addresses = [
                    AddressRange.vector(args[2]),
                    AddressRange.vector(args[3]),
                    AddressRange.vector(args[4]),
                ]
                self.write_addresses = [AddressRange.vector(args[1])]
            else:
                # Standard valu ops: read from args[2:], write to args[1]
                self.read_addresses = [AddressRange.vector(arg) for arg in args[2:]]
                self.write_addresses = [AddressRange.vector(args[1])]
        elif self.engine == "load":
            match args:
                case ("load", dest, addr):
                    self.write_addresses = [AddressRange.single(dest)]
                    self.read_addresses = [AddressRange.single(addr)]
                case ("load_offset", dest, addr, offset):
                    self.write_addresses = [AddressRange.single(dest + offset)]
                    self.read_addresses = [AddressRange.single(addr + offset)]
                case ("vload", dest, addr):
                    self.read_addresses = [AddressRange.single(addr)]  # addr is scalar base address
                    self.write_addresses = [AddressRange.vector(dest)]
                case ("const", dest, _):
                    self.write_addresses = [AddressRange.single(dest)]
                case _:
                    raise NotImplementedError(f"Unknown load op {args}")
        elif self.engine == "store":
            match args:
                case ("store", addr, src):
                    self.read_addresses = [AddressRange.single(addr), AddressRange.single(src)]
                case ("vstore", addr, src):
                    self.read_addresses = [AddressRange.single(addr), AddressRange.vector(src)]
                case _:
                    raise NotImplementedError(f"Unknown store op {args}")
        elif self.engine == "flow":
            match args:
                case ("select", dest, cond, a, b):
                    self.read_addresses = [AddressRange.single(cond), AddressRange.single(a), AddressRange.single(b)]
                    self.write_addresses = [AddressRange.single(dest)]
                case ("vselect", dest, cond, a, b):
                    self.read_addresses = [AddressRange.vector(cond), AddressRange.vector(a), AddressRange.vector(b)]
                    self.write_addresses = [AddressRange.vector(dest)]
                case ("halt",):
                    raise NotImplementedError("We do not support halt")
                case ("pause",):
                    raise NotImplementedError("We do not support pause")
                case ("trace_write", val):
                    self.read_addresses = [AddressRange.single(val)]
                case ("add_imm", dest, a, imm):
                    self.read_addresses = [AddressRange.single(a)]
                    self.write_addresses = [AddressRange.single(dest)]
                case ("cond_jump", cond, addr):
                    raise NotImplementedError("We do not support jump")
                case ("cond_jump_rel", cond, offset):
                    raise NotImplementedError("We do not support jump")
                case ("jump", addr):
                    raise NotImplementedError("We do not support jump")
                case ("jump_indirect", addr):
                    raise NotImplementedError("We do not support jump")
                case ("coreid", dest):
                    self.write_addresses = [AddressRange.single(dest)]
                case _:
                    raise NotImplementedError(f"Unknown flow op {args}")
        else:
            raise NotImplementedError(f"Unknown engine {self.engine}")


class Compiler:
    @staticmethod
    def compile(input_instructions: list[tuple[Engine, tuple[Any]]]) -> list[Instruction]:
        # Create nodes without dependencies first
        nodes = [Node(engine, args) for engine, args in input_instructions]
        # Eliminate dead code
        nodes = Compiler.eliminate_dead_code(nodes)
        # Build dependencies on live nodes only
        Compiler.build_dependencies(nodes)
        return Compiler.pack_instructions(nodes)

    @staticmethod
    def eliminate_dead_code(nodes: list[Node]) -> list[Node]:
        """
        Eliminate dead code using backward liveness analysis.

        An instruction is dead if:
        1. It writes to addresses that are never read by any subsequent live instruction
        2. It has no side effects (not a store or control flow operation)

        Algorithm:
        1. Start from the end, mark all side-effect instructions as live
        2. Work backwards: if an instruction is live, mark all addresses it reads as live
        3. A write to an address "kills" its liveness for earlier instructions
        4. An instruction is live if it has side effects OR writes to a live address
        """
        if not nodes:
            return nodes

        n = len(nodes)
        is_live = [False] * n
        live_addresses: set[int] = set()

        # Backward pass: determine liveness
        for i in range(n - 1, -1, -1):
            node = nodes[i]

            # Check if this instruction writes to any live address
            writes_to_live = any(
                addr in live_addresses
                for addr_range in node.write_addresses
                for addr in addr_range
            )

            if node.has_side_effect() or writes_to_live:
                is_live[i] = True
                # A write kills liveness for that address (earlier writes are dead)
                for addr_range in node.write_addresses:
                    for addr in addr_range:
                        live_addresses.discard(addr)
                # Mark all addresses this instruction reads as live
                for addr_range in node.read_addresses:
                    for addr in addr_range:
                        live_addresses.add(addr)

        # Filter to only live nodes
        return [node for i, node in enumerate(nodes) if is_live[i]]

    @staticmethod
    def build_dependencies(nodes: list[Node]) -> None:
        """Build RAW, WAR, WAW dependencies between nodes."""
        address_2_last_read_instructions: dict[int, list[Node]] = defaultdict(list)
        address_2_last_write_instructions: dict[int, list[Node]] = defaultdict(list)

        for node in nodes:
            for addr_range in node.read_addresses:
                for address in addr_range:
                    # RAW
                    for last_write_instruction in address_2_last_write_instructions.get(address, []):
                        node.raw_deps.append(last_write_instruction)

            for addr_range in node.write_addresses:
                for address in addr_range:
                    # WAR
                    for last_read_instruction in address_2_last_read_instructions.get(address, []):
                        node.war_deps.append(last_read_instruction)

                    # WAW
                    for last_write_instruction in address_2_last_write_instructions.get(address, []):
                        node.waw_deps.append(last_write_instruction)

            # Update the read instructions after data hazards to avoid conflicts
            for addr_range in node.read_addresses:
                for address in addr_range:
                    address_2_last_read_instructions[address].append(node)

            # Reset dependency instructions
            for addr_range in node.write_addresses:
                for address in addr_range:
                    address_2_last_read_instructions[address] = []
                    address_2_last_write_instructions[address] = [node]

    @staticmethod
    def pack_instructions(nodes: list[Node]) -> list[Instruction]:
        packed: list[Instruction] = []

        for node in nodes:
            min_schedulable_index = 0
            for dep in node.raw_deps + node.waw_deps:
                if dep.scheduled_index is None:
                    raise ValueError("Dependency not scheduled")
                min_schedulable_index = max(min_schedulable_index, dep.scheduled_index + 1)

            for dep in node.war_deps:
                if dep.scheduled_index is None:
                    raise ValueError("Dependency not scheduled")
                min_schedulable_index = max(min_schedulable_index, dep.scheduled_index)


            for i, cand in enumerate(packed[min_schedulable_index:], start=min_schedulable_index):
                if cand.get(node.engine) is None:
                    cand[node.engine] = []

                if len(cand[node.engine]) < SLOT_LIMITS[node.engine]:
                    cand[node.engine].append(node.args)
                    node.scheduled_index = i
                    break

            if node.scheduled_index is None:
                packed.append({node.engine: [node.args]})
                node.scheduled_index = len(packed) - 1

        return packed
