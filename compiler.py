from collections import defaultdict
from typing import Any
from problem import SLOT_LIMITS, VLEN, Engine, Instruction


class Node:
    engine: Engine

    read_address: list[int]
    write_address: list[int]

    raw_deps: list["Node"]
    war_deps: list["Node"]
    waw_deps: list["Node"]

    scheduled_index: int | None = None

    def __init__(self, engine: Engine, args: Any):
        self.engine = engine
        self.args = args

        self.read_address = []
        self.write_address = []

        # Initialize dependency lists
        self.raw_deps = []
        self.war_deps = []
        self.waw_deps = []

        self.parse_addresses()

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
            self.read_address = [args[2], args[3]]
            self.write_address = [args[1]]
        elif self.engine == "valu":
            if args[0] == "vbroadcast":
                self.read_address = [args[2]]
                self.write_address = [args[1] + i for i in range(VLEN)]
            elif args[0] == "multiply_add":
                # multiply_add has 4 operands: dest, a, b, c
                for i in range(VLEN):
                    self.read_address.append(args[2] + i)
                    self.read_address.append(args[3] + i)
                    self.read_address.append(args[4] + i)
                    self.write_address.append(args[1] + i)
            else:
                for i in range(VLEN):
                    for arg in args[2:]:
                        self.read_address.append(arg + i)
                    self.write_address.append(args[1] + i)
        elif self.engine == "load":
            match args:
                case ("load", dest, addr):
                    self.write_address = [dest]
                    self.read_address = [addr]
                case ("load_offset", dest, addr, offset):
                    self.write_address = [dest + offset]
                    self.read_address = [addr + offset]
                case ("vload", dest, addr):
                    self.read_address = [addr]  # addr is scalar base address
                    self.write_address = [dest + vi for vi in range(VLEN)]
                case ("const", dest, _):
                    self.write_address += [dest]
                case _:
                    raise NotImplementedError(f"Unknown load op {args}")
        elif self.engine == "store":
            match args:
                case ("store", addr, src):
                    self.read_address = [addr, src]
                case ("vstore", addr, src):
                    self.read_address = [addr] + [src + vi for vi in range(VLEN)]
                case _:
                    raise NotImplementedError(f"Unknown store op {args}")
        elif self.engine == "flow":
            match args:
                case ("select", dest, cond, a, b):
                    self.read_address = [cond, a, b]
                    self.write_address = [dest]
                case ("vselect", dest, cond, a, b):
                    for vi in range(VLEN):
                        self.read_address += [cond + vi, a + vi, b + vi]
                        self.write_address += [dest + vi]
                case ("halt",):
                    raise NotImplementedError(f"We do not support halt")
                case ("pause",):
                    raise NotImplementedError(f"We do not support pause")
                case ("trace_write", val):
                    self.read_address = [val]
                case ("add_imm", dest, a, imm):
                    self.read_address = [a]
                    self.write_address = [dest]
                case ("cond_jump", cond, addr):
                    raise NotImplementedError(f"We do not support jump")
                case ("cond_jump_rel", cond, offset):
                    raise NotImplementedError(f"We do not support jump")
                case ("jump", addr):
                    raise NotImplementedError(f"We do not support jump")
                case ("jump_indirect", addr):
                    raise NotImplementedError(f"We do not support jump")
                case ("coreid", dest):
                    self.write_address = [dest]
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
            writes_to_live = any(addr in live_addresses for addr in node.write_address)

            if node.has_side_effect() or writes_to_live:
                is_live[i] = True
                # A write kills liveness for that address (earlier writes are dead)
                for addr in node.write_address:
                    live_addresses.discard(addr)
                # Mark all addresses this instruction reads as live
                for addr in node.read_address:
                    live_addresses.add(addr)

        # Filter to only live nodes
        return [node for i, node in enumerate(nodes) if is_live[i]]

    @staticmethod
    def build_dependencies(nodes: list[Node]) -> None:
        """Build RAW, WAR, WAW dependencies between nodes."""
        address_2_last_read_instructions: dict[int, list[Node]] = defaultdict(list)
        address_2_last_write_instructions: dict[int, list[Node]] = defaultdict(list)

        for node in nodes:
            for address in node.read_address:
                # RAW
                for last_write_instruction in address_2_last_write_instructions.get(address, []):
                    node.raw_deps.append(last_write_instruction)

            for address in node.write_address:
                # WAR
                for last_read_instruction in address_2_last_read_instructions.get(address, []):
                    node.war_deps.append(last_read_instruction)

                # WAW
                for last_write_instruction in address_2_last_write_instructions.get(address, []):
                    node.waw_deps.append(last_write_instruction)

            # Update the read instructions after data hazards to avoid conflicts
            for address in node.read_address:
                address_2_last_read_instructions[address].append(node)

            # Reset dependency instructions
            for address in node.write_address:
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