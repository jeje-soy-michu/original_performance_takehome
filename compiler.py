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

    def parse_addresses(self):
        args = self.args
        if self.engine == "alu":
            self.read_address = [args[2], args[3]]
            self.write_address = [args[1]]
        elif self.engine == "valu":
            if args[0] == "vbroadcast":
                self.read_address = [args[2]]
                for i in range(VLEN):
                    self.write_address = [args[1] + i]
            else:
                for i in range(VLEN):
                    self.read_address += map(lambda x: x+i, args[2:])
                    self.write_address += [args[1] + i]
        elif self.engine == "load":
            match args:
                case ("load", dest, addr):
                    self.write_address = [dest]
                    self.read_address = [addr]
                case ("load_offset", dest, addr, offset):
                    self.write_address = [dest]
                    self.read_address = [addr + offset]
                case ("vload", dest, addr):
                    for vi in range(VLEN):
                        self.write_address += [dest + vi]
                        self.read_address += [addr + vi]
                case ("const", dest, _):
                    self.write_address += [dest]
                case _:
                    raise NotImplementedError(f"Unknown load op {args}")
        elif self.engine == "store":
            match args:
                case ("store", addr, src):
                    self.read_address = [addr, src]
                case ("vstore", addr, src):
                    for vi in range(VLEN):
                        self.read_address += [addr + vi, src + vi]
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
        nodes = Compiler.parse_nodes(input_instructions)

        return Compiler.pack_instructions(nodes)

    @staticmethod
    def parse_nodes(input_instructions: list[tuple[Engine, tuple[Any]]]) -> list[Node]:
        nodes: list[Node] = []

        address_2_last_read_instructions: dict[int, list[Node]] = defaultdict(list)
        address_2_last_write_instructions: dict[int, list[Node]] = defaultdict(list)
        for engine, args in input_instructions:
            node = Node(engine, args)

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

            # Reset depencency instructions
            for address in node.write_address:
                address_2_last_read_instructions[address] = []
                address_2_last_write_instructions[address] = [node]

            nodes.append(node)
        return nodes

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