"""SSA Converter: Transforms physical address instructions to SSA form.

For straight-line code (no control flow), this is essentially value numbering -
each definition gets a unique VReg ID, and reads resolve to the most recent
definition at that address.
"""

from pathlib import Path
from problem import VLEN, Engine
from compiler_types import VReg, AddressState, IRNode

IR_DUMP_DIR = Path("ir_dumps")


class SSAConverter:
    """Converts physical address instructions to SSA form."""

    def __init__(self) -> None:
        self.vreg_counter: int = 0
        self.addr_state: dict[int, AddressState] = {}

    def _new_vreg(self, is_vector: bool = False, physical_base: int = 0) -> VReg:
        """Create a new virtual register with a unique ID."""
        vreg = VReg(id=self.vreg_counter, is_vector=is_vector, physical_base=physical_base)
        self.vreg_counter += 1
        return vreg

    def _record_scalar_write(self, addr: int, vreg: VReg) -> None:
        """Record that a scalar VReg now holds the value at addr."""
        self.addr_state[addr] = AddressState(vreg=vreg, element_offset=0)

    def _record_vector_write(self, base: int, vreg: VReg) -> None:
        """Record that a vector VReg now holds values at base to base+VLEN-1."""
        for i in range(VLEN):
            self.addr_state[base + i] = AddressState(vreg=vreg, element_offset=i)

    def _resolve_scalar_read(self, addr: int) -> VReg:
        """Get the VReg currently holding the value at addr."""
        if addr not in self.addr_state:
            raise ValueError(f"Read from undefined address {addr}")
        return self.addr_state[addr].vreg

    def _resolve_vector_read(self, base: int) -> list[VReg]:
        """Resolve a vector read, returning unique VRegs covering the range."""
        seen: set[int] = set()
        vregs: list[VReg] = []
        for i in range(VLEN):
            addr = base + i
            if addr not in self.addr_state:
                raise ValueError(f"Read from undefined address {addr}")
            vreg = self.addr_state[addr].vreg
            if vreg.id not in seen:
                seen.add(vreg.id)
                vregs.append(vreg)
        return vregs

    def convert(self, instructions: list[tuple[Engine, tuple]], debug: bool = False) -> list[IRNode]:
        """Convert physical instructions to IR with virtual registers."""
        ir_nodes = []
        for engine, args in instructions:
            node = self._convert_instruction(engine, args)
            ir_nodes.append(node)

        if debug:
            self._dump(ir_nodes)

        return ir_nodes

    def _dump(self, ir_nodes: list[IRNode]) -> None:
        """Write SSA form to debug file."""
        IR_DUMP_DIR.mkdir(exist_ok=True)
        with open(IR_DUMP_DIR / "01_ssa_form.txt", "w") as f:
            f.write(f"# SSA Form: {len(ir_nodes)} instructions\n\n")
            for i, node in enumerate(ir_nodes):
                dest = f"v{node.dest.id}" if node.dest else "None"
                uses = ", ".join(f"v{v.id}" for v in node.uses)
                f.write(f"[{i:3d}] {node.engine}.{node.op:12s} {dest:6s} <- {node.original_args} (uses: [{uses}])\n")

    def _convert_instruction(self, engine: Engine, args: tuple) -> IRNode:
        """Convert a single instruction to IRNode."""
        if engine == "alu":
            return self._convert_alu(args)
        elif engine == "valu":
            return self._convert_valu(args)
        elif engine == "load":
            return self._convert_load(args)
        elif engine == "store":
            return self._convert_store(args)
        elif engine == "flow":
            return self._convert_flow(args)
        else:
            raise NotImplementedError(f"Unknown engine {engine}")

    def _convert_alu(self, args: tuple) -> IRNode:
        """ALU format: (op, dest, src1, src2)"""
        op, dest_addr, src1_addr, src2_addr = args

        src1_vreg = self._resolve_scalar_read(src1_addr)
        src2_vreg = self._resolve_scalar_read(src2_addr)

        dest_vreg = self._new_vreg(is_vector=False, physical_base=dest_addr)
        self._record_scalar_write(dest_addr, dest_vreg)

        uses = [src1_vreg] if src1_vreg.id == src2_vreg.id else [src1_vreg, src2_vreg]

        return IRNode(
            engine="alu",
            op=op,
            dest=dest_vreg,
            operands=[src1_vreg, src2_vreg],
            original_args=args,
            uses=uses,
        )

    def _convert_valu(self, args: tuple) -> IRNode:
        """VALU formats: vbroadcast, multiply_add, binary ops."""
        op = args[0]

        if op == "vbroadcast":
            _, dest_addr, src_addr = args
            src_vreg = self._resolve_scalar_read(src_addr)
            dest_vreg = self._new_vreg(is_vector=True, physical_base=dest_addr)
            self._record_vector_write(dest_addr, dest_vreg)

            return IRNode(
                engine="valu",
                op=op,
                dest=dest_vreg,
                operands=[src_vreg],
                original_args=args,
                uses=[src_vreg],
            )

        elif op == "multiply_add":
            _, dest_addr, a_addr, b_addr, c_addr = args

            a_vregs = self._resolve_vector_read(a_addr)
            b_vregs = self._resolve_vector_read(b_addr)
            c_vregs = self._resolve_vector_read(c_addr)

            dest_vreg = self._new_vreg(is_vector=True, physical_base=dest_addr)
            self._record_vector_write(dest_addr, dest_vreg)

            uses = self._unique_vregs(a_vregs + b_vregs + c_vregs)

            return IRNode(
                engine="valu",
                op=op,
                dest=dest_vreg,
                operands=[a_vregs, b_vregs, c_vregs],
                original_args=args,
                uses=uses,
            )

        else:
            # Binary vector ops: (op, dest, src1, src2)
            _, dest_addr, src1_addr, src2_addr = args

            src1_vregs = self._resolve_vector_read(src1_addr)
            src2_vregs = self._resolve_vector_read(src2_addr)

            dest_vreg = self._new_vreg(is_vector=True, physical_base=dest_addr)
            self._record_vector_write(dest_addr, dest_vreg)

            uses = self._unique_vregs(src1_vregs + src2_vregs)

            return IRNode(
                engine="valu",
                op=op,
                dest=dest_vreg,
                operands=[src1_vregs, src2_vregs],
                original_args=args,
                uses=uses,
            )

    def _convert_load(self, args: tuple) -> IRNode:
        """Load formats: load, vload, const."""
        op = args[0]

        if op == "load":
            _, dest_addr, addr_addr = args
            addr_vreg = self._resolve_scalar_read(addr_addr)
            dest_vreg = self._new_vreg(is_vector=False, physical_base=dest_addr)
            self._record_scalar_write(dest_addr, dest_vreg)

            return IRNode(
                engine="load",
                op=op,
                dest=dest_vreg,
                operands=[addr_vreg],
                original_args=args,
                uses=[addr_vreg],
            )

        elif op == "vload":
            _, dest_addr, addr_addr = args
            addr_vreg = self._resolve_scalar_read(addr_addr)
            dest_vreg = self._new_vreg(is_vector=True, physical_base=dest_addr)
            self._record_vector_write(dest_addr, dest_vreg)

            return IRNode(
                engine="load",
                op=op,
                dest=dest_vreg,
                operands=[addr_vreg],
                original_args=args,
                uses=[addr_vreg],
            )

        elif op == "const":
            _, dest_addr, value = args
            dest_vreg = self._new_vreg(is_vector=False, physical_base=dest_addr)
            self._record_scalar_write(dest_addr, dest_vreg)

            return IRNode(
                engine="load",
                op=op,
                dest=dest_vreg,
                operands=[value],
                original_args=args,
                uses=[],
            )

        elif op == "load_offset":
            # Note: This instruction isn't used in the current kernel
            _, dest_addr, addr_addr, offset = args
            addr_vreg = self._resolve_scalar_read(addr_addr + offset)
            actual_dest = dest_addr + offset
            dest_vreg = self._new_vreg(is_vector=False, physical_base=actual_dest)
            self._record_scalar_write(actual_dest, dest_vreg)

            return IRNode(
                engine="load",
                op=op,
                dest=dest_vreg,
                operands=[addr_vreg],
                original_args=args,
                uses=[addr_vreg],
            )

        else:
            raise NotImplementedError(f"Unknown load op {op}")

    def _convert_store(self, args: tuple) -> IRNode:
        """Store formats: store, vstore."""
        op = args[0]

        if op == "store":
            _, addr_addr, src_addr = args
            addr_vreg = self._resolve_scalar_read(addr_addr)
            src_vreg = self._resolve_scalar_read(src_addr)
            uses = [addr_vreg] if addr_vreg.id == src_vreg.id else [addr_vreg, src_vreg]

            return IRNode(
                engine="store",
                op=op,
                dest=None,
                operands=[addr_vreg, src_vreg],
                original_args=args,
                uses=uses,
            )

        elif op == "vstore":
            _, addr_addr, src_addr = args
            addr_vreg = self._resolve_scalar_read(addr_addr)
            src_vregs = self._resolve_vector_read(src_addr)
            uses = self._unique_vregs([addr_vreg] + src_vregs)

            return IRNode(
                engine="store",
                op=op,
                dest=None,
                operands=[addr_vreg, src_vregs],
                original_args=args,
                uses=uses,
            )

        else:
            raise NotImplementedError(f"Unknown store op {op}")

    def _convert_flow(self, args: tuple) -> IRNode:
        """Flow formats: select, vselect, add_imm, trace_write, pause, coreid."""
        op = args[0]

        if op == "select":
            _, dest_addr, cond_addr, a_addr, b_addr = args
            cond_vreg = self._resolve_scalar_read(cond_addr)
            a_vreg = self._resolve_scalar_read(a_addr)
            b_vreg = self._resolve_scalar_read(b_addr)
            dest_vreg = self._new_vreg(is_vector=False, physical_base=dest_addr)
            self._record_scalar_write(dest_addr, dest_vreg)

            uses = self._unique_vregs([cond_vreg, a_vreg, b_vreg])

            return IRNode(
                engine="flow",
                op=op,
                dest=dest_vreg,
                operands=[cond_vreg, a_vreg, b_vreg],
                original_args=args,
                uses=uses,
            )

        elif op == "vselect":
            _, dest_addr, cond_addr, a_addr, b_addr = args
            cond_vregs = self._resolve_vector_read(cond_addr)
            a_vregs = self._resolve_vector_read(a_addr)
            b_vregs = self._resolve_vector_read(b_addr)
            dest_vreg = self._new_vreg(is_vector=True, physical_base=dest_addr)
            self._record_vector_write(dest_addr, dest_vreg)

            uses = self._unique_vregs(cond_vregs + a_vregs + b_vregs)

            return IRNode(
                engine="flow",
                op=op,
                dest=dest_vreg,
                operands=[cond_vregs, a_vregs, b_vregs],
                original_args=args,
                uses=uses,
            )

        elif op == "add_imm":
            _, dest_addr, a_addr, imm = args
            a_vreg = self._resolve_scalar_read(a_addr)
            dest_vreg = self._new_vreg(is_vector=False, physical_base=dest_addr)
            self._record_scalar_write(dest_addr, dest_vreg)

            return IRNode(
                engine="flow",
                op=op,
                dest=dest_vreg,
                operands=[a_vreg, imm],
                original_args=args,
                uses=[a_vreg],
            )

        elif op == "trace_write":
            _, val_addr = args
            val_vreg = self._resolve_scalar_read(val_addr)

            return IRNode(
                engine="flow",
                op=op,
                dest=None,
                operands=[val_vreg],
                original_args=args,
                uses=[val_vreg],
            )

        elif op == "pause":
            return IRNode(
                engine="flow",
                op=op,
                dest=None,
                operands=[],
                original_args=args,
                uses=[],
            )

        elif op == "coreid":
            _, dest_addr = args
            dest_vreg = self._new_vreg(is_vector=False, physical_base=dest_addr)
            self._record_scalar_write(dest_addr, dest_vreg)

            return IRNode(
                engine="flow",
                op=op,
                dest=dest_vreg,
                operands=[],
                original_args=args,
                uses=[],
            )

        else:
            raise NotImplementedError(f"Unknown flow op {op}")

    def _unique_vregs(self, vregs: list[VReg]) -> list[VReg]:
        """Return unique VRegs preserving first occurrence order."""
        seen: set[int] = set()
        result: list[VReg] = []
        for vreg in vregs:
            if vreg.id not in seen:
                seen.add(vreg.id)
                result.append(vreg)
        return result
