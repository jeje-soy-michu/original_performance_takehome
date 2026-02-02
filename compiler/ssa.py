"""SSA Converter: Transforms physical address instructions to SSA form.

For straight-line code (no control flow), this is essentially value numbering -
each definition gets a unique VReg ID, and reads resolve to the most recent
definition at that address.

The converter populates operand_vregs with explicit position → VReg mappings:
- Scalar operands: (VReg, offset) tuple
- Vector operands: list[VReg] (single vector = [vreg], coalesced = [vreg1, ...])

This standardized format eliminates type inconsistency and simplifies
instruction rewriting during register allocation.
"""

from pathlib import Path
from problem import VLEN
from .types import VReg, AddressState, IRNode

IR_DUMP_DIR = Path("ir_dumps")


class SSAConverter:
    """Converts physical address instructions to SSA form."""

    def __init__(self) -> None:
        self.vreg_counter: int = 0
        self.addr_state: dict[int, AddressState] = {}
        self.const_vregs: dict[int, VReg] = {}  # value -> canonical VReg
        self.vreg_values: dict[int, int] = {}   # vreg.id -> constant value
        self.optimization_stats = {
            'zero_consts_deduplicated': 0,
            'one_broadcasts_optimized': 0,
            'identity_ops_eliminated': 0,
        }
        
        # Create zero scalar (v0) and zero vector (v1) as SSA constants
        # These represent the zero value - allocator will place them appropriately
        # Scalars and vectors have separate address spaces, so both can be at "address 0"
        self.zero_scalar_vreg = self._new_vreg(is_vector=False)
        self.vreg_values[self.zero_scalar_vreg.id] = 0
        self.const_vregs[0] = self.zero_scalar_vreg
        self._record_scalar_write(0, self.zero_scalar_vreg)
        
        self.zero_vector_vreg = self._new_vreg(is_vector=True)
        # Don't call _record_vector_write - it would overwrite scalar addr_state
        # Vector reads will be handled specially when src is zero_vector_vreg

    def _new_vreg(self, is_vector: bool = False) -> VReg:
        """Create a new virtual register with a unique ID.

        VReg is now a pure SSA value identifier - no physical_base.
        """
        vreg = VReg(id=self.vreg_counter, is_vector=is_vector)
        self.vreg_counter += 1
        return vreg

    def _record_scalar_write(self, addr: int, vreg: VReg, element_offset: int = 0) -> None:
        """Record that a scalar VReg now holds the value at addr."""
        self.addr_state[addr] = AddressState(vreg=vreg, element_offset=element_offset)

    def _record_vector_write(self, base: int, vreg: VReg) -> None:
        """Record that a vector VReg now holds values at base to base+VLEN-1."""
        for i in range(VLEN):
            self.addr_state[base + i] = AddressState(vreg=vreg, element_offset=i)

    def _resolve_scalar_read(self, addr: int) -> VReg:
        """Get the VReg currently holding the value at addr."""
        if addr not in self.addr_state:
            raise ValueError(f"Read from undefined address {addr}")
        return self.addr_state[addr].vreg

    def _resolve_scalar_read_with_offset(self, addr: int) -> tuple[VReg, int]:
        """Get the VReg and element offset for a scalar read.

        Returns (vreg, offset) where offset is the element index within the vreg.
        For scalar vregs, offset is always 0.
        For vector vregs, offset is the element index (0-7).
        """
        if addr not in self.addr_state:
            raise ValueError(f"Read from undefined address {addr}")
        state = self.addr_state[addr]
        return (state.vreg, state.element_offset)

    def _try_synthesize_constant(self, target: int) -> tuple[str, int, int] | None:
        """Try to synthesize target constant from existing constants using ALU."""
        existing = list(self.const_vregs.keys())
        
        # Fast path: single operand synthesis
        if 0 in existing:
            if target == 1:
                return ('==', 0, 0)
            # Powers of 2 via left shift
            if target > 0 and (target & (target - 1)) == 0:
                shift = target.bit_length() - 1
                if shift < 32 and shift in existing:
                    return ('<<', 1 if 1 in existing else 0, shift)
        
        if len(existing) < 2:
            return None
        
        MOD = 2**32
        
        # Prioritize cheap operations and common patterns
        for src1 in existing:
            for src2 in existing:
                # XOR (cheapest)
                if (src1 ^ src2) == target:
                    return ('^', src1, src2)
                # Addition/subtraction
                if (src1 + src2) % MOD == target:
                    return ('+', src1, src2)
                if (src1 - src2) % MOD == target:
                    return ('-', src1, src2)
                # Shifts (only for small shift amounts)
                if src2 < 8:  # Limit to reasonable shifts
                    if (src1 << src2) % MOD == target:
                        return ('<<', src1, src2)
                    if (src1 >> src2) == target:
                        return ('>>', src1, src2)
        
        return None

    def _resolve_vector_read(self, base: int) -> list[VReg]:
        """Resolve a vector read, returning VRegs covering the range in order."""
        # Special case: reading from zero vector
        if base == 0 and self.zero_vector_vreg is not None:
            # Check if all elements are from zero vector
            all_zero = True
            for i in range(VLEN):
                if base + i in self.addr_state:
                    state = self.addr_state[base + i]
                    if state.vreg != self.zero_vector_vreg:
                        all_zero = False
                        break
                else:
                    all_zero = False
                    break
            if all_zero:
                return [self.zero_vector_vreg]
        
        vregs: list[VReg] = []
        seen: set[int] = set()
        for i in range(VLEN):
            addr = base + i
            if addr not in self.addr_state:
                raise ValueError(f"Read from undefined address {addr}")
            vreg = self.addr_state[addr].vreg
            if vreg.id not in seen:
                seen.add(vreg.id)
                vregs.append(vreg)
        return vregs

    def convert(self, instructions: list[tuple[str, tuple]], debug: bool = False) -> list[IRNode]:
        """Convert physical instructions to IR with virtual registers."""
        ir_nodes = []
        for engine, args in instructions:
            node = self._convert_instruction(engine, args)
            if node is not None:  # Filter eliminated instructions
                ir_nodes.append(node)

        if debug:
            self._dump(ir_nodes)

        return ir_nodes

    def _dump(self, ir_nodes: list[IRNode]) -> None:
        """Write SSA form to debug file."""
        IR_DUMP_DIR.mkdir(exist_ok=True)
        with open(IR_DUMP_DIR / "01_ssa_form.txt", "w") as f:
            f.write(f"# SSA Form: {len(ir_nodes)} instructions\n")
            f.write(f"# Optimizations: {self.optimization_stats}\n")
            if self.zero_vector_vreg:
                f.write(f"# Zero vector: v{self.zero_vector_vreg.id}\n")
            f.write("\n")
            for i, node in enumerate(ir_nodes):
                dest = f"v{node.dest.id}" if node.dest else "None"
                uses = ", ".join(f"v{v.id}" for v in node.uses)
                f.write(f"[{i:3d}] {node.engine}.{node.op:12s} {dest:6s} <- {node.original_args} (uses: [{uses}])\n")

    def _convert_instruction(self, engine: str, args: tuple) -> IRNode:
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

    def _convert_alu(self, args: tuple) -> IRNode | None:
        """ALU format: (op, dest, src1, src2)"""
        op, dest_addr, src1_addr, src2_addr = args

        src1_vreg, src1_offset = self._resolve_scalar_read_with_offset(src1_addr)
        src2_vreg, src2_offset = self._resolve_scalar_read_with_offset(src2_addr)
        
        src1_val = self.vreg_values.get(src1_vreg.id)
        src2_val = self.vreg_values.get(src2_vreg.id)
        
        # Identity elimination: X + 0, X ^ 0, X >> 0, X << 0 → forward to X
        if op in ('+', '^') and src2_val == 0:
            self._record_scalar_write(dest_addr, src1_vreg, src1_offset)
            self.optimization_stats['identity_ops_eliminated'] += 1
            return None
        if op in ('+', '^') and src1_val == 0:
            self._record_scalar_write(dest_addr, src2_vreg, src2_offset)
            self.optimization_stats['identity_ops_eliminated'] += 1
            return None
        if op in ('>>', '<<') and src2_val == 0:
            self._record_scalar_write(dest_addr, src1_vreg, src1_offset)
            self.optimization_stats['identity_ops_eliminated'] += 1
            return None

        dest_vreg = self._new_vreg(is_vector=False)
        self._record_scalar_write(dest_addr, dest_vreg)

        uses = [src1_vreg] if src1_vreg.id == src2_vreg.id else [src1_vreg, src2_vreg]

        return IRNode(
            engine="alu",
            op=op,
            dest=dest_vreg,
            operand_vregs={2: (src1_vreg, src1_offset), 3: (src2_vreg, src2_offset)},
            original_args=args,
            uses=uses,
        )

    def _convert_valu(self, args: tuple) -> IRNode | None:
        """VALU formats: vbroadcast, multiply_add, binary ops."""
        op = args[0]

        if op == "vbroadcast":
            _, dest_addr, src_addr = args
            src_vreg, src_offset = self._resolve_scalar_read_with_offset(src_addr)
            src_val = self.vreg_values.get(src_vreg.id)
            
            # Zero broadcast: forward to pre-allocated zero vector (eliminated)
            if src_val == 0:
                self._record_vector_write(dest_addr, self.zero_vector_vreg)
                self.optimization_stats['zero_consts_deduplicated'] += 1
                return None  # Eliminated - use pre-allocated zero vector
            
            # One broadcast: vbroadcast(1) → valu.== (zero_vector == zero_vector = all 1s)
            if src_val == 1:
                dest_vreg = self._new_vreg(is_vector=True)
                self._record_vector_write(dest_addr, dest_vreg)
                self.optimization_stats['one_broadcasts_optimized'] += 1
                return IRNode(
                    engine="valu",
                    op="==",
                    dest=dest_vreg,
                    operand_vregs={
                        2: [self.zero_vector_vreg],
                        3: [self.zero_vector_vreg],
                    },
                    original_args=('==', dest_addr, 0, 0),  # Rewritten args
                    uses=[self.zero_vector_vreg],
                )
            
            dest_vreg = self._new_vreg(is_vector=True)
            self._record_vector_write(dest_addr, dest_vreg)

            return IRNode(
                engine="valu",
                op=op,
                dest=dest_vreg,
                operand_vregs={2: (src_vreg, src_offset)},  # Store (vreg, offset) tuple
                original_args=args,
                uses=[src_vreg],
            )

        elif op == "multiply_add":
            _, dest_addr, a_addr, b_addr, c_addr = args

            a_vregs = self._resolve_vector_read(a_addr)
            b_vregs = self._resolve_vector_read(b_addr)
            c_vregs = self._resolve_vector_read(c_addr)

            dest_vreg = self._new_vreg(is_vector=True)
            self._record_vector_write(dest_addr, dest_vreg)

            uses = self._unique_vregs(a_vregs + b_vregs + c_vregs)

            return IRNode(
                engine="valu",
                op=op,
                dest=dest_vreg,
                operand_vregs={
                    2: a_vregs,  # Always list for vector operands
                    3: b_vregs,
                    4: c_vregs,
                },
                original_args=args,
                uses=uses,
            )

        else:
            # Binary vector ops: (op, dest, src1, src2)
            _, dest_addr, src1_addr, src2_addr = args

            src1_vregs = self._resolve_vector_read(src1_addr)
            src2_vregs = self._resolve_vector_read(src2_addr)
            
            # Vector identity elimination: X + zero_vector, X ^ zero_vector → forward to X
            if op in ('+', '^') and self.zero_vector_vreg is not None:
                if len(src2_vregs) == 1 and src2_vregs[0] == self.zero_vector_vreg:
                    self._record_vector_write(dest_addr, src1_vregs[0] if len(src1_vregs) == 1 else self._new_vreg(is_vector=True))
                    if len(src1_vregs) == 1:
                        self.optimization_stats['identity_ops_eliminated'] += 1
                        return None
                if len(src1_vregs) == 1 and src1_vregs[0] == self.zero_vector_vreg:
                    self._record_vector_write(dest_addr, src2_vregs[0] if len(src2_vregs) == 1 else self._new_vreg(is_vector=True))
                    if len(src2_vregs) == 1:
                        self.optimization_stats['identity_ops_eliminated'] += 1
                        return None

            dest_vreg = self._new_vreg(is_vector=True)
            self._record_vector_write(dest_addr, dest_vreg)

            uses = self._unique_vregs(src1_vregs + src2_vregs)

            return IRNode(
                engine="valu",
                op=op,
                dest=dest_vreg,
                operand_vregs={
                    2: src1_vregs,  # Always list for vector operands
                    3: src2_vregs,
                },
                original_args=args,
                uses=uses,
            )

    def _convert_load(self, args: tuple) -> IRNode:
        """Load formats: load, vload, const."""
        op = args[0]

        if op == "load":
            _, dest_addr, addr_addr = args
            addr_vreg, addr_offset = self._resolve_scalar_read_with_offset(addr_addr)
            dest_vreg = self._new_vreg(is_vector=False)
            self._record_scalar_write(dest_addr, dest_vreg)

            return IRNode(
                engine="load",
                op=op,
                dest=dest_vreg,
                operand_vregs={2: (addr_vreg, addr_offset)},  # Store (vreg, offset) tuple
                original_args=args,
                uses=[addr_vreg],
            )

        elif op == "vload":
            _, dest_addr, addr_addr = args
            addr_vreg, addr_offset = self._resolve_scalar_read_with_offset(addr_addr)
            dest_vreg = self._new_vreg(is_vector=True)
            self._record_vector_write(dest_addr, dest_vreg)

            return IRNode(
                engine="load",
                op=op,
                dest=dest_vreg,
                operand_vregs={2: (addr_vreg, addr_offset)},
                original_args=args,
                uses=[addr_vreg],
            )

        elif op == "const":
            _, dest_addr, value = args
            
            # Deduplicate all constants (not just zero)
            if value in self.const_vregs:
                existing_vreg = self.const_vregs[value]
                self._record_scalar_write(dest_addr, existing_vreg)
                self.optimization_stats['zero_consts_deduplicated'] += 1
                return None  # Eliminated
            
            # Try ALU synthesis from existing constants BEFORE adding to const_vregs
            synthesis = self._try_synthesize_constant(value)
            
            dest_vreg = self._new_vreg(is_vector=False)
            self._record_scalar_write(dest_addr, dest_vreg)
            self.vreg_values[dest_vreg.id] = value
            self.const_vregs[value] = dest_vreg

            if synthesis is not None:
                alu_op, src1_val, src2_val = synthesis
                src1_vreg = self.const_vregs[src1_val]
                src2_vreg = self.const_vregs[src2_val]
                
                if 'constants_synthesized' not in self.optimization_stats:
                    self.optimization_stats['constants_synthesized'] = 0
                self.optimization_stats['constants_synthesized'] += 1
                
                uses = [src1_vreg, src2_vreg] if src1_vreg != src2_vreg else [src1_vreg]
                
                return IRNode(
                    engine="alu",
                    op=alu_op,
                    dest=dest_vreg,
                    operand_vregs={2: (src1_vreg, 0), 3: (src2_vreg, 0)},
                    original_args=(alu_op, dest_addr, src1_val, src2_val),
                    uses=uses,
                    is_constant=True,
                    constant_value=value,
                )

            # Use pseudo-engine "const" - scheduler will pick load.const or flow.add_imm
            return IRNode(
                engine="const",  # Pseudo-engine, scheduler decides actual encoding
                op="materialize",
                dest=dest_vreg,
                operand_vregs={2: (self.zero_scalar_vreg, 0)},  # For flow.add_imm fallback
                original_args=("const", dest_addr, value),
                uses=[self.zero_scalar_vreg],
                is_constant=True,
                constant_value=value,
            )

        elif op == "load_offset":
            # Note: This instruction isn't used in the current kernel
            _, dest_addr, addr_addr, offset = args
            addr_vreg, addr_offset = self._resolve_scalar_read_with_offset(addr_addr + offset)
            actual_dest = dest_addr + offset
            dest_vreg = self._new_vreg(is_vector=False)
            self._record_scalar_write(actual_dest, dest_vreg)

            return IRNode(
                engine="load",
                op=op,
                dest=dest_vreg,
                operand_vregs={2: (addr_vreg, addr_offset)},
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
            addr_vreg, addr_offset = self._resolve_scalar_read_with_offset(addr_addr)
            src_vreg, src_offset = self._resolve_scalar_read_with_offset(src_addr)
            uses = [addr_vreg] if addr_vreg.id == src_vreg.id else [addr_vreg, src_vreg]

            return IRNode(
                engine="store",
                op=op,
                dest=None,
                operand_vregs={1: (addr_vreg, addr_offset), 2: (src_vreg, src_offset)},
                original_args=args,
                uses=uses,
            )

        elif op == "vstore":
            _, addr_addr, src_addr = args
            addr_vreg, addr_offset = self._resolve_scalar_read_with_offset(addr_addr)
            src_vregs = self._resolve_vector_read(src_addr)
            uses = self._unique_vregs([addr_vreg] + src_vregs)

            return IRNode(
                engine="store",
                op=op,
                dest=None,
                operand_vregs={
                    1: (addr_vreg, addr_offset),
                    2: src_vregs,  # Always list for vector operands
                },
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
            cond_vreg, cond_offset = self._resolve_scalar_read_with_offset(cond_addr)
            a_vreg, a_offset = self._resolve_scalar_read_with_offset(a_addr)
            b_vreg, b_offset = self._resolve_scalar_read_with_offset(b_addr)
            dest_vreg = self._new_vreg(is_vector=False)
            self._record_scalar_write(dest_addr, dest_vreg)

            uses = self._unique_vregs([cond_vreg, a_vreg, b_vreg])

            return IRNode(
                engine="flow",
                op=op,
                dest=dest_vreg,
                operand_vregs={2: (cond_vreg, cond_offset), 3: (a_vreg, a_offset), 4: (b_vreg, b_offset)},
                original_args=args,
                uses=uses,
            )

        elif op == "vselect":
            _, dest_addr, cond_addr, a_addr, b_addr = args
            cond_vregs = self._resolve_vector_read(cond_addr)
            a_vregs = self._resolve_vector_read(a_addr)
            b_vregs = self._resolve_vector_read(b_addr)
            dest_vreg = self._new_vreg(is_vector=True)
            self._record_vector_write(dest_addr, dest_vreg)

            uses = self._unique_vregs(cond_vregs + a_vregs + b_vregs)

            return IRNode(
                engine="flow",
                op=op,
                dest=dest_vreg,
                operand_vregs={
                    2: cond_vregs,  # Always list for vector operands
                    3: a_vregs,
                    4: b_vregs,
                },
                original_args=args,
                uses=uses,
            )

        elif op == "add_imm":
            _, dest_addr, a_addr, imm = args
            a_vreg, a_offset = self._resolve_scalar_read_with_offset(a_addr)
            dest_vreg = self._new_vreg(is_vector=False)
            self._record_scalar_write(dest_addr, dest_vreg)

            return IRNode(
                engine="flow",
                op=op,
                dest=dest_vreg,
                operand_vregs={2: (a_vreg, a_offset)},  # position 3 is immediate
                original_args=args,
                uses=[a_vreg],
            )

        elif op == "trace_write":
            _, val_addr = args
            val_vreg, val_offset = self._resolve_scalar_read_with_offset(val_addr)

            return IRNode(
                engine="flow",
                op=op,
                dest=None,
                operand_vregs={1: (val_vreg, val_offset)},
                original_args=args,
                uses=[val_vreg],
            )

        elif op == "pause":
            return IRNode(
                engine="flow",
                op=op,
                dest=None,
                operand_vregs={},
                original_args=args,
                uses=[],
            )

        elif op == "coreid":
            _, dest_addr = args
            dest_vreg = self._new_vreg(is_vector=False)
            self._record_scalar_write(dest_addr, dest_vreg)

            return IRNode(
                engine="flow",
                op=op,
                dest=dest_vreg,
                operand_vregs={},
                original_args=args,
                uses=[],
            )

        else:
            raise NotImplementedError(f"Unknown flow op {op}")

    def _unique_vregs(self, vregs: list[VReg]) -> list[VReg]:
        """Return unique VRegs preserving first occurrence order."""
        if len(vregs) <= 1:
            return vregs
        seen: set[int] = set()
        result: list[VReg] = []
        for vreg in vregs:
            if vreg.id not in seen:
                seen.add(vreg.id)
                result.append(vreg)
        return result
