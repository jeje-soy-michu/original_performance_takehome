"""Unit tests for SSA Converter."""

import unittest
from ssa_converter import SSAConverter
from compiler_types import VReg, IRNode
from problem import VLEN


class TestSSAConverterBasic(unittest.TestCase):
    """Basic tests for SSAConverter initialization and VReg creation."""

    def test_init(self):
        """Test SSAConverter initializes with empty state."""
        converter = SSAConverter()
        self.assertEqual(converter.vreg_counter, 0)
        self.assertEqual(converter.addr_state, {})

    def test_new_vreg_increments_counter(self):
        """Test _new_vreg creates unique IDs."""
        converter = SSAConverter()
        v0 = converter._new_vreg()
        v1 = converter._new_vreg()
        v2 = converter._new_vreg()
        self.assertEqual(v0.id, 0)
        self.assertEqual(v1.id, 1)
        self.assertEqual(v2.id, 2)

    def test_new_vreg_with_attributes(self):
        """Test _new_vreg preserves attributes."""
        converter = SSAConverter()
        v = converter._new_vreg(is_vector=True, physical_base=100)
        self.assertTrue(v.is_vector)
        self.assertEqual(v.physical_base, 100)


class TestSSAConverterScalarWriteRead(unittest.TestCase):
    """Tests for scalar write/read chains."""

    def test_scalar_write_read_chain(self):
        """Test simple scalar write followed by read."""
        converter = SSAConverter()
        # Initialize addresses 1, 2, and 100 (store addr) with const
        instructions = [
            ("load", ("const", 1, 10)),
            ("load", ("const", 2, 20)),
            ("load", ("const", 100, 0)),  # Initialize store address
            ("alu", ("+", 10, 1, 2)),
            ("store", ("store", 100, 10)),
        ]
        ir_nodes = converter.convert(instructions)

        self.assertEqual(len(ir_nodes), 5)

        # First const creates v0
        self.assertEqual(ir_nodes[0].dest.id, 0)
        self.assertEqual(ir_nodes[0].op, "const")

        # Second const creates v1
        self.assertEqual(ir_nodes[1].dest.id, 1)

        # Third const creates v2 (store address)
        self.assertEqual(ir_nodes[2].dest.id, 2)

        # ALU reads v0 and v1, creates v3
        self.assertEqual(ir_nodes[3].dest.id, 3)
        self.assertEqual(len(ir_nodes[3].uses), 2)
        self.assertIn(ir_nodes[0].dest, ir_nodes[3].uses)
        self.assertIn(ir_nodes[1].dest, ir_nodes[3].uses)

        # Store reads v2 (addr) and v3 (src)
        self.assertIsNone(ir_nodes[4].dest)
        self.assertIn(ir_nodes[3].dest, ir_nodes[4].uses)

    def test_multiple_writes_same_address(self):
        """Test SSA renaming for multiple writes to same address."""
        converter = SSAConverter()
        instructions = [
            ("load", ("const", 1, 5)),
            ("load", ("const", 2, 10)),
            ("load", ("const", 10, 0)),  # First write to addr 10
            ("load", ("const", 100, 0)),  # Initialize store address
            ("alu", ("+", 10, 1, 2)),    # Second write to addr 10 (SSA rename)
            ("store", ("store", 100, 10)),
        ]
        ir_nodes = converter.convert(instructions)

        # const to addr 10 creates v2
        self.assertEqual(ir_nodes[2].dest.id, 2)
        self.assertEqual(ir_nodes[2].dest.physical_base, 10)

        # const to addr 100 creates v3
        self.assertEqual(ir_nodes[3].dest.id, 3)

        # ALU to addr 10 creates v4 (new VReg, SSA rename)
        self.assertEqual(ir_nodes[4].dest.id, 4)
        self.assertEqual(ir_nodes[4].dest.physical_base, 10)

        # Store reads v4 (the latest value at addr 10)
        self.assertIn(ir_nodes[4].dest, ir_nodes[5].uses)


class TestSSAConverterVectorWriteRead(unittest.TestCase):
    """Tests for vector write/read chains."""

    def test_vector_write_read_chain(self):
        """Test vector write followed by vector read."""
        converter = SSAConverter()
        # Initialize vector addresses
        for i in range(VLEN):
            converter._record_scalar_write(i, converter._new_vreg(physical_base=i))
            converter._record_scalar_write(8 + i, converter._new_vreg(physical_base=8 + i))
        # Initialize store address
        converter._record_scalar_write(100, converter._new_vreg(physical_base=100))

        instructions = [
            ("valu", ("+", 20, 0, 8)),  # Vector add
            ("store", ("vstore", 100, 20)),
        ]
        ir_nodes = converter.convert(instructions)

        self.assertEqual(len(ir_nodes), 2)

        # VALU creates vector VReg
        self.assertTrue(ir_nodes[0].dest.is_vector)
        self.assertEqual(ir_nodes[0].dest.physical_base, 20)

        # vstore reads the vector
        self.assertIn(ir_nodes[0].dest, ir_nodes[1].uses)

    def test_vbroadcast(self):
        """Test vbroadcast: scalar read, vector write."""
        converter = SSAConverter()
        # Initialize scalar source
        converter._record_scalar_write(5, converter._new_vreg(physical_base=5))

        instructions = [
            ("valu", ("vbroadcast", 10, 5)),
        ]
        ir_nodes = converter.convert(instructions)

        self.assertEqual(len(ir_nodes), 1)
        node = ir_nodes[0]

        # Dest is vector
        self.assertTrue(node.dest.is_vector)
        self.assertEqual(node.dest.physical_base, 10)

        # Uses scalar source
        self.assertEqual(len(node.uses), 1)
        self.assertFalse(node.uses[0].is_vector)


class TestSSAConverterVloadScalarReads(unittest.TestCase):
    """Tests for vload followed by scalar reads."""

    def test_vload_then_scalar_reads(self):
        """Test vload followed by scalar reads of individual elements."""
        converter = SSAConverter()
        # Initialize address register
        converter._record_scalar_write(5, converter._new_vreg(physical_base=5))

        instructions = [
            ("load", ("vload", 20, 5)),  # Writes to 20-27
            ("load", ("const", 30, 0)),  # Dummy to read from
            ("alu", ("+", 40, 22, 30)),  # Read element 2 of vector
            ("alu", ("+", 41, 25, 30)),  # Read element 5 of vector
        ]
        ir_nodes = converter.convert(instructions)

        # vload creates vector VReg
        vload_vreg = ir_nodes[0].dest
        self.assertTrue(vload_vreg.is_vector)
        self.assertEqual(vload_vreg.physical_base, 20)

        # ALU at addr 22 should read from vload_vreg (element 2)
        self.assertIn(vload_vreg, ir_nodes[2].uses)

        # ALU at addr 25 should read from vload_vreg (element 5)
        self.assertIn(vload_vreg, ir_nodes[3].uses)


class TestSSAConverterScalarLoadsValu(unittest.TestCase):
    """Tests for scalar loads followed by valu."""

    def test_scalar_loads_then_valu(self):
        """Test multiple scalar loads to contiguous addresses, then vector op."""
        converter = SSAConverter()

        # Initialize with scalar loads to addresses 40-47
        instructions = []
        for i in range(VLEN):
            instructions.append(("load", ("const", 40 + i, i * 10)))

        # Also initialize addresses 48-55
        for i in range(VLEN):
            instructions.append(("load", ("const", 48 + i, i * 20)))

        # Initialize store address
        instructions.append(("load", ("const", 100, 0)))

        # Vector operation reads from 40-47 and 48-55
        instructions.append(("valu", ("+", 60, 40, 48)))
        instructions.append(("store", ("vstore", 100, 60)))

        ir_nodes = converter.convert(instructions)

        # The valu should have uses from all 16 scalar loads
        valu_node = ir_nodes[17]  # After 16 const loads + 1 store addr
        self.assertEqual(valu_node.op, "+")
        self.assertTrue(valu_node.dest.is_vector)

        # Should have 16 unique uses (8 from each source vector)
        self.assertEqual(len(valu_node.uses), 16)


class TestSSAConverterPartialVectorOverwrite(unittest.TestCase):
    """Tests for partial vector overwrite scenarios."""

    def test_partial_vector_overwrite(self):
        """Test vector write, scalar overwrite of one element, vector read."""
        converter = SSAConverter()

        # Initialize source vectors
        for i in range(VLEN):
            converter._record_scalar_write(i, converter._new_vreg(physical_base=i))
            converter._record_scalar_write(8 + i, converter._new_vreg(physical_base=8 + i))
        # Initialize store address
        converter._record_scalar_write(100, converter._new_vreg(physical_base=100))

        instructions = [
            ("valu", ("+", 60, 0, 8)),   # Write to 60-67
            ("load", ("const", 1, 99)),  # Initialize addr 1 for ALU
            ("load", ("const", 2, 1)),   # Initialize addr 2 for ALU
            ("alu", ("+", 63, 1, 2)),    # Overwrite just addr 63
            ("store", ("vstore", 100, 60)),  # Read 60-67
        ]
        ir_nodes = converter.convert(instructions)

        # valu creates vector VReg for 60-67
        valu_vreg = ir_nodes[0].dest
        self.assertTrue(valu_vreg.is_vector)

        # ALU creates scalar VReg for addr 63
        alu_vreg = ir_nodes[3].dest
        self.assertFalse(alu_vreg.is_vector)
        self.assertEqual(alu_vreg.physical_base, 63)

        # vstore should read from BOTH valu_vreg (elements 0-2, 4-7) and alu_vreg (element 3)
        vstore_node = ir_nodes[4]
        self.assertIn(valu_vreg, vstore_node.uses)
        self.assertIn(alu_vreg, vstore_node.uses)


class TestSSAConverterFlowInstructions(unittest.TestCase):
    """Tests for flow instruction conversion."""

    def test_select(self):
        """Test scalar select conversion."""
        converter = SSAConverter()
        # Initialize condition and operands
        converter._record_scalar_write(10, converter._new_vreg(physical_base=10))
        converter._record_scalar_write(20, converter._new_vreg(physical_base=20))
        converter._record_scalar_write(30, converter._new_vreg(physical_base=30))

        instructions = [
            ("flow", ("select", 40, 10, 20, 30)),
        ]
        ir_nodes = converter.convert(instructions)

        node = ir_nodes[0]
        self.assertEqual(node.op, "select")
        self.assertFalse(node.dest.is_vector)
        self.assertEqual(len(node.uses), 3)

    def test_vselect(self):
        """Test vector select conversion."""
        converter = SSAConverter()
        # Initialize vector operands
        for base in [10, 20, 30]:
            for i in range(VLEN):
                converter._record_scalar_write(base + i, converter._new_vreg(physical_base=base + i))

        instructions = [
            ("flow", ("vselect", 40, 10, 20, 30)),
        ]
        ir_nodes = converter.convert(instructions)

        node = ir_nodes[0]
        self.assertEqual(node.op, "vselect")
        self.assertTrue(node.dest.is_vector)
        # Should have uses from all three vector sources
        self.assertEqual(len(node.uses), 24)  # 8 * 3

    def test_add_imm(self):
        """Test add_imm conversion."""
        converter = SSAConverter()
        converter._record_scalar_write(5, converter._new_vreg(physical_base=5))

        instructions = [
            ("flow", ("add_imm", 10, 5, 42)),
        ]
        ir_nodes = converter.convert(instructions)

        node = ir_nodes[0]
        self.assertEqual(node.op, "add_imm")
        self.assertFalse(node.dest.is_vector)
        self.assertEqual(len(node.uses), 1)

    def test_trace_write(self):
        """Test trace_write conversion."""
        converter = SSAConverter()
        converter._record_scalar_write(10, converter._new_vreg(physical_base=10))

        instructions = [
            ("flow", ("trace_write", 10)),
        ]
        ir_nodes = converter.convert(instructions)

        node = ir_nodes[0]
        self.assertEqual(node.op, "trace_write")
        self.assertIsNone(node.dest)
        self.assertEqual(len(node.uses), 1)
        self.assertTrue(node.has_side_effect())

    def test_coreid(self):
        """Test coreid conversion."""
        converter = SSAConverter()

        instructions = [
            ("flow", ("coreid", 10)),
        ]
        ir_nodes = converter.convert(instructions)

        node = ir_nodes[0]
        self.assertEqual(node.op, "coreid")
        self.assertFalse(node.dest.is_vector)
        self.assertEqual(len(node.uses), 0)

    def test_pause(self):
        """Test pause instruction conversion."""
        converter = SSAConverter()

        instructions = [
            ("flow", ("pause",)),
        ]
        ir_nodes = converter.convert(instructions)

        self.assertEqual(len(ir_nodes), 1)
        node = ir_nodes[0]
        self.assertEqual(node.op, "pause")
        self.assertIsNone(node.dest)
        self.assertEqual(len(node.uses), 0)
        # pause has no side effects (it's just a yield point)
        self.assertFalse(node.has_side_effect())


class TestSSAConverterLoadInstructions(unittest.TestCase):
    """Tests for load instruction conversion."""

    def test_load(self):
        """Test scalar load conversion."""
        converter = SSAConverter()
        converter._record_scalar_write(100, converter._new_vreg(physical_base=100))

        instructions = [
            ("load", ("load", 10, 100)),
        ]
        ir_nodes = converter.convert(instructions)

        node = ir_nodes[0]
        self.assertEqual(node.op, "load")
        self.assertFalse(node.dest.is_vector)
        self.assertEqual(len(node.uses), 1)

    def test_const(self):
        """Test const load conversion."""
        converter = SSAConverter()

        instructions = [
            ("load", ("const", 10, 42)),
        ]
        ir_nodes = converter.convert(instructions)

        node = ir_nodes[0]
        self.assertEqual(node.op, "const")
        self.assertFalse(node.dest.is_vector)
        self.assertEqual(len(node.uses), 0)  # No VReg uses for const

    def test_vload(self):
        """Test vector load conversion."""
        converter = SSAConverter()
        converter._record_scalar_write(100, converter._new_vreg(physical_base=100))

        instructions = [
            ("load", ("vload", 10, 100)),
        ]
        ir_nodes = converter.convert(instructions)

        node = ir_nodes[0]
        self.assertEqual(node.op, "vload")
        self.assertTrue(node.dest.is_vector)
        self.assertEqual(len(node.uses), 1)  # Address register


class TestSSAConverterStoreInstructions(unittest.TestCase):
    """Tests for store instruction conversion."""

    def test_store(self):
        """Test scalar store conversion."""
        converter = SSAConverter()
        converter._record_scalar_write(100, converter._new_vreg(physical_base=100))
        converter._record_scalar_write(10, converter._new_vreg(physical_base=10))

        instructions = [
            ("store", ("store", 100, 10)),
        ]
        ir_nodes = converter.convert(instructions)

        node = ir_nodes[0]
        self.assertEqual(node.op, "store")
        self.assertIsNone(node.dest)
        self.assertEqual(len(node.uses), 2)  # addr and src
        self.assertTrue(node.has_side_effect())

    def test_vstore(self):
        """Test vector store conversion."""
        converter = SSAConverter()
        converter._record_scalar_write(100, converter._new_vreg(physical_base=100))
        for i in range(VLEN):
            converter._record_scalar_write(10 + i, converter._new_vreg(physical_base=10 + i))

        instructions = [
            ("store", ("vstore", 100, 10)),
        ]
        ir_nodes = converter.convert(instructions)

        node = ir_nodes[0]
        self.assertEqual(node.op, "vstore")
        self.assertIsNone(node.dest)
        self.assertEqual(len(node.uses), 9)  # 1 addr + 8 src elements
        self.assertTrue(node.has_side_effect())


class TestSSAConverterMultiplyAdd(unittest.TestCase):
    """Tests for multiply_add instruction."""

    def test_multiply_add(self):
        """Test multiply_add conversion."""
        converter = SSAConverter()
        # Initialize three vector sources
        for base in [10, 20, 30]:
            for i in range(VLEN):
                converter._record_scalar_write(base + i, converter._new_vreg(physical_base=base + i))

        instructions = [
            ("valu", ("multiply_add", 50, 10, 20, 30)),
        ]
        ir_nodes = converter.convert(instructions)

        node = ir_nodes[0]
        self.assertEqual(node.op, "multiply_add")
        self.assertTrue(node.dest.is_vector)
        self.assertEqual(node.dest.physical_base, 50)
        # Should have uses from all three vector sources
        self.assertEqual(len(node.uses), 24)  # 8 * 3


class TestSSAConverterErrors(unittest.TestCase):
    """Tests for error handling."""

    def test_read_undefined_address(self):
        """Test error when reading from undefined address."""
        converter = SSAConverter()

        instructions = [
            ("alu", ("+", 10, 1, 2)),  # Reads from undefined 1 and 2
        ]
        with self.assertRaises(ValueError) as ctx:
            converter.convert(instructions)
        self.assertIn("undefined address", str(ctx.exception))

    def test_unknown_engine(self):
        """Test error for unknown engine."""
        converter = SSAConverter()

        instructions = [
            ("unknown", ("op", 1, 2, 3)),
        ]
        with self.assertRaises(NotImplementedError):
            converter.convert(instructions)


if __name__ == "__main__":
    unittest.main()
