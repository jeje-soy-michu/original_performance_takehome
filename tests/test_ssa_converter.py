"""Unit tests for SSA Converter."""

import unittest
from compiler import SSAConverter, VReg, IRNode
from problem import VLEN


class TestSSAConverterBasic(unittest.TestCase):
    """Basic tests for SSAConverter initialization and VReg creation."""

    def test_init(self):
        """Test SSAConverter initializes with pre-allocated zero VRegs."""
        converter = SSAConverter()
        # v0 = zero scalar, v1 = zero vector (pre-allocated)
        self.assertEqual(converter.vreg_counter, 2)
        # Zero scalar at address 0
        self.assertIn(0, converter.addr_state)
        self.assertIsNotNone(converter.zero_scalar_vreg)
        self.assertIsNotNone(converter.zero_vector_vreg)

    def test_new_vreg_increments_counter(self):
        """Test _new_vreg creates unique IDs after pre-allocated VRegs."""
        converter = SSAConverter()
        # v0, v1 are pre-allocated, so next is v2
        v2 = converter._new_vreg()
        v3 = converter._new_vreg()
        v4 = converter._new_vreg()
        self.assertEqual(v2.id, 2)
        self.assertEqual(v3.id, 3)
        self.assertEqual(v4.id, 4)

    def test_new_vreg_with_attributes(self):
        """Test _new_vreg preserves is_vector attribute."""
        converter = SSAConverter()
        v = converter._new_vreg(is_vector=True)
        self.assertTrue(v.is_vector)


class TestSSAConverterScalarWriteRead(unittest.TestCase):
    """Tests for scalar write/read chains."""

    def test_scalar_write_read_chain(self):
        """Test simple scalar write followed by read."""
        converter = SSAConverter()
        # v0=zero_scalar, v1=zero_vector are pre-allocated
        instructions = [
            ("load", ("const", 1, 10)),
            ("load", ("const", 2, 20)),
            ("load", ("const", 100, 999)),  # Non-zero to avoid elimination
            ("alu", ("+", 10, 1, 2)),
            ("store", ("store", 100, 10)),
        ]
        ir_nodes = converter.convert(instructions)

        self.assertEqual(len(ir_nodes), 5)

        # First const creates v2 (v0, v1 pre-allocated), now as add_imm
        self.assertEqual(ir_nodes[0].dest.id, 2)
        self.assertEqual(ir_nodes[0].op, "add_imm")

        # Second const creates v3
        self.assertEqual(ir_nodes[1].dest.id, 3)

        # Third const creates v4 (store address)
        self.assertEqual(ir_nodes[2].dest.id, 4)

        # ALU reads v2 and v3, creates v5
        self.assertEqual(ir_nodes[3].dest.id, 5)
        self.assertEqual(len(ir_nodes[3].uses), 2)
        self.assertIn(ir_nodes[0].dest, ir_nodes[3].uses)
        self.assertIn(ir_nodes[1].dest, ir_nodes[3].uses)

        # Store reads v4 (addr) and v5 (src)
        self.assertIsNone(ir_nodes[4].dest)
        self.assertIn(ir_nodes[3].dest, ir_nodes[4].uses)

    def test_multiple_writes_same_address(self):
        """Test SSA renaming for multiple writes to same address."""
        converter = SSAConverter()
        # v0, v1 pre-allocated
        instructions = [
            ("load", ("const", 1, 5)),
            ("load", ("const", 2, 10)),
            ("load", ("const", 10, 99)),  # First write to addr 10 (non-zero to avoid dedup)
            ("load", ("const", 100, 200)),  # Initialize store address (non-zero)
            ("alu", ("+", 10, 1, 2)),    # Second write to addr 10 (SSA rename)
            ("store", ("store", 100, 10)),
        ]
        ir_nodes = converter.convert(instructions)

        # const to addr 10 creates v4 (v0,v1 pre-alloc, v2,v3 first two consts)
        self.assertEqual(ir_nodes[2].dest.id, 4)

        # const to addr 100 creates v5
        self.assertEqual(ir_nodes[3].dest.id, 5)

        # ALU to addr 10 creates v6 (new VReg, SSA rename)
        self.assertEqual(ir_nodes[4].dest.id, 6)

        # Store reads v6 (the latest value at addr 10)
        self.assertIn(ir_nodes[4].dest, ir_nodes[5].uses)


class TestSSAConverterVectorWriteRead(unittest.TestCase):
    """Tests for vector write/read chains."""

    def test_vector_write_read_chain(self):
        """Test vector write followed by vector read."""
        converter = SSAConverter()
        # Initialize vector addresses
        for i in range(VLEN):
            converter._record_scalar_write(i, converter._new_vreg())
            converter._record_scalar_write(8 + i, converter._new_vreg())
        # Initialize store address
        converter._record_scalar_write(100, converter._new_vreg())

        instructions = [
            ("valu", ("+", 20, 0, 8)),  # Vector add
            ("store", ("vstore", 100, 20)),
        ]
        ir_nodes = converter.convert(instructions)

        self.assertEqual(len(ir_nodes), 2)

        # VALU creates vector VReg
        self.assertTrue(ir_nodes[0].dest.is_vector)

        # vstore reads the vector
        self.assertIn(ir_nodes[0].dest, ir_nodes[1].uses)

    def test_vbroadcast(self):
        """Test vbroadcast: scalar read, vector write."""
        converter = SSAConverter()
        # Initialize scalar source
        converter._record_scalar_write(5, converter._new_vreg())

        instructions = [
            ("valu", ("vbroadcast", 10, 5)),
        ]
        ir_nodes = converter.convert(instructions)

        self.assertEqual(len(ir_nodes), 1)
        node = ir_nodes[0]

        # Dest is vector
        self.assertTrue(node.dest.is_vector)

        # Uses scalar source
        self.assertEqual(len(node.uses), 1)
        self.assertFalse(node.uses[0].is_vector)


class TestSSAConverterVloadScalarReads(unittest.TestCase):
    """Tests for vload followed by scalar reads."""

    def test_vload_then_scalar_reads(self):
        """Test vload followed by scalar reads of individual elements."""
        converter = SSAConverter()
        # Initialize address register
        converter._record_scalar_write(5, converter._new_vreg())

        instructions = [
            ("load", ("vload", 20, 5)),  # Writes to 20-27
            ("load", ("const", 30, 99)),  # Non-zero to avoid identity elimination
            ("alu", ("+", 40, 22, 30)),  # Read element 2 of vector
            ("alu", ("+", 41, 25, 30)),  # Read element 5 of vector
        ]
        ir_nodes = converter.convert(instructions)

        # vload creates vector VReg
        vload_vreg = ir_nodes[0].dest
        self.assertTrue(vload_vreg.is_vector)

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
        # Use unique values that won't be deduplicated
        instructions = []
        for i in range(VLEN):
            instructions.append(("load", ("const", 40 + i, 1000 + i)))

        # Also initialize addresses 48-55 with different unique values
        for i in range(VLEN):
            instructions.append(("load", ("const", 48 + i, 2000 + i)))

        # Initialize store address (non-zero)
        instructions.append(("load", ("const", 100, 999)))

        # Vector operation reads from 40-47 and 48-55
        instructions.append(("valu", ("+", 60, 40, 48)))
        instructions.append(("store", ("vstore", 100, 60)))

        ir_nodes = converter.convert(instructions)

        # The valu should have uses from all 16 scalar loads
        # 16 const loads + 1 store addr = 17 nodes, valu is at index 17
        valu_node = ir_nodes[17]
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
            converter._record_scalar_write(i, converter._new_vreg())
            converter._record_scalar_write(8 + i, converter._new_vreg())
        # Initialize store address
        converter._record_scalar_write(100, converter._new_vreg())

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
        converter._record_scalar_write(10, converter._new_vreg())
        converter._record_scalar_write(20, converter._new_vreg())
        converter._record_scalar_write(30, converter._new_vreg())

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
                converter._record_scalar_write(base + i, converter._new_vreg())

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
        converter._record_scalar_write(5, converter._new_vreg())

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
        converter._record_scalar_write(10, converter._new_vreg())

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
        converter._record_scalar_write(100, converter._new_vreg())

        instructions = [
            ("load", ("load", 10, 100)),
        ]
        ir_nodes = converter.convert(instructions)

        node = ir_nodes[0]
        self.assertEqual(node.op, "load")
        self.assertFalse(node.dest.is_vector)
        self.assertEqual(len(node.uses), 1)

    def test_const(self):
        """Test const load conversion - now converted to flow.add_imm."""
        converter = SSAConverter()

        instructions = [
            ("load", ("const", 10, 42)),
        ]
        ir_nodes = converter.convert(instructions)

        node = ir_nodes[0]
        self.assertEqual(node.op, "add_imm")
        self.assertEqual(node.engine, "flow")
        self.assertFalse(node.dest.is_vector)
        self.assertEqual(len(node.uses), 1)  # Uses zero scalar
        self.assertEqual(node.uses[0], converter.zero_scalar_vreg)

    def test_vload(self):
        """Test vector load conversion."""
        converter = SSAConverter()
        converter._record_scalar_write(100, converter._new_vreg())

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
        converter._record_scalar_write(100, converter._new_vreg())
        converter._record_scalar_write(10, converter._new_vreg())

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
        converter._record_scalar_write(100, converter._new_vreg())
        for i in range(VLEN):
            converter._record_scalar_write(10 + i, converter._new_vreg())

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
                converter._record_scalar_write(base + i, converter._new_vreg())

        instructions = [
            ("valu", ("multiply_add", 50, 10, 20, 30)),
        ]
        ir_nodes = converter.convert(instructions)

        node = ir_nodes[0]
        self.assertEqual(node.op, "multiply_add")
        self.assertTrue(node.dest.is_vector)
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


class TestSSAConverterElementOffset(unittest.TestCase):
    """Tests for element offset tracking when reading from vector elements."""

    def test_scalar_read_from_vector_element_stores_offset(self):
        """Test that reading a scalar from a vector element stores the offset in operand_vregs."""
        converter = SSAConverter()
        # Create a vector at addresses 10-17
        vec_vreg = converter._new_vreg(is_vector=True)
        converter._record_vector_write(10, vec_vreg)
        # Initialize another scalar for the second operand
        scalar_vreg = converter._new_vreg(is_vector=False)
        converter._record_scalar_write(100, scalar_vreg)

        # ALU reads from address 13 (element 3 of the vector)
        instructions = [
            ("alu", ("+", 50, 13, 100)),
        ]
        ir_nodes = converter.convert(instructions)

        node = ir_nodes[0]
        # operand_vregs[2] should be (vec_vreg, 3) - element 3
        self.assertIn(2, node.operand_vregs)
        vreg_or_tuple = node.operand_vregs[2]
        self.assertIsInstance(vreg_or_tuple, tuple)
        self.assertEqual(len(vreg_or_tuple), 2)
        self.assertEqual(vreg_or_tuple[0], vec_vreg)
        self.assertEqual(vreg_or_tuple[1], 3)  # Element offset

    def test_vbroadcast_from_vector_element_stores_offset(self):
        """Test that vbroadcast from a vector element stores the offset."""
        converter = SSAConverter()
        # Create a vector at addresses 20-27
        vec_vreg = converter._new_vreg(is_vector=True)
        converter._record_vector_write(20, vec_vreg)

        # vbroadcast reads from address 25 (element 5 of the vector)
        instructions = [
            ("valu", ("vbroadcast", 40, 25)),
        ]
        ir_nodes = converter.convert(instructions)

        node = ir_nodes[0]
        # operand_vregs[2] should be (vec_vreg, 5) - element 5
        self.assertIn(2, node.operand_vregs)
        vreg_or_tuple = node.operand_vregs[2]
        self.assertIsInstance(vreg_or_tuple, tuple)
        self.assertEqual(vreg_or_tuple[0], vec_vreg)
        self.assertEqual(vreg_or_tuple[1], 5)

    def test_load_from_vector_element_stores_offset(self):
        """Test that load from a vector element address stores the offset."""
        converter = SSAConverter()
        # Create a vector at addresses 30-37 (these contain memory addresses)
        vec_vreg = converter._new_vreg(is_vector=True)
        converter._record_vector_write(30, vec_vreg)

        # load reads from address 32 (element 2 of the vector)
        instructions = [
            ("load", ("load", 50, 32)),
        ]
        ir_nodes = converter.convert(instructions)

        node = ir_nodes[0]
        # operand_vregs[2] should be (vec_vreg, 2) - element 2
        self.assertIn(2, node.operand_vregs)
        vreg_or_tuple = node.operand_vregs[2]
        self.assertIsInstance(vreg_or_tuple, tuple)
        self.assertEqual(vreg_or_tuple[0], vec_vreg)
        self.assertEqual(vreg_or_tuple[1], 2)

    def test_vload_from_vector_element_stores_offset(self):
        """Test that vload from a vector element address stores the offset."""
        converter = SSAConverter()
        # Create a vector at addresses 40-47 (these contain memory addresses)
        vec_vreg = converter._new_vreg(is_vector=True)
        converter._record_vector_write(40, vec_vreg)

        # vload reads address from 46 (element 6 of the vector)
        instructions = [
            ("load", ("vload", 60, 46)),
        ]
        ir_nodes = converter.convert(instructions)

        node = ir_nodes[0]
        # operand_vregs[2] should be (vec_vreg, 6) - element 6
        self.assertIn(2, node.operand_vregs)
        vreg_or_tuple = node.operand_vregs[2]
        self.assertIsInstance(vreg_or_tuple, tuple)
        self.assertEqual(vreg_or_tuple[0], vec_vreg)
        self.assertEqual(vreg_or_tuple[1], 6)

    def test_store_from_vector_elements_stores_offsets(self):
        """Test that store from vector elements stores offsets for both operands."""
        converter = SSAConverter()
        # Create vectors for addr and src
        addr_vec = converter._new_vreg(is_vector=True)
        converter._record_vector_write(50, addr_vec)
        src_vec = converter._new_vreg(is_vector=True)
        converter._record_vector_write(60, src_vec)

        # store reads addr from 53 (element 3) and src from 67 (element 7)
        instructions = [
            ("store", ("store", 53, 67)),
        ]
        ir_nodes = converter.convert(instructions)

        node = ir_nodes[0]
        # operand_vregs[1] should be (addr_vec, 3)
        self.assertIn(1, node.operand_vregs)
        addr_tuple = node.operand_vregs[1]
        self.assertIsInstance(addr_tuple, tuple)
        self.assertEqual(addr_tuple[0], addr_vec)
        self.assertEqual(addr_tuple[1], 3)

        # operand_vregs[2] should be (src_vec, 7)
        self.assertIn(2, node.operand_vregs)
        src_tuple = node.operand_vregs[2]
        self.assertIsInstance(src_tuple, tuple)
        self.assertEqual(src_tuple[0], src_vec)
        self.assertEqual(src_tuple[1], 7)

    def test_vstore_addr_from_vector_element_stores_offset(self):
        """Test that vstore addr from vector element stores offset."""
        converter = SSAConverter()
        # Create vector for addr
        addr_vec = converter._new_vreg(is_vector=True)
        converter._record_vector_write(70, addr_vec)
        # Create vector for src
        src_vec = converter._new_vreg(is_vector=True)
        converter._record_vector_write(80, src_vec)

        # vstore reads addr from 74 (element 4)
        instructions = [
            ("store", ("vstore", 74, 80)),
        ]
        ir_nodes = converter.convert(instructions)

        node = ir_nodes[0]
        # operand_vregs[1] should be (addr_vec, 4)
        self.assertIn(1, node.operand_vregs)
        addr_tuple = node.operand_vregs[1]
        self.assertIsInstance(addr_tuple, tuple)
        self.assertEqual(addr_tuple[0], addr_vec)
        self.assertEqual(addr_tuple[1], 4)

    def test_select_from_vector_elements_stores_offsets(self):
        """Test that select from vector elements stores offsets."""
        converter = SSAConverter()
        # Create vectors for cond, a, b
        cond_vec = converter._new_vreg(is_vector=True)
        converter._record_vector_write(90, cond_vec)
        a_vec = converter._new_vreg(is_vector=True)
        converter._record_vector_write(100, a_vec)
        b_vec = converter._new_vreg(is_vector=True)
        converter._record_vector_write(110, b_vec)

        # select reads cond from 91 (elem 1), a from 105 (elem 5), b from 117 (elem 7)
        instructions = [
            ("flow", ("select", 200, 91, 105, 117)),
        ]
        ir_nodes = converter.convert(instructions)

        node = ir_nodes[0]
        # Check all three operands have correct offsets
        cond_tuple = node.operand_vregs[2]
        self.assertEqual(cond_tuple, (cond_vec, 1))

        a_tuple = node.operand_vregs[3]
        self.assertEqual(a_tuple, (a_vec, 5))

        b_tuple = node.operand_vregs[4]
        self.assertEqual(b_tuple, (b_vec, 7))

    def test_add_imm_from_vector_element_stores_offset(self):
        """Test that add_imm from vector element stores offset."""
        converter = SSAConverter()
        vec_vreg = converter._new_vreg(is_vector=True)
        converter._record_vector_write(120, vec_vreg)

        # add_imm reads from 126 (element 6)
        instructions = [
            ("flow", ("add_imm", 200, 126, 42)),
        ]
        ir_nodes = converter.convert(instructions)

        node = ir_nodes[0]
        a_tuple = node.operand_vregs[2]
        self.assertEqual(a_tuple, (vec_vreg, 6))

    def test_trace_write_from_vector_element_stores_offset(self):
        """Test that trace_write from vector element stores offset."""
        converter = SSAConverter()
        vec_vreg = converter._new_vreg(is_vector=True)
        converter._record_vector_write(130, vec_vreg)

        # trace_write reads from 134 (element 4)
        instructions = [
            ("flow", ("trace_write", 134)),
        ]
        ir_nodes = converter.convert(instructions)

        node = ir_nodes[0]
        val_tuple = node.operand_vregs[1]
        self.assertEqual(val_tuple, (vec_vreg, 4))

    def test_scalar_read_has_zero_offset(self):
        """Test that reading from a scalar VReg has offset 0."""
        converter = SSAConverter()
        # Create a scalar at address 10
        scalar_vreg = converter._new_vreg(is_vector=False)
        converter._record_scalar_write(10, scalar_vreg)
        # Create another scalar for second operand
        scalar2_vreg = converter._new_vreg(is_vector=False)
        converter._record_scalar_write(20, scalar2_vreg)

        instructions = [
            ("alu", ("+", 50, 10, 20)),
        ]
        ir_nodes = converter.convert(instructions)

        node = ir_nodes[0]
        # Both operands should have offset 0
        src1_tuple = node.operand_vregs[2]
        self.assertEqual(src1_tuple, (scalar_vreg, 0))

        src2_tuple = node.operand_vregs[3]
        self.assertEqual(src2_tuple, (scalar2_vreg, 0))


class TestSSAConverterScatterLoadPattern(unittest.TestCase):
    """Tests for the scatter load pattern that was causing bugs."""

    def test_scatter_load_pattern(self):
        """Test the scatter load pattern: valu computes addresses, then 8 scalar loads."""
        converter = SSAConverter()

        # Initialize source vectors for the VALU
        src1_vreg = converter._new_vreg(is_vector=True)
        converter._record_vector_write(10, src1_vreg)
        src2_vreg = converter._new_vreg(is_vector=True)
        converter._record_vector_write(20, src2_vreg)

        instructions = [
            # VALU computes addresses at 30-37
            ("valu", ("+", 30, 10, 20)),
            # 8 scalar loads from the computed addresses
            ("load", ("load", 50, 30)),  # Element 0
            ("load", ("load", 51, 31)),  # Element 1
            ("load", ("load", 52, 32)),  # Element 2
            ("load", ("load", 53, 33)),  # Element 3
            ("load", ("load", 54, 34)),  # Element 4
            ("load", ("load", 55, 35)),  # Element 5
            ("load", ("load", 56, 36)),  # Element 6
            ("load", ("load", 57, 37)),  # Element 7
        ]
        ir_nodes = converter.convert(instructions)

        # The VALU creates a vector VReg
        valu_vreg = ir_nodes[0].dest
        self.assertTrue(valu_vreg.is_vector)

        # Each load should reference the VALU vreg with the correct offset
        for i in range(8):
            load_node = ir_nodes[1 + i]
            self.assertEqual(load_node.op, "load")

            # Check the address operand has the correct offset
            addr_tuple = load_node.operand_vregs[2]
            self.assertIsInstance(addr_tuple, tuple)
            self.assertEqual(addr_tuple[0], valu_vreg)
            self.assertEqual(addr_tuple[1], i)  # Offset should be 0, 1, 2, ..., 7

            # Check uses includes the VALU vreg
            self.assertIn(valu_vreg, load_node.uses)
