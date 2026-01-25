"""Unit tests for SSA/IR data structures."""

import unittest
from compiler_types import VReg, AddressState, IRNode


class TestVReg(unittest.TestCase):
    """Tests for VReg dataclass."""

    def test_vreg_creation(self):
        """Test basic VReg creation with all fields."""
        vreg = VReg(id=0, is_vector=False, physical_base=10)
        self.assertEqual(vreg.id, 0)
        self.assertFalse(vreg.is_vector)
        self.assertEqual(vreg.physical_base, 10)

    def test_vreg_defaults(self):
        """Test VReg default values."""
        vreg = VReg(id=5)
        self.assertEqual(vreg.id, 5)
        self.assertFalse(vreg.is_vector)
        self.assertEqual(vreg.physical_base, 0)

    def test_vreg_vector(self):
        """Test VReg for vector values."""
        vreg = VReg(id=1, is_vector=True, physical_base=20)
        self.assertTrue(vreg.is_vector)

    def test_vreg_hash_by_id(self):
        """Test that VReg hashes by id only."""
        v1 = VReg(id=0, is_vector=False, physical_base=10)
        v2 = VReg(id=0, is_vector=True, physical_base=20)
        self.assertEqual(hash(v1), hash(v2))

    def test_vreg_equality_by_id(self):
        """Test that VReg equality is by id only."""
        v1 = VReg(id=0, is_vector=False, physical_base=10)
        v2 = VReg(id=0, is_vector=True, physical_base=20)
        self.assertEqual(v1, v2)

    def test_vreg_inequality(self):
        """Test that different ids are not equal."""
        v1 = VReg(id=0)
        v2 = VReg(id=1)
        self.assertNotEqual(v1, v2)

    def test_vreg_in_dict(self):
        """Test VReg can be used as dict key."""
        v1 = VReg(id=0)
        v2 = VReg(id=0, is_vector=True)  # Same id, different attrs
        d = {v1: "value1"}
        self.assertEqual(d[v2], "value1")  # Should find by id

    def test_vreg_in_set(self):
        """Test VReg can be used in sets."""
        v1 = VReg(id=0)
        v2 = VReg(id=0, is_vector=True)
        v3 = VReg(id=1)
        s = {v1, v2, v3}
        self.assertEqual(len(s), 2)  # v1 and v2 are same by id


class TestAddressState(unittest.TestCase):
    """Tests for AddressState dataclass."""

    def test_address_state_creation(self):
        """Test basic AddressState creation."""
        vreg = VReg(id=0)
        state = AddressState(vreg=vreg, element_offset=0)
        self.assertEqual(state.vreg, vreg)
        self.assertEqual(state.element_offset, 0)

    def test_address_state_vector_element(self):
        """Test AddressState for vector element."""
        vreg = VReg(id=1, is_vector=True, physical_base=20)
        state = AddressState(vreg=vreg, element_offset=3)
        self.assertEqual(state.element_offset, 3)

    def test_address_state_default_offset(self):
        """Test AddressState default element_offset."""
        vreg = VReg(id=0)
        state = AddressState(vreg=vreg)
        self.assertEqual(state.element_offset, 0)


class TestIRNode(unittest.TestCase):
    """Tests for IRNode dataclass."""

    def test_irnode_alu_creation(self):
        """Test IRNode creation for ALU instruction."""
        dest = VReg(id=0, physical_base=10)
        src1 = VReg(id=1, physical_base=1)
        src2 = VReg(id=2, physical_base=2)
        node = IRNode(
            engine="alu",
            op="+",
            dest=dest,
            operands=[src1, src2],
            original_args=("+", 10, 1, 2),
            uses=[src1, src2],
        )
        self.assertEqual(node.engine, "alu")
        self.assertEqual(node.op, "+")
        self.assertEqual(node.dest, dest)
        self.assertEqual(len(node.operands), 2)
        self.assertEqual(len(node.uses), 2)

    def test_irnode_store_no_dest(self):
        """Test IRNode for store has no dest."""
        src = VReg(id=0)
        node = IRNode(
            engine="store",
            op="store",
            dest=None,
            operands=[src],
            original_args=("store", 100, 10),
            uses=[src],
        )
        self.assertIsNone(node.dest)

    def test_irnode_has_side_effect_store(self):
        """Test store has side effect."""
        node = IRNode(
            engine="store",
            op="store",
            dest=None,
            operands=[],
            original_args=("store", 100, 10),
        )
        self.assertTrue(node.has_side_effect())

    def test_irnode_has_side_effect_vstore(self):
        """Test vstore has side effect."""
        node = IRNode(
            engine="store",
            op="vstore",
            dest=None,
            operands=[],
            original_args=("vstore", 100, 10),
        )
        self.assertTrue(node.has_side_effect())

    def test_irnode_has_side_effect_trace_write(self):
        """Test trace_write has side effect."""
        node = IRNode(
            engine="flow",
            op="trace_write",
            dest=None,
            operands=[],
            original_args=("trace_write", 10),
        )
        self.assertTrue(node.has_side_effect())

    def test_irnode_no_side_effect_alu(self):
        """Test ALU has no side effect."""
        node = IRNode(
            engine="alu",
            op="+",
            dest=VReg(id=0),
            operands=[],
            original_args=("+", 10, 1, 2),
        )
        self.assertFalse(node.has_side_effect())

    def test_irnode_no_side_effect_valu(self):
        """Test VALU has no side effect."""
        node = IRNode(
            engine="valu",
            op="+",
            dest=VReg(id=0, is_vector=True),
            operands=[],
            original_args=("+", 10, 20, 30),
        )
        self.assertFalse(node.has_side_effect())

    def test_irnode_no_side_effect_load(self):
        """Test load has no side effect."""
        node = IRNode(
            engine="load",
            op="load",
            dest=VReg(id=0),
            operands=[],
            original_args=("load", 10, 100),
        )
        self.assertFalse(node.has_side_effect())

    def test_irnode_no_side_effect_select(self):
        """Test select has no side effect."""
        node = IRNode(
            engine="flow",
            op="select",
            dest=VReg(id=0),
            operands=[],
            original_args=("select", 10, 1, 2, 3),
        )
        self.assertFalse(node.has_side_effect())

    def test_irnode_no_side_effect_vselect(self):
        """Test vselect has no side effect."""
        node = IRNode(
            engine="flow",
            op="vselect",
            dest=VReg(id=0, is_vector=True),
            operands=[],
            original_args=("vselect", 10, 20, 30, 40),
        )
        self.assertFalse(node.has_side_effect())

    def test_irnode_no_side_effect_add_imm(self):
        """Test add_imm has no side effect."""
        node = IRNode(
            engine="flow",
            op="add_imm",
            dest=VReg(id=0),
            operands=[],
            original_args=("add_imm", 10, 5, 42),
        )
        self.assertFalse(node.has_side_effect())

    def test_irnode_default_uses(self):
        """Test IRNode default uses is empty list."""
        node = IRNode(
            engine="alu",
            op="+",
            dest=VReg(id=0),
            operands=[],
            original_args=("+", 10, 1, 2),
        )
        self.assertEqual(node.uses, [])


if __name__ == "__main__":
    unittest.main()
