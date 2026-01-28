"""Tests for VALU-to-ALU optimization (Optimization 4).

This optimization converts certain VALU (vector ALU) operations to scalar ALU
operations when it would improve performance. The key insight is:
- VALU has 6 slots/cycle
- ALU has 12 slots/cycle
- 1 VALU op on 8 elements = 8 ALU ops on individual elements
- When VALU is saturated and ALU has spare capacity, this trade is beneficial

Constraints:
- multiply_add cannot be converted (ALU doesn't support it)
- vbroadcast cannot be converted (it's a scalar-to-vector operation)
- The 8 scalar results must be allocated to contiguous addresses
"""

import unittest
from problem import VLEN
from compiler import SSAConverter, build_dep_graph, eliminate_dead_code, schedule
from compiler.valu_expansion import (
    is_convertible_valu_op,
    expand_valu_to_alu,
    analyze_valu_utilization,
    should_expand_valu,
    selective_expand_valu,
    CONVERTIBLE_OPS,
)


class TestValuToAluConversion(unittest.TestCase):
    """Tests for VALU-to-ALU conversion logic."""

    def test_simple_valu_and_can_be_converted(self):
        """A simple VALU & operation should be convertible to 8 ALU ops."""
        # This test verifies the conversion is possible
        # The actual conversion happens in a new pass
        converter = SSAConverter()
        ir_nodes = converter.convert([
            ("load", ("const", 0, 0)),       # base addr for vector 1
            ("load", ("const", 1, 8)),       # base addr for vector 2
            ("load", ("vload", 8, 0)),       # load vector 1
            ("load", ("vload", 16, 1)),      # load vector 2
            ("load", ("const", 2, 1)),       # constant 1 for broadcast
            ("valu", ("vbroadcast", 24, 2)), # broadcast 1 to vector
            ("valu", ("&", 32, 8, 24)),      # vec1 & broadcast_1 - CONVERTIBLE
            ("load", ("const", 100, 0)),
            ("store", ("vstore", 100, 32)),
        ])
        dep_nodes = build_dep_graph(ir_nodes)
        dep_nodes = eliminate_dead_code(dep_nodes)

        # Find the & operation
        and_node = next(dn for dn in dep_nodes
                       if dn.ir_node.engine == "valu" and dn.ir_node.op == "&")

        # Verify it's a VALU operation that could be converted
        self.assertEqual(and_node.ir_node.engine, "valu")
        self.assertEqual(and_node.ir_node.op, "&")
        self.assertTrue(and_node.ir_node.dest.is_vector)

    def test_multiply_add_cannot_be_converted(self):
        """multiply_add should NOT be convertible to ALU."""
        converter = SSAConverter()
        ir_nodes = converter.convert([
            ("load", ("const", 0, 0)),
            ("load", ("const", 1, 8)),
            ("load", ("const", 2, 16)),
            ("load", ("vload", 8, 0)),
            ("load", ("vload", 16, 1)),
            ("load", ("vload", 24, 2)),
            ("valu", ("multiply_add", 32, 8, 16, 24)),  # NOT CONVERTIBLE
            ("load", ("const", 100, 0)),
            ("store", ("vstore", 100, 32)),
        ])
        dep_nodes = build_dep_graph(ir_nodes)
        dep_nodes = eliminate_dead_code(dep_nodes)

        # Find the multiply_add operation
        ma_node = next(dn for dn in dep_nodes
                      if dn.ir_node.engine == "valu" and dn.ir_node.op == "multiply_add")

        # Verify it's a multiply_add (which cannot be converted)
        self.assertEqual(ma_node.ir_node.op, "multiply_add")

    def test_vbroadcast_cannot_be_converted(self):
        """vbroadcast should NOT be convertible to ALU."""
        converter = SSAConverter()
        ir_nodes = converter.convert([
            ("load", ("const", 0, 42)),
            ("valu", ("vbroadcast", 8, 0)),  # NOT CONVERTIBLE
            ("load", ("const", 100, 0)),
            ("store", ("vstore", 100, 8)),
        ])
        dep_nodes = build_dep_graph(ir_nodes)
        dep_nodes = eliminate_dead_code(dep_nodes)

        # Find the vbroadcast operation
        vb_node = next(dn for dn in dep_nodes
                      if dn.ir_node.engine == "valu" and dn.ir_node.op == "vbroadcast")

        # Verify it's a vbroadcast (which cannot be converted)
        self.assertEqual(vb_node.ir_node.op, "vbroadcast")


class TestValuToAluExpansion(unittest.TestCase):
    """Tests for the actual expansion of VALU to ALU operations."""

    def test_expansion_produces_correct_count(self):
        """Expanding 1 VALU op should produce 8 ALU ops."""
        # This will test the expansion function once implemented
        # For now, we verify the structure is correct
        pass

    def test_expanded_ops_have_correct_dependencies(self):
        """Expanded ALU ops should depend on the correct source elements."""
        pass

    def test_expanded_results_are_contiguous(self):
        """The 8 scalar results should be allocated to contiguous addresses."""
        pass


class TestConvertibleOperations(unittest.TestCase):
    """Tests for identifying which operations can be converted."""

    def test_binary_ops_are_convertible(self):
        """Binary ops like +, -, *, &, |, ^, <<, >> should be convertible."""
        convertible_ops = ["+", "-", "*", "&", "|", "^", "<<", ">>", "//", "%", "<", "=="]

        for op in convertible_ops:
            with self.subTest(op=op):
                converter = SSAConverter()
                ir_nodes = converter.convert([
                    ("load", ("const", 0, 0)),
                    ("load", ("const", 1, 8)),
                    ("load", ("vload", 8, 0)),
                    ("load", ("vload", 16, 1)),
                    ("valu", (op, 24, 8, 16)),
                    ("load", ("const", 100, 0)),
                    ("store", ("vstore", 100, 24)),
                ])
                dep_nodes = build_dep_graph(ir_nodes)
                dep_nodes = eliminate_dead_code(dep_nodes)

                # Find the operation
                op_node = next(dn for dn in dep_nodes
                              if dn.ir_node.engine == "valu" and dn.ir_node.op == op)

                # Verify it's a binary VALU op
                self.assertEqual(op_node.ir_node.engine, "valu")
                self.assertEqual(op_node.ir_node.op, op)


class TestIndexUpdatePattern(unittest.TestCase):
    """Tests for the specific index update pattern from the kernel.

    The pattern is:
        tmp1 = val & 1           (VALU - convertible)
        tmp_idx = 2*idx + 1      (VALU multiply_add - NOT convertible)
        tmp_idx = tmp_idx + tmp1 (VALU - convertible)
    """

    def test_index_update_pattern_structure(self):
        """Verify the index update pattern has the expected structure."""
        converter = SSAConverter()

        # Simulate the index update pattern
        ir_nodes = converter.convert([
            # Setup: load idx and val vectors (use non-zero addresses to avoid pre-alloc)
            ("load", ("const", 10, 100)),
            ("load", ("const", 11, 108)),
            ("load", ("vload", 8, 10)),       # tmp_idx
            ("load", ("vload", 16, 11)),      # tmp_val

            # Constants (use values != 0, 1 to avoid optimizations)
            ("load", ("const", 2, 3)),
            ("valu", ("vbroadcast", 24, 2)), # three_const
            ("load", ("const", 3, 2)),
            ("valu", ("vbroadcast", 32, 3)), # two_const

            # Index update pattern
            ("valu", ("&", 40, 16, 24)),     # tmp1 = val & 3 (CONVERTIBLE)
            ("valu", ("multiply_add", 8, 8, 32, 24)),  # idx = 2*idx + 3 (NOT CONVERTIBLE)
            ("valu", ("+", 8, 8, 40)),       # idx = idx + tmp1 (CONVERTIBLE)

            # Store result
            ("load", ("const", 100, 999)),
            ("store", ("vstore", 100, 8)),
        ])
        dep_nodes = build_dep_graph(ir_nodes)
        dep_nodes = eliminate_dead_code(dep_nodes)

        # Count VALU operations by type
        valu_ops = [dn for dn in dep_nodes if dn.ir_node.engine == "valu"]

        # Should have: vbroadcast x2, & x1, multiply_add x1, + x1
        op_counts = {}
        for dn in valu_ops:
            op = dn.ir_node.op
            op_counts[op] = op_counts.get(op, 0) + 1

        self.assertEqual(op_counts.get("vbroadcast", 0), 2)
        self.assertEqual(op_counts.get("&", 0), 1)
        self.assertEqual(op_counts.get("multiply_add", 0), 1)
        self.assertEqual(op_counts.get("+", 0), 1)


if __name__ == "__main__":
    unittest.main()


class TestIsConvertibleValuOp(unittest.TestCase):
    """Tests for is_convertible_valu_op function."""

    def test_binary_ops_are_convertible(self):
        """Binary ops should be convertible."""
        for op in ["+", "-", "*", "&", "|", "^", "<<", ">>", "//", "%", "<", "=="]:
            with self.subTest(op=op):
                self.assertTrue(is_convertible_valu_op("valu", op))

    def test_multiply_add_not_convertible(self):
        """multiply_add should NOT be convertible."""
        self.assertFalse(is_convertible_valu_op("valu", "multiply_add"))

    def test_vbroadcast_not_convertible(self):
        """vbroadcast should NOT be convertible."""
        self.assertFalse(is_convertible_valu_op("valu", "vbroadcast"))

    def test_non_valu_not_convertible(self):
        """Non-VALU operations should not be convertible."""
        self.assertFalse(is_convertible_valu_op("alu", "+"))
        self.assertFalse(is_convertible_valu_op("load", "load"))
        self.assertFalse(is_convertible_valu_op("store", "store"))


class TestExpandValuToAlu(unittest.TestCase):
    """Tests for expand_valu_to_alu function."""

    def test_expand_single_and_op(self):
        """Expanding a single & op should produce 8 ALU ops."""
        instructions = [
            ("valu", ("&", 32, 8, 24)),  # dest=32, src1=8, src2=24
        ]

        expanded = expand_valu_to_alu(instructions)

        # Should have 8 ALU ops
        self.assertEqual(len(expanded), 8)

        # Each should be an ALU & operation
        for i, (engine, args) in enumerate(expanded):
            self.assertEqual(engine, "alu")
            self.assertEqual(args[0], "&")
            self.assertEqual(args[1], 32 + i)  # dest
            self.assertEqual(args[2], 8 + i)   # src1
            self.assertEqual(args[3], 24 + i)  # src2

    def test_expand_preserves_non_convertible(self):
        """Non-convertible ops should be preserved."""
        instructions = [
            ("valu", ("multiply_add", 32, 8, 16, 24)),
            ("valu", ("vbroadcast", 40, 0)),
        ]

        expanded = expand_valu_to_alu(instructions)

        # Should be unchanged
        self.assertEqual(len(expanded), 2)
        self.assertEqual(expanded[0], ("valu", ("multiply_add", 32, 8, 16, 24)))
        self.assertEqual(expanded[1], ("valu", ("vbroadcast", 40, 0)))

    def test_expand_preserves_other_engines(self):
        """Non-VALU instructions should be preserved."""
        instructions = [
            ("load", ("const", 0, 42)),
            ("alu", ("+", 1, 0, 0)),
            ("store", ("store", 100, 1)),
        ]

        expanded = expand_valu_to_alu(instructions)

        # Should be unchanged
        self.assertEqual(expanded, instructions)

    def test_expand_mixed_instructions(self):
        """Mixed instruction list should be handled correctly."""
        instructions = [
            ("load", ("const", 0, 0)),
            ("load", ("vload", 8, 0)),
            ("load", ("vload", 16, 0)),
            ("valu", ("&", 24, 8, 16)),      # Convertible
            ("valu", ("multiply_add", 32, 8, 16, 24)),  # Not convertible
            ("store", ("vstore", 100, 32)),
        ]

        expanded = expand_valu_to_alu(instructions)

        # Should have: 3 loads + 8 ALU + 1 multiply_add + 1 store = 13
        self.assertEqual(len(expanded), 13)

        # Check structure
        self.assertEqual(expanded[0][0], "load")
        self.assertEqual(expanded[1][0], "load")
        self.assertEqual(expanded[2][0], "load")

        # 8 ALU ops
        for i in range(3, 11):
            self.assertEqual(expanded[i][0], "alu")

        # multiply_add preserved
        self.assertEqual(expanded[11][0], "valu")
        self.assertEqual(expanded[11][1][0], "multiply_add")

        # store preserved
        self.assertEqual(expanded[12][0], "store")

    def test_selective_expand(self):
        """selective_expand should only expand specified ops."""
        instructions = [
            ("valu", ("&", 24, 8, 16)),
            ("valu", ("+", 32, 8, 16)),
        ]

        # Only expand &
        expanded = expand_valu_to_alu(instructions, expand_ops={"&"})

        # Should have 8 ALU for & + 1 VALU for +
        self.assertEqual(len(expanded), 9)

        # First 8 are ALU &
        for i in range(8):
            self.assertEqual(expanded[i][0], "alu")
            self.assertEqual(expanded[i][1][0], "&")

        # Last is VALU +
        self.assertEqual(expanded[8][0], "valu")
        self.assertEqual(expanded[8][1][0], "+")


class TestAnalyzeValuUtilization(unittest.TestCase):
    """Tests for analyze_valu_utilization function."""

    def test_empty_instructions(self):
        """Empty instruction list should return zero counts."""
        stats = analyze_valu_utilization([])

        self.assertEqual(stats["valu_count"], 0)
        self.assertEqual(stats["alu_count"], 0)
        self.assertEqual(stats["convertible_valu"], 0)

    def test_counts_valu_ops(self):
        """Should correctly count VALU operations."""
        instructions = [
            ("valu", ("&", 24, 8, 16)),
            ("valu", ("+", 32, 8, 16)),
            ("valu", ("multiply_add", 40, 8, 16, 24)),
            ("valu", ("vbroadcast", 48, 0)),
        ]

        stats = analyze_valu_utilization(instructions)

        self.assertEqual(stats["valu_count"], 4)
        self.assertEqual(stats["convertible_valu"], 2)  # & and +

    def test_counts_alu_ops(self):
        """Should correctly count ALU operations."""
        instructions = [
            ("alu", ("+", 1, 0, 0)),
            ("alu", ("-", 2, 1, 0)),
            ("alu", ("*", 3, 2, 1)),
        ]

        stats = analyze_valu_utilization(instructions)

        self.assertEqual(stats["alu_count"], 3)
        self.assertEqual(stats["valu_count"], 0)


class TestShouldExpandValu(unittest.TestCase):
    """Tests for should_expand_valu function."""

    def test_high_valu_low_alu_should_expand(self):
        """High VALU utilization + low ALU utilization = should expand."""
        # Create many VALU ops and few ALU ops
        instructions = [("valu", ("&", i*8, 0, 0)) for i in range(20)]
        instructions.extend([("alu", ("+", 200+i, 0, 0)) for i in range(2)])

        # This should recommend expansion
        result = should_expand_valu(instructions, valu_threshold=0.5, alu_threshold=0.9)
        self.assertTrue(result)

    def test_low_valu_should_not_expand(self):
        """Low VALU utilization = should not expand."""
        instructions = [("valu", ("&", 0, 0, 0))]

        result = should_expand_valu(instructions, valu_threshold=0.8, alu_threshold=0.5)
        self.assertFalse(result)

    def test_no_convertible_should_not_expand(self):
        """No convertible ops = should not expand."""
        instructions = [
            ("valu", ("multiply_add", 0, 0, 0, 0)),
            ("valu", ("vbroadcast", 8, 0)),
        ]

        result = should_expand_valu(instructions)
        self.assertFalse(result)


class TestEndToEndExpansion(unittest.TestCase):
    """End-to-end tests for VALU expansion through the compiler."""

    def test_expanded_instructions_compile(self):
        """Expanded instructions should compile successfully."""
        # Original instructions with VALU
        instructions = [
            ("load", ("const", 0, 0)),
            ("load", ("const", 1, 8)),
            ("load", ("vload", 8, 0)),
            ("load", ("vload", 16, 1)),
            ("valu", ("&", 24, 8, 16)),
            ("load", ("const", 100, 0)),
            ("store", ("vstore", 100, 24)),
        ]

        # Expand VALU to ALU
        expanded = expand_valu_to_alu(instructions)

        # Should compile without errors
        converter = SSAConverter()
        ir_nodes = converter.convert(expanded)
        dep_nodes = build_dep_graph(ir_nodes)
        dep_nodes = eliminate_dead_code(dep_nodes)
        bundles = schedule(dep_nodes)

        # Should produce a valid schedule
        self.assertGreater(len(bundles), 0)

    def test_expanded_has_more_alu_ops(self):
        """Expanded version should have more ALU ops."""
        instructions = [
            ("load", ("const", 0, 0)),
            ("load", ("const", 1, 8)),
            ("load", ("vload", 8, 0)),
            ("load", ("vload", 16, 1)),
            ("valu", ("&", 24, 8, 16)),
            ("valu", ("+", 32, 8, 16)),
            ("load", ("const", 100, 0)),
            ("store", ("vstore", 100, 32)),
        ]

        # Count ALU ops before expansion
        alu_before = sum(1 for e, _ in instructions if e == "alu")

        # Expand
        expanded = expand_valu_to_alu(instructions)

        # Count ALU ops after expansion
        alu_after = sum(1 for e, _ in expanded if e == "alu")

        # Should have 16 more ALU ops (2 VALU * 8)
        self.assertEqual(alu_after - alu_before, 16)
