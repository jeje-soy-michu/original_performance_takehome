import unittest

from compiler import Compiler, Node

class TestCompiler(unittest.TestCase):
    def setUp(self):
        self.compiler = Compiler()

    def test_independent_add(self):
        input_instructions = [
            ("alu", ("+", 0, 0, 0)),
            ("alu", ("+", 1, 1, 1)),
            ("store", ("store", 100, 0)),
            ("store", ("store", 101, 1)),
        ]

        actual = self.compiler.compile(input_instructions)

        # Stores have RAW dependency on ALUs, so scheduled in next cycle
        self.assertEqual(len(actual), 2)
        expected = [
            {"alu": [("+", 0, 0, 0), ("+", 1, 1, 1)]},
            {"store": [("store", 100, 0), ("store", 101, 1)]},
        ]
        self.assertEqual(actual, expected)

    def test_add_rar(self):
        input_instructions = [
            ("alu", ("+", 0, 0, 2)),
            ("alu", ("+", 1, 1, 2)),
            ("store", ("store", 100, 0)),
            ("store", ("store", 101, 1)),
        ]

        actual = self.compiler.compile(input_instructions)

        # Stores have RAW dependency on ALUs
        self.assertEqual(len(actual), 2)
        expected = [
            {"alu": [("+", 0, 0, 2), ("+", 1, 1, 2)]},
            {"store": [("store", 100, 0), ("store", 101, 1)]},
        ]
        self.assertEqual(actual, expected)

    def test_add_raw(self):
        input_instructions = [
            ("alu", ("+", 0, 0, 0)),
            ("alu", ("+", 1, 1, 0)),
            ("store", ("store", 100, 1)),
        ]

        actual = self.compiler.compile(input_instructions)

        # First ALU writes to 0, second ALU reads from 0 (RAW), store reads from 1 (RAW)
        self.assertEqual(len(actual), 3)
        expected = [
            {"alu": [("+", 0, 0, 0)]},
            {"alu": [("+", 1, 1, 0)]},
            {"store": [("store", 100, 1)]},
        ]
        self.assertEqual(actual, expected)

    def test_add_war(self):
        input_instructions = [
            ("alu", ("+", 1, 0, 0)),
            ("alu", ("+", 0, 0, 0)),
            ("store", ("store", 100, 1)),
            ("store", ("store", 101, 0)),
        ]

        actual = self.compiler.compile(input_instructions)

        # WAR allows same cycle for ALUs, but stores have RAW on ALU outputs
        self.assertEqual(len(actual), 2)
        expected = [
            {"alu": [("+", 1, 0, 0), ("+", 0, 0, 0)]},
            {"store": [("store", 100, 1), ("store", 101, 0)]},
        ]
        self.assertEqual(actual, expected)

    def test_add_waw(self):
        input_instructions = [
            ("alu", ("+", 0, 0, 0)),
            ("alu", ("+", 0, 1, 1)),
            ("store", ("store", 100, 0)),
        ]

        actual = self.compiler.compile(input_instructions)

        # DCE eliminates the first write since it's overwritten before use
        # Second ALU writes to 0, store reads from 0 (RAW)
        self.assertEqual(len(actual), 2)
        expected = [
            {"alu": [("+", 0, 1, 1)]},
            {"store": [("store", 100, 0)]},
        ]
        self.assertEqual(actual, expected)


def make_nodes(instructions: list[tuple]) -> list[Node]:
    """Helper to create nodes from instruction tuples for testing."""
    return [Node(engine, args) for engine, args in instructions]


def nodes_to_instructions(nodes: list[Node]) -> list[tuple]:
    """Helper to convert nodes back to instruction tuples for comparison."""
    return [(node.engine, node.args) for node in nodes]


class TestDeadCodeElimination(unittest.TestCase):
    """Tests for dead code elimination in the compiler."""

    def test_no_dead_code_with_store(self):
        """Instructions feeding into a store should be kept."""
        input_instructions = [
            ("alu", ("+", 10, 1, 2)),  # Compute into addr 10
            ("store", ("store", 100, 10)),  # Store from addr 10
        ]
        nodes = make_nodes(input_instructions)
        result = Compiler.eliminate_dead_code(nodes)
        self.assertEqual(len(result), 2)
        self.assertEqual(nodes_to_instructions(result), input_instructions)

    def test_dead_code_no_store(self):
        """Instructions not feeding into any store should be eliminated."""
        input_instructions = [
            ("alu", ("+", 10, 1, 2)),  # Compute into addr 10, never used
        ]
        nodes = make_nodes(input_instructions)
        result = Compiler.eliminate_dead_code(nodes)
        self.assertEqual(len(result), 0)

    def test_dead_code_overwritten_before_use(self):
        """First write is dead if overwritten before being read."""
        input_instructions = [
            ("alu", ("+", 10, 1, 2)),  # Write to 10 (dead - overwritten)
            ("alu", ("*", 10, 3, 4)),  # Overwrite 10
            ("store", ("store", 100, 10)),  # Store from 10
        ]
        nodes = make_nodes(input_instructions)
        result = Compiler.eliminate_dead_code(nodes)
        result_instrs = nodes_to_instructions(result)
        self.assertEqual(len(result), 2)
        self.assertEqual(result_instrs[0], ("alu", ("*", 10, 3, 4)))
        self.assertEqual(result_instrs[1], ("store", ("store", 100, 10)))

    def test_chain_to_store_kept(self):
        """Full computation chain to store should be kept."""
        input_instructions = [
            ("alu", ("+", 10, 1, 2)),  # a = 1 + 2
            ("alu", ("*", 11, 10, 3)),  # b = a * 3
            ("alu", ("+", 12, 11, 4)),  # c = b + 4
            ("store", ("store", 100, 12)),  # store c
        ]
        nodes = make_nodes(input_instructions)
        result = Compiler.eliminate_dead_code(nodes)
        self.assertEqual(len(result), 4)
        self.assertEqual(nodes_to_instructions(result), input_instructions)

    def test_parallel_chains_one_dead(self):
        """One chain leads to store, other is dead."""
        input_instructions = [
            ("alu", ("+", 10, 1, 2)),  # Chain 1: live
            ("alu", ("+", 20, 5, 6)),  # Chain 2: dead
            ("alu", ("*", 11, 10, 3)),  # Chain 1 continues
            ("alu", ("*", 21, 20, 7)),  # Chain 2 continues (dead)
            ("store", ("store", 100, 11)),  # Only chain 1 stored
        ]
        nodes = make_nodes(input_instructions)
        result = Compiler.eliminate_dead_code(nodes)
        result_instrs = nodes_to_instructions(result)
        self.assertEqual(len(result), 3)
        self.assertIn(("alu", ("+", 10, 1, 2)), result_instrs)
        self.assertIn(("alu", ("*", 11, 10, 3)), result_instrs)
        self.assertIn(("store", ("store", 100, 11)), result_instrs)
        self.assertNotIn(("alu", ("+", 20, 5, 6)), result_instrs)
        self.assertNotIn(("alu", ("*", 21, 20, 7)), result_instrs)

    def test_vstore_keeps_chain(self):
        """Vector store should keep its feeding chain."""
        input_instructions = [
            ("valu", ("+", 10, 1, 2)),  # Vector add
            ("store", ("vstore", 100, 10)),  # Vector store
        ]
        nodes = make_nodes(input_instructions)
        result = Compiler.eliminate_dead_code(nodes)
        self.assertEqual(len(result), 2)

    def test_trace_write_is_side_effect(self):
        """trace_write has side effects and should keep its chain."""
        input_instructions = [
            ("alu", ("+", 10, 1, 2)),
            ("flow", ("trace_write", 10)),
        ]
        nodes = make_nodes(input_instructions)
        result = Compiler.eliminate_dead_code(nodes)
        self.assertEqual(len(result), 2)

    def test_select_not_side_effect(self):
        """select/vselect without downstream use is dead."""
        input_instructions = [
            ("alu", ("+", 10, 1, 2)),
            ("flow", ("select", 20, 10, 1, 2)),  # No downstream use
        ]
        nodes = make_nodes(input_instructions)
        result = Compiler.eliminate_dead_code(nodes)
        self.assertEqual(len(result), 0)

    def test_select_with_store_kept(self):
        """select feeding into store should be kept."""
        input_instructions = [
            ("alu", ("+", 10, 1, 2)),  # Condition
            ("flow", ("select", 20, 10, 3, 4)),  # Select based on condition
            ("store", ("store", 100, 20)),  # Store result
        ]
        nodes = make_nodes(input_instructions)
        result = Compiler.eliminate_dead_code(nodes)
        self.assertEqual(len(result), 3)

    def test_empty_input(self):
        """Empty input should return empty output."""
        result = Compiler.eliminate_dead_code([])
        self.assertEqual(result, [])

    def test_multiple_stores(self):
        """Multiple stores should keep all their chains."""
        input_instructions = [
            ("alu", ("+", 10, 1, 2)),  # For store 1
            ("alu", ("+", 20, 3, 4)),  # For store 2
            ("store", ("store", 100, 10)),
            ("store", ("store", 200, 20)),
        ]
        nodes = make_nodes(input_instructions)
        result = Compiler.eliminate_dead_code(nodes)
        self.assertEqual(len(result), 4)

    def test_load_const_dead_if_unused(self):
        """Load const is dead if result is never used."""
        input_instructions = [
            ("load", ("const", 10, 42)),  # Load constant, never used
        ]
        nodes = make_nodes(input_instructions)
        result = Compiler.eliminate_dead_code(nodes)
        self.assertEqual(len(result), 0)

    def test_load_const_kept_if_used(self):
        """Load const is kept if result feeds into store."""
        input_instructions = [
            ("load", ("const", 10, 42)),
            ("store", ("store", 100, 10)),
        ]
        nodes = make_nodes(input_instructions)
        result = Compiler.eliminate_dead_code(nodes)
        self.assertEqual(len(result), 2)

    def test_compile_applies_dce(self):
        """Test that compile() applies dead code elimination."""
        input_instructions = [
            ("alu", ("+", 10, 1, 2)),  # Dead
            ("alu", ("+", 20, 3, 4)),  # Live
            ("store", ("store", 100, 20)),
        ]

        result = Compiler.compile(input_instructions)
        # Should only have the live ALU instruction
        all_alu = []
        for instr in result:
            all_alu.extend(instr.get("alu", []))
        self.assertEqual(len(all_alu), 1)
        self.assertEqual(all_alu[0], ("+", 20, 3, 4))

    def test_read_and_write_same_address(self):
        """Instruction that reads and writes same address (e.g., x = x + 1)."""
        input_instructions = [
            ("load", ("const", 1, 5)),  # Initialize addr 1
            ("alu", ("+", 10, 10, 1)),  # addr 10 = addr 10 + addr 1
            ("store", ("store", 100, 10)),
        ]
        nodes = make_nodes(input_instructions)
        result = Compiler.eliminate_dead_code(nodes)
        # All should be kept - ALU reads from 10 and 1
        self.assertEqual(len(result), 3)

    def test_vbroadcast_keeps_all_lanes(self):
        """vbroadcast writes to all VLEN lanes - should be kept when any lane is used."""
        input_instructions = [
            ("alu", ("+", 5, 1, 2)),  # Scalar computation
            ("valu", ("vbroadcast", 10, 5)),  # Broadcast to 10-17
            ("store", ("store", 100, 10)),  # Use only lane 0
        ]
        nodes = make_nodes(input_instructions)
        result = Compiler.eliminate_dead_code(nodes)
        self.assertEqual(len(result), 3)
        self.assertEqual(nodes_to_instructions(result), input_instructions)

    def test_partial_vector_overwrite(self):
        """Scalar overwrites one element of vector - both should be kept."""
        input_instructions = [
            ("valu", ("+", 10, 0, 8)),  # Write to 10-17 (VLEN=8)
            ("alu", ("+", 12, 1, 2)),   # Overwrite just addr 12
            ("store", ("vstore", 100, 10)),  # Store 10-17
        ]
        nodes = make_nodes(input_instructions)
        result = Compiler.eliminate_dead_code(nodes)
        # Both should be kept - scalar only overwrites one element
        self.assertEqual(len(result), 3)

    def test_vector_overwrites_scalar(self):
        """Vector write overwrites earlier scalar write."""
        input_instructions = [
            ("alu", ("+", 52, 1, 2)),   # Write to addr 52 (dead - will be overwritten by valu)
            ("valu", ("+", 50, 0, 8)),  # Write to 50-57, overwrites 52
            ("store", ("vstore", 100, 50)),
        ]
        nodes = make_nodes(input_instructions)
        result = Compiler.eliminate_dead_code(nodes)
        # Scalar ALU should be eliminated - valu writes to 50-57 which includes 52
        self.assertEqual(len(result), 2)

    def test_store_address_computation_kept(self):
        """Store reads both addr and src - both chains should be kept."""
        input_instructions = [
            ("alu", ("+", 10, 1, 2)),  # Compute address
            ("alu", ("+", 20, 3, 4)),  # Compute value
            ("store", ("store", 10, 20)),  # store uses addr 10 AND src 20
        ]
        nodes = make_nodes(input_instructions)
        result = Compiler.eliminate_dead_code(nodes)
        self.assertEqual(len(result), 3)

    def test_vselect_keeps_all_inputs(self):
        """vselect reads cond, a, b vectors - all should be kept."""
        input_instructions = [
            ("valu", ("+", 10, 0, 8)),    # Condition vector
            ("valu", ("+", 20, 16, 24)),  # Option A vector
            ("valu", ("+", 30, 32, 40)),  # Option B vector
            ("flow", ("vselect", 50, 10, 20, 30)),
            ("store", ("vstore", 100, 50)),
        ]
        nodes = make_nodes(input_instructions)
        result = Compiler.eliminate_dead_code(nodes)
        self.assertEqual(len(result), 5)

    def test_multiply_add_keeps_all_inputs(self):
        """multiply_add reads 3 vectors - all should be kept."""
        input_instructions = [
            ("valu", ("+", 10, 0, 8)),    # Vector a
            ("valu", ("+", 20, 16, 24)),  # Vector b
            ("valu", ("+", 30, 32, 40)),  # Vector c
            ("valu", ("multiply_add", 50, 10, 20, 30)),  # dest = a*b + c
            ("store", ("vstore", 100, 50)),
        ]
        nodes = make_nodes(input_instructions)
        result = Compiler.eliminate_dead_code(nodes)
        self.assertEqual(len(result), 5)

    def test_vload_kept_if_used(self):
        """vload should be kept if result feeds into store."""
        input_instructions = [
            ("alu", ("+", 5, 1, 2)),  # Compute address
            ("load", ("vload", 10, 5)),  # Load VLEN elements
            ("store", ("vstore", 100, 10)),
        ]
        nodes = make_nodes(input_instructions)
        result = Compiler.eliminate_dead_code(nodes)
        self.assertEqual(len(result), 3)

    def test_load_offset_kept_if_used(self):
        """load_offset should be kept if result feeds into store."""
        input_instructions = [
            ("alu", ("+", 8, 1, 2)),  # Compute value at addr 8 (which load_offset reads)
            ("load", ("load_offset", 10, 5, 3)),  # Read from scratch[5+3]=scratch[8], write to 10+3=13
            ("store", ("store", 100, 13)),  # Store from addr 13
        ]
        nodes = make_nodes(input_instructions)
        result = Compiler.eliminate_dead_code(nodes)
        self.assertEqual(len(result), 3)

    def test_add_imm_kept_if_used(self):
        """add_imm should be kept if result feeds into store."""
        input_instructions = [
            ("alu", ("+", 5, 1, 2)),  # Compute input
            ("flow", ("add_imm", 10, 5, 42)),  # dest = scratch[5] + 42
            ("store", ("store", 100, 10)),
        ]
        nodes = make_nodes(input_instructions)
        result = Compiler.eliminate_dead_code(nodes)
        self.assertEqual(len(result), 3)

    def test_coreid_kept_if_used(self):
        """coreid should be kept if result feeds into store."""
        input_instructions = [
            ("flow", ("coreid", 10)),
            ("store", ("store", 100, 10)),
        ]
        nodes = make_nodes(input_instructions)
        result = Compiler.eliminate_dead_code(nodes)
        self.assertEqual(len(result), 2)

    def test_dce_preserves_order(self):
        """DCE should preserve relative order of live instructions."""
        input_instructions = [
            ("alu", ("+", 10, 1, 2)),   # Live
            ("alu", ("+", 99, 5, 6)),   # Dead
            ("alu", ("+", 20, 10, 3)),  # Live
            ("alu", ("+", 98, 7, 8)),   # Dead
            ("store", ("store", 100, 20)),
        ]
        nodes = make_nodes(input_instructions)
        result = Compiler.eliminate_dead_code(nodes)
        result_instrs = nodes_to_instructions(result)
        self.assertEqual(len(result), 3)
        # Verify order is preserved
        self.assertEqual(result_instrs[0], ("alu", ("+", 10, 1, 2)))
        self.assertEqual(result_instrs[1], ("alu", ("+", 20, 10, 3)))
        self.assertEqual(result_instrs[2], ("store", ("store", 100, 20)))

