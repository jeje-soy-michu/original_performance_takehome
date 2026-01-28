"""Tests for Optimization S3: Scalar Load Path Priority.

TDD tests for compute_load_path_score function which will be implemented
in compiler/scheduler.py. These tests should FAIL until the feature is implemented.
"""

import unittest
from compiler import SSAConverter, build_dep_graph, eliminate_dead_code
from compiler.scheduler import compute_load_path_score


class TestComputeLoadPathScore(unittest.TestCase):
    """Tests for compute_load_path_score function."""

    def test_no_successors_no_loads(self):
        """Instruction with no successors and not a load scores 0."""
        converter = SSAConverter()
        ir_nodes = converter.convert([
            ("load", ("const", 0, 10)),
            ("alu", ("+", 1, 0, 0)),
            ("load", ("const", 100, 0)),
            ("store", ("store", 100, 1)),  # Keep ALU result live
        ])
        dep_nodes = build_dep_graph(ir_nodes)
        dep_nodes = eliminate_dead_code(dep_nodes)

        # Find the ALU instruction
        alu_node = next(dn for dn in dep_nodes if dn.ir_node.engine == "alu")

        # ALU instruction doesn't lead to any scalar loads
        # (const is not a scalar load, store is not a load)
        score = compute_load_path_score(dep_nodes, alu_node)
        self.assertEqual(score, 0)

    def test_single_scalar_load_scores_one(self):
        """A scalar load instruction scores 1 for itself."""
        converter = SSAConverter()
        ir_nodes = converter.convert([
            ("load", ("const", 0, 42)),      # address
            ("load", ("load", 1, 0)),        # scalar load from address
            ("load", ("const", 100, 0)),     # store address
            ("store", ("store", 100, 1)),    # keep it live
        ])
        dep_nodes = build_dep_graph(ir_nodes)
        dep_nodes = eliminate_dead_code(dep_nodes)

        # Find the scalar load node
        load_node = next(dn for dn in dep_nodes if dn.ir_node.op == "load")
        score = compute_load_path_score(dep_nodes, load_node)
        self.assertEqual(score, 1)

    def test_const_load_not_counted(self):
        """A const load (load.const) should not be counted."""
        converter = SSAConverter()
        ir_nodes = converter.convert([
            ("load", ("const", 0, 10)),
            ("load", ("const", 100, 0)),
            ("store", ("store", 100, 0)),
        ])
        dep_nodes = build_dep_graph(ir_nodes)
        dep_nodes = eliminate_dead_code(dep_nodes)

        const_node = dep_nodes[0]
        score = compute_load_path_score(dep_nodes, const_node)
        self.assertEqual(score, 0)

    def test_path_to_scalar_load(self):
        """Instruction leading to a scalar load scores 1."""
        converter = SSAConverter()
        ir_nodes = converter.convert([
            ("load", ("const", 0, 100)),     # base address
            ("load", ("const", 1, 5)),       # offset
            ("alu", ("+", 2, 0, 1)),         # compute address
            ("load", ("load", 3, 2)),        # scalar load
            ("load", ("const", 100, 0)),
            ("store", ("store", 100, 3)),
        ])
        dep_nodes = build_dep_graph(ir_nodes)
        dep_nodes = eliminate_dead_code(dep_nodes)

        # Find the ALU node that computes the address
        alu_node = next(dn for dn in dep_nodes if dn.ir_node.engine == "alu")
        score = compute_load_path_score(dep_nodes, alu_node)
        self.assertEqual(score, 1)

    def test_path_to_multiple_loads(self):
        """Instruction leading to multiple scalar loads."""
        converter = SSAConverter()
        ir_nodes = converter.convert([
            ("load", ("const", 0, 100)),     # base
            ("load", ("const", 1, 1)),       # offset 1
            ("load", ("const", 2, 2)),       # offset 2
            ("alu", ("+", 3, 0, 1)),         # addr1
            ("alu", ("+", 4, 0, 2)),         # addr2
            ("load", ("load", 5, 3)),        # load 1
            ("load", ("load", 6, 4)),        # load 2
            ("alu", ("+", 7, 5, 6)),         # combine
            ("load", ("const", 100, 0)),
            ("store", ("store", 100, 7)),
        ])
        dep_nodes = build_dep_graph(ir_nodes)
        dep_nodes = eliminate_dead_code(dep_nodes)

        # The base const (now add_imm) leads to both loads
        base_node = next(dn for dn in dep_nodes
                        if dn.ir_node.op == "add_imm" and dn.ir_node.original_args[3] == 100)
        score = compute_load_path_score(dep_nodes, base_node)
        self.assertEqual(score, 2)

    def test_vload_not_counted(self):
        """Vector loads (vload) should not be counted as scalar loads."""
        converter = SSAConverter()
        ir_nodes = converter.convert([
            ("load", ("const", 0, 0)),       # vector base address
            ("load", ("vload", 8, 0)),       # vector load (8 elements)
            ("load", ("const", 100, 0)),
            ("store", ("vstore", 100, 8)),
        ])
        dep_nodes = build_dep_graph(ir_nodes)
        dep_nodes = eliminate_dead_code(dep_nodes)

        # The const (now add_imm) leading to vload should score 0
        const_node = dep_nodes[0]
        score = compute_load_path_score(dep_nodes, const_node)
        self.assertEqual(score, 0)


class TestLoadPathScoreSchedulerIntegration(unittest.TestCase):
    """Tests showing how load path score should affect scheduling decisions."""

    def test_prioritizes_path_to_loads(self):
        """Path leading to scalar loads should be prioritized over path to store.

        Two parallel paths:
        - Path A: const -> alu -> scalar_load -> store
        - Path B: const -> alu -> store

        Path A should have higher priority (higher load path score).
        """
        converter = SSAConverter()
        ir_nodes = converter.convert([
            # Path A: leads to scalar load
            ("load", ("const", 0, 100)),
            ("alu", ("+", 1, 0, 0)),
            ("load", ("load", 2, 1)),

            # Path B: leads directly to store
            ("load", ("const", 3, 200)),
            ("alu", ("+", 4, 3, 3)),

            # Both paths end in stores
            ("load", ("const", 100, 0)),
            ("load", ("const", 101, 8)),
            ("store", ("store", 100, 2)),
            ("store", ("store", 101, 4)),
        ])
        dep_nodes = build_dep_graph(ir_nodes)
        dep_nodes = eliminate_dead_code(dep_nodes)

        # Find the two ALU nodes
        alu_nodes = [dn for dn in dep_nodes if dn.ir_node.engine == "alu"]

        # One leads to a load, one doesn't
        scores = [compute_load_path_score(dep_nodes, dn) for dn in alu_nodes]

        # At least one should have score > 0 (the one leading to load)
        self.assertIn(1, scores)
        # At least one should have score 0 (the one not leading to load)
        self.assertIn(0, scores)


if __name__ == "__main__":
    unittest.main()
