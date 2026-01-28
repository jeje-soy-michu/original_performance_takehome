"""Tests for scheduler module (dep graph, DCE, scheduling)."""

import unittest
from compiler import SSAConverter, build_dep_graph, eliminate_dead_code, schedule
from problem import SLOT_LIMITS


class TestBuildDepGraph(unittest.TestCase):
    """Tests for build_dep_graph function."""

    def test_empty_input(self):
        self.assertEqual(build_dep_graph([]), [])

    def test_creates_dep_nodes(self):
        converter = SSAConverter()
        ir_nodes = converter.convert([
            ("load", ("const", 0, 10)),
            ("load", ("const", 1, 20)),
        ])
        dep_nodes = build_dep_graph(ir_nodes)
        self.assertEqual(len(dep_nodes), 2)

    def test_captures_dependencies(self):
        converter = SSAConverter()
        ir_nodes = converter.convert([
            ("load", ("const", 0, 10)),
            ("load", ("const", 1, 20)),
            ("alu", ("+", 2, 0, 1)),  # depends on both consts
        ])
        dep_nodes = build_dep_graph(ir_nodes)
        # The ALU node should have 2 dependencies
        self.assertEqual(len(dep_nodes[2].deps), 2)


class TestEliminateDeadCode(unittest.TestCase):
    """Tests for eliminate_dead_code function."""

    def test_empty_input(self):
        self.assertEqual(eliminate_dead_code([]), [])

    def test_removes_dead_code(self):
        converter = SSAConverter()
        # Use values that can't be synthesized from each other
        ir_nodes = converter.convert([
            ("load", ("const", 10, 12345)),   # dead - unique value
            ("load", ("const", 1, 67890)),    # live - used by store
            ("load", ("const", 100, 999)),    # live - store addr (non-zero)
            ("store", ("store", 100, 1)),
        ])
        dep_nodes = build_dep_graph(ir_nodes)
        live = eliminate_dead_code(dep_nodes)
        self.assertEqual(len(live), 3)  # const 12345 removed

    def test_preserves_side_effects(self):
        converter = SSAConverter()
        ir_nodes = converter.convert([
            ("load", ("const", 10, 10)),   # live - used by store
            ("load", ("const", 100, 999)), # live - store addr (non-zero)
            ("store", ("store", 100, 10)),
        ])
        dep_nodes = build_dep_graph(ir_nodes)
        live = eliminate_dead_code(dep_nodes)
        # Store and its dependencies preserved
        self.assertEqual(len(live), 3)


class TestSchedule(unittest.TestCase):
    """Tests for schedule function."""

    def test_empty_input(self):
        self.assertEqual(schedule([]), [])

    def test_independent_ops_pack_together(self):
        converter = SSAConverter()
        ir_nodes = converter.convert([
            ("load", ("const", 0, 10)),
            ("load", ("const", 1, 20)),
        ])
        dep_nodes = build_dep_graph(ir_nodes)
        bundles = schedule(dep_nodes)
        # Consts are now flow.add_imm (1 slot per cycle)
        self.assertEqual(len(bundles), 2)

    def test_dependent_ops_sequential(self):
        converter = SSAConverter()
        ir_nodes = converter.convert([
            ("load", ("const", 0, 10)),
            ("load", ("const", 1, 20)),
            ("alu", ("+", 2, 0, 1)),  # depends on both
        ])
        dep_nodes = build_dep_graph(ir_nodes)
        bundles = schedule(dep_nodes)
        # Consts are now flow.add_imm (1 slot), so 2 consts = 2 cycles, ALU = 1 more
        self.assertEqual(len(bundles), 3)

    def test_respects_slot_limits(self):
        converter = SSAConverter()
        # Create more loads than slot limit allows
        instructions = [("load", ("const", i, i)) for i in range(5)]
        ir_nodes = converter.convert(instructions)
        dep_nodes = build_dep_graph(ir_nodes)
        bundles = schedule(dep_nodes)
        # Should need multiple bundles (load limit is 2)
        for bundle in bundles:
            if "load" in bundle:
                self.assertLessEqual(len(bundle["load"]), SLOT_LIMITS["load"])


if __name__ == "__main__":
    unittest.main()
