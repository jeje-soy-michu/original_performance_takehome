"""
Determinism tests for the B&B scheduler.

These tests verify that the scheduler produces identical results
when given identical inputs, which is essential for:
1. Reproducible builds
2. Debugging
3. Testing
"""

import pytest
from compiler.types import VReg, IRNode, DepNode
from compiler.search import BBScheduler


class TestSchedulerDeterminism:
    """Tests for scheduler determinism."""

    def _make_test_graph(self, seed: int = 42) -> list[DepNode]:
        """Create a deterministic test graph.

        Uses a simple pattern that creates some parallelism and dependencies.
        """
        dep_nodes = []

        # Layer 0: 4 independent loads
        for i in range(4):
            ir = IRNode(
                engine="load",
                op="const",
                dest=VReg(id=i),
                operand_vregs={},
                original_args=("const", i, seed + i),
                uses=[],
            )
            dep_nodes.append(DepNode(ir_node=ir))

        # Layer 1: 4 ALU ops depending on loads
        for i in range(4):
            ir = IRNode(
                engine="alu",
                op="+",
                dest=VReg(id=4 + i),
                operand_vregs={2: (VReg(id=i), 0), 3: (VReg(id=(i+1) % 4), 0)},
                original_args=("+", 4 + i, i, (i+1) % 4),
                uses=[VReg(id=i), VReg(id=(i+1) % 4)],
            )
            dn = DepNode(ir_node=ir)
            dn.deps.append(dep_nodes[i])
            dn.deps.append(dep_nodes[(i+1) % 4])
            dep_nodes.append(dn)

        # Layer 2: 2 VALU ops combining ALU results
        for i in range(2):
            ir = IRNode(
                engine="valu",
                op="+",
                dest=VReg(id=8 + i, is_vector=True),
                operand_vregs={2: (VReg(id=4 + i*2), 0), 3: (VReg(id=5 + i*2), 0)},
                original_args=("+", 8 + i, 4 + i*2, 5 + i*2),
                uses=[VReg(id=4 + i*2), VReg(id=5 + i*2)],
            )
            dn = DepNode(ir_node=ir)
            dn.deps.append(dep_nodes[4 + i*2])
            dn.deps.append(dep_nodes[5 + i*2])
            dep_nodes.append(dn)

        return dep_nodes

    def test_same_input_same_output(self):
        """Identical inputs should produce identical outputs."""
        # Run scheduler twice with same input
        dep_nodes1 = self._make_test_graph(seed=42)
        dep_nodes2 = self._make_test_graph(seed=42)

        scheduler1 = BBScheduler(dep_nodes1)
        result1 = scheduler1.schedule()

        scheduler2 = BBScheduler(dep_nodes2)
        result2 = scheduler2.schedule()

        assert result1.num_cycles == result2.num_cycles
        assert result1.cycle_assignments == result2.cycle_assignments
        assert result1.is_optimal == result2.is_optimal

    def test_multiple_runs_same_result(self):
        """Multiple runs should produce identical results."""
        results = []
        for _ in range(5):
            dep_nodes = self._make_test_graph(seed=123)
            scheduler = BBScheduler(dep_nodes)
            result = scheduler.schedule()
            results.append(result)

        # All results should be identical
        for i in range(1, len(results)):
            assert results[0].num_cycles == results[i].num_cycles, (
                f"Run 0 got {results[0].num_cycles} cycles, "
                f"run {i} got {results[i].num_cycles} cycles"
            )
            assert results[0].cycle_assignments == results[i].cycle_assignments, (
                f"Run 0 and run {i} have different cycle assignments"
            )

    def test_independent_instructions_deterministic_order(self):
        """Independent instructions should be scheduled in deterministic order."""
        # Create many independent instructions of same type
        def make_independent(n: int) -> list[DepNode]:
            dep_nodes = []
            for i in range(n):
                ir = IRNode(
                    engine="alu",
                    op="+",
                    dest=VReg(id=i),
                    operand_vregs={},
                    original_args=("+", i, 0, 0),
                    uses=[],
                )
                dep_nodes.append(DepNode(ir_node=ir))
            return dep_nodes

        # Run multiple times
        assignments_list = []
        for _ in range(3):
            dep_nodes = make_independent(24)  # 2 cycles worth of ALU
            scheduler = BBScheduler(dep_nodes)
            result = scheduler.schedule()
            assignments_list.append(result.cycle_assignments)

        # All should be identical
        for i in range(1, len(assignments_list)):
            assert assignments_list[0] == assignments_list[i]

    def test_different_seeds_may_differ(self):
        """Different inputs should (generally) produce different outputs.

        This is a sanity check that we're not just returning a constant.
        """
        dep_nodes1 = self._make_test_graph(seed=1)
        dep_nodes2 = self._make_test_graph(seed=999)

        scheduler1 = BBScheduler(dep_nodes1)
        result1 = scheduler1.schedule()

        scheduler2 = BBScheduler(dep_nodes2)
        result2 = scheduler2.schedule()

        # Results might be same (if optimal is same), but at least verify
        # we're actually running the scheduler
        assert result1.num_cycles > 0
        assert result2.num_cycles > 0


class TestEquivalenceClassDeterminism:
    """Tests for determinism in equivalence class handling."""

    def test_equivalence_class_ordering_deterministic(self):
        """Equivalence classes should be ordered deterministically."""
        from compiler.equivalence import EquivalenceClass

        # Create instructions with same (depth, engine)
        ready = {0, 1, 2, 3, 4}
        depths = [0, 0, 0, 0, 0]
        engines = ["alu", "alu", "alu", "alu", "alu"]

        # Get classes multiple times
        classes_list = []
        for _ in range(5):
            classes = EquivalenceClass.from_ready_set(ready, depths, engines)
            classes_list.append(classes)

        # All should be identical
        for i in range(1, len(classes_list)):
            assert len(classes_list[0]) == len(classes_list[i])
            for j in range(len(classes_list[0])):
                assert classes_list[0][j].members == classes_list[i][j].members

    def test_mixed_engines_deterministic_ordering(self):
        """Mixed engine types should have deterministic class ordering."""
        from compiler.equivalence import EquivalenceClass

        ready = {0, 1, 2, 3, 4, 5}
        depths = [2, 2, 1, 1, 0, 0]
        engines = ["alu", "valu", "alu", "valu", "alu", "valu"]

        classes_list = []
        for _ in range(5):
            classes = EquivalenceClass.from_ready_set(ready, depths, engines)
            classes_list.append([(c.depth, c.engine, sorted(c.members)) for c in classes])

        # All should be identical
        for i in range(1, len(classes_list)):
            assert classes_list[0] == classes_list[i]
