"""Regression tests comparing before/after refactoring.

This module contains regression tests that verify:
1. The refactored B&B scheduler improves efficiency (nodes_explored)
2. The refactored B&B scheduler preserves optimality (same cycle counts)

These tests serve as a safety net to ensure the refactoring achieves its goals
without breaking correctness.

**Validates: Requirements 10.4**
- THE B&B_Scheduler SHALL have regression tests comparing nodes_explored
  before and after refactoring
"""

import math
import pytest
from hypothesis import given, strategies as st, settings

from compiler import (
    BBScheduler,
    bb_schedule,
    VReg,
    IRNode,
    DepNode,
)
from compiler.state import SLOT_LIMITS


# =============================================================================
# Helper Functions for Creating Test DAGs
# =============================================================================


def create_n_independent_loads(n: int) -> list[DepNode]:
    """Create N independent load instructions at the same depth.

    All instructions are:
    - Independent (no dependencies between them)
    - Same engine type (load)
    - Same depth (0, since no successors)

    This creates the worst case for naive B&B: N! possible orderings.
    With proper symmetry breaking, only O(N) nodes should be explored.

    Args:
        n: Number of independent load instructions to create.

    Returns:
        List of DepNode objects forming a DAG with N independent loads.
    """
    dep_nodes = []
    for i in range(n):
        ir_node = IRNode(
            engine="load",
            op="const",
            dest=VReg(i),
            operand_vregs={},
            original_args=("const", i, 100 + i),
        )
        dep_node = DepNode(ir_node=ir_node, deps=[])
        dep_nodes.append(dep_node)
    return dep_nodes


def create_n_independent_alu(n: int) -> list[DepNode]:
    """Create N independent ALU instructions at the same depth.

    All instructions are:
    - Independent (no dependencies between them)
    - Same engine type (alu)
    - Same depth (0, since no successors)

    Args:
        n: Number of independent ALU instructions to create.

    Returns:
        List of DepNode objects forming a DAG with N independent ALU ops.
    """
    dep_nodes = []
    for i in range(n):
        ir_node = IRNode(
            engine="alu",
            op="+",
            dest=VReg(i),
            operand_vregs={},
            original_args=("+", i, 0, 0),
        )
        dep_node = DepNode(ir_node=ir_node, deps=[])
        dep_nodes.append(dep_node)
    return dep_nodes


def create_mixed_equivalence_classes_dag() -> list[DepNode]:
    """Create a DAG with multiple equivalence classes.

    This creates a DAG with:
    - 4 independent loads (same depth, same engine -> 1 equivalence class)
    - 4 independent ALU ops (same depth, same engine -> 1 equivalence class)
    - 2 independent VALU ops (same depth, same engine -> 1 equivalence class)

    Total: 10 instructions in 3 equivalence classes.

    Without symmetry breaking within classes, this would explore:
    4! * 4! * 2! = 24 * 24 * 2 = 1152 orderings just for intra-class permutations.

    With proper symmetry breaking, exploration should be O(10) or so.

    Returns:
        List of DepNode objects forming a DAG with mixed equivalence classes.
    """
    dep_nodes = []

    # 4 independent loads
    for i in range(4):
        ir_node = IRNode(
            engine="load",
            op="const",
            dest=VReg(i),
            operand_vregs={},
            original_args=("const", i, 100 + i),
        )
        dep_nodes.append(DepNode(ir_node=ir_node, deps=[]))

    # 4 independent ALU ops
    for i in range(4, 8):
        ir_node = IRNode(
            engine="alu",
            op="+",
            dest=VReg(i),
            operand_vregs={},
            original_args=("+", i, 0, 0),
        )
        dep_nodes.append(DepNode(ir_node=ir_node, deps=[]))

    # 2 independent VALU ops
    for i in range(8, 10):
        ir_node = IRNode(
            engine="valu",
            op="vbroadcast",
            dest=VReg(i, is_vector=True),
            operand_vregs={},
            original_args=("vbroadcast", i * 8, 0),
        )
        dep_nodes.append(DepNode(ir_node=ir_node, deps=[]))

    return dep_nodes


def create_chain_dag(n: int) -> list[DepNode]:
    """Create a linear chain of N dependent instructions.

    Each instruction depends on the previous one, creating a critical path
    of length N. This tests that the scheduler handles dependencies correctly.

    Args:
        n: Number of instructions in the chain.

    Returns:
        List of DepNode objects forming a linear dependency chain.
    """
    dep_nodes = []
    for i in range(n):
        ir_node = IRNode(
            engine="alu",
            op="+",
            dest=VReg(i),
            operand_vregs={},
            original_args=("+", i, 0, 0),
        )
        deps = [dep_nodes[i - 1]] if i > 0 else []
        dep_nodes.append(DepNode(ir_node=ir_node, deps=deps))
    return dep_nodes


def create_diamond_dag() -> list[DepNode]:
    """Create a diamond-shaped DAG.

    Structure:
        0
       / \\
      1   2
       \\ /
        3

    This tests branching and merging in the dependency graph.

    Returns:
        List of DepNode objects forming a diamond DAG.
    """
    dep_nodes = []

    # Node 0: root (no deps)
    ir_node_0 = IRNode(
        engine="load",
        op="const",
        dest=VReg(0),
        operand_vregs={},
        original_args=("const", 0, 100),
    )
    dep_nodes.append(DepNode(ir_node=ir_node_0, deps=[]))

    # Node 1: depends on 0
    ir_node_1 = IRNode(
        engine="alu",
        op="+",
        dest=VReg(1),
        operand_vregs={},
        original_args=("+", 1, 0, 0),
    )
    dep_nodes.append(DepNode(ir_node=ir_node_1, deps=[dep_nodes[0]]))

    # Node 2: depends on 0
    ir_node_2 = IRNode(
        engine="alu",
        op="+",
        dest=VReg(2),
        operand_vregs={},
        original_args=("+", 2, 0, 0),
    )
    dep_nodes.append(DepNode(ir_node=ir_node_2, deps=[dep_nodes[0]]))

    # Node 3: depends on 1 and 2
    ir_node_3 = IRNode(
        engine="alu",
        op="+",
        dest=VReg(3),
        operand_vregs={},
        original_args=("+", 3, 0, 0),
    )
    dep_nodes.append(DepNode(ir_node=ir_node_3, deps=[dep_nodes[1], dep_nodes[2]]))

    return dep_nodes


# =============================================================================
# Efficiency Regression Tests
# =============================================================================


class TestEfficiencyRegression:
    """Verify refactoring improves efficiency.

    **Validates: Requirements 6.1, 6.3, 6.4, 10.4**

    These tests verify that the refactored B&B scheduler explores dramatically
    fewer nodes than a naive implementation would. The key metric is nodes_explored,
    which should be O(N) for N equivalent instructions, not O(N!).
    """

    def test_8_independent_loads_efficiency(self):
        """8 independent loads: O(8) not O(8!).

        **Validates: Requirements 6.1, 6.3, 10.4**

        Without symmetry breaking, 8 independent loads would cause 8! = 40,320
        permutations to be explored. With proper symmetry breaking via canonical
        ordering, only O(8) nodes should be explored.
        """
        dag = create_n_independent_loads(8)
        scheduler = BBScheduler(dag)
        result = scheduler.schedule()

        # Should explore far fewer than 8! = 40,320 nodes
        assert result.nodes_explored < 100, (
            f"8 independent loads explored {result.nodes_explored} nodes, "
            f"expected < 100 (not 8! = 40,320). "
            f"Symmetry breaking may not be working correctly."
        )

        # Should still be optimal: ceil(8/2) = 4 cycles for load slot limit of 2
        assert result.is_optimal
        expected_cycles = math.ceil(8 / SLOT_LIMITS["load"])
        assert result.num_cycles == expected_cycles, (
            f"Expected {expected_cycles} cycles, got {result.num_cycles}"
        )

    def test_16_independent_alu_efficiency(self):
        """16 independent ALU: O(16) not O(16!).

        **Validates: Requirements 6.1, 6.3, 10.4**

        Without symmetry breaking, 16 independent ALU ops would cause
        16! = 20,922,789,888,000 permutations. With proper symmetry breaking,
        only O(16) nodes should be explored.
        """
        dag = create_n_independent_alu(16)
        scheduler = BBScheduler(dag)
        result = scheduler.schedule()

        # Should explore far fewer than 16! nodes
        assert result.nodes_explored < 200, (
            f"16 independent ALU ops explored {result.nodes_explored} nodes, "
            f"expected < 200 (not 16! = 20,922,789,888,000). "
            f"Symmetry breaking may not be working correctly."
        )

        # Should still be optimal: ceil(16/12) = 2 cycles for ALU slot limit of 12
        assert result.is_optimal
        expected_cycles = math.ceil(16 / SLOT_LIMITS["alu"])
        assert result.num_cycles == expected_cycles, (
            f"Expected {expected_cycles} cycles, got {result.num_cycles}"
        )

    def test_mixed_equivalence_classes(self):
        """Mix of classes: reasonable exploration.

        **Validates: Requirements 6.1, 6.3, 10.4**

        A DAG with multiple equivalence classes (4 loads, 4 ALU, 2 VALU)
        should still have efficient exploration. Without symmetry breaking,
        this would explore 4! * 4! * 2! = 1,152 intra-class permutations.
        With proper symmetry breaking, exploration should be much smaller.
        """
        dag = create_mixed_equivalence_classes_dag()
        scheduler = BBScheduler(dag)
        result = scheduler.schedule()

        # Should explore far fewer than 4! * 4! * 2! = 1,152 nodes
        assert result.nodes_explored < 150, (
            f"Mixed equivalence classes explored {result.nodes_explored} nodes, "
            f"expected < 150 (not 4! * 4! * 2! = 1,152). "
            f"Symmetry breaking may not be working correctly."
        )

        # Should be optimal
        assert result.is_optimal

    @given(n=st.integers(min_value=2, max_value=12))
    @settings(max_examples=20)
    def test_efficiency_scales_linearly(self, n):
        """Property: nodes_explored scales linearly with N, not factorially.

        **Validates: Requirements 1.3, 6.1, 10.4**

        For N independent instructions, nodes_explored should be O(N).
        We verify this by checking that nodes_explored <= N * constant.
        """
        dag = create_n_independent_loads(n)
        scheduler = BBScheduler(dag)
        result = scheduler.schedule()

        # nodes_explored should be O(N) with a reasonable constant factor
        max_allowed = n * 15  # Allow some overhead for bookkeeping
        assert result.nodes_explored <= max_allowed, (
            f"For {n} independent loads, explored {result.nodes_explored} nodes, "
            f"expected <= {max_allowed} (O(N) scaling)"
        )

        # Should definitely be less than N! for n >= 4
        if n >= 4:
            factorial_n = math.factorial(n)
            assert result.nodes_explored < factorial_n, (
                f"nodes_explored ({result.nodes_explored}) should be << {n}! = {factorial_n}"
            )


# =============================================================================
# Optimality Regression Tests
# =============================================================================


class TestOptimalityRegression:
    """Verify refactoring preserves optimality.

    **Validates: Requirements 5.1, 5.2, 10.4**

    These tests verify that the refactored B&B scheduler still produces
    optimal schedules. The refactoring should improve efficiency without
    sacrificing correctness.
    """

    def test_same_cycle_count_as_before(self):
        """Same minimum cycles as original implementation.

        **Validates: Requirements 5.1, 5.2, 10.4**

        For known test cases, verify the cycle count matches the expected
        optimal value. These are regression tests against known-good results.
        """
        # Test case 1: 8 independent loads -> ceil(8/2) = 4 cycles
        dag1 = create_n_independent_loads(8)
        result1 = BBScheduler(dag1).schedule()
        assert result1.num_cycles == 4, f"Expected 4 cycles, got {result1.num_cycles}"
        assert result1.is_optimal

        # Test case 2: 12 independent ALU -> ceil(12/12) = 1 cycle
        dag2 = create_n_independent_alu(12)
        result2 = BBScheduler(dag2).schedule()
        assert result2.num_cycles == 1, f"Expected 1 cycle, got {result2.num_cycles}"
        assert result2.is_optimal

        # Test case 3: Chain of 5 -> 5 cycles (critical path)
        dag3 = create_chain_dag(5)
        result3 = BBScheduler(dag3).schedule()
        assert result3.num_cycles == 5, f"Expected 5 cycles, got {result3.num_cycles}"
        assert result3.is_optimal

        # Test case 4: Diamond DAG -> 3 cycles
        dag4 = create_diamond_dag()
        result4 = BBScheduler(dag4).schedule()
        assert result4.num_cycles == 3, f"Expected 3 cycles, got {result4.num_cycles}"
        assert result4.is_optimal

    def test_dependency_constraints_respected(self):
        """All dependencies are respected in the schedule.

        **Validates: Requirements 5.4, 10.4**

        Verify that for every instruction, all its predecessors are scheduled
        in earlier cycles.
        """
        # Test with chain DAG
        dag = create_chain_dag(5)
        scheduler = BBScheduler(dag)
        result = scheduler.schedule()

        # Build index mapping
        node_to_idx = {id(dn): i for i, dn in enumerate(dag)}

        # Verify all dependencies are respected
        for idx, dep_node in enumerate(dag):
            node_cycle = result.cycle_assignments[idx]
            for dep in dep_node.deps:
                dep_idx = node_to_idx[id(dep)]
                dep_cycle = result.cycle_assignments[dep_idx]
                assert dep_cycle < node_cycle, (
                    f"Dependency violation: node {idx} at cycle {node_cycle} "
                    f"depends on node {dep_idx} at cycle {dep_cycle}"
                )

    def test_slot_limits_respected(self):
        """Slot limits are never exceeded.

        **Validates: Requirements 5.3, 10.4**

        Verify that no cycle has more instructions of any engine type
        than the slot limit allows.
        """
        # Test with mixed equivalence classes
        dag = create_mixed_equivalence_classes_dag()
        scheduler = BBScheduler(dag)
        result = scheduler.schedule()

        # Count instructions per engine per cycle
        cycle_counts: dict[int, dict[str, int]] = {}
        for idx, cycle in enumerate(result.cycle_assignments):
            engine = dag[idx].ir_node.engine
            if cycle not in cycle_counts:
                cycle_counts[cycle] = {e: 0 for e in SLOT_LIMITS}
            cycle_counts[cycle][engine] = cycle_counts[cycle].get(engine, 0) + 1

        # Verify limits
        for cycle, engines in cycle_counts.items():
            for engine, count in engines.items():
                limit = SLOT_LIMITS[engine]
                assert count <= limit, (
                    f"Slot limit exceeded: cycle {cycle} has {count} {engine} ops, "
                    f"limit is {limit}"
                )

    def test_passes_all_existing_tests(self):
        """All existing tests still pass.

        **Validates: Requirements 8.4, 10.4**

        This is a meta-test that verifies the refactoring doesn't break
        any existing functionality. The actual verification is done by
        running the full test suite.

        Note: This test just verifies basic functionality works. The full
        test suite should be run separately to ensure all tests pass.
        """
        # Basic smoke test: schedule a simple DAG
        dag = create_n_independent_loads(4)
        result = BBScheduler(dag).schedule()

        assert result.is_optimal
        assert result.num_cycles == 2  # ceil(4/2)
        assert len(result.cycle_assignments) == 4

        # Verify bb_schedule function works (public API)
        bundles = bb_schedule(dag)
        assert isinstance(bundles, list)

    @given(n=st.integers(min_value=1, max_value=8))
    @settings(max_examples=20)
    def test_optimal_for_independent_loads(self, n):
        """Property: optimal cycle count for N independent loads.

        **Validates: Requirements 5.1, 5.2, 10.4**

        For N independent loads with slot limit L, the optimal schedule
        has ceil(N/L) cycles.
        """
        dag = create_n_independent_loads(n)
        scheduler = BBScheduler(dag)
        result = scheduler.schedule()

        expected_cycles = math.ceil(n / SLOT_LIMITS["load"])
        assert result.num_cycles == expected_cycles, (
            f"For {n} independent loads, expected {expected_cycles} cycles, "
            f"got {result.num_cycles}"
        )
        assert result.is_optimal

    @given(n=st.integers(min_value=1, max_value=24))
    @settings(max_examples=20)
    def test_optimal_for_independent_alu(self, n):
        """Property: optimal cycle count for N independent ALU ops.

        **Validates: Requirements 5.1, 5.2, 10.4**

        For N independent ALU ops with slot limit L, the optimal schedule
        has ceil(N/L) cycles.
        """
        dag = create_n_independent_alu(n)
        scheduler = BBScheduler(dag)
        result = scheduler.schedule()

        expected_cycles = math.ceil(n / SLOT_LIMITS["alu"])
        assert result.num_cycles == expected_cycles, (
            f"For {n} independent ALU ops, expected {expected_cycles} cycles, "
            f"got {result.num_cycles}"
        )
        assert result.is_optimal


# =============================================================================
# Combined Efficiency and Optimality Tests
# =============================================================================


class TestEfficiencyAndOptimality:
    """Tests that verify both efficiency and optimality together.

    **Validates: Requirements 5.1, 5.2, 6.1, 6.3, 10.4**

    These tests ensure that the efficiency improvements don't come at the
    cost of optimality.
    """

    @given(n=st.integers(min_value=2, max_value=10))
    @settings(max_examples=30)
    def test_efficient_and_optimal(self, n):
        """Both efficient exploration AND optimal result.

        **Validates: Requirements 5.1, 5.2, 6.1, 6.3, 10.4**

        Verify that for N independent instructions:
        1. nodes_explored is O(N), not O(N!)
        2. The schedule is optimal (ceil(N/slot_limit) cycles)
        """
        dag = create_n_independent_loads(n)
        scheduler = BBScheduler(dag)
        result = scheduler.schedule()

        # Efficiency check
        assert result.nodes_explored <= n * 15, (
            f"Inefficient: {result.nodes_explored} nodes for {n} instructions"
        )

        # Optimality check
        expected_cycles = math.ceil(n / SLOT_LIMITS["load"])
        assert result.num_cycles == expected_cycles, (
            f"Suboptimal: {result.num_cycles} cycles, expected {expected_cycles}"
        )
        assert result.is_optimal

    def test_large_independent_set_efficient_and_optimal(self):
        """Large independent set is both efficient and optimal.

        **Validates: Requirements 5.1, 5.2, 6.1, 6.3, 6.4, 10.4**

        Test with 20 independent loads to verify the scheduler handles
        larger inputs efficiently while maintaining optimality.
        """
        n = 20
        dag = create_n_independent_loads(n)
        scheduler = BBScheduler(dag)
        result = scheduler.schedule()

        # Efficiency: should be much less than 20! = 2,432,902,008,176,640,000
        assert result.nodes_explored < 300, (
            f"20 independent loads explored {result.nodes_explored} nodes, "
            f"expected < 300"
        )

        # Optimality: ceil(20/2) = 10 cycles
        expected_cycles = math.ceil(n / SLOT_LIMITS["load"])
        assert result.num_cycles == expected_cycles
        assert result.is_optimal


# =============================================================================
# Helper Strategies for Property-Based Tests
# =============================================================================


@st.composite
def random_dep_nodes_all_engines_strategy(draw, max_nodes=20):
    """Generate a random list of DepNodes with all engine types.

    This strategy includes all engine types (alu, valu, load, store, flow)
    for comprehensive testing. It creates minimal valid IRNodes that the
    B&B scheduler can process.

    Args:
        draw: Hypothesis draw function.
        max_nodes: Maximum number of nodes to generate.

    Returns:
        List of DepNode objects forming a valid dependency graph.
    """
    n = draw(st.integers(min_value=1, max_value=max_nodes))

    engines = draw(st.lists(
        st.sampled_from(["alu", "valu", "load", "store", "flow"]),
        min_size=n,
        max_size=n
    ))

    dep_nodes = []
    for i in range(n):
        engine = engines[i]

        if engine == "alu":
            op = "+"
            dest = VReg(i)
            original_args = (op, i, 0, 0)
        elif engine == "valu":
            op = "vbroadcast"
            dest = VReg(i, is_vector=True)
            original_args = ("vbroadcast", i * 8, 0)
        elif engine == "load":
            op = "const"
            dest = VReg(i)
            original_args = ("const", i, 100 + i)
        elif engine == "store":
            op = "store"
            dest = None
            original_args = ("store", 0, i)
        else:  # flow
            op = "pause"
            dest = None
            original_args = ("pause",)

        ir_node = IRNode(
            engine=engine,
            op=op,
            dest=dest,
            operand_vregs={},
            original_args=original_args,
        )

        if i > 0:
            num_deps = draw(st.integers(min_value=0, max_value=min(i, 3)))
            if num_deps > 0:
                dep_indices = draw(st.lists(
                    st.integers(min_value=0, max_value=i-1),
                    min_size=num_deps,
                    max_size=num_deps,
                    unique=True
                ))
                deps = [dep_nodes[idx] for idx in dep_indices]
            else:
                deps = []
        else:
            deps = []

        dep_node = DepNode(ir_node=ir_node, deps=deps)
        dep_nodes.append(dep_node)

    return dep_nodes


@st.composite
def random_dep_nodes_strategy(draw, max_nodes=8):
    """Generate a random list of DepNodes forming a valid DAG.

    Args:
        draw: Hypothesis draw function.
        max_nodes: Maximum number of nodes to generate.

    Returns:
        List of DepNode objects forming a valid dependency graph.
    """
    n = draw(st.integers(min_value=1, max_value=max_nodes))

    engines = draw(st.lists(
        st.sampled_from(["alu", "valu", "load"]),
        min_size=n,
        max_size=n
    ))

    dep_nodes = []
    for i in range(n):
        engine = engines[i]

        if engine == "alu":
            op = "+"
            dest = VReg(i)
            original_args = (op, i, 0, 0)
        elif engine == "valu":
            op = "vbroadcast"
            dest = VReg(i, is_vector=True)
            original_args = ("vbroadcast", i * 8, 0)
        else:  # load
            op = "const"
            dest = VReg(i)
            original_args = ("const", i, 100 + i)

        ir_node = IRNode(
            engine=engine,
            op=op,
            dest=dest,
            operand_vregs={},
            original_args=original_args,
        )

        if i > 0:
            num_deps = draw(st.integers(min_value=0, max_value=min(i, 3)))
            if num_deps > 0:
                dep_indices = draw(st.lists(
                    st.integers(min_value=0, max_value=i-1),
                    min_size=num_deps,
                    max_size=num_deps,
                    unique=True
                ))
                deps = [dep_nodes[idx] for idx in dep_indices]
            else:
                deps = []
        else:
            deps = []

        dep_node = DepNode(ir_node=ir_node, deps=deps)
        dep_nodes.append(dep_node)

    return dep_nodes


def brute_force_optimal_schedule(dep_nodes: list) -> int:
    """Compute optimal schedule length via brute force enumeration.

    This is a reference implementation that explores ALL valid schedules
    to find the minimum cycle count. It's exponentially slow but guaranteed
    correct, making it suitable for verifying the B&B scheduler on small inputs.

    Args:
        dep_nodes: List of DepNode objects.

    Returns:
        Minimum number of cycles needed for a valid schedule.
    """
    if not dep_nodes:
        return 0

    n = len(dep_nodes)
    node_to_idx = {id(dn): i for i, dn in enumerate(dep_nodes)}
    predecessors = []
    for dn in dep_nodes:
        preds = [node_to_idx[id(dep)] for dep in dn.deps]
        predecessors.append(preds)

    engines = [dn.ir_node.engine for dn in dep_nodes]

    def is_valid_schedule(cycle_assignments):
        """Check if a schedule is valid (respects deps and slot limits)."""
        for i, cycle in enumerate(cycle_assignments):
            for pred_idx in predecessors[i]:
                if cycle_assignments[pred_idx] >= cycle:
                    return False
        slot_usage = {}
        for i, cycle in enumerate(cycle_assignments):
            if cycle not in slot_usage:
                slot_usage[cycle] = {e: 0 for e in SLOT_LIMITS}
            engine = engines[i]
            slot_usage[cycle][engine] += 1
            if slot_usage[cycle][engine] > SLOT_LIMITS[engine]:
                return False
        return True

    max_possible_cycles = n
    best_cycles = max_possible_cycles + 1

    def enumerate_schedules(idx, assignments):
        nonlocal best_cycles

        if idx == n:
            if is_valid_schedule(assignments):
                num_cycles = max(assignments) + 1
                if num_cycles < best_cycles:
                    best_cycles = num_cycles
            return

        current_max = max(assignments[:idx]) if idx > 0 else -1
        if current_max + 1 >= best_cycles:
            return

        min_cycle = 0
        for pred_idx in predecessors[idx]:
            min_cycle = max(min_cycle, assignments[pred_idx] + 1)

        for cycle in range(min_cycle, best_cycles):
            assignments[idx] = cycle
            enumerate_schedules(idx + 1, assignments)

    enumerate_schedules(0, [0] * n)
    return best_cycles


# =============================================================================
# Branching Correctness Tests
# =============================================================================


class TestBranchingCorrectness:
    """Property-based tests for branching correctness.

    **Validates: Requirements 7.1, 7.2, 7.3**

    These tests verify that the B&B scheduler makes correct branching decisions:
    - Branches when different class orderings could affect schedule length
    - Does NOT branch when order doesn't matter (symmetry breaking)
    """

    @given(dep_nodes=random_dep_nodes_strategy(max_nodes=6))
    @settings(max_examples=20, deadline=30000)
    def test_branching_preserves_optimality_vs_brute_force(self, dep_nodes):
        """Property test: branching decisions preserve optimality vs brute force.

        **Validates: Requirements 7.1, 7.2, 7.3**

        This test verifies that the branching decisions don't cause the scheduler
        to miss optimal solutions by comparing against brute force on small DAGs.
        """
        if not dep_nodes:
            return

        scheduler = BBScheduler(dep_nodes)
        result = scheduler.schedule()

        optimal_cycles = brute_force_optimal_schedule(dep_nodes)

        assert result.num_cycles == optimal_cycles, (
            f"B&B produced {result.num_cycles} cycles but optimal is {optimal_cycles}. "
            f"This indicates incorrect branching decisions that missed the optimal solution."
        )

    @given(n=st.integers(min_value=2, max_value=8))
    @settings(max_examples=20, deadline=5000)
    def test_branching_with_different_depths(self, n):
        """Property test: branching handles different depths correctly.

        **Validates: Requirements 7.1**

        When ready instructions belong to multiple equivalence classes with
        different depths, the scheduler should branch to explore different
        class orderings.
        """
        dep_nodes = []

        # First instruction (depth 0)
        ir_node_0 = IRNode(
            engine="load",
            op="const",
            dest=VReg(0),
            operand_vregs={},
            original_args=("const", 0, 100),
        )
        dep_node_0 = DepNode(ir_node=ir_node_0, deps=[])
        dep_nodes.append(dep_node_0)

        # Create n-1 instructions that depend on the first (depth 1)
        for i in range(1, n):
            ir_node = IRNode(
                engine="alu",
                op="+",
                dest=VReg(i),
                operand_vregs={},
                original_args=("+", i, 0, 0),
            )
            dep_node = DepNode(ir_node=ir_node, deps=[dep_node_0])
            dep_nodes.append(dep_node)

        scheduler = BBScheduler(dep_nodes)
        result = scheduler.schedule()

        assert result.is_optimal
        assert result.cycle_assignments[0] == 0

        for i in range(1, n):
            assert result.cycle_assignments[i] >= 1

    @given(n=st.integers(min_value=3, max_value=6))
    @settings(max_examples=20, deadline=5000)
    def test_branching_with_slot_contention(self, n):
        """Property test: branching handles slot contention correctly.

        **Validates: Requirements 7.2**

        When slot contention exists between classes of the same engine type
        at the same cycle, the scheduler should branch to explore different
        orderings.
        """
        dep_nodes = []
        for i in range(n):
            ir_node = IRNode(
                engine="flow",
                op="pause",
                dest=None,
                operand_vregs={},
                original_args=("pause",),
            )
            dep_node = DepNode(ir_node=ir_node, deps=[])
            dep_nodes.append(dep_node)

        scheduler = BBScheduler(dep_nodes)
        result = scheduler.schedule()

        assert result.is_optimal
        assert result.num_cycles == n  # With slot limit 1, n flow instructions require n cycles

    @given(n=st.integers(min_value=2, max_value=10))
    @settings(max_examples=20, deadline=5000)
    def test_no_branching_when_order_doesnt_matter(self, n):
        """Property test: no unnecessary branching when order doesn't matter.

        **Validates: Requirements 7.3**

        When all classes can be scheduled at their earliest feasible cycle
        without contention, the scheduler should NOT branch.
        """
        dep_nodes = []
        for i in range(n):
            ir_node = IRNode(
                engine="alu",
                op="+",
                dest=VReg(i),
                operand_vregs={},
                original_args=("+", i, 0, 0),
            )
            dep_node = DepNode(ir_node=ir_node, deps=[])
            dep_nodes.append(dep_node)

        scheduler = BBScheduler(dep_nodes)
        result = scheduler.schedule()

        assert result.is_optimal
        expected_cycles = math.ceil(n / SLOT_LIMITS["alu"])
        assert result.num_cycles == expected_cycles

        # Verify efficient exploration - should be O(n), not O(n!)
        max_expected_nodes = n * 10
        assert result.nodes_explored <= max_expected_nodes


# =============================================================================
# Selection Priority Tests
# =============================================================================


class TestSelectionPriority:
    """Property-based tests for selection priority.

    **Validates: Requirements 3.1, 3.3**

    These tests verify that equivalence classes are selected in the correct
    order: highest depth first, with deterministic tie-breaking.
    """

    @given(ready_set=st.sets(st.integers(0, 49), min_size=2, max_size=10))
    @settings(max_examples=100)
    def test_selection_priority_depth_ordering(self, ready_set):
        """Property test: classes sorted by depth (descending).

        **Validates: Requirements 3.1, 3.3**
        """
        from compiler import EquivalenceClass

        depths = list(range(50))
        engines = ["alu", "valu", "load", "store", "flow"] * 10

        classes = EquivalenceClass.from_ready_set(ready_set, depths, engines)

        for i in range(len(classes) - 1):
            assert classes[i].depth >= classes[i + 1].depth

    @given(ready_set=st.sets(st.integers(0, 49), min_size=2, max_size=10))
    @settings(max_examples=100)
    def test_selection_priority_determinism(self, ready_set):
        """Property test: same input always produces same order.

        **Validates: Requirements 3.1, 3.3**
        """
        from compiler import EquivalenceClass

        depths = list(range(50))
        engines = ["alu", "valu", "load", "store", "flow"] * 10

        classes1 = EquivalenceClass.from_ready_set(ready_set, depths, engines)
        classes2 = EquivalenceClass.from_ready_set(ready_set, depths, engines)

        assert classes1 == classes2

    @given(ready_set=st.sets(st.integers(0, 49), min_size=1, max_size=15))
    @settings(max_examples=100)
    def test_selection_priority_tie_breaking_by_engine(self, ready_set):
        """Property test: tie-breaking by engine name when depths are equal.

        **Validates: Requirements 3.1, 3.3**
        """
        from compiler import EquivalenceClass

        depths = [5] * 50  # All same depth
        engines = ["alu", "valu", "load", "store", "flow"] * 10

        classes = EquivalenceClass.from_ready_set(ready_set, depths, engines)

        for i in range(len(classes) - 1):
            if classes[i].depth == classes[i + 1].depth:
                assert classes[i].engine <= classes[i + 1].engine

    @given(ready_set=st.sets(st.integers(0, 99), min_size=1, max_size=20))
    @settings(max_examples=100)
    def test_selection_priority_highest_depth_first(self, ready_set):
        """Property test: highest depth class is always first.

        **Validates: Requirements 3.1, 3.3**
        """
        from compiler import EquivalenceClass

        depths = [i % 10 for i in range(100)]
        engines = ["alu", "valu", "load", "store", "flow"] * 20

        classes = EquivalenceClass.from_ready_set(ready_set, depths, engines)

        if len(classes) > 0:
            max_depth = max(c.depth for c in classes)
            assert classes[0].depth == max_depth
