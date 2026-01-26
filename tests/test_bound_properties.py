"""
Property-based tests for bound admissibility.

These tests verify that lower bounds are always admissible:
lower_bound(state) <= optimal_solution

An admissible bound never overestimates the true cost, which is
essential for B&B correctness - we must never prune optimal solutions.
"""

import pytest
from hypothesis import given, strategies as st, settings, assume

from compiler.types import VReg, IRNode, DepNode
from compiler.bounds import BoundCalc, GraphInfo, _build_graph_info
from compiler.state import SearchState
from compiler.search import BBScheduler


class TestBoundAdmissibility:
    """Property tests for bound admissibility."""

    @given(
        n_alu=st.integers(min_value=0, max_value=20),
        n_valu=st.integers(min_value=0, max_value=20),
        n_load=st.integers(min_value=0, max_value=20),
        n_flow=st.integers(min_value=0, max_value=10),
    )
    @settings(max_examples=50, deadline=30000)
    def test_initial_bound_admissible(self, n_alu, n_valu, n_load, n_flow):
        """Initial lower bound should never exceed optimal solution.

        Property: lower_bound(empty_state) <= optimal_cycles
        """
        total = n_alu + n_valu + n_load + n_flow
        assume(total > 0)  # Need at least one instruction

        # Create independent instructions with valid ops
        dep_nodes = []
        idx = 0
        engine_ops = [
            ("alu", "+", n_alu),
            ("valu", "+", n_valu),
            ("load", "const", n_load),
            ("flow", "pause", n_flow),
        ]
        for engine, op, count in engine_ops:
            for _ in range(count):
                has_dest = engine not in ("flow",)
                ir = IRNode(
                    engine=engine,
                    op=op,
                    dest=VReg(id=idx) if has_dest else None,
                    operand_vregs={},
                    original_args=(op, idx, 0, 0) if engine != "flow" else ("pause",),
                    uses=[],
                )
                dep_nodes.append(DepNode(ir_node=ir))
                idx += 1

        # Compute bounds
        graph_info = _build_graph_info(dep_nodes)
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        state.init_incremental(graph_info.engines, graph_info.depths)
        for i in range(len(dep_nodes)):
            state.ready.add(i)

        initial_lb = bound_calc.lower_bound(state)

        # Get optimal solution
        scheduler = BBScheduler(dep_nodes)
        result = scheduler.schedule()

        assert initial_lb <= result.num_cycles, (
            f"Initial bound {initial_lb} exceeds optimal {result.num_cycles}. "
            f"Instructions: {n_alu} ALU, {n_valu} VALU, {n_load} load, {n_flow} flow"
        )

    @given(chain_length=st.integers(min_value=1, max_value=50))
    @settings(max_examples=30, deadline=5000)
    def test_chain_bound_admissible(self, chain_length):
        """Bound for dependency chain should equal chain length.

        A chain of n instructions has critical path n, so optimal = n cycles.
        The bound should be exactly n (tight bound).
        """
        dep_nodes = []
        for i in range(chain_length):
            ir = IRNode(
                engine="alu",
                op="+",
                dest=VReg(id=i),
                operand_vregs={2: (VReg(id=i-1), 0)} if i > 0 else {},
                original_args=("+", i, i-1 if i > 0 else 0, 0),
                uses=[VReg(id=i-1)] if i > 0 else [],
            )
            dn = DepNode(ir_node=ir)
            if i > 0:
                dn.deps.append(dep_nodes[i-1])
            dep_nodes.append(dn)

        graph_info = _build_graph_info(dep_nodes)
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        state.init_incremental(graph_info.engines, graph_info.depths)
        state.ready.add(0)  # Only first instruction is ready

        initial_lb = bound_calc.lower_bound(state)

        # Chain of length n requires exactly n cycles
        assert initial_lb == chain_length, (
            f"Chain bound {initial_lb} should equal chain length {chain_length}"
        )

    @given(
        n_instructions=st.integers(min_value=1, max_value=30),
        n_scheduled=st.integers(min_value=0, max_value=15),
    )
    @settings(max_examples=50, deadline=10000)
    def test_partial_schedule_bound_admissible(self, n_instructions, n_scheduled):
        """Bound after partial scheduling should still be admissible.

        Property: For any partial schedule, lower_bound <= optimal_remaining
        """
        assume(n_scheduled < n_instructions)

        # Create independent instructions
        dep_nodes = []
        for i in range(n_instructions):
            ir = IRNode(
                engine="alu",
                op="+",
                dest=VReg(id=i),
                operand_vregs={},
                original_args=("+", i, 0, 0),
                uses=[],
            )
            dep_nodes.append(DepNode(ir_node=ir))

        graph_info = _build_graph_info(dep_nodes)
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        state.init_incremental(graph_info.engines, graph_info.depths)
        for i in range(n_instructions):
            state.ready.add(i)

        # Schedule some instructions
        for i in range(n_scheduled):
            cycle = i // 12  # Pack into cycles respecting ALU limit
            state.schedule_instruction(i, cycle, "alu")

        # Compute bound on remaining
        lb = bound_calc.lower_bound(state)

        # Get optimal for full problem
        scheduler = BBScheduler(dep_nodes)
        result = scheduler.schedule()

        assert lb <= result.num_cycles, (
            f"Partial bound {lb} exceeds optimal {result.num_cycles} "
            f"after scheduling {n_scheduled}/{n_instructions}"
        )


class TestBoundMonotonicity:
    """Tests for bound monotonicity properties."""

    @given(n=st.integers(min_value=2, max_value=30))
    @settings(max_examples=30, deadline=5000)
    def test_bound_non_decreasing_as_schedule_progresses(self, n):
        """Lower bound should be non-decreasing as we schedule more instructions.

        This isn't strictly required for correctness, but violations might
        indicate a bug in bound computation.
        """
        dep_nodes = []
        for i in range(n):
            ir = IRNode(
                engine="flow",  # 1 slot per cycle = easy to reason about
                op="pause",
                dest=None,
                operand_vregs={},
                original_args=("pause",),
                uses=[],
            )
            dep_nodes.append(DepNode(ir_node=ir))

        graph_info = _build_graph_info(dep_nodes)
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        state.init_incremental(graph_info.engines, graph_info.depths)
        for i in range(n):
            state.ready.add(i)

        bounds = []
        for i in range(n):
            lb = bound_calc.lower_bound(state)
            bounds.append(lb)
            state.schedule_instruction(i, i, "flow")

        # For flow instructions (1 per cycle), bound should stay at n
        # until we've scheduled enough that remaining < n
        for i, lb in enumerate(bounds):
            remaining = n - i
            assert lb >= remaining, (
                f"Bound {lb} at step {i} is less than remaining {remaining}"
            )


class TestCriticalPathBound:
    """Tests specifically for critical path bound tightness."""

    def test_critical_path_considers_predecessor_cycles(self):
        """Critical path bound should consider when predecessors are scheduled.

        If predecessor is scheduled at cycle 5, successor can't start before 6.
        """
        # Create: A -> B -> C chain
        dep_nodes = []
        for i in range(3):
            ir = IRNode(
                engine="alu",
                op="+",
                dest=VReg(id=i),
                operand_vregs={2: (VReg(id=i-1), 0)} if i > 0 else {},
                original_args=("+", i, 0, 0),
                uses=[VReg(id=i-1)] if i > 0 else [],
            )
            dn = DepNode(ir_node=ir)
            if i > 0:
                dn.deps.append(dep_nodes[i-1])
            dep_nodes.append(dn)

        graph_info = _build_graph_info(dep_nodes)
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        state.init_incremental(graph_info.engines, graph_info.depths)
        state.ready.add(0)

        # Schedule A at cycle 0
        state.schedule_instruction(0, 0, "alu")
        state.ready.add(1)

        # Now B is ready, C depends on B
        # B has depth 1 (one more instruction after it)
        # B can start at cycle 1 (after A)
        # So completion = 1 + 1 + 1 = 3 cycles total
        lb = bound_calc.critical_path_bound(state)
        assert lb >= 3, f"Critical path bound {lb} should be at least 3"

        # Schedule B at cycle 5 (delayed)
        state.schedule_instruction(1, 5, "alu")
        state.ready.add(2)

        # Now C can't start until cycle 6
        # C has depth 0, so completion = 6 + 0 + 1 = 7
        lb = bound_calc.critical_path_bound(state)
        assert lb >= 7, f"Critical path bound {lb} should be at least 7 after B at cycle 5"
