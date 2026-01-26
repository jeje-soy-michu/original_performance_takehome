"""
Unit tests for the Branch-and-Bound scheduler.
"""

import pytest
from hypothesis import given, strategies as st, settings

from compiler import (
    SearchState,
    GraphInfo,
    BoundCalc,
    BBScheduler,
    _build_graph_info,
    _compute_depths,
    _select_instruction,
    _get_feasible_cycles,
    bb_schedule,
    VLEN,
    VReg,
    IRNode,
    DepNode,
)
from compiler.state import SLOT_LIMITS
from memory_verify import MemoryConstraintVerifier, MemoryConstraintError



class TestSelectInstruction:
    """Unit tests for _select_instruction function.

    The _select_instruction function selects the next instruction to schedule
    from the ready set, prioritizing instructions on the critical path
    (highest successor depth).

    **Validates: Requirements 4.1, 4.2, 4.3**
    """

    def test_select_instruction_single_ready(self):
        """Test selecting from a ready set with a single instruction."""
        ready = {0}
        depths = [5]

        result = _select_instruction(ready, depths)

        assert result == 0

    def test_select_instruction_empty_ready_raises(self):
        """Test that empty ready set raises ValueError."""
        ready = set()
        depths = [1, 2, 3]

        with pytest.raises(ValueError, match="Cannot select from empty ready set"):
            _select_instruction(ready, depths)

    def test_select_instruction_highest_depth_selected(self):
        """Test that instruction with highest depth is selected."""
        # Instruction 2 has highest depth (on critical path)
        ready = {0, 1, 2}
        depths = [1, 3, 5]

        result = _select_instruction(ready, depths)

        assert result == 2

    def test_select_instruction_all_same_depth(self):
        """Test selection when all ready instructions have same depth."""
        ready = {0, 1, 2}
        depths = [3, 3, 3]

        result = _select_instruction(ready, depths)

        # Any of the three is valid since they have equal depth
        assert result in ready

    def test_select_instruction_subset_of_all_nodes(self):
        """Test selection when ready set is a subset of all nodes."""
        # Only nodes 1 and 3 are ready
        ready = {1, 3}
        depths = [10, 5, 8, 7]  # Node 0 has highest depth but not ready

        result = _select_instruction(ready, depths)

        # Should select node 3 (depth 7) over node 1 (depth 5)
        assert result == 3

    def test_select_instruction_first_node_highest_depth(self):
        """Test when first node in ready set has highest depth."""
        ready = {0, 1, 2}
        depths = [10, 5, 3]

        result = _select_instruction(ready, depths)

        assert result == 0

    def test_select_instruction_last_node_highest_depth(self):
        """Test when last node in ready set has highest depth."""
        ready = {0, 1, 2}
        depths = [3, 5, 10]

        result = _select_instruction(ready, depths)

        assert result == 2

    def test_select_instruction_middle_node_highest_depth(self):
        """Test when middle node in ready set has highest depth."""
        ready = {0, 1, 2}
        depths = [3, 10, 5]

        result = _select_instruction(ready, depths)

        assert result == 1

    def test_select_instruction_large_ready_set(self):
        """Test selection from a large ready set."""
        ready = set(range(100))
        # Node 42 has the highest depth
        depths = [i if i != 42 else 1000 for i in range(100)]

        result = _select_instruction(ready, depths)

        assert result == 42

    def test_select_instruction_non_contiguous_ready_set(self):
        """Test selection from non-contiguous ready set indices."""
        ready = {5, 10, 15, 20}
        depths = [0, 1, 2, 3, 4, 100, 6, 7, 8, 9, 50, 11, 12, 13, 14, 75, 16, 17, 18, 19, 25]

        result = _select_instruction(ready, depths)

        # Node 5 has depth 100 (highest among ready set)
        assert result == 5

    def test_select_instruction_zero_depths(self):
        """Test selection when all depths are zero (all sink nodes)."""
        ready = {0, 1, 2}
        depths = [0, 0, 0]

        result = _select_instruction(ready, depths)

        # Any is valid since all have depth 0
        assert result in ready

    def test_select_instruction_tie_breaking_deterministic(self):
        """Test that tie-breaking is deterministic (max returns consistent result)."""
        ready = {0, 1, 2}
        depths = [5, 5, 5]

        # Call multiple times to verify determinism
        results = [_select_instruction(ready, depths) for _ in range(10)]

        # All results should be the same
        assert len(set(results)) == 1

    def test_select_instruction_single_high_depth_among_zeros(self):
        """Test selection when one instruction has high depth, others zero."""
        ready = {0, 1, 2, 3, 4}
        depths = [0, 0, 100, 0, 0]

        result = _select_instruction(ready, depths)

        assert result == 2

    def test_select_instruction_realistic_dag_scenario(self):
        """Test selection in a realistic DAG scenario.

        Simulates a linear chain where node 0 is the source (highest depth)
        and node 4 is the sink (depth 0).
        """
        # Linear chain: 0 -> 1 -> 2 -> 3 -> 4
        # depths: [4, 3, 2, 1, 0]
        ready = {0}  # Only source is initially ready
        depths = [4, 3, 2, 1, 0]

        result = _select_instruction(ready, depths)

        assert result == 0

    def test_select_instruction_diamond_dag_scenario(self):
        """Test selection in a diamond DAG scenario.

        Diamond: 0 -> 1, 0 -> 2, 1 -> 3, 2 -> 3
        After scheduling 0, both 1 and 2 are ready.
        """
        # depths: [2, 1, 1, 0]
        ready = {1, 2}  # Both branches ready after scheduling 0
        depths = [2, 1, 1, 0]

        result = _select_instruction(ready, depths)

        # Both have same depth, either is valid
        assert result in {1, 2}

    # =========================================================================
    # Tests for tie-breaking by most constrained (fewest feasible cycles)
    # =========================================================================

    def test_select_instruction_tie_break_by_index(self):
        """Test that tie-breaking uses lowest index when depths are equal.

        When two instructions have the same depth, the one with the lowest
        index should be selected (symmetry breaking).

        Note: We no longer compute feasible cycles for tie-breaking as this
        was a performance bottleneck. Simple index-based tie-breaking provides
        symmetry breaking without the performance cost.
        """
        # Setup: Two instructions with same depth
        ready = {0, 1}
        depths = [5, 5]

        # With same depth, lowest index should be selected
        result = _select_instruction(ready, depths)

        # Instruction 0 has lowest index, so should be selected
        assert result == 0

    def test_select_instruction_tie_break_depth_still_primary(self):
        """Test that depth is still the primary criterion even with tie-breaking.

        Even when one instruction has fewer feasible cycles, if another
        has higher depth, the higher depth instruction should be selected.
        """
        ready = {0, 1}
        depths = [10, 5]  # Instruction 0 has higher depth

        state = SearchState()
        predecessors = [[], []]
        engines = ["alu", "flow"]  # flow is more constrained

        # Even though instruction 1 (flow) is more constrained,
        # instruction 0 has higher depth and should be selected
        result = _select_instruction(ready, depths, state, predecessors, engines)

        assert result == 0

    def test_select_instruction_tie_break_with_dependencies(self):
        """Test tie-breaking uses lowest index regardless of dependencies.

        Note: We no longer compute feasible cycles for tie-breaking.
        With same depth, lowest index wins.
        """
        ready = {0, 1}
        depths = [3, 3]

        # With same depth, lowest index should be selected
        result = _select_instruction(ready, depths)

        # Instruction 0 has lowest index
        assert result == 0

    def test_select_instruction_tie_break_multiple_same_constraint(self):
        """Test selection when multiple instructions have same depth and constraints."""
        ready = {0, 1, 2}
        depths = [5, 5, 5]

        state = SearchState()
        predecessors = [[], [], []]
        engines = ["alu", "alu", "alu"]

        result = _select_instruction(ready, depths, state, predecessors, engines)

        # All have same depth and same feasible cycles - symmetry breaking
        # should select the lowest index (Requirement 9.1)
        assert result == 0

    def test_select_instruction_symmetry_breaking_lowest_index(self):
        """Test symmetry breaking selects lowest index among equivalent instructions.

        **Validates: Requirements 9.1**

        When two independent instructions of the same engine type are ready
        with the same depth and same number of feasible cycles, scheduling
        A before B is equivalent to scheduling B before A. We break this
        symmetry by always choosing the lower-indexed instruction first.
        """
        # Test with various ready sets to ensure lowest index is always selected
        test_cases = [
            ({0, 1, 2}, 0),      # Lowest is 0
            ({5, 10, 15}, 5),    # Lowest is 5
            ({100, 50, 75}, 50), # Lowest is 50
            ({3, 7}, 3),         # Lowest is 3
        ]

        for ready, expected in test_cases:
            # All instructions have same depth
            max_idx = max(ready) + 1
            depths = [5] * max_idx

            state = SearchState()
            predecessors = [[] for _ in range(max_idx)]
            engines = ["alu"] * max_idx  # Same engine type

            result = _select_instruction(ready, depths, state, predecessors, engines)

            assert result == expected, (
                f"Expected lowest index {expected} from ready set {ready}, got {result}"
            )

    def test_select_instruction_symmetry_breaking_deterministic(self):
        """Test that symmetry breaking produces deterministic results.

        **Validates: Requirements 9.1**

        Multiple calls with the same inputs should always return the same result.
        """
        ready = {5, 10, 15, 20}
        depths = [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3]

        state = SearchState()
        predecessors = [[] for _ in range(21)]
        engines = ["valu"] * 21

        # Call multiple times
        results = [
            _select_instruction(ready, depths, state, predecessors, engines)
            for _ in range(10)
        ]

        # All results should be the same (lowest index = 5)
        assert all(r == 5 for r in results), f"Results not deterministic: {results}"

    def test_select_instruction_symmetry_breaking_respects_depth_priority(self):
        """Test that depth is still primary criterion over symmetry breaking.

        **Validates: Requirements 4.1, 9.1**

        Symmetry breaking (lowest index) should only apply when depth and
        feasible cycles are equal. Higher depth should still win.
        """
        ready = {0, 1, 2}
        # Instruction 2 has highest depth, even though it has highest index
        depths = [3, 3, 5]

        state = SearchState()
        predecessors = [[], [], []]
        engines = ["alu", "alu", "alu"]

        result = _select_instruction(ready, depths, state, predecessors, engines)

        # Instruction 2 should be selected due to higher depth
        assert result == 2

    def test_select_instruction_symmetry_breaking_respects_feasibility_priority(self):
        """Test that feasible cycles is secondary criterion over symmetry breaking.

        **Validates: Requirements 4.2, 9.1**

        Symmetry breaking (lowest index) should only apply when both depth
        and feasible cycles are equal. Fewer feasible cycles should win.
        """
        ready = {0, 1, 2}
        depths = [5, 5, 5]  # Same depth

        state = SearchState()
        # Fill some slots to make instruction 2 more constrained
        state.slots_used = {
            0: {"alu": 12},  # ALU full at cycle 0
            1: {"alu": 12},  # ALU full at cycle 1
        }
        state.max_cycle = 2

        predecessors = [[], [], []]
        # Instruction 2 is load (can use cycles 0, 1, 2 = 3 options)
        # Instructions 0, 1 are alu (can only use cycle 2 = 1 option each)
        engines = ["alu", "alu", "load"]

        result = _select_instruction(ready, depths, state, predecessors, engines)

        # Instructions 0 and 1 are more constrained (1 feasible cycle each)
        # Between them, symmetry breaking should select 0 (lowest index)
        assert result == 0

    def test_select_instruction_tie_break_slot_limits_affect_feasibility(self):
        """Test that slot limits affect feasible cycle count for tie-breaking.

        When a slot is full at certain cycles, those cycles are not feasible.
        """
        ready = {0, 1}
        depths = [5, 5]

        state = SearchState()
        # Fill all load slots at cycles 0 and 1
        state.slots_used = {
            0: {"load": 2},  # Load limit is 2
            1: {"load": 2},
        }
        state.max_cycle = 2

        predecessors = [[], []]
        engines = ["load", "alu"]

        result = _select_instruction(ready, depths, state, predecessors, engines)

        # Instruction 0 (load) can only be scheduled at cycle 2 (1 option)
        # Instruction 1 (alu) can be scheduled at cycles 0, 1, 2 (3 options)
        # Instruction 0 is more constrained
        assert result == 0

    def test_select_instruction_without_state_falls_back_to_depth_only(self):
        """Test that without state parameters, only depth is used."""
        ready = {0, 1}
        depths = [3, 5]

        # Call without state parameters - should use depth only
        result = _select_instruction(ready, depths)

        # Instruction 1 has higher depth
        assert result == 1

    def test_select_instruction_with_none_state_falls_back(self):
        """Test that None state parameters fall back to depth-only selection."""
        ready = {0, 1}
        depths = [3, 5]

        result = _select_instruction(ready, depths, None, None, None)

        # Should fall back to depth-only, instruction 1 has higher depth
        assert result == 1


# =============================================================================
# Property-Based Tests for Bound Computation
# =============================================================================

from hypothesis import given, strategies as st, settings


def reference_critical_path(successors: list[list[int]]) -> list[int]:
    """Reference implementation of depth computation using DFS.

    This is a simple, obviously-correct implementation used to verify
    the BoundCalc.critical_path_bound() implementation.

    Depth is defined as the longest path from a node to any sink node
    (node with no successors). A sink node has depth 0.

    Args:
        successors: For each node index, a list of successor indices.

    Returns:
        List of depths, one per node. depths[i] is the longest path
        from node i to any sink.
    """
    n = len(successors)
    if n == 0:
        return []

    depths = [-1] * n

    def dfs(node: int) -> int:
        if depths[node] != -1:
            return depths[node]
        if not successors[node]:  # Sink node
            depths[node] = 0
        else:
            depths[node] = 1 + max(dfs(succ) for succ in successors[node])
        return depths[node]

    for i in range(n):
        dfs(i)
    return depths


@st.composite
def random_dag_strategy(draw, max_nodes=10):
    """Generate a random DAG with up to max_nodes nodes.

    The DAG is generated by only allowing edges from lower-indexed nodes
    to higher-indexed nodes, which guarantees acyclicity.

    Returns:
        Tuple of (predecessors, successors, engines) where:
        - predecessors[i] is a list of predecessor indices for node i
        - successors[i] is a list of successor indices for node i
        - engines[i] is the engine type for node i
    """
    n = draw(st.integers(min_value=1, max_value=max_nodes))

    # Generate edges ensuring DAG property (only forward edges)
    predecessors = [[] for _ in range(n)]
    successors = [[] for _ in range(n)]

    for i in range(1, n):
        # Each node can have edges from earlier nodes
        num_preds = draw(st.integers(min_value=0, max_value=min(i, 3)))
        if num_preds > 0:
            pred_indices = draw(st.lists(
                st.integers(min_value=0, max_value=i-1),
                min_size=num_preds,
                max_size=num_preds,
                unique=True
            ))
            predecessors[i] = pred_indices
            for pred in pred_indices:
                successors[pred].append(i)

    # Generate engine types
    engines = draw(st.lists(
        st.sampled_from(["alu", "valu", "load", "store", "flow"]),
        min_size=n,
        max_size=n
    ))

    return predecessors, successors, engines



class TestGetFeasibleCycles:
    """Unit tests for _get_feasible_cycles function.

    Tests the function that returns valid cycles for scheduling an instruction,
    from earliest_cycle up to max_cycle + 1, filtered by slot availability.

    Validates: Requirements 4.1, 4.2, 4.3
    """

    def test_no_predecessors_empty_state(self):
        """Test with no predecessors and empty state - should return [0, 1]."""
        state = SearchState()
        # max_cycle is 0, so range is [0, 0+1+1) = [0, 2) = [0, 1]
        # With no slots used, both should be feasible
        result = _get_feasible_cycles(state, idx=0, predecessors=[], engine="alu")
        assert result == [0, 1]

    def test_no_predecessors_with_scheduled_instructions(self):
        """Test with no predecessors but some instructions already scheduled."""
        state = SearchState()
        state.ready.add(0)
        state.schedule_instruction(idx=0, cycle=2, engine="alu")
        # max_cycle is 3, earliest is 0
        # Returns all cycles from earliest (0) to max_cycle+1 (4)
        result = _get_feasible_cycles(state, idx=1, predecessors=[], engine="valu")
        assert result == [0, 1, 2, 3, 4]

    def test_single_predecessor(self):
        """Test with a single predecessor - earliest cycle is predecessor + 1."""
        state = SearchState()
        state.ready.add(0)
        state.schedule_instruction(idx=0, cycle=2, engine="alu")
        # Predecessor at cycle 2, so earliest is 3
        # max_cycle is 3, so range is [3, 4]
        result = _get_feasible_cycles(state, idx=1, predecessors=[0], engine="valu")
        assert result == [3, 4]

    def test_multiple_predecessors(self):
        """Test with multiple predecessors - earliest is max(pred cycles) + 1."""
        state = SearchState()
        state.ready.add(0)
        state.ready.add(1)
        state.ready.add(2)
        state.schedule_instruction(idx=0, cycle=0, engine="alu")
        state.schedule_instruction(idx=1, cycle=3, engine="alu")
        state.schedule_instruction(idx=2, cycle=1, engine="alu")
        # max predecessor cycle is 3, so earliest is 4
        # max_cycle is 4, so range is [4, 5]
        result = _get_feasible_cycles(state, idx=3, predecessors=[0, 1, 2], engine="valu")
        assert result == [4, 5]

    def test_slot_limit_filters_cycles(self):
        """Test that cycles at slot limit are filtered out."""
        state = SearchState()
        # Fill up flow slot at cycle 0 (limit is 1)
        state.ready.add(0)
        state.schedule_instruction(idx=0, cycle=0, engine="flow")
        # max_cycle is 1, so range would be [0, 2]
        # But cycle 0 is full for flow, so only [1, 2] should be returned
        result = _get_feasible_cycles(state, idx=1, predecessors=[], engine="flow")
        assert result == [1, 2]

    def test_slot_limit_with_predecessors(self):
        """Test slot limit filtering combined with predecessor constraints."""
        state = SearchState()
        state.ready.add(0)
        state.ready.add(1)
        # Schedule predecessor at cycle 1
        state.schedule_instruction(idx=0, cycle=1, engine="alu")
        # Fill flow slot at cycle 2
        state.schedule_instruction(idx=1, cycle=2, engine="flow")
        # Instruction depends on idx=0 (cycle 1), so earliest is 2
        # max_cycle is 3, so range is [2, 4]
        # But cycle 2 is full for flow, so [3, 4] should be returned
        result = _get_feasible_cycles(state, idx=2, predecessors=[0], engine="flow")
        assert result == [3, 4]

    def test_all_cycles_full(self):
        """Test when all feasible cycles are at slot limit - returns empty list."""
        state = SearchState()
        # Fill flow slot at cycles 0 and 1
        state.ready.add(0)
        state.ready.add(1)
        state.schedule_instruction(idx=0, cycle=0, engine="flow")
        state.schedule_instruction(idx=1, cycle=1, engine="flow")
        # max_cycle is 2, so range is [0, 3]
        # Cycles 0 and 1 are full, but 2 and 3 should be available
        result = _get_feasible_cycles(state, idx=2, predecessors=[], engine="flow")
        assert result == [2, 3]

    def test_extends_schedule_by_one_cycle(self):
        """Test that max_cycle + 1 is included in feasible cycles."""
        state = SearchState()
        state.ready.add(0)
        state.schedule_instruction(idx=0, cycle=0, engine="alu")
        # max_cycle is 1
        # Range should be [0, 2] (includes max_cycle + 1 = 2)
        result = _get_feasible_cycles(state, idx=1, predecessors=[], engine="valu")
        assert 2 in result
        assert result == [0, 1, 2]

    def test_different_engine_types(self):
        """Test feasible cycles for different engine types."""
        state = SearchState()
        # Fill up some slots at cycle 0
        for i in range(12):  # Fill all ALU slots
            state.ready.add(i)
            state.schedule_instruction(idx=i, cycle=0, engine="alu")

        # ALU should not have cycle 0 available
        result_alu = _get_feasible_cycles(state, idx=100, predecessors=[], engine="alu")
        assert 0 not in result_alu

        # But VALU should have cycle 0 available
        result_valu = _get_feasible_cycles(state, idx=100, predecessors=[], engine="valu")
        assert 0 in result_valu

    def test_ascending_order(self):
        """Test that feasible cycles are returned in ascending order."""
        state = SearchState()
        state.ready.add(0)
        state.schedule_instruction(idx=0, cycle=5, engine="alu")
        # max_cycle is 6, range is [0, 7]
        result = _get_feasible_cycles(state, idx=1, predecessors=[], engine="valu")
        assert result == sorted(result)
        assert result == [0, 1, 2, 3, 4, 5, 6, 7]

    def test_predecessor_at_cycle_zero(self):
        """Test with predecessor at cycle 0 - earliest is 1."""
        state = SearchState()
        state.ready.add(0)
        state.schedule_instruction(idx=0, cycle=0, engine="alu")
        # Predecessor at cycle 0, so earliest is 1
        # max_cycle is 1, so range is [1, 2]
        result = _get_feasible_cycles(state, idx=1, predecessors=[0], engine="valu")
        assert result == [1, 2]

    def test_max_cycle_zero_no_predecessors(self):
        """Test edge case: max_cycle=0 with no predecessors."""
        state = SearchState()
        # max_cycle is 0, range is [0, 1]
        result = _get_feasible_cycles(state, idx=0, predecessors=[], engine="alu")
        assert result == [0, 1]

    def test_load_slot_limit(self):
        """Test load engine slot limit (2 per cycle)."""
        state = SearchState()
        state.ready.add(0)
        state.ready.add(1)
        state.schedule_instruction(idx=0, cycle=0, engine="load")
        state.schedule_instruction(idx=1, cycle=0, engine="load")
        # Load slots at cycle 0 are full (limit is 2)
        result = _get_feasible_cycles(state, idx=2, predecessors=[], engine="load")
        assert 0 not in result
        assert 1 in result

    def test_store_slot_limit(self):
        """Test store engine slot limit (2 per cycle)."""
        state = SearchState()
        state.ready.add(0)
        state.ready.add(1)
        state.schedule_instruction(idx=0, cycle=0, engine="store")
        state.schedule_instruction(idx=1, cycle=0, engine="store")
        # Store slots at cycle 0 are full (limit is 2)
        result = _get_feasible_cycles(state, idx=2, predecessors=[], engine="store")
        assert 0 not in result
        assert 1 in result

    def test_valu_slot_limit(self):
        """Test VALU engine slot limit (6 per cycle)."""
        state = SearchState()
        for i in range(6):
            state.ready.add(i)
            state.schedule_instruction(idx=i, cycle=0, engine="valu")
        # VALU slots at cycle 0 are full (limit is 6)
        result = _get_feasible_cycles(state, idx=10, predecessors=[], engine="valu")
        assert 0 not in result
        assert 1 in result

    def test_partial_slot_usage(self):
        """Test with partial slot usage - some slots still available."""
        state = SearchState()
        # Use 5 out of 6 VALU slots at cycle 0
        for i in range(5):
            state.ready.add(i)
            state.schedule_instruction(idx=i, cycle=0, engine="valu")
        # One VALU slot still available at cycle 0
        result = _get_feasible_cycles(state, idx=10, predecessors=[], engine="valu")
        assert 0 in result

    def test_complex_dependency_chain(self):
        """Test with a chain of dependencies A -> B -> C."""
        state = SearchState()
        state.ready.add(0)
        state.schedule_instruction(idx=0, cycle=0, engine="alu")  # A at cycle 0

        # B depends on A, earliest is 1
        result_b = _get_feasible_cycles(state, idx=1, predecessors=[0], engine="alu")
        assert result_b[0] == 1  # Earliest feasible is 1

        # Schedule B at cycle 1
        state.ready.add(1)
        state.schedule_instruction(idx=1, cycle=1, engine="alu")

        # C depends on B, earliest is 2
        result_c = _get_feasible_cycles(state, idx=2, predecessors=[1], engine="alu")
        assert result_c[0] == 2  # Earliest feasible is 2

    def test_diamond_dependency_pattern(self):
        """Test diamond pattern: A -> B, A -> C, B -> D, C -> D."""
        state = SearchState()
        state.ready.add(0)
        state.schedule_instruction(idx=0, cycle=0, engine="alu")  # A at cycle 0

        # B and C both depend on A
        state.ready.add(1)
        state.ready.add(2)
        state.schedule_instruction(idx=1, cycle=1, engine="alu")  # B at cycle 1
        state.schedule_instruction(idx=2, cycle=2, engine="alu")  # C at cycle 2

        # D depends on both B and C, earliest is max(1, 2) + 1 = 3
        result_d = _get_feasible_cycles(state, idx=3, predecessors=[1, 2], engine="alu")
        assert result_d[0] == 3

    def test_idx_parameter_consistency(self):
        """Test that idx parameter is passed correctly (for API consistency)."""
        state = SearchState()
        # The idx parameter should not affect the result for slot checking
        # (it's for API consistency with can_schedule_at)
        result1 = _get_feasible_cycles(state, idx=0, predecessors=[], engine="alu")
        result2 = _get_feasible_cycles(state, idx=100, predecessors=[], engine="alu")
        assert result1 == result2



class TestForcedMoves:
    """Unit tests for forced move optimization in B&B scheduler.

    Tests that when an instruction has only one feasible cycle, it is
    scheduled immediately without creating unnecessary branch points.

    Validates: Requirements 9.3
    """

    def test_forced_move_single_feasible_cycle(self):
        """Test that instruction with single feasible cycle is scheduled immediately.

        When an instruction can only be scheduled at one cycle (due to dependencies
        or slot limits), it should be scheduled without branching.
        """
        from compiler import BBScheduler
        from compiler import DepNode, IRNode, VReg

        # Create a simple chain: A -> B -> C
        # Each instruction has only one feasible cycle due to dependencies
        ir_a = IRNode(engine="alu", op="+", dest=VReg(0), operand_vregs={}, original_args=("+", 0, 0, 0))
        ir_b = IRNode(engine="alu", op="+", dest=VReg(1), operand_vregs={}, original_args=("+", 1, 0, 0))
        ir_c = IRNode(engine="alu", op="+", dest=VReg(2), operand_vregs={}, original_args=("+", 2, 1, 0))

        dep_a = DepNode(ir_node=ir_a, deps=[])
        dep_b = DepNode(ir_node=ir_b, deps=[dep_a])
        dep_c = DepNode(ir_node=ir_c, deps=[dep_b])

        dep_nodes = [dep_a, dep_b, dep_c]

        scheduler = BBScheduler(dep_nodes)
        result = scheduler.schedule()

        # Verify correct schedule: A at 0, B at 1, C at 2
        assert result.cycle_assignments[0] == 0  # A
        assert result.cycle_assignments[1] == 1  # B
        assert result.cycle_assignments[2] == 2  # C
        assert result.num_cycles == 3
        assert result.is_optimal

    def test_forced_move_slot_limit_constraint(self):
        """Test forced move when slot limit forces a specific cycle.

        When slot limits are exhausted at certain cycles, the instruction
        may have only one feasible cycle.
        """
        from compiler import BBScheduler
        from compiler import DepNode, IRNode, VReg

        # Create 2 independent flow instructions (flow limit is 1 per cycle)
        # First one can go at cycle 0 or 1, second is forced to the other cycle
        ir_a = IRNode(engine="flow", op="pause", dest=None, operand_vregs={}, original_args=("pause",))
        ir_b = IRNode(engine="flow", op="pause", dest=None, operand_vregs={}, original_args=("pause",))

        dep_a = DepNode(ir_node=ir_a, deps=[])
        dep_b = DepNode(ir_node=ir_b, deps=[])

        dep_nodes = [dep_a, dep_b]

        scheduler = BBScheduler(dep_nodes)
        result = scheduler.schedule()

        # Both should be scheduled, in different cycles
        assert result.cycle_assignments[0] != result.cycle_assignments[1]
        assert result.num_cycles == 2
        assert result.is_optimal

    def test_forced_move_preserves_optimality(self):
        """Test that forced move optimization doesn't affect optimality.

        The optimization should only skip unnecessary branching, not
        change the final result.
        """
        from compiler import BBScheduler
        from compiler import DepNode, IRNode, VReg

        # Create a DAG where some moves are forced and some have choices
        # A -> C
        # B -> C
        # A and B are independent, C depends on both
        ir_a = IRNode(engine="alu", op="+", dest=VReg(0), operand_vregs={}, original_args=("+", 0, 0, 0))
        ir_b = IRNode(engine="alu", op="+", dest=VReg(1), operand_vregs={}, original_args=("+", 1, 0, 0))
        ir_c = IRNode(engine="alu", op="+", dest=VReg(2), operand_vregs={}, original_args=("+", 2, 0, 1))

        dep_a = DepNode(ir_node=ir_a, deps=[])
        dep_b = DepNode(ir_node=ir_b, deps=[])
        dep_c = DepNode(ir_node=ir_c, deps=[dep_a, dep_b])

        dep_nodes = [dep_a, dep_b, dep_c]

        scheduler = BBScheduler(dep_nodes)
        result = scheduler.schedule()

        # A and B can be at cycle 0, C must be at cycle 1
        assert result.cycle_assignments[0] == 0  # A at cycle 0
        assert result.cycle_assignments[1] == 0  # B at cycle 0
        assert result.cycle_assignments[2] == 1  # C at cycle 1 (forced by deps)
        assert result.num_cycles == 2
        assert result.is_optimal

    def test_forced_move_long_chain(self):
        """Test forced moves in a long dependency chain.

        In a linear chain, every instruction after the first is a forced move
        because it can only be scheduled one cycle after its predecessor.
        """
        from compiler import BBScheduler
        from compiler import DepNode, IRNode, VReg

        # Create a chain of 5 instructions
        chain_length = 5
        dep_nodes = []
        prev_dep = None

        for i in range(chain_length):
            ir = IRNode(engine="alu", op="+", dest=VReg(i), operand_vregs={}, original_args=("+", i, 0, 0))
            deps = [prev_dep] if prev_dep else []
            dep = DepNode(ir_node=ir, deps=deps)
            dep_nodes.append(dep)
            prev_dep = dep

        scheduler = BBScheduler(dep_nodes)
        result = scheduler.schedule()

        # Each instruction should be at its index cycle
        for i in range(chain_length):
            assert result.cycle_assignments[i] == i

        assert result.num_cycles == chain_length
        assert result.is_optimal

    def test_forced_move_backtracking_works(self):
        """Test that backtracking still works correctly with forced moves.

        Even though forced moves don't create branch points, they should
        still be properly undone during backtracking from other branches.
        """
        from compiler import BBScheduler
        from compiler import DepNode, IRNode, VReg

        # Create a scenario where:
        # - A is independent (has choices)
        # - B depends on A (forced after A)
        # - C is independent (has choices)
        # The scheduler should still find optimal packing
        ir_a = IRNode(engine="load", op="const", dest=VReg(0), operand_vregs={}, original_args=("const", 0, 100))
        ir_b = IRNode(engine="alu", op="+", dest=VReg(1), operand_vregs={}, original_args=("+", 1, 0, 0))
        ir_c = IRNode(engine="load", op="const", dest=VReg(2), operand_vregs={}, original_args=("const", 2, 200))

        dep_a = DepNode(ir_node=ir_a, deps=[])
        dep_b = DepNode(ir_node=ir_b, deps=[dep_a])
        dep_c = DepNode(ir_node=ir_c, deps=[])

        dep_nodes = [dep_a, dep_b, dep_c]

        scheduler = BBScheduler(dep_nodes)
        result = scheduler.schedule()

        # A and C can be at cycle 0 (both are loads, limit is 2)
        # B must be at cycle 1 (depends on A)
        assert result.cycle_assignments[0] == 0  # A
        assert result.cycle_assignments[1] == 1  # B (forced)
        assert result.cycle_assignments[2] == 0  # C can pack with A
        assert result.num_cycles == 2
        assert result.is_optimal



class TestDominatedSchedulePruning:
    """Unit tests for dominated schedule pruning in B&B scheduler.

    Tests that dominated partial schedules are pruned effectively.
    A partial schedule S1 is dominated by S2 if:
    1. Both have scheduled the same set of instructions
    2. S2 has the same or earlier cycle for every instruction
    3. S2 has strictly earlier cycle for at least one instruction

    In the B&B scheduler, dominated schedule pruning is implicitly handled
    by lower bound pruning: if a partial schedule has a higher lower bound,
    it's dominated by any schedule that achieves the current best solution.

    Validates: Requirements 9.2
    """

    def test_dominated_schedule_pruned_via_lower_bound(self):
        """Test that dominated schedules are pruned via lower bound check.

        When a partial schedule leads to a higher lower bound than the best
        known solution, it is pruned. This implicitly handles dominated
        schedule detection.
        """
        from compiler import BBScheduler
        from compiler import DepNode, IRNode, VReg

        # Create a simple DAG where some schedules are clearly dominated
        # A and B are independent, C depends on both
        # If we schedule A at cycle 1 instead of 0, that schedule is dominated
        # by the one where A is at cycle 0
        ir_a = IRNode(engine="alu", op="+", dest=VReg(0), operand_vregs={}, original_args=("+", 0, 0, 0))
        ir_b = IRNode(engine="alu", op="+", dest=VReg(1), operand_vregs={}, original_args=("+", 1, 0, 0))
        ir_c = IRNode(engine="alu", op="+", dest=VReg(2), operand_vregs={}, original_args=("+", 2, 0, 1))

        dep_a = DepNode(ir_node=ir_a, deps=[])
        dep_b = DepNode(ir_node=ir_b, deps=[])
        dep_c = DepNode(ir_node=ir_c, deps=[dep_a, dep_b])

        dep_nodes = [dep_a, dep_b, dep_c]

        scheduler = BBScheduler(dep_nodes)
        result = scheduler.schedule()

        # The optimal schedule packs A and B at cycle 0, C at cycle 1
        # Any schedule with A or B at cycle 1 is dominated and should be pruned
        assert result.cycle_assignments[0] == 0  # A at cycle 0
        assert result.cycle_assignments[1] == 0  # B at cycle 0
        assert result.cycle_assignments[2] == 1  # C at cycle 1
        assert result.num_cycles == 2
        assert result.is_optimal

    def test_dominated_schedule_pruning_reduces_exploration(self):
        """Test that pruning reduces the number of nodes explored.

        By pruning dominated schedules (via lower bound), the scheduler
        should explore fewer nodes than a naive exhaustive search.
        """
        from compiler import BBScheduler
        from compiler import DepNode, IRNode, VReg

        # Create a DAG with multiple independent instructions
        # Without pruning, this would explore many equivalent orderings
        num_independent = 4
        dep_nodes = []

        for i in range(num_independent):
            ir = IRNode(engine="alu", op="+", dest=VReg(i), operand_vregs={}, original_args=("+", i, 0, 0))
            dep = DepNode(ir_node=ir, deps=[])
            dep_nodes.append(dep)

        scheduler = BBScheduler(dep_nodes)
        result = scheduler.schedule()

        # All should be at cycle 0 (ALU limit is 12, we have 4)
        for i in range(num_independent):
            assert result.cycle_assignments[i] == 0

        assert result.num_cycles == 1
        assert result.is_optimal

        # The number of nodes explored should be much less than factorial(4)
        # because dominated schedules are pruned
        # factorial(4) = 24, but with pruning we should explore far fewer
        assert result.nodes_explored < 24

    def test_dominated_schedule_with_resource_constraints(self):
        """Test dominated schedule pruning with resource constraints.

        When slot limits force instructions to later cycles, schedules
        that unnecessarily delay instructions are dominated.
        """
        from compiler import BBScheduler
        from compiler import DepNode, IRNode, VReg

        # Create 3 flow instructions (flow limit is 1 per cycle)
        # Optimal: each at cycles 0, 1, 2
        # Any schedule with gaps (e.g., 0, 2, 3) is dominated
        dep_nodes = []
        for i in range(3):
            ir = IRNode(engine="flow", op="pause", dest=None, operand_vregs={}, original_args=("pause",))
            dep = DepNode(ir_node=ir, deps=[])
            dep_nodes.append(dep)

        scheduler = BBScheduler(dep_nodes)
        result = scheduler.schedule()

        # Should use exactly 3 cycles (one flow per cycle)
        assert result.num_cycles == 3
        assert result.is_optimal

        # All cycles should be consecutive (0, 1, 2)
        cycles = sorted(result.cycle_assignments)
        assert cycles == [0, 1, 2]

    def test_dominated_schedule_chain_with_slack(self):
        """Test that schedules with unnecessary slack are dominated.

        In a dependency chain, scheduling an instruction later than
        necessary creates a dominated schedule.
        """
        from compiler import BBScheduler
        from compiler import DepNode, IRNode, VReg

        # Create chain: A -> B -> C
        # Optimal: A at 0, B at 1, C at 2
        # Schedule with A at 1, B at 2, C at 3 is dominated
        ir_a = IRNode(engine="alu", op="+", dest=VReg(0), operand_vregs={}, original_args=("+", 0, 0, 0))
        ir_b = IRNode(engine="alu", op="+", dest=VReg(1), operand_vregs={}, original_args=("+", 1, 0, 0))
        ir_c = IRNode(engine="alu", op="+", dest=VReg(2), operand_vregs={}, original_args=("+", 2, 1, 0))

        dep_a = DepNode(ir_node=ir_a, deps=[])
        dep_b = DepNode(ir_node=ir_b, deps=[dep_a])
        dep_c = DepNode(ir_node=ir_c, deps=[dep_b])

        dep_nodes = [dep_a, dep_b, dep_c]

        scheduler = BBScheduler(dep_nodes)
        result = scheduler.schedule()

        # Optimal schedule has no slack
        assert result.cycle_assignments[0] == 0  # A
        assert result.cycle_assignments[1] == 1  # B
        assert result.cycle_assignments[2] == 2  # C
        assert result.num_cycles == 3
        assert result.is_optimal

    def test_lower_bound_pruning_effectiveness(self):
        """Test that lower bound pruning effectively handles dominated schedules.

        The lower bound (max of critical path and resource bounds) should
        cause dominated schedules to be pruned early in the search.
        """
        from compiler import BBScheduler, BoundCalc, SearchState, _build_graph_info
        from compiler import DepNode, IRNode, VReg

        # Create a DAG where the lower bound clearly identifies dominated states
        # Two parallel chains: A -> C, B -> D
        ir_a = IRNode(engine="alu", op="+", dest=VReg(0), operand_vregs={}, original_args=("+", 0, 0, 0))
        ir_b = IRNode(engine="alu", op="+", dest=VReg(1), operand_vregs={}, original_args=("+", 1, 0, 0))
        ir_c = IRNode(engine="alu", op="+", dest=VReg(2), operand_vregs={}, original_args=("+", 2, 0, 0))
        ir_d = IRNode(engine="alu", op="+", dest=VReg(3), operand_vregs={}, original_args=("+", 3, 1, 0))

        dep_a = DepNode(ir_node=ir_a, deps=[])
        dep_b = DepNode(ir_node=ir_b, deps=[])
        dep_c = DepNode(ir_node=ir_c, deps=[dep_a])
        dep_d = DepNode(ir_node=ir_d, deps=[dep_b])

        dep_nodes = [dep_a, dep_b, dep_c, dep_d]

        # Build graph info and bound calculator
        graph_info = _build_graph_info(dep_nodes)
        bound_calc = BoundCalc(graph_info)

        # Create a state where A is scheduled at cycle 0
        state_good = SearchState()
        state_good.ready = {0, 1}  # A and B are ready
        state_good.schedule_instruction(0, 0, "alu")  # A at cycle 0

        # Create a dominated state where A is scheduled at cycle 1
        state_dominated = SearchState()
        state_dominated.ready = {0, 1}
        state_dominated.schedule_instruction(0, 1, "alu")  # A at cycle 1 (worse)

        # The dominated state should have a higher or equal lower bound
        lb_good = bound_calc.lower_bound(state_good)
        lb_dominated = bound_calc.lower_bound(state_dominated)

        # The dominated state has max_cycle = 2, good state has max_cycle = 1
        # So lb_dominated >= lb_good
        assert lb_dominated >= lb_good
