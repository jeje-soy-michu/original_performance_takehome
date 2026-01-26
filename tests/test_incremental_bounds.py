"""
Tests for O(1) incremental bound computation.

These tests verify that the incremental tracking in SearchState
correctly maintains remaining_by_engine, depth_counts, and
max_unscheduled_depth, and that BoundCalc uses them for O(1) bounds.
"""

import pytest
from compiler import SearchState, GraphInfo, BoundCalc


class TestIncrementalTracking:
    """Tests for incremental tracking in SearchState."""

    def test_init_incremental_sets_remaining_by_engine(self):
        """init_incremental should count instructions per engine."""
        state = SearchState()
        engines = ["alu", "alu", "valu", "load", "flow"]
        depths = [0, 0, 0, 0, 0]

        state.init_incremental(engines, depths)

        assert state.remaining_by_engine["alu"] == 2
        assert state.remaining_by_engine["valu"] == 1
        assert state.remaining_by_engine["load"] == 1
        assert state.remaining_by_engine["flow"] == 1
        assert state.remaining_by_engine["store"] == 0

    def test_init_incremental_sets_depth_counts(self):
        """init_incremental should count instructions per depth."""
        state = SearchState()
        engines = ["alu"] * 5
        depths = [0, 1, 1, 2, 2]

        state.init_incremental(engines, depths)

        assert state.depth_counts[0] == 1
        assert state.depth_counts[1] == 2
        assert state.depth_counts[2] == 2

    def test_init_incremental_sets_max_unscheduled_depth(self):
        """init_incremental should set max_unscheduled_depth."""
        state = SearchState()
        engines = ["alu"] * 5
        depths = [0, 1, 2, 3, 4]

        state.init_incremental(engines, depths)

        assert state.max_unscheduled_depth == 4

    def test_schedule_decrements_remaining_by_engine(self):
        """Scheduling should decrement remaining_by_engine."""
        state = SearchState()
        engines = ["alu", "alu", "valu"]
        depths = [0, 0, 0]
        state.init_incremental(engines, depths)
        state.ready = {0, 1, 2}

        state.schedule_instruction(idx=0, cycle=0, engine="alu")

        assert state.remaining_by_engine["alu"] == 1
        assert state.remaining_by_engine["valu"] == 1

    def test_schedule_decrements_depth_counts(self):
        """Scheduling should decrement depth_counts."""
        state = SearchState()
        engines = ["alu", "alu", "alu"]
        depths = [0, 1, 1]
        state.init_incremental(engines, depths)
        state.ready = {0, 1, 2}

        state.schedule_instruction(idx=1, cycle=0, engine="alu")

        assert state.depth_counts[0] == 1
        assert state.depth_counts[1] == 1

    def test_schedule_updates_max_unscheduled_depth(self):
        """Scheduling max-depth instruction should update max_unscheduled_depth."""
        state = SearchState()
        engines = ["alu", "alu", "alu"]
        depths = [0, 1, 2]
        state.init_incremental(engines, depths)
        state.ready = {0, 1, 2}

        # Schedule the max-depth instruction
        state.schedule_instruction(idx=2, cycle=0, engine="alu")

        assert state.max_unscheduled_depth == 1

    def test_schedule_all_sets_max_unscheduled_depth_negative(self):
        """Scheduling all instructions should set max_unscheduled_depth to -1."""
        state = SearchState()
        engines = ["alu", "alu"]
        depths = [0, 1]
        state.init_incremental(engines, depths)
        state.ready = {0, 1}

        state.schedule_instruction(idx=0, cycle=0, engine="alu")
        state.schedule_instruction(idx=1, cycle=1, engine="alu")

        assert state.max_unscheduled_depth == -1

    def test_unschedule_increments_remaining_by_engine(self):
        """Unscheduling should increment remaining_by_engine."""
        state = SearchState()
        engines = ["alu", "valu"]
        depths = [0, 0]
        state.init_incremental(engines, depths)
        state.ready = {0, 1}

        state.schedule_instruction(idx=0, cycle=0, engine="alu")
        assert state.remaining_by_engine["alu"] == 0

        state.unschedule_instruction(idx=0, engine="alu")
        assert state.remaining_by_engine["alu"] == 1

    def test_unschedule_increments_depth_counts(self):
        """Unscheduling should increment depth_counts."""
        state = SearchState()
        engines = ["alu", "alu"]
        depths = [0, 1]
        state.init_incremental(engines, depths)
        state.ready = {0, 1}

        state.schedule_instruction(idx=1, cycle=0, engine="alu")
        assert state.depth_counts.get(1, 0) == 0

        state.unschedule_instruction(idx=1, engine="alu")
        assert state.depth_counts[1] == 1

    def test_unschedule_restores_max_unscheduled_depth(self):
        """Unscheduling should restore max_unscheduled_depth if needed."""
        state = SearchState()
        engines = ["alu", "alu", "alu"]
        depths = [0, 1, 2]
        state.init_incremental(engines, depths)
        state.ready = {0, 1, 2}

        state.schedule_instruction(idx=2, cycle=0, engine="alu")
        assert state.max_unscheduled_depth == 1

        state.unschedule_instruction(idx=2, engine="alu")
        assert state.max_unscheduled_depth == 2

    def test_round_trip_preserves_incremental_state(self):
        """Schedule/unschedule round trip should preserve incremental state."""
        state = SearchState()
        engines = ["alu", "valu", "load", "flow"]
        depths = [0, 1, 2, 3]
        state.init_incremental(engines, depths)
        state.ready = {0, 1, 2, 3}

        # Save initial state
        initial_remaining = dict(state.remaining_by_engine)
        initial_depth_counts = dict(state.depth_counts)
        initial_max_depth = state.max_unscheduled_depth

        # Schedule all
        state.schedule_instruction(idx=0, cycle=0, engine="alu")
        state.schedule_instruction(idx=1, cycle=0, engine="valu")
        state.schedule_instruction(idx=2, cycle=0, engine="load")
        state.schedule_instruction(idx=3, cycle=0, engine="flow")

        # Unschedule all
        state.unschedule_instruction(idx=3, engine="flow")
        state.unschedule_instruction(idx=2, engine="load")
        state.unschedule_instruction(idx=1, engine="valu")
        state.unschedule_instruction(idx=0, engine="alu")

        # Verify state restored
        assert state.remaining_by_engine == initial_remaining
        assert state.depth_counts == initial_depth_counts
        assert state.max_unscheduled_depth == initial_max_depth


class TestIncrementalBoundCalc:
    """Tests for BoundCalc using incremental tracking."""

    def test_critical_path_uses_incremental(self):
        """critical_path_bound should use max_unscheduled_depth when available."""
        graph_info = GraphInfo(
            predecessors=[[], [], []],
            successors=[[], [], []],
            engines=["alu", "alu", "alu"],
            depths=[0, 1, 2],
            engine_counts={"alu": 3, "valu": 0, "load": 0, "store": 0, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)

        state = SearchState()
        state.init_incremental(graph_info.engines, graph_info.depths)
        for i in range(3):
            state.ready.add(i)

        # Initial bound should be max_depth + 1 = 3
        assert bound_calc.critical_path_bound(state) == 3

        # Schedule max-depth instruction
        state.schedule_instruction(idx=2, cycle=0, engine="alu")

        # Now bound should be max_depth + 1 = 2
        assert bound_calc.critical_path_bound(state) == 2

    def test_resource_bound_uses_incremental(self):
        """resource_bound should use remaining_by_engine when available."""
        graph_info = GraphInfo(
            predecessors=[[], [], [], [], []],
            successors=[[], [], [], [], []],
            engines=["flow", "flow", "flow", "flow", "flow"],
            depths=[0, 0, 0, 0, 0],
            engine_counts={"alu": 0, "valu": 0, "load": 0, "store": 0, "flow": 5},
        )
        bound_calc = BoundCalc(graph_info)

        state = SearchState()
        state.init_incremental(graph_info.engines, graph_info.depths)
        for i in range(5):
            state.ready.add(i)

        # Initial bound: 5 flow instructions / 1 slot = 5 cycles
        assert bound_calc.resource_bound(state) == 5

        # Schedule 2 flow instructions
        state.schedule_instruction(idx=0, cycle=0, engine="flow")
        state.schedule_instruction(idx=1, cycle=1, engine="flow")

        # Now: max_cycle=2, 3 remaining, 0 available in existing cycles
        # Bound: 2 + ceil(3/1) = 5
        assert bound_calc.resource_bound(state) == 5

    def test_fallback_without_incremental(self):
        """BoundCalc should fall back to O(n) when incremental not initialized."""
        graph_info = GraphInfo(
            predecessors=[[], []],
            successors=[[], []],
            engines=["alu", "alu"],
            depths=[0, 1],
            engine_counts={"alu": 2, "valu": 0, "load": 0, "store": 0, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)

        # State without init_incremental
        state = SearchState()
        state.ready = {0, 1}

        # Should still work using fallback O(n) computation
        assert bound_calc.critical_path_bound(state) == 2
        assert bound_calc.resource_bound(state) == 1

    def test_incremental_matches_fallback(self):
        """Incremental computation should match fallback computation."""
        graph_info = GraphInfo(
            predecessors=[[], [], [], []],
            successors=[[], [], [], []],
            engines=["alu", "valu", "load", "flow"],
            depths=[0, 1, 2, 3],
            engine_counts={"alu": 1, "valu": 1, "load": 1, "store": 0, "flow": 1},
        )
        bound_calc = BoundCalc(graph_info)

        # State with incremental
        state_inc = SearchState()
        state_inc.init_incremental(graph_info.engines, graph_info.depths)
        for i in range(4):
            state_inc.ready.add(i)

        # State without incremental
        state_fallback = SearchState()
        for i in range(4):
            state_fallback.ready.add(i)

        # Both should give same results
        assert bound_calc.critical_path_bound(state_inc) == bound_calc.critical_path_bound(state_fallback)
        assert bound_calc.resource_bound(state_inc) == bound_calc.resource_bound(state_fallback)

        # Schedule some instructions
        state_inc.schedule_instruction(idx=3, cycle=0, engine="flow")
        state_fallback.schedule_instruction(idx=3, cycle=0, engine="flow")
        state_fallback.scheduled.add(3)  # Manually add since fallback doesn't track

        assert bound_calc.critical_path_bound(state_inc) == bound_calc.critical_path_bound(state_fallback)
