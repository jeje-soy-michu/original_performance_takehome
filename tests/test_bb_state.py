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



class TestSearchState:
    """Unit tests for SearchState class."""

    def test_schedule_instruction_basic(self):
        """Test basic scheduling of a single instruction."""
        state = SearchState()
        state.ready.add(0)  # Instruction 0 is ready

        state.schedule_instruction(idx=0, cycle=0, engine="alu")

        # Verify all state updates
        assert 0 in state.scheduled
        assert state.cycle_of[0] == 0
        assert state.slots_used[0]["alu"] == 1
        assert 0 not in state.ready
        assert state.max_cycle == 1

    def test_schedule_instruction_updates_max_cycle(self):
        """Test that max_cycle is updated correctly."""
        state = SearchState()
        state.ready.add(0)
        state.ready.add(1)

        # Schedule at cycle 0
        state.schedule_instruction(idx=0, cycle=0, engine="alu")
        assert state.max_cycle == 1

        # Schedule at cycle 2 (skipping cycle 1)
        state.schedule_instruction(idx=1, cycle=2, engine="valu")
        assert state.max_cycle == 3

    def test_schedule_instruction_multiple_same_cycle(self):
        """Test scheduling multiple instructions in the same cycle."""
        state = SearchState()
        state.ready.add(0)
        state.ready.add(1)
        state.ready.add(2)

        state.schedule_instruction(idx=0, cycle=0, engine="alu")
        state.schedule_instruction(idx=1, cycle=0, engine="alu")
        state.schedule_instruction(idx=2, cycle=0, engine="valu")

        assert state.slots_used[0]["alu"] == 2
        assert state.slots_used[0]["valu"] == 1
        assert state.max_cycle == 1

    def test_schedule_instruction_different_engines(self):
        """Test scheduling instructions with different engine types."""
        state = SearchState()
        for i in range(5):
            state.ready.add(i)

        engines = ["alu", "valu", "load", "store", "flow"]
        for i, engine in enumerate(engines):
            state.schedule_instruction(idx=i, cycle=0, engine=engine)

        for engine in engines:
            assert state.slots_used[0][engine] == 1

    def test_schedule_instruction_removes_from_ready(self):
        """Test that scheduling removes instruction from ready set."""
        state = SearchState()
        state.ready.add(0)
        state.ready.add(1)
        state.ready.add(2)

        state.schedule_instruction(idx=1, cycle=0, engine="alu")

        assert 0 in state.ready
        assert 1 not in state.ready
        assert 2 in state.ready

    def test_schedule_instruction_not_in_ready(self):
        """Test scheduling an instruction that wasn't in ready set."""
        state = SearchState()
        # Don't add to ready set

        state.schedule_instruction(idx=0, cycle=0, engine="alu")

        # Should still work - discard is safe on non-existent elements
        assert 0 in state.scheduled
        assert state.cycle_of[0] == 0

    def test_schedule_instruction_creates_nested_dicts(self):
        """Test that slots_used nested dicts are created as needed."""
        state = SearchState()
        state.ready.add(0)

        # slots_used should be empty initially
        assert len(state.slots_used) == 0

        state.schedule_instruction(idx=0, cycle=5, engine="load")

        # Should have created the nested structure
        assert 5 in state.slots_used
        assert "load" in state.slots_used[5]
        assert state.slots_used[5]["load"] == 1

    def test_schedule_instruction_increments_existing_slot(self):
        """Test that slot count is incremented for existing engine."""
        state = SearchState()
        state.ready.add(0)
        state.ready.add(1)

        state.schedule_instruction(idx=0, cycle=0, engine="alu")
        state.schedule_instruction(idx=1, cycle=0, engine="alu")

        assert state.slots_used[0]["alu"] == 2

    # Tests for unschedule_instruction

    def test_unschedule_instruction_basic(self):
        """Test basic unscheduling of a single instruction."""
        state = SearchState()
        state.ready.add(0)

        # Schedule then unschedule
        state.schedule_instruction(idx=0, cycle=0, engine="alu")
        state.unschedule_instruction(idx=0, engine="alu")

        # Verify all state is restored
        assert 0 not in state.scheduled
        assert 0 not in state.cycle_of
        assert 0 not in state.slots_used  # Cycle dict should be cleaned up
        assert 0 in state.ready
        assert state.max_cycle == 0

    def test_unschedule_instruction_restores_ready_set(self):
        """Test that unscheduling adds instruction back to ready set."""
        state = SearchState()
        state.ready.add(0)
        state.ready.add(1)

        state.schedule_instruction(idx=0, cycle=0, engine="alu")
        assert 0 not in state.ready

        state.unschedule_instruction(idx=0, engine="alu")
        assert 0 in state.ready
        assert 1 in state.ready

    def test_unschedule_instruction_updates_max_cycle(self):
        """Test that max_cycle is recalculated correctly after unscheduling."""
        state = SearchState()
        state.ready.add(0)
        state.ready.add(1)
        state.ready.add(2)

        # Schedule at cycles 0, 1, 2
        state.schedule_instruction(idx=0, cycle=0, engine="alu")
        state.schedule_instruction(idx=1, cycle=1, engine="alu")
        state.schedule_instruction(idx=2, cycle=2, engine="alu")
        assert state.max_cycle == 3

        # Unschedule the last one (cycle 2)
        state.unschedule_instruction(idx=2, engine="alu")
        assert state.max_cycle == 2

        # Unschedule cycle 1
        state.unschedule_instruction(idx=1, engine="alu")
        assert state.max_cycle == 1

        # Unschedule cycle 0
        state.unschedule_instruction(idx=0, engine="alu")
        assert state.max_cycle == 0

    def test_unschedule_instruction_max_cycle_with_gaps(self):
        """Test max_cycle recalculation when unscheduling creates gaps."""
        state = SearchState()
        state.ready.add(0)
        state.ready.add(1)
        state.ready.add(2)

        # Schedule at cycles 0, 2, 4 (with gaps)
        state.schedule_instruction(idx=0, cycle=0, engine="alu")
        state.schedule_instruction(idx=1, cycle=2, engine="alu")
        state.schedule_instruction(idx=2, cycle=4, engine="alu")
        assert state.max_cycle == 5

        # Unschedule cycle 4 - max should become 3
        state.unschedule_instruction(idx=2, engine="alu")
        assert state.max_cycle == 3

        # Unschedule cycle 0 - max should still be 3 (cycle 2 is still there)
        state.unschedule_instruction(idx=0, engine="alu")
        assert state.max_cycle == 3

    def test_unschedule_instruction_decrements_slot_count(self):
        """Test that slot count is decremented correctly."""
        state = SearchState()
        state.ready.add(0)
        state.ready.add(1)

        state.schedule_instruction(idx=0, cycle=0, engine="alu")
        state.schedule_instruction(idx=1, cycle=0, engine="alu")
        assert state.slots_used[0]["alu"] == 2

        state.unschedule_instruction(idx=1, engine="alu")
        assert state.slots_used[0]["alu"] == 1

    def test_unschedule_instruction_cleans_up_empty_engine(self):
        """Test that empty engine entries are removed from slots_used."""
        state = SearchState()
        state.ready.add(0)
        state.ready.add(1)

        state.schedule_instruction(idx=0, cycle=0, engine="alu")
        state.schedule_instruction(idx=1, cycle=0, engine="valu")

        # Both engines should be present
        assert "alu" in state.slots_used[0]
        assert "valu" in state.slots_used[0]

        # Unschedule the valu instruction
        state.unschedule_instruction(idx=1, engine="valu")

        # valu should be removed, alu should remain
        assert "alu" in state.slots_used[0]
        assert "valu" not in state.slots_used[0]

    def test_unschedule_instruction_cleans_up_empty_cycle(self):
        """Test that empty cycle entries are removed from slots_used."""
        state = SearchState()
        state.ready.add(0)
        state.ready.add(1)

        state.schedule_instruction(idx=0, cycle=0, engine="alu")
        state.schedule_instruction(idx=1, cycle=1, engine="valu")

        assert 0 in state.slots_used
        assert 1 in state.slots_used

        # Unschedule cycle 1
        state.unschedule_instruction(idx=1, engine="valu")

        # Cycle 1 should be removed entirely
        assert 0 in state.slots_used
        assert 1 not in state.slots_used

    def test_unschedule_instruction_round_trip(self):
        """Test that schedule followed by unschedule restores original state."""
        state = SearchState()
        state.ready.add(0)
        state.ready.add(1)
        state.ready.add(2)

        # Capture initial state
        initial_scheduled = state.scheduled.copy()
        initial_cycle_of = state.cycle_of.copy()
        initial_slots_used = {k: v.copy() for k, v in state.slots_used.items()}
        initial_ready = state.ready.copy()
        initial_max_cycle = state.max_cycle

        # Schedule and unschedule
        state.schedule_instruction(idx=0, cycle=0, engine="alu")
        state.unschedule_instruction(idx=0, engine="alu")

        # Verify state is restored
        assert state.scheduled == initial_scheduled
        assert state.cycle_of == initial_cycle_of
        assert state.slots_used == initial_slots_used
        assert state.ready == initial_ready
        assert state.max_cycle == initial_max_cycle

    def test_unschedule_instruction_multiple_round_trips(self):
        """Test multiple schedule/unschedule cycles maintain consistency."""
        state = SearchState()
        state.ready.add(0)
        state.ready.add(1)
        state.ready.add(2)

        # Schedule all three
        state.schedule_instruction(idx=0, cycle=0, engine="alu")
        state.schedule_instruction(idx=1, cycle=1, engine="valu")
        state.schedule_instruction(idx=2, cycle=2, engine="load")

        # Unschedule in reverse order
        state.unschedule_instruction(idx=2, engine="load")
        assert state.max_cycle == 2
        assert 2 in state.ready

        state.unschedule_instruction(idx=1, engine="valu")
        assert state.max_cycle == 1
        assert 1 in state.ready

        state.unschedule_instruction(idx=0, engine="alu")
        assert state.max_cycle == 0
        assert 0 in state.ready

        # All should be back in ready set
        assert state.ready == {0, 1, 2}
        assert len(state.scheduled) == 0
        assert len(state.cycle_of) == 0
        assert len(state.slots_used) == 0

    def test_unschedule_instruction_different_engines_same_cycle(self):
        """Test unscheduling with multiple engines in the same cycle."""
        state = SearchState()
        for i in range(5):
            state.ready.add(i)

        # Schedule all in cycle 0 with different engines
        engines = ["alu", "valu", "load", "store", "flow"]
        for i, engine in enumerate(engines):
            state.schedule_instruction(idx=i, cycle=0, engine=engine)

        # Unschedule one by one
        for i, engine in enumerate(engines):
            state.unschedule_instruction(idx=i, engine=engine)

        # All state should be clean
        assert len(state.scheduled) == 0
        assert len(state.cycle_of) == 0
        assert len(state.slots_used) == 0
        assert state.max_cycle == 0
        assert state.ready == {0, 1, 2, 3, 4}

    # Tests for can_schedule_at

    def test_can_schedule_at_empty_state(self):
        """Test can_schedule_at returns True for empty state (no slots used)."""
        state = SearchState()

        # All engines should be available at any cycle when nothing is scheduled
        for engine in ["alu", "valu", "load", "store", "flow"]:
            assert state.can_schedule_at(idx=0, cycle=0, engine=engine) is True
            assert state.can_schedule_at(idx=0, cycle=5, engine=engine) is True
            assert state.can_schedule_at(idx=0, cycle=100, engine=engine) is True

    def test_can_schedule_at_below_limit(self):
        """Test can_schedule_at returns True when below slot limit."""
        state = SearchState()
        state.ready.add(0)

        # Schedule one ALU instruction (limit is 12)
        state.schedule_instruction(idx=0, cycle=0, engine="alu")

        # Should still have room for more ALU instructions
        assert state.can_schedule_at(idx=1, cycle=0, engine="alu") is True

    def test_can_schedule_at_at_limit(self):
        """Test can_schedule_at returns False when at slot limit."""
        state = SearchState()

        # Schedule up to the flow limit (1)
        state.ready.add(0)
        state.schedule_instruction(idx=0, cycle=0, engine="flow")

        # Should not have room for another flow instruction
        assert state.can_schedule_at(idx=1, cycle=0, engine="flow") is False

    def test_can_schedule_at_different_cycle_available(self):
        """Test that a full cycle doesn't affect other cycles."""
        state = SearchState()

        # Fill up flow slot at cycle 0
        state.ready.add(0)
        state.schedule_instruction(idx=0, cycle=0, engine="flow")

        # Cycle 0 is full for flow
        assert state.can_schedule_at(idx=1, cycle=0, engine="flow") is False

        # But cycle 1 should be available
        assert state.can_schedule_at(idx=1, cycle=1, engine="flow") is True

    def test_can_schedule_at_different_engine_available(self):
        """Test that a full engine doesn't affect other engines."""
        state = SearchState()

        # Fill up flow slot at cycle 0
        state.ready.add(0)
        state.schedule_instruction(idx=0, cycle=0, engine="flow")

        # Flow is full at cycle 0
        assert state.can_schedule_at(idx=1, cycle=0, engine="flow") is False

        # But other engines should be available at cycle 0
        assert state.can_schedule_at(idx=1, cycle=0, engine="alu") is True
        assert state.can_schedule_at(idx=1, cycle=0, engine="valu") is True
        assert state.can_schedule_at(idx=1, cycle=0, engine="load") is True
        assert state.can_schedule_at(idx=1, cycle=0, engine="store") is True

    def test_can_schedule_at_all_slot_limits(self):
        """Test can_schedule_at respects all slot limits correctly."""
        # Test each engine type reaches its specific limit
        slot_limits = {"alu": 12, "valu": 6, "load": 2, "store": 2, "flow": 1}

        for engine, limit in slot_limits.items():
            state = SearchState()

            # Schedule up to the limit
            for i in range(limit):
                state.ready.add(i)
                state.schedule_instruction(idx=i, cycle=0, engine=engine)

            # At limit - should return False
            assert state.can_schedule_at(idx=limit, cycle=0, engine=engine) is False

            # Unschedule one - should return True again
            state.unschedule_instruction(idx=0, engine=engine)
            assert state.can_schedule_at(idx=limit, cycle=0, engine=engine) is True

    def test_can_schedule_at_one_below_limit(self):
        """Test can_schedule_at returns True when one below limit."""
        state = SearchState()

        # Schedule 11 ALU instructions (limit is 12)
        for i in range(11):
            state.ready.add(i)
            state.schedule_instruction(idx=i, cycle=0, engine="alu")

        # Should have room for one more
        assert state.can_schedule_at(idx=11, cycle=0, engine="alu") is True

        # Schedule the 12th
        state.ready.add(11)
        state.schedule_instruction(idx=11, cycle=0, engine="alu")

        # Now should be full
        assert state.can_schedule_at(idx=12, cycle=0, engine="alu") is False

    def test_can_schedule_at_idx_parameter_unused(self):
        """Test that idx parameter doesn't affect the result."""
        state = SearchState()

        # The idx parameter is for API consistency but shouldn't affect result
        # All these should return the same result
        assert state.can_schedule_at(idx=0, cycle=0, engine="alu") is True
        assert state.can_schedule_at(idx=100, cycle=0, engine="alu") is True
        assert state.can_schedule_at(idx=-1, cycle=0, engine="alu") is True

    def test_can_schedule_at_after_unschedule(self):
        """Test can_schedule_at works correctly after unscheduling."""
        state = SearchState()

        # Fill up flow slot
        state.ready.add(0)
        state.schedule_instruction(idx=0, cycle=0, engine="flow")
        assert state.can_schedule_at(idx=1, cycle=0, engine="flow") is False

        # Unschedule
        state.unschedule_instruction(idx=0, engine="flow")

        # Should be available again
        assert state.can_schedule_at(idx=1, cycle=0, engine="flow") is True

    def test_can_schedule_at_mixed_engines_same_cycle(self):
        """Test can_schedule_at with multiple engines in the same cycle."""
        state = SearchState()

        # Schedule different engines at cycle 0
        engines_to_schedule = [
            ("alu", 5),   # 5 ALU instructions
            ("valu", 3),  # 3 VALU instructions
            ("load", 1),  # 1 load instruction
        ]

        idx = 0
        for engine, count in engines_to_schedule:
            for _ in range(count):
                state.ready.add(idx)
                state.schedule_instruction(idx=idx, cycle=0, engine=engine)
                idx += 1

        # Check availability - all should have room
        assert state.can_schedule_at(idx=100, cycle=0, engine="alu") is True   # 5 < 12
        assert state.can_schedule_at(idx=100, cycle=0, engine="valu") is True  # 3 < 6
        assert state.can_schedule_at(idx=100, cycle=0, engine="load") is True  # 1 < 2
        assert state.can_schedule_at(idx=100, cycle=0, engine="store") is True # 0 < 2
        assert state.can_schedule_at(idx=100, cycle=0, engine="flow") is True  # 0 < 1

    # Tests for earliest_cycle

    def test_earliest_cycle_no_predecessors(self):
        """Test earliest_cycle returns 0 when there are no predecessors."""
        state = SearchState()

        # No predecessors - should return 0
        assert state.earliest_cycle(idx=0, predecessors=[]) == 0

    def test_earliest_cycle_single_predecessor(self):
        """Test earliest_cycle with a single predecessor."""
        state = SearchState()
        state.ready.add(0)

        # Schedule predecessor at cycle 0
        state.schedule_instruction(idx=0, cycle=0, engine="alu")

        # Instruction with predecessor at cycle 0 should have earliest cycle 1
        assert state.earliest_cycle(idx=1, predecessors=[0]) == 1

    def test_earliest_cycle_single_predecessor_later_cycle(self):
        """Test earliest_cycle when predecessor is at a later cycle."""
        state = SearchState()
        state.ready.add(0)

        # Schedule predecessor at cycle 5
        state.schedule_instruction(idx=0, cycle=5, engine="alu")

        # Instruction with predecessor at cycle 5 should have earliest cycle 6
        assert state.earliest_cycle(idx=1, predecessors=[0]) == 6

    def test_earliest_cycle_multiple_predecessors(self):
        """Test earliest_cycle with multiple predecessors."""
        state = SearchState()
        state.ready.add(0)
        state.ready.add(1)
        state.ready.add(2)

        # Schedule predecessors at different cycles
        state.schedule_instruction(idx=0, cycle=0, engine="alu")
        state.schedule_instruction(idx=1, cycle=2, engine="alu")
        state.schedule_instruction(idx=2, cycle=1, engine="alu")

        # Earliest cycle should be max(0, 2, 1) + 1 = 3
        assert state.earliest_cycle(idx=3, predecessors=[0, 1, 2]) == 3

    def test_earliest_cycle_multiple_predecessors_same_cycle(self):
        """Test earliest_cycle when all predecessors are at the same cycle."""
        state = SearchState()
        state.ready.add(0)
        state.ready.add(1)
        state.ready.add(2)

        # Schedule all predecessors at cycle 3
        state.schedule_instruction(idx=0, cycle=3, engine="alu")
        state.schedule_instruction(idx=1, cycle=3, engine="valu")
        state.schedule_instruction(idx=2, cycle=3, engine="load")

        # Earliest cycle should be 3 + 1 = 4
        assert state.earliest_cycle(idx=3, predecessors=[0, 1, 2]) == 4

    def test_earliest_cycle_chain_of_dependencies(self):
        """Test earliest_cycle in a chain of dependencies (A -> B -> C)."""
        state = SearchState()
        state.ready.add(0)

        # Schedule A at cycle 0
        state.schedule_instruction(idx=0, cycle=0, engine="alu")

        # B depends on A, earliest is 1
        assert state.earliest_cycle(idx=1, predecessors=[0]) == 1

        # Schedule B at cycle 1
        state.ready.add(1)
        state.schedule_instruction(idx=1, cycle=1, engine="alu")

        # C depends on B, earliest is 2
        assert state.earliest_cycle(idx=2, predecessors=[1]) == 2

    def test_earliest_cycle_diamond_dependency(self):
        """Test earliest_cycle with diamond dependency pattern (A -> B, A -> C, B -> D, C -> D)."""
        state = SearchState()
        state.ready.add(0)

        # Schedule A at cycle 0
        state.schedule_instruction(idx=0, cycle=0, engine="alu")

        # B and C both depend on A, earliest is 1
        assert state.earliest_cycle(idx=1, predecessors=[0]) == 1
        assert state.earliest_cycle(idx=2, predecessors=[0]) == 1

        # Schedule B at cycle 1, C at cycle 2
        state.ready.add(1)
        state.ready.add(2)
        state.schedule_instruction(idx=1, cycle=1, engine="alu")
        state.schedule_instruction(idx=2, cycle=2, engine="alu")

        # D depends on both B and C, earliest is max(1, 2) + 1 = 3
        assert state.earliest_cycle(idx=3, predecessors=[1, 2]) == 3

    def test_earliest_cycle_idx_parameter_unused(self):
        """Test that idx parameter doesn't affect the result."""
        state = SearchState()
        state.ready.add(0)
        state.schedule_instruction(idx=0, cycle=5, engine="alu")

        # The idx parameter is for API consistency but shouldn't affect result
        assert state.earliest_cycle(idx=1, predecessors=[0]) == 6
        assert state.earliest_cycle(idx=100, predecessors=[0]) == 6
        assert state.earliest_cycle(idx=-1, predecessors=[0]) == 6

    def test_earliest_cycle_empty_predecessors_list(self):
        """Test earliest_cycle with empty list (not None)."""
        state = SearchState()

        # Empty list should return 0
        assert state.earliest_cycle(idx=0, predecessors=[]) == 0

    def test_earliest_cycle_after_unschedule(self):
        """Test earliest_cycle works correctly after unscheduling predecessors."""
        state = SearchState()
        state.ready.add(0)
        state.ready.add(1)

        # Schedule two predecessors
        state.schedule_instruction(idx=0, cycle=0, engine="alu")
        state.schedule_instruction(idx=1, cycle=3, engine="alu")

        # Earliest for instruction depending on both is 4
        assert state.earliest_cycle(idx=2, predecessors=[0, 1]) == 4

        # Unschedule the later predecessor
        state.unschedule_instruction(idx=1, engine="alu")

        # Now earliest should be based only on predecessor 0
        assert state.earliest_cycle(idx=2, predecessors=[0]) == 1


