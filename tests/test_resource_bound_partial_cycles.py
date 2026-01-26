"""
Test for resource bound partial cycle usage bug.

This test verifies that the resource bound correctly accounts for slots
already used in existing cycles, rather than assuming all remaining
instructions need fresh cycles.

Bug scenario:
1. Cycle 5 has 10/12 ALU slots used
2. 15 remaining ALU instructions
3. Current (buggy) bound: max(6, ceil(15/12)) = max(6, 2) = 6 (too optimistic!)
4. Correct bound: Cycle 5 can fit 2 more, then ceil(13/12) = 2 more cycles
   So we need cycles 0-5 (existing) + 2 more = 8 total, but since we're at
   max_cycle=6, we need 6 + ceil((15-available_in_0_to_5)/12)

The fix: Account for available slots in existing cycles before computing
how many new cycles are needed.
"""

import pytest
import math
from compiler import (
    SearchState,
    GraphInfo,
    BoundCalc,
)
from compiler.state import SLOT_LIMITS


class TestResourceBoundPartialCycleUsage:
    """Tests for resource bound accounting for partial cycle usage."""

    def test_resource_bound_accounts_for_partial_alu_usage(self):
        """Resource bound should account for available ALU slots in existing cycles.

        Scenario:
        - 15 ALU instructions total, 0 scheduled
        - We manually set up slots_used to simulate 10 ALU slots used at cycle 0
        - Available in cycle 0: 12 - 10 = 2 slots
        - Remaining after filling cycle 0: 15 - 2 = 13
        - New cycles needed: ceil(13/12) = 2
        - Total bound: max_cycle (1) + 2 = 3? No wait...

        Actually the bound should be:
        - We have max_cycle = 1 (cycle 0 exists)
        - Available slots in existing cycles (0): 12 - 10 = 2
        - Remaining needing new cycles: 15 - 2 = 13
        - New cycles needed: ceil(13/12) = 2
        - Bound: 1 + 2 = 3

        Old buggy bound: max(1, ceil(15/12)) = max(1, 2) = 2 (wrong!)
        """
        # Create graph with 15 ALU instructions
        n = 15
        graph_info = GraphInfo(
            predecessors=[[] for _ in range(n)],
            successors=[[] for _ in range(n)],
            engines=["alu"] * n,
            depths=[0] * n,
            engine_counts={"alu": n, "valu": 0, "load": 0, "store": 0, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)

        state = SearchState()
        for i in range(n):
            state.ready.add(i)

        # Simulate: 10 ALU slots already used at cycle 0 (by some other means)
        # We'll do this by scheduling 10 instructions
        for i in range(10):
            state.schedule_instruction(idx=i, cycle=0, engine="alu")

        # Now: max_cycle = 1, 5 remaining ALU instructions
        # Available in cycle 0: 12 - 10 = 2 slots
        # Remaining after filling: 5 - 2 = 3
        # New cycles needed: ceil(3/12) = 1
        # Correct bound: 1 + 1 = 2

        # Old buggy bound: max(1, ceil(5/12)) = max(1, 1) = 1 (wrong!)

        bound = bound_calc.resource_bound(state)

        # The correct bound should be 2 (need 1 more cycle beyond max_cycle=1)
        assert bound >= 2, (
            f"Resource bound should be at least 2, got {bound}. "
            f"5 remaining ALU instructions with only 2 slots available in cycle 0 "
            f"means we need at least 1 new cycle."
        )

    def test_resource_bound_flow_engine_partial_usage(self):
        """Resource bound for flow engine (limit 1) with partial usage.

        Scenario:
        - 3 flow instructions total
        - 1 already scheduled at cycle 0
        - 2 remaining
        - Cycle 0 is full (1/1 flow slot used)
        - Need 2 more cycles for remaining 2 flow instructions
        - Correct bound: max_cycle (1) + 2 = 3

        Old buggy bound: max(1, ceil(2/1)) = max(1, 2) = 2 (wrong!)
        """
        n = 3
        graph_info = GraphInfo(
            predecessors=[[] for _ in range(n)],
            successors=[[] for _ in range(n)],
            engines=["flow"] * n,
            depths=[0] * n,
            engine_counts={"alu": 0, "valu": 0, "load": 0, "store": 0, "flow": n},
        )
        bound_calc = BoundCalc(graph_info)

        state = SearchState()
        for i in range(n):
            state.ready.add(i)

        # Schedule 1 flow instruction at cycle 0
        state.schedule_instruction(idx=0, cycle=0, engine="flow")

        # Now: max_cycle = 1, 2 remaining flow instructions
        # Available in cycle 0: 1 - 1 = 0 slots (full!)
        # Remaining needing new cycles: 2 - 0 = 2
        # New cycles needed: ceil(2/1) = 2
        # Correct bound: 1 + 2 = 3

        bound = bound_calc.resource_bound(state)

        assert bound >= 3, (
            f"Resource bound should be at least 3, got {bound}. "
            f"2 remaining flow instructions with 0 slots available in existing cycles "
            f"means we need 2 new cycles beyond max_cycle=1."
        )

    def test_resource_bound_load_engine_partial_usage(self):
        """Resource bound for load engine (limit 2) with partial usage.

        Scenario:
        - 5 load instructions total
        - 1 already scheduled at cycle 0
        - 4 remaining
        - Cycle 0 has 1 slot available (2 - 1 = 1)
        - After filling cycle 0: 4 - 1 = 3 remaining
        - New cycles needed: ceil(3/2) = 2
        - Correct bound: max_cycle (1) + 2 = 3

        Old buggy bound: max(1, ceil(4/2)) = max(1, 2) = 2 (wrong!)
        """
        n = 5
        graph_info = GraphInfo(
            predecessors=[[] for _ in range(n)],
            successors=[[] for _ in range(n)],
            engines=["load"] * n,
            depths=[0] * n,
            engine_counts={"alu": 0, "valu": 0, "load": n, "store": 0, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)

        state = SearchState()
        for i in range(n):
            state.ready.add(i)

        # Schedule 1 load instruction at cycle 0
        state.schedule_instruction(idx=0, cycle=0, engine="load")

        # Now: max_cycle = 1, 4 remaining load instructions
        # Available in cycle 0: 2 - 1 = 1 slot
        # Remaining after filling: 4 - 1 = 3
        # New cycles needed: ceil(3/2) = 2
        # Correct bound: 1 + 2 = 3

        bound = bound_calc.resource_bound(state)

        assert bound >= 3, (
            f"Resource bound should be at least 3, got {bound}. "
            f"4 remaining load instructions with 1 slot available in cycle 0 "
            f"means we need 2 new cycles beyond max_cycle=1."
        )

    def test_resource_bound_multiple_cycles_partial_usage(self):
        """Resource bound with partial usage across multiple existing cycles.

        Scenario:
        - 10 flow instructions total
        - 3 scheduled: cycle 0, cycle 1, cycle 2
        - 7 remaining
        - Cycles 0, 1, 2 are all full (1/1 flow slot each)
        - Need 7 new cycles for remaining 7 flow instructions
        - Correct bound: max_cycle (3) + 7 = 10

        Old buggy bound: max(3, ceil(7/1)) = max(3, 7) = 7 (wrong!)
        """
        n = 10
        graph_info = GraphInfo(
            predecessors=[[] for _ in range(n)],
            successors=[[] for _ in range(n)],
            engines=["flow"] * n,
            depths=[0] * n,
            engine_counts={"alu": 0, "valu": 0, "load": 0, "store": 0, "flow": n},
        )
        bound_calc = BoundCalc(graph_info)

        state = SearchState()
        for i in range(n):
            state.ready.add(i)

        # Schedule 3 flow instructions at cycles 0, 1, 2
        state.schedule_instruction(idx=0, cycle=0, engine="flow")
        state.schedule_instruction(idx=1, cycle=1, engine="flow")
        state.schedule_instruction(idx=2, cycle=2, engine="flow")

        # Now: max_cycle = 3, 7 remaining flow instructions
        # Available in cycles 0-2: 0 slots each (all full)
        # Remaining needing new cycles: 7
        # New cycles needed: ceil(7/1) = 7
        # Correct bound: 3 + 7 = 10

        bound = bound_calc.resource_bound(state)

        assert bound >= 10, (
            f"Resource bound should be at least 10, got {bound}. "
            f"7 remaining flow instructions with 0 slots available in existing cycles "
            f"means we need 7 new cycles beyond max_cycle=3."
        )

    def test_resource_bound_mixed_engines_partial_usage(self):
        """Resource bound with mixed engines and partial usage.

        Scenario:
        - 5 ALU + 3 flow instructions
        - 2 ALU scheduled at cycle 0, 1 flow scheduled at cycle 0
        - Remaining: 3 ALU, 2 flow
        - Cycle 0: ALU has 10 slots available, flow has 0 slots available
        - ALU: 3 remaining, 10 available -> all fit in cycle 0, need 0 new cycles
        - Flow: 2 remaining, 0 available -> need ceil(2/1) = 2 new cycles
        - Correct bound: max_cycle (1) + 2 = 3

        Old buggy bound: max(1, ceil(3/12), ceil(2/1)) = max(1, 1, 2) = 2 (wrong!)
        """
        engines = ["alu"] * 5 + ["flow"] * 3
        n = len(engines)
        graph_info = GraphInfo(
            predecessors=[[] for _ in range(n)],
            successors=[[] for _ in range(n)],
            engines=engines,
            depths=[0] * n,
            engine_counts={"alu": 5, "valu": 0, "load": 0, "store": 0, "flow": 3},
        )
        bound_calc = BoundCalc(graph_info)

        state = SearchState()
        for i in range(n):
            state.ready.add(i)

        # Schedule 2 ALU at cycle 0, 1 flow at cycle 0
        state.schedule_instruction(idx=0, cycle=0, engine="alu")
        state.schedule_instruction(idx=1, cycle=0, engine="alu")
        state.schedule_instruction(idx=5, cycle=0, engine="flow")  # First flow instruction

        # Now: max_cycle = 1
        # Remaining: 3 ALU (indices 2,3,4), 2 flow (indices 6,7)
        # Cycle 0 ALU: 12 - 2 = 10 available (more than enough for 3)
        # Cycle 0 flow: 1 - 1 = 0 available
        # ALU needs: 0 new cycles (all 3 fit in existing)
        # Flow needs: ceil(2/1) = 2 new cycles
        # Correct bound: 1 + 2 = 3

        bound = bound_calc.resource_bound(state)

        assert bound >= 3, (
            f"Resource bound should be at least 3, got {bound}. "
            f"Flow engine is the bottleneck with 2 remaining and 0 available slots."
        )

    def test_resource_bound_exact_fit_in_existing_cycles(self):
        """Resource bound when remaining instructions exactly fit in existing cycles.

        Scenario:
        - 4 load instructions total
        - 2 scheduled at cycle 0
        - 2 remaining
        - Cycle 0 has 0 slots available (2/2 used)
        - But wait, we need to check if there are other cycles...

        Let's make it clearer:
        - 4 load instructions
        - 1 scheduled at cycle 0, 1 scheduled at cycle 1
        - 2 remaining
        - Cycle 0: 1 slot available, Cycle 1: 1 slot available
        - Total available: 2 slots = exactly enough for 2 remaining
        - Correct bound: max_cycle (2) + 0 = 2
        """
        n = 4
        graph_info = GraphInfo(
            predecessors=[[] for _ in range(n)],
            successors=[[] for _ in range(n)],
            engines=["load"] * n,
            depths=[0] * n,
            engine_counts={"alu": 0, "valu": 0, "load": n, "store": 0, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)

        state = SearchState()
        for i in range(n):
            state.ready.add(i)

        # Schedule 1 load at cycle 0, 1 load at cycle 1
        state.schedule_instruction(idx=0, cycle=0, engine="load")
        state.schedule_instruction(idx=1, cycle=1, engine="load")

        # Now: max_cycle = 2, 2 remaining load instructions
        # Available in cycle 0: 2 - 1 = 1
        # Available in cycle 1: 2 - 1 = 1
        # Total available: 2 = exactly enough for 2 remaining
        # New cycles needed: 0
        # Correct bound: 2 + 0 = 2

        bound = bound_calc.resource_bound(state)

        # This should be exactly 2 (no new cycles needed)
        assert bound == 2, (
            f"Resource bound should be exactly 2, got {bound}. "
            f"2 remaining load instructions fit exactly in 2 available slots."
        )

    def test_resource_bound_no_available_slots(self):
        """Resource bound when all existing cycles are completely full.

        Scenario:
        - 3 flow instructions total
        - 2 scheduled at cycles 0 and 1 (both full)
        - 1 remaining
        - No slots available in existing cycles
        - Need 1 new cycle
        - Correct bound: max_cycle (2) + 1 = 3
        """
        n = 3
        graph_info = GraphInfo(
            predecessors=[[] for _ in range(n)],
            successors=[[] for _ in range(n)],
            engines=["flow"] * n,
            depths=[0] * n,
            engine_counts={"alu": 0, "valu": 0, "load": 0, "store": 0, "flow": n},
        )
        bound_calc = BoundCalc(graph_info)

        state = SearchState()
        for i in range(n):
            state.ready.add(i)

        # Schedule 2 flow instructions at cycles 0 and 1
        state.schedule_instruction(idx=0, cycle=0, engine="flow")
        state.schedule_instruction(idx=1, cycle=1, engine="flow")

        # Now: max_cycle = 2, 1 remaining flow instruction
        # Available in cycle 0: 0, cycle 1: 0
        # Need 1 new cycle
        # Correct bound: 2 + 1 = 3

        bound = bound_calc.resource_bound(state)

        assert bound >= 3, (
            f"Resource bound should be at least 3, got {bound}. "
            f"1 remaining flow instruction with 0 available slots needs 1 new cycle."
        )
