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



def reference_critical_path(successors: list[list[int]]) -> list[int]:
    """Reference implementation of depth computation using DFS."""
    n = len(successors)
    if n == 0:
        return []

    depths = [-1] * n

    def dfs(node: int) -> int:
        if depths[node] != -1:
            return depths[node]
        if not successors[node]:
            depths[node] = 0
        else:
            depths[node] = 1 + max(dfs(succ) for succ in successors[node])
        return depths[node]

    for i in range(n):
        dfs(i)
    return depths


@st.composite
def random_dag_strategy(draw, max_nodes=10):
    """Generate a random DAG with up to max_nodes nodes."""
    n = draw(st.integers(min_value=1, max_value=max_nodes))

    predecessors = [[] for _ in range(n)]
    successors = [[] for _ in range(n)]

    for i in range(1, n):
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

    engines = draw(st.lists(
        st.sampled_from(["alu", "valu", "load", "store", "flow"]),
        min_size=n,
        max_size=n
    ))

    return predecessors, successors, engines



class TestBoundCalc:
    """Unit tests for BoundCalc class."""

    def _create_mock_dep_node(self, engine: str, deps: list = None):
        """Helper to create a mock DepNode for testing."""
        from compiler import IRNode, VReg, DepNode

        ir_node = IRNode(
            engine=engine,
            op="test_op",
            dest=VReg(id=0),
            operand_vregs={},
            original_args=(),
        )
        return DepNode(ir_node=ir_node, deps=deps or [])

    def _create_graph_info_from_dep_nodes(self, dep_nodes: list) -> GraphInfo:
        """Helper to create GraphInfo from DepNodes."""
        return _build_graph_info(dep_nodes)

    # Tests for critical_path_bound

    def test_critical_path_bound_empty_graph(self):
        """Test critical_path_bound with empty graph returns 0."""
        from compiler import BoundCalc

        graph_info = GraphInfo(
            predecessors=[],
            successors=[],
            engines=[],
            depths=[],
            engine_counts={engine: 0 for engine in SLOT_LIMITS},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()

        # Empty graph - all scheduled (vacuously), return max_cycle = 0
        assert bound_calc.critical_path_bound(state) == 0

    def test_critical_path_bound_single_node_unscheduled(self):
        """Test critical_path_bound with single unscheduled node."""
        from compiler import BoundCalc

        # Single node with depth 0 (sink)
        graph_info = GraphInfo(
            predecessors=[[]],
            successors=[[]],
            engines=["alu"],
            depths=[0],  # Sink node has depth 0
            engine_counts={"alu": 1, "valu": 0, "load": 0, "store": 0, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        state.ready.add(0)

        # One unscheduled node with depth 0
        # Lower bound = max_cycle (0) + max_depth (0) + 1 = 1
        assert bound_calc.critical_path_bound(state) == 1

    def test_critical_path_bound_single_node_scheduled(self):
        """Test critical_path_bound with single scheduled node."""
        from compiler import BoundCalc

        graph_info = GraphInfo(
            predecessors=[[]],
            successors=[[]],
            engines=["alu"],
            depths=[0],
            engine_counts={"alu": 1, "valu": 0, "load": 0, "store": 0, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        state.ready.add(0)
        state.schedule_instruction(idx=0, cycle=0, engine="alu")

        # All scheduled - return max_cycle = 1
        assert bound_calc.critical_path_bound(state) == 1

    def test_critical_path_bound_linear_chain_all_unscheduled(self):
        """Test critical_path_bound with linear chain A -> B -> C (all unscheduled)."""
        from compiler import BoundCalc

        # Linear chain: node 0 -> node 1 -> node 2
        # depths: [2, 1, 0] (node 0 has longest path to sink)
        graph_info = GraphInfo(
            predecessors=[[], [0], [1]],
            successors=[[1], [2], []],
            engines=["alu", "alu", "alu"],
            depths=[2, 1, 0],
            engine_counts={"alu": 3, "valu": 0, "load": 0, "store": 0, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        state.ready.add(0)

        # All unscheduled, max_depth = 2
        # Lower bound = 0 + 2 + 1 = 3
        assert bound_calc.critical_path_bound(state) == 3

    def test_critical_path_bound_linear_chain_partial_scheduled(self):
        """Test critical_path_bound with linear chain, first node scheduled."""
        from compiler import BoundCalc

        # Linear chain: node 0 -> node 1 -> node 2
        graph_info = GraphInfo(
            predecessors=[[], [0], [1]],
            successors=[[1], [2], []],
            engines=["alu", "alu", "alu"],
            depths=[2, 1, 0],
            engine_counts={"alu": 3, "valu": 0, "load": 0, "store": 0, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        state.ready.add(0)
        state.schedule_instruction(idx=0, cycle=0, engine="alu")
        state.ready.add(1)

        # Node 0 scheduled at cycle 0, max_cycle = 1
        # Unscheduled: {1, 2}
        # Node 1: earliest_start = 1 (after node 0), depth = 1, completion = 1 + 1 + 1 = 3
        # Node 2: earliest_start = 0 (no scheduled preds), depth = 0, completion = 0 + 0 + 1 = 1
        # But node 2 depends on node 1, so its actual earliest is after node 1
        # Tighter bound considers: node 1 can start at 1, has depth 1, so completion = 3
        assert bound_calc.critical_path_bound(state) == 3

    def test_critical_path_bound_linear_chain_two_scheduled(self):
        """Test critical_path_bound with linear chain, two nodes scheduled."""
        from compiler import BoundCalc

        # Linear chain: node 0 -> node 1 -> node 2
        graph_info = GraphInfo(
            predecessors=[[], [0], [1]],
            successors=[[1], [2], []],
            engines=["alu", "alu", "alu"],
            depths=[2, 1, 0],
            engine_counts={"alu": 3, "valu": 0, "load": 0, "store": 0, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        state.ready.add(0)
        state.schedule_instruction(idx=0, cycle=0, engine="alu")
        state.ready.add(1)
        state.schedule_instruction(idx=1, cycle=1, engine="alu")
        state.ready.add(2)

        # Nodes 0, 1 scheduled at cycles 0, 1. max_cycle = 2
        # Unscheduled: {2}, depth = 0
        # Node 2: earliest_start = 2 (after node 1), depth = 0, completion = 2 + 0 + 1 = 3
        assert bound_calc.critical_path_bound(state) == 3

    def test_critical_path_bound_wide_dag_all_unscheduled(self):
        """Test critical_path_bound with wide DAG (independent nodes)."""
        from compiler import BoundCalc

        # 5 independent nodes (no dependencies)
        # All have depth 0 (all are sinks)
        graph_info = GraphInfo(
            predecessors=[[], [], [], [], []],
            successors=[[], [], [], [], []],
            engines=["alu", "alu", "alu", "alu", "alu"],
            depths=[0, 0, 0, 0, 0],
            engine_counts={"alu": 5, "valu": 0, "load": 0, "store": 0, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        for i in range(5):
            state.ready.add(i)

        # All unscheduled, max_depth = 0
        # Lower bound = 0 + 0 + 1 = 1
        assert bound_calc.critical_path_bound(state) == 1

    def test_critical_path_bound_diamond_dag(self):
        """Test critical_path_bound with diamond DAG (A -> B, A -> C, B -> D, C -> D)."""
        from compiler import BoundCalc

        # Diamond: 0 -> 1, 0 -> 2, 1 -> 3, 2 -> 3
        # depths: [2, 1, 1, 0]
        graph_info = GraphInfo(
            predecessors=[[], [0], [0], [1, 2]],
            successors=[[1, 2], [3], [3], []],
            engines=["alu", "alu", "alu", "alu"],
            depths=[2, 1, 1, 0],
            engine_counts={"alu": 4, "valu": 0, "load": 0, "store": 0, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        state.ready.add(0)

        # All unscheduled, max_depth = 2
        # Lower bound = 0 + 2 + 1 = 3
        assert bound_calc.critical_path_bound(state) == 3

    def test_critical_path_bound_with_nonzero_max_cycle(self):
        """Test critical_path_bound returns global critical path length.

        The critical path bound is a global property of the DAG - it's the
        longest path from any source to any sink. It doesn't depend on the
        current partial schedule because independent chains can be scheduled
        in parallel.
        """
        from compiler import BoundCalc

        # Two independent chains: 0 -> 1 and 2 -> 3
        # depths: [1, 0, 1, 0]
        # Global critical path = max(depths) + 1 = 1 + 1 = 2
        graph_info = GraphInfo(
            predecessors=[[], [0], [], [2]],
            successors=[[1], [], [3], []],
            engines=["alu", "alu", "valu", "valu"],
            depths=[1, 0, 1, 0],
            engine_counts={"alu": 2, "valu": 2, "load": 0, "store": 0, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        state.ready.add(0)
        state.ready.add(2)

        # Schedule first chain completely
        state.schedule_instruction(idx=0, cycle=0, engine="alu")
        state.ready.add(1)
        state.schedule_instruction(idx=1, cycle=1, engine="alu")

        # Global critical path = 2 (both chains have length 2)
        # The remaining chain 2->3 can be scheduled in cycles 0,1 alongside 0->1
        assert bound_calc.critical_path_bound(state) == 2

    def test_critical_path_bound_all_scheduled_returns_max_cycle(self):
        """Test critical_path_bound returns max_cycle when all scheduled."""
        from compiler import BoundCalc

        graph_info = GraphInfo(
            predecessors=[[], [0]],
            successors=[[1], []],
            engines=["alu", "alu"],
            depths=[1, 0],
            engine_counts={"alu": 2, "valu": 0, "load": 0, "store": 0, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        state.ready.add(0)
        state.schedule_instruction(idx=0, cycle=0, engine="alu")
        state.ready.add(1)
        state.schedule_instruction(idx=1, cycle=1, engine="alu")

        # All scheduled, max_cycle = 2
        assert bound_calc.critical_path_bound(state) == 2

    def test_critical_path_bound_scheduled_at_later_cycle(self):
        """Test critical_path_bound considers predecessor constraints.

        When instructions are scheduled at later cycles, the tighter bound
        considers when successors can actually start.
        """
        from compiler import BoundCalc

        # Linear chain: 0 -> 1 -> 2
        # Global critical path = max(depths) + 1 = 2 + 1 = 3
        graph_info = GraphInfo(
            predecessors=[[], [0], [1]],
            successors=[[1], [2], []],
            engines=["alu", "alu", "alu"],
            depths=[2, 1, 0],
            engine_counts={"alu": 3, "valu": 0, "load": 0, "store": 0, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        state.ready.add(0)

        # Schedule node 0 at cycle 5 (not 0)
        state.schedule_instruction(idx=0, cycle=5, engine="alu")
        state.ready.add(1)

        # Node 1: earliest_start = 6 (after node 0 at 5), depth = 1, completion = 6 + 1 + 1 = 8
        # Node 2: no scheduled preds yet, but depends on node 1
        # Tighter bound = 8
        assert bound_calc.critical_path_bound(state) == 8

    def test_critical_path_bound_mixed_engines(self):
        """Test critical_path_bound with mixed engine types."""
        from compiler import BoundCalc

        # Chain with different engines: load -> alu -> valu -> store
        graph_info = GraphInfo(
            predecessors=[[], [0], [1], [2]],
            successors=[[1], [2], [3], []],
            engines=["load", "alu", "valu", "store"],
            depths=[3, 2, 1, 0],
            engine_counts={"alu": 1, "valu": 1, "load": 1, "store": 1, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        state.ready.add(0)

        # All unscheduled, max_depth = 3
        # Lower bound = 0 + 3 + 1 = 4
        assert bound_calc.critical_path_bound(state) == 4

    # Tests for resource_bound

    def test_resource_bound_empty_graph(self):
        """Test resource_bound with empty graph returns 0."""
        from compiler import BoundCalc

        graph_info = GraphInfo(
            predecessors=[],
            successors=[],
            engines=[],
            depths=[],
            engine_counts={engine: 0 for engine in SLOT_LIMITS},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()

        # Empty graph - no remaining instructions, return max_cycle = 0
        assert bound_calc.resource_bound(state) == 0

    def test_resource_bound_single_node_unscheduled(self):
        """Test resource_bound with single unscheduled node."""
        from compiler import BoundCalc

        graph_info = GraphInfo(
            predecessors=[[]],
            successors=[[]],
            engines=["alu"],
            depths=[0],
            engine_counts={"alu": 1, "valu": 0, "load": 0, "store": 0, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        state.ready.add(0)

        # 1 ALU instruction remaining, limit is 12
        # ceil(1/12) = 1 cycle needed
        # Lower bound = 0 + 1 = 1
        assert bound_calc.resource_bound(state) == 1

    def test_resource_bound_single_node_scheduled(self):
        """Test resource_bound with single scheduled node."""
        from compiler import BoundCalc

        graph_info = GraphInfo(
            predecessors=[[]],
            successors=[[]],
            engines=["alu"],
            depths=[0],
            engine_counts={"alu": 1, "valu": 0, "load": 0, "store": 0, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        state.ready.add(0)
        state.schedule_instruction(idx=0, cycle=0, engine="alu")

        # All scheduled - no remaining instructions
        # Lower bound = max_cycle = 1
        assert bound_calc.resource_bound(state) == 1

    def test_resource_bound_flow_engine_bottleneck(self):
        """Test resource_bound with flow engine (limit 1) as bottleneck."""
        from compiler import BoundCalc

        # 3 flow instructions - limit is 1, so need 3 cycles
        graph_info = GraphInfo(
            predecessors=[[], [], []],
            successors=[[], [], []],
            engines=["flow", "flow", "flow"],
            depths=[0, 0, 0],
            engine_counts={"alu": 0, "valu": 0, "load": 0, "store": 0, "flow": 3},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        for i in range(3):
            state.ready.add(i)

        # 3 flow instructions, limit is 1
        # ceil(3/1) = 3 cycles needed
        # Lower bound = 0 + 3 = 3
        assert bound_calc.resource_bound(state) == 3

    def test_resource_bound_load_engine_bottleneck(self):
        """Test resource_bound with load engine (limit 2) as bottleneck."""
        from compiler import BoundCalc

        # 5 load instructions - limit is 2, so need ceil(5/2) = 3 cycles
        graph_info = GraphInfo(
            predecessors=[[], [], [], [], []],
            successors=[[], [], [], [], []],
            engines=["load", "load", "load", "load", "load"],
            depths=[0, 0, 0, 0, 0],
            engine_counts={"alu": 0, "valu": 0, "load": 5, "store": 0, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        for i in range(5):
            state.ready.add(i)

        # 5 load instructions, limit is 2
        # ceil(5/2) = 3 cycles needed
        # Lower bound = 0 + 3 = 3
        assert bound_calc.resource_bound(state) == 3

    def test_resource_bound_store_engine_bottleneck(self):
        """Test resource_bound with store engine (limit 2) as bottleneck."""
        from compiler import BoundCalc

        # 4 store instructions - limit is 2, so need ceil(4/2) = 2 cycles
        graph_info = GraphInfo(
            predecessors=[[], [], [], []],
            successors=[[], [], [], []],
            engines=["store", "store", "store", "store"],
            depths=[0, 0, 0, 0],
            engine_counts={"alu": 0, "valu": 0, "load": 0, "store": 4, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        for i in range(4):
            state.ready.add(i)

        # 4 store instructions, limit is 2
        # ceil(4/2) = 2 cycles needed
        # Lower bound = 0 + 2 = 2
        assert bound_calc.resource_bound(state) == 2

    def test_resource_bound_valu_engine_bottleneck(self):
        """Test resource_bound with valu engine (limit 6) as bottleneck."""
        from compiler import BoundCalc

        # 13 valu instructions - limit is 6, so need ceil(13/6) = 3 cycles
        graph_info = GraphInfo(
            predecessors=[[] for _ in range(13)],
            successors=[[] for _ in range(13)],
            engines=["valu"] * 13,
            depths=[0] * 13,
            engine_counts={"alu": 0, "valu": 13, "load": 0, "store": 0, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        for i in range(13):
            state.ready.add(i)

        # 13 valu instructions, limit is 6
        # ceil(13/6) = 3 cycles needed
        # Lower bound = 0 + 3 = 3
        assert bound_calc.resource_bound(state) == 3

    def test_resource_bound_alu_engine_many_instructions(self):
        """Test resource_bound with many ALU instructions (limit 12)."""
        from compiler import BoundCalc

        # 25 ALU instructions - limit is 12, so need ceil(25/12) = 3 cycles
        graph_info = GraphInfo(
            predecessors=[[] for _ in range(25)],
            successors=[[] for _ in range(25)],
            engines=["alu"] * 25,
            depths=[0] * 25,
            engine_counts={"alu": 25, "valu": 0, "load": 0, "store": 0, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        for i in range(25):
            state.ready.add(i)

        # 25 ALU instructions, limit is 12
        # ceil(25/12) = 3 cycles needed
        # Lower bound = 0 + 3 = 3
        assert bound_calc.resource_bound(state) == 3

    def test_resource_bound_mixed_engines_flow_bottleneck(self):
        """Test resource_bound with mixed engines where flow is bottleneck."""
        from compiler import BoundCalc

        # 10 ALU (ceil(10/12)=1), 3 VALU (ceil(3/6)=1), 2 flow (ceil(2/1)=2)
        # Flow is the bottleneck with 2 cycles needed
        engines = ["alu"] * 10 + ["valu"] * 3 + ["flow"] * 2
        n = len(engines)
        graph_info = GraphInfo(
            predecessors=[[] for _ in range(n)],
            successors=[[] for _ in range(n)],
            engines=engines,
            depths=[0] * n,
            engine_counts={"alu": 10, "valu": 3, "load": 0, "store": 0, "flow": 2},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        for i in range(n):
            state.ready.add(i)

        # Flow is bottleneck: ceil(2/1) = 2 cycles
        # Lower bound = 0 + 2 = 2
        assert bound_calc.resource_bound(state) == 2

    def test_resource_bound_mixed_engines_load_bottleneck(self):
        """Test resource_bound with mixed engines where load is bottleneck."""
        from compiler import BoundCalc

        # 5 ALU (ceil(5/12)=1), 5 load (ceil(5/2)=3), 1 flow (ceil(1/1)=1)
        # Load is the bottleneck with 3 cycles needed
        engines = ["alu"] * 5 + ["load"] * 5 + ["flow"]
        n = len(engines)
        graph_info = GraphInfo(
            predecessors=[[] for _ in range(n)],
            successors=[[] for _ in range(n)],
            engines=engines,
            depths=[0] * n,
            engine_counts={"alu": 5, "valu": 0, "load": 5, "store": 0, "flow": 1},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        for i in range(n):
            state.ready.add(i)

        # Load is bottleneck: ceil(5/2) = 3 cycles
        # Lower bound = 0 + 3 = 3
        assert bound_calc.resource_bound(state) == 3

    def test_resource_bound_partial_scheduled(self):
        """Test resource_bound with some instructions already scheduled."""
        from compiler import BoundCalc

        # 5 flow instructions, schedule 2, leaving 3 remaining
        graph_info = GraphInfo(
            predecessors=[[], [], [], [], []],
            successors=[[], [], [], [], []],
            engines=["flow", "flow", "flow", "flow", "flow"],
            depths=[0, 0, 0, 0, 0],
            engine_counts={"alu": 0, "valu": 0, "load": 0, "store": 0, "flow": 5},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        for i in range(5):
            state.ready.add(i)

        # Schedule 2 flow instructions
        state.schedule_instruction(idx=0, cycle=0, engine="flow")
        state.schedule_instruction(idx=1, cycle=1, engine="flow")

        # max_cycle = 2, remaining = 3 flow instructions
        # Cycles 0 and 1 are full (1/1 flow slot each)
        # Available in existing cycles: 0
        # Need new cycles: ceil(3/1) = 3
        # Correct bound: 2 + 3 = 5
        assert bound_calc.resource_bound(state) == 5

    def test_resource_bound_with_nonzero_max_cycle(self):
        """Test resource_bound considers max_cycle.

        The resource bound is max(max_cycle, ceil(total/limit)) for each engine.
        When max_cycle is larger than the global resource bound, it dominates.
        """
        from compiler import BoundCalc

        # 4 load instructions, schedule 1 at cycle 5
        graph_info = GraphInfo(
            predecessors=[[], [], [], []],
            successors=[[], [], [], []],
            engines=["load", "load", "load", "load"],
            depths=[0, 0, 0, 0],
            engine_counts={"alu": 0, "valu": 0, "load": 4, "store": 0, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        for i in range(4):
            state.ready.add(i)

        # Schedule 1 load at cycle 5
        state.schedule_instruction(idx=0, cycle=5, engine="load")

        # Global resource bound = ceil(4/2) = 2 cycles
        # But max_cycle = 6, so bound = max(6, 2) = 6
        assert bound_calc.resource_bound(state) == 6

    def test_resource_bound_all_scheduled_returns_max_cycle(self):
        """Test resource_bound returns max_cycle when all scheduled."""
        from compiler import BoundCalc

        graph_info = GraphInfo(
            predecessors=[[], []],
            successors=[[], []],
            engines=["alu", "valu"],
            depths=[0, 0],
            engine_counts={"alu": 1, "valu": 1, "load": 0, "store": 0, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        state.ready.add(0)
        state.ready.add(1)
        state.schedule_instruction(idx=0, cycle=0, engine="alu")
        state.schedule_instruction(idx=1, cycle=0, engine="valu")

        # All scheduled, max_cycle = 1, no remaining instructions
        # Lower bound = 1 + 0 = 1
        assert bound_calc.resource_bound(state) == 1

    def test_resource_bound_exact_multiple_of_limit(self):
        """Test resource_bound when remaining is exact multiple of limit."""
        from compiler import BoundCalc

        # 6 valu instructions - limit is 6, so need exactly 1 cycle
        graph_info = GraphInfo(
            predecessors=[[] for _ in range(6)],
            successors=[[] for _ in range(6)],
            engines=["valu"] * 6,
            depths=[0] * 6,
            engine_counts={"alu": 0, "valu": 6, "load": 0, "store": 0, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        for i in range(6):
            state.ready.add(i)

        # 6 valu instructions, limit is 6
        # ceil(6/6) = 1 cycle needed
        # Lower bound = 0 + 1 = 1
        assert bound_calc.resource_bound(state) == 1

    def test_resource_bound_one_over_limit(self):
        """Test resource_bound when remaining is one over a multiple of limit."""
        from compiler import BoundCalc

        # 7 valu instructions - limit is 6, so need ceil(7/6) = 2 cycles
        graph_info = GraphInfo(
            predecessors=[[] for _ in range(7)],
            successors=[[] for _ in range(7)],
            engines=["valu"] * 7,
            depths=[0] * 7,
            engine_counts={"alu": 0, "valu": 7, "load": 0, "store": 0, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        for i in range(7):
            state.ready.add(i)

        # 7 valu instructions, limit is 6
        # ceil(7/6) = 2 cycles needed
        # Lower bound = 0 + 2 = 2
        assert bound_calc.resource_bound(state) == 2

    def test_resource_bound_all_engines_used(self):
        """Test resource_bound with all engine types present."""
        from compiler import BoundCalc

        # Mix of all engines:
        # 12 ALU (ceil(12/12)=1), 6 VALU (ceil(6/6)=1), 4 load (ceil(4/2)=2),
        # 3 store (ceil(3/2)=2), 2 flow (ceil(2/1)=2)
        # All tied at 2 cycles (except ALU and VALU at 1)
        engines = ["alu"] * 12 + ["valu"] * 6 + ["load"] * 4 + ["store"] * 3 + ["flow"] * 2
        n = len(engines)
        graph_info = GraphInfo(
            predecessors=[[] for _ in range(n)],
            successors=[[] for _ in range(n)],
            engines=engines,
            depths=[0] * n,
            engine_counts={"alu": 12, "valu": 6, "load": 4, "store": 3, "flow": 2},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        for i in range(n):
            state.ready.add(i)

        # Max is 2 cycles (load, store, flow all need 2)
        # Lower bound = 0 + 2 = 2
        assert bound_calc.resource_bound(state) == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])



class TestLowerBound:
    """Unit tests for BoundCalc.lower_bound() method.

    Validates: Requirements 2.3 - Combined bound equals max(critical_path, resource)
    """

    def test_lower_bound_empty_graph(self):
        """Test lower_bound with empty graph returns 0."""
        from compiler import BoundCalc

        graph_info = GraphInfo(
            predecessors=[],
            successors=[],
            engines=[],
            depths=[],
            engine_counts={engine: 0 for engine in SLOT_LIMITS},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()

        # Both bounds are 0, max is 0
        assert bound_calc.lower_bound(state) == 0
        assert bound_calc.lower_bound(state) == max(
            bound_calc.critical_path_bound(state),
            bound_calc.resource_bound(state)
        )

    def test_lower_bound_critical_path_dominates(self):
        """Test lower_bound when critical path bound is larger than resource bound."""
        from compiler import BoundCalc

        # Long chain of 3 ALU instructions: 0 -> 1 -> 2
        # Critical path = 3 cycles (depth 2 + 1)
        # Resource bound = ceil(3/12) = 1 cycle (ALU limit is 12)
        # Lower bound should be 3 (critical path dominates)
        graph_info = GraphInfo(
            predecessors=[[], [0], [1]],
            successors=[[1], [2], []],
            engines=["alu", "alu", "alu"],
            depths=[2, 1, 0],
            engine_counts={"alu": 3, "valu": 0, "load": 0, "store": 0, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        state.ready.add(0)

        cp_bound = bound_calc.critical_path_bound(state)
        res_bound = bound_calc.resource_bound(state)
        combined = bound_calc.lower_bound(state)

        assert cp_bound == 3  # 0 + 2 + 1
        assert res_bound == 1  # ceil(3/12)
        assert combined == 3
        assert combined == max(cp_bound, res_bound)

    def test_lower_bound_resource_dominates(self):
        """Test lower_bound when resource bound is larger than critical path bound."""
        from compiler import BoundCalc

        # 5 independent flow instructions (no dependencies)
        # Critical path = 1 cycle (all have depth 0, so 0 + 0 + 1 = 1)
        # Resource bound = ceil(5/1) = 5 cycles (flow limit is 1)
        # Lower bound should be 5 (resource dominates)
        graph_info = GraphInfo(
            predecessors=[[], [], [], [], []],
            successors=[[], [], [], [], []],
            engines=["flow", "flow", "flow", "flow", "flow"],
            depths=[0, 0, 0, 0, 0],
            engine_counts={"alu": 0, "valu": 0, "load": 0, "store": 0, "flow": 5},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        for i in range(5):
            state.ready.add(i)

        cp_bound = bound_calc.critical_path_bound(state)
        res_bound = bound_calc.resource_bound(state)
        combined = bound_calc.lower_bound(state)

        assert cp_bound == 1  # 0 + 0 + 1
        assert res_bound == 5  # ceil(5/1)
        assert combined == 5
        assert combined == max(cp_bound, res_bound)

    def test_lower_bound_equal_bounds(self):
        """Test lower_bound when critical path and resource bounds are equal."""
        from compiler import BoundCalc

        # Chain of 2 flow instructions: 0 -> 1
        # Critical path = 2 cycles (depth 1 + 1)
        # Resource bound = ceil(2/1) = 2 cycles (flow limit is 1)
        # Both bounds are equal at 2
        graph_info = GraphInfo(
            predecessors=[[], [0]],
            successors=[[1], []],
            engines=["flow", "flow"],
            depths=[1, 0],
            engine_counts={"alu": 0, "valu": 0, "load": 0, "store": 0, "flow": 2},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        state.ready.add(0)

        cp_bound = bound_calc.critical_path_bound(state)
        res_bound = bound_calc.resource_bound(state)
        combined = bound_calc.lower_bound(state)

        assert cp_bound == 2  # 0 + 1 + 1
        assert res_bound == 2  # ceil(2/1)
        assert combined == 2
        assert combined == max(cp_bound, res_bound)

    def test_lower_bound_partial_schedule_critical_path_dominates(self):
        """Test lower_bound with partial schedule where critical path dominates."""
        from compiler import BoundCalc

        # Chain: 0 -> 1 -> 2 -> 3 (4 ALU instructions)
        # Schedule first instruction at cycle 0
        # Remaining nodes: {1, 2, 3} with depths [2, 1, 0]
        # max_cycle = 1
        # Tighter cp_bound considers predecessor constraints:
        # Node 1: earliest_start = 1, depth = 2, completion = 1 + 2 + 1 = 4
        # res_bound = max(1, ceil(3/12)) = max(1, 1) = 1
        graph_info = GraphInfo(
            predecessors=[[], [0], [1], [2]],
            successors=[[1], [2], [3], []],
            engines=["alu", "alu", "alu", "alu"],
            depths=[3, 2, 1, 0],
            engine_counts={"alu": 4, "valu": 0, "load": 0, "store": 0, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        state.ready.add(0)
        state.schedule_instruction(idx=0, cycle=0, engine="alu")
        state.ready.add(1)

        cp_bound = bound_calc.critical_path_bound(state)
        res_bound = bound_calc.resource_bound(state)
        combined = bound_calc.lower_bound(state)

        assert cp_bound == 4  # Node 1 starts at 1, depth 2, completion = 4
        assert res_bound == 1  # max(1, ceil(3/12)) = max(1, 1) = 1
        assert combined == 4
        assert combined == max(cp_bound, res_bound)

    def test_lower_bound_partial_schedule_resource_dominates(self):
        """Test lower_bound with partial schedule where resource dominates."""
        from compiler import BoundCalc

        # 6 independent flow instructions, schedule 1 at cycle 0
        # Remaining: 5 flow instructions with depth 0
        # max_cycle = 1
        # cp_bound = max(1, 0+1) = max(1, 1) = 1
        # Cycle 0 is full (1/1 flow slot)
        # Available in existing cycles: 0
        # Need new cycles: ceil(5/1) = 5
        # res_bound = 1 + 5 = 6
        graph_info = GraphInfo(
            predecessors=[[], [], [], [], [], []],
            successors=[[], [], [], [], [], []],
            engines=["flow", "flow", "flow", "flow", "flow", "flow"],
            depths=[0, 0, 0, 0, 0, 0],
            engine_counts={"alu": 0, "valu": 0, "load": 0, "store": 0, "flow": 6},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        for i in range(6):
            state.ready.add(i)
        state.schedule_instruction(idx=0, cycle=0, engine="flow")

        cp_bound = bound_calc.critical_path_bound(state)
        res_bound = bound_calc.resource_bound(state)
        combined = bound_calc.lower_bound(state)

        assert cp_bound == 1  # max(1, 0+1) = max(1, 1) = 1
        assert res_bound == 6  # 1 + ceil(5/1) = 1 + 5 = 6
        assert combined == 6
        assert combined == max(cp_bound, res_bound)

    def test_lower_bound_all_scheduled(self):
        """Test lower_bound when all instructions are scheduled."""
        from compiler import BoundCalc

        # 2 instructions, both scheduled
        graph_info = GraphInfo(
            predecessors=[[], [0]],
            successors=[[1], []],
            engines=["alu", "alu"],
            depths=[1, 0],
            engine_counts={"alu": 2, "valu": 0, "load": 0, "store": 0, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        state.ready.add(0)
        state.schedule_instruction(idx=0, cycle=0, engine="alu")
        state.ready.add(1)
        state.schedule_instruction(idx=1, cycle=1, engine="alu")

        cp_bound = bound_calc.critical_path_bound(state)
        res_bound = bound_calc.resource_bound(state)
        combined = bound_calc.lower_bound(state)

        # Both should return max_cycle = 2
        assert cp_bound == 2
        assert res_bound == 2
        assert combined == 2
        assert combined == max(cp_bound, res_bound)

    def test_lower_bound_mixed_engines(self):
        """Test lower_bound with mixed engine types."""
        from compiler import BoundCalc

        # Mix: 2 ALU in chain, 3 independent loads
        # Chain: 0 -> 1 (ALU), independent: 2, 3, 4 (load)
        # Critical path = max(depth 1, depth 0, depth 0, depth 0) + 1 = 2
        # Resource bound = max(ceil(2/12), ceil(3/2)) = max(1, 2) = 2
        graph_info = GraphInfo(
            predecessors=[[], [0], [], [], []],
            successors=[[1], [], [], [], []],
            engines=["alu", "alu", "load", "load", "load"],
            depths=[1, 0, 0, 0, 0],
            engine_counts={"alu": 2, "valu": 0, "load": 3, "store": 0, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        state.ready.add(0)
        state.ready.add(2)
        state.ready.add(3)
        state.ready.add(4)

        cp_bound = bound_calc.critical_path_bound(state)
        res_bound = bound_calc.resource_bound(state)
        combined = bound_calc.lower_bound(state)

        assert cp_bound == 2  # 0 + 1 + 1
        assert res_bound == 2  # max(ceil(2/12), ceil(3/2)) = max(1, 2)
        assert combined == 2
        assert combined == max(cp_bound, res_bound)

    def test_lower_bound_with_nonzero_max_cycle(self):
        """Test lower_bound correctly considers predecessor constraints."""
        from compiler import BoundCalc

        # Chain of 3 ALU, schedule first at cycle 5
        # Global critical path = max(depths) + 1 = 2 + 1 = 3
        # Global resource bound = ceil(3/12) = 1
        # max_cycle = 6
        # Tighter cp_bound: Node 1 starts at 6, depth 1, completion = 6 + 1 + 1 = 8
        # res_bound = max(6, 1) = 6
        graph_info = GraphInfo(
            predecessors=[[], [0], [1]],
            successors=[[1], [2], []],
            engines=["alu", "alu", "alu"],
            depths=[2, 1, 0],
            engine_counts={"alu": 3, "valu": 0, "load": 0, "store": 0, "flow": 0},
        )
        bound_calc = BoundCalc(graph_info)
        state = SearchState()
        state.ready.add(0)
        state.schedule_instruction(idx=0, cycle=5, engine="alu")
        state.ready.add(1)

        cp_bound = bound_calc.critical_path_bound(state)
        res_bound = bound_calc.resource_bound(state)
        combined = bound_calc.lower_bound(state)

        # Tighter bound considers predecessor constraints
        assert cp_bound == 8  # Node 1 starts at 6, depth 1, completion = 8
        assert res_bound == 6  # max(6, 1) = 6
        assert combined == 8
        assert combined == max(cp_bound, res_bound)


