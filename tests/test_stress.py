"""
Stress tests with large instruction counts.

These tests verify that the B&B scheduler handles large inputs correctly
and falls back gracefully when NODE_LIMIT is reached.
"""

import pytest
from compiler.types import VReg, IRNode, DepNode
from compiler.scheduler import build_dep_graph, schedule
from compiler.search import BBScheduler, NODE_LIMIT


class TestStressLargeInputs:
    """Stress tests with 1000+ instructions."""

    def _make_independent_instructions(self, n: int, engine: str = "alu") -> list[DepNode]:
        """Create n independent instructions (no dependencies)."""
        dep_nodes = []
        # Use appropriate op for each engine
        op_map = {
            "alu": "+",
            "valu": "+",
            "load": "const",
            "store": "store",
            "flow": "pause",
        }
        op = op_map.get(engine, "+")

        for i in range(n):
            ir = IRNode(
                engine=engine,
                op=op,
                dest=VReg(id=i) if engine not in ("store", "flow") else None,
                operand_vregs={},
                original_args=(op, i, 0, 0) if engine != "flow" else ("pause",),
                uses=[],
            )
            dep_nodes.append(DepNode(ir_node=ir))
        return dep_nodes

    def _make_chain(self, n: int, engine: str = "alu") -> list[DepNode]:
        """Create a chain of n dependent instructions."""
        dep_nodes = []
        for i in range(n):
            ir = IRNode(
                engine=engine,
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
        return dep_nodes

    def test_1000_independent_alu_instructions(self):
        """Schedule 1000 independent ALU instructions.

        With 12 ALU slots per cycle, optimal is ceil(1000/12) = 84 cycles.
        """
        dep_nodes = self._make_independent_instructions(1000, "alu")
        scheduler = BBScheduler(dep_nodes)
        result = scheduler.schedule()

        # Optimal: ceil(1000/12) = 84 cycles
        assert result.num_cycles == 84, f"Expected 84 cycles, got {result.num_cycles}"
        # Should complete quickly without hitting NODE_LIMIT
        assert result.nodes_explored < NODE_LIMIT

    def test_1000_independent_flow_instructions(self):
        """Schedule 1000 independent flow instructions.

        With 1 flow slot per cycle, optimal is 1000 cycles.
        This is a trivial case - no branching needed.
        """
        dep_nodes = self._make_independent_instructions(1000, "flow")
        scheduler = BBScheduler(dep_nodes)
        result = scheduler.schedule()

        assert result.num_cycles == 1000
        # Should be very fast - no real search needed
        assert result.nodes_explored < 2000

    def test_1000_instruction_chain(self):
        """Schedule a chain of 1000 dependent instructions.

        Critical path = 1000, so optimal is 1000 cycles.
        """
        dep_nodes = self._make_chain(1000, "alu")
        scheduler = BBScheduler(dep_nodes)
        result = scheduler.schedule()

        assert result.num_cycles == 1000
        # Chain has no parallelism, so search is trivial
        assert result.nodes_explored < 2000

    def test_mixed_engines_1000_instructions(self):
        """Schedule 1000 instructions across multiple engines."""
        dep_nodes = []
        engine_configs = [
            ("alu", "+"),
            ("valu", "+"),
            ("load", "const"),
            ("flow", "pause"),
        ]
        for i in range(1000):
            engine, op = engine_configs[i % len(engine_configs)]
            has_dest = engine not in ("flow",)
            ir = IRNode(
                engine=engine,
                op=op,
                dest=VReg(id=i) if has_dest else None,
                operand_vregs={},
                original_args=(op, i, 0, 0) if engine != "flow" else ("pause",),
                uses=[],
            )
            dep_nodes.append(DepNode(ir_node=ir))

        scheduler = BBScheduler(dep_nodes)
        result = scheduler.schedule()

        # 250 of each engine type
        # ALU: ceil(250/12) = 21
        # VALU: ceil(250/6) = 42
        # Load: ceil(250/2) = 125
        # Flow: ceil(250/1) = 250
        # Bottleneck is flow at 250 cycles
        assert result.num_cycles == 250

    def test_large_input_graceful_handling(self):
        """Test behavior with large input.

        This test verifies the scheduler handles large inputs correctly.
        We use a size that fits in scratch space.
        """
        # Create a mix that requires some search but fits in scratch
        # SCRATCH_SIZE is 1536, so we need fewer than that many live values
        dep_nodes = []
        for i in range(500):
            engine = "alu" if i % 2 == 0 else "valu"
            ir = IRNode(
                engine=engine,
                op="+",
                dest=VReg(id=i),
                operand_vregs={},
                original_args=("+", i, 0, 0),
                uses=[],
            )
            dep_nodes.append(DepNode(ir_node=ir))

        scheduler = BBScheduler(dep_nodes)
        result = scheduler.schedule()

        # Should return a valid schedule
        assert result.num_cycles > 0
        assert len(result.cycle_assignments) == 500

        # Verify all assignments are valid
        for idx, cycle in enumerate(result.cycle_assignments):
            assert cycle >= 0
            assert cycle < result.num_cycles


class TestNodeLimitFallback:
    """Tests for NODE_LIMIT fallback behavior."""

    def test_node_limit_returns_valid_schedule(self):
        """When NODE_LIMIT is hit, should return best schedule found so far."""
        # Create a pathological case with many equivalence classes
        # This creates high branching factor
        dep_nodes = []
        for depth in range(10):
            for engine_idx, engine in enumerate(["alu", "valu", "load"]):
                for i in range(5):
                    idx = depth * 15 + engine_idx * 5 + i
                    op = "+" if engine in ("alu", "valu") else "const"
                    ir = IRNode(
                        engine=engine,
                        op=op,
                        dest=VReg(id=idx),
                        operand_vregs={},
                        original_args=(op, idx, 0, 0),
                        uses=[],
                    )
                    dn = DepNode(ir_node=ir)
                    # Add dependency to previous depth
                    if depth > 0:
                        prev_idx = (depth - 1) * 15 + engine_idx * 5 + i
                        dn.deps.append(dep_nodes[prev_idx])
                        dn.ir_node.uses.append(VReg(id=prev_idx))
                    dep_nodes.append(dn)

        scheduler = BBScheduler(dep_nodes)
        result = scheduler.schedule()

        # Should return a valid schedule
        assert result.num_cycles > 0
        assert len(result.cycle_assignments) == len(dep_nodes)

        # Verify dependency correctness
        for idx, dn in enumerate(dep_nodes):
            my_cycle = result.cycle_assignments[idx]
            for dep in dn.deps:
                dep_idx = dep_nodes.index(dep)
                dep_cycle = result.cycle_assignments[dep_idx]
                assert dep_cycle < my_cycle, (
                    f"Instruction {idx} at cycle {my_cycle} depends on "
                    f"instruction {dep_idx} at cycle {dep_cycle}"
                )

    def test_is_optimal_flag_reflects_completion(self):
        """is_optimal should be True only if search completed without hitting limit."""
        # Small input that should complete
        dep_nodes = []
        for i in range(10):
            ir = IRNode(
                engine="alu",
                op="+",
                dest=VReg(id=i),
                operand_vregs={},
                original_args=("+", i, 0, 0),
                uses=[],
            )
            dep_nodes.append(DepNode(ir_node=ir))

        scheduler = BBScheduler(dep_nodes)
        result = scheduler.schedule()

        # Small input should complete and be optimal
        assert result.is_optimal
        assert result.nodes_explored < NODE_LIMIT
