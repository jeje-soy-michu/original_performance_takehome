"""Tests for incremental batch scheduling."""

import unittest
from compiler.ssa import SSAConverter
from compiler.scheduler import build_dep_graph, eliminate_dead_code
from compiler.incremental_batch import (
    IncrementalBatchScheduler,
    compile as incremental_compile,
    _find_alu_completion,
    _is_expandable_valu,
)
from problem import SLOT_LIMITS


class TestValuExpansion(unittest.TestCase):
    """Test VALU to ALU expansion."""

    def test_expandable_ops(self):
        """Binary ops should be expandable."""
        for op in ["+", "-", "*", "&", "|", "^", "<<", ">>", "<", "=="]:
            self.assertTrue(_is_expandable_valu(op), f"{op} should be expandable")

    def test_non_expandable_ops(self):
        """multiply_add and vbroadcast should not be expandable."""
        self.assertFalse(_is_expandable_valu("multiply_add"))
        self.assertFalse(_is_expandable_valu("vbroadcast"))

    def test_alu_completion_empty_schedule(self):
        """ALU completion with empty slots_used."""
        slots_used = {}
        completion, schedule = _find_alu_completion(slots_used, min_cycle=0, n_ops=8)
        
        # All 8 ops should fit in cycle 0 (limit is 12)
        self.assertEqual(completion, 0)
        self.assertEqual(len(schedule), 8)

    def test_alu_completion_splits_across_cycles(self):
        """ALU ops should split when slots are full."""
        slots_used = {0: {"alu": 10}}  # Only 2 slots left in cycle 0
        completion, schedule = _find_alu_completion(slots_used, min_cycle=0, n_ops=8)
        
        # 2 in cycle 0, 6 in cycle 1
        self.assertEqual(completion, 1)
        cycles = [c for c, _ in schedule]
        self.assertEqual(cycles.count(0), 2)
        self.assertEqual(cycles.count(1), 6)


class TestScheduling(unittest.TestCase):
    """Test the scheduling algorithm."""

    def test_respects_slot_limits(self):
        """Schedule should not exceed slot limits."""
        ops = []
        ops.append(("load", ("const", 100, 0)))
        for i in range(4):
            ops.append(("load", ("vload", 200 + i * 8, 100)))
            ops.append(("store", ("vstore", 100, 200 + i * 8)))
        
        ir_nodes = SSAConverter().convert(ops)
        dep_nodes = build_dep_graph(ir_nodes)
        dep_nodes = eliminate_dead_code(dep_nodes)
        
        bundles = incremental_compile(dep_nodes)
        
        for cycle, bundle in enumerate(bundles):
            for engine, slots in bundle.items():
                limit = SLOT_LIMITS.get(engine, 999)
                self.assertLessEqual(
                    len(slots), limit,
                    f"Cycle {cycle}: {engine} has {len(slots)} ops, limit is {limit}"
                )


class TestRealProblemSize(unittest.TestCase):
    """Test with the real problem size (32 batches, 256 batch_size)."""

    def test_real_problem_produces_valid_output(self):
        """Real problem size should produce valid bundles without errors."""
        from perf_takehome import KernelBuilder
        import perf_takehome
        
        kb = KernelBuilder()
        
        # Use real problem parameters: forest_height=10, rounds=16, batch_size=256
        original = perf_takehome.IRCompiler.compile
        perf_takehome.IRCompiler.compile = lambda ops: ops
        kb.build_kernel(forest_height=10, n_nodes=2047, rounds=16, batch_size=256)
        ops = kb.instrs
        perf_takehome.IRCompiler.compile = original
        
        ir_nodes = SSAConverter().convert(ops)
        dep_nodes = build_dep_graph(ir_nodes)
        dep_nodes = eliminate_dead_code(dep_nodes)
        
        bundles = incremental_compile(dep_nodes)
        
        # Should produce valid bundles
        self.assertGreater(len(bundles), 0)
        
        # Should have 32 batches (256 / 8 = 32)
        vstores = sum(
            1 for b in bundles for e, slots in b.items() 
            if e == "store" for s in slots if s[0] == "vstore"
        )
        self.assertEqual(vstores, 32)
        
        # All bundles should respect slot limits
        for cycle, bundle in enumerate(bundles):
            for engine, slots in bundle.items():
                limit = SLOT_LIMITS.get(engine, 999)
                self.assertLessEqual(
                    len(slots), limit,
                    f"Cycle {cycle}: {engine} has {len(slots)} ops, limit is {limit}"
                )


if __name__ == "__main__":
    unittest.main()
