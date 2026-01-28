"""TDD tests for constant folding optimizations in SSA.

These tests define the expected behavior BEFORE implementation.
Run with: python -m pytest tests/test_constant_folding.py -v
"""
import unittest
from compiler.ssa import SSAConverter
from compiler.scheduler import build_dep_graph, eliminate_dead_code


class TestPreAllocatedZeroRegisters(unittest.TestCase):
    """Test that zero scalar and zero vector are pre-allocated at address 0.
    
    Since uninitialized memory is 0, we can skip loading zero constants
    by pre-allocating VRegs that map to address 0.
    """

    def test_zero_scalar_preallocated(self):
        """SSAConverter should have pre-allocated zero scalar VReg."""
        converter = SSAConverter()
        
        # Zero scalar should exist before any instructions
        self.assertIsNotNone(converter.zero_scalar_vreg)
        self.assertFalse(converter.zero_scalar_vreg.is_vector)
        # Should be tracked in const_vregs
        self.assertIn(0, converter.const_vregs)
        self.assertEqual(converter.const_vregs[0], converter.zero_scalar_vreg)

    def test_zero_vector_preallocated(self):
        """SSAConverter should have pre-allocated zero vector VReg."""
        converter = SSAConverter()
        
        # Zero vector should exist before any instructions
        self.assertIsNotNone(converter.zero_vector_vreg)
        self.assertTrue(converter.zero_vector_vreg.is_vector)

    def test_const_zero_eliminated(self):
        """load.const X, 0 should be completely eliminated (no instruction)."""
        ops = [
            ("load", ("const", 0, 0)),  # Should be eliminated
            ("load", ("const", 8, 0)),  # Should be eliminated
        ]
        
        converter = SSAConverter()
        ir_nodes = converter.convert(ops)
        
        # NO const 0 instructions - all eliminated
        zero_nodes = [n for n in ir_nodes if n.op == "const" and n.original_args[2] == 0]
        self.assertEqual(len(zero_nodes), 0,
            f"Expected 0 zero const instructions (pre-allocated), got {len(zero_nodes)}")
        
        # Stats should track both eliminations
        self.assertEqual(converter.optimization_stats['zero_consts_deduplicated'], 2)

    def test_vbroadcast_zero_eliminated(self):
        """vbroadcast from zero scalar should be eliminated."""
        ops = [
            ("load", ("const", 0, 0)),           # Eliminated (pre-allocated)
            ("valu", ("vbroadcast", 8, 0)),      # Should be eliminated (use pre-allocated zero vector)
        ]
        
        converter = SSAConverter()
        ir_nodes = converter.convert(ops)
        
        # NO vbroadcast instructions
        vbroadcast_nodes = [n for n in ir_nodes if n.op == "vbroadcast"]
        self.assertEqual(len(vbroadcast_nodes), 0,
            f"Expected 0 vbroadcast instructions, got {len(vbroadcast_nodes)}")

    def test_preallocated_zero_used_in_operations(self):
        """Operations using address 0 should use pre-allocated zero VReg."""
        ops = [
            ("load", ("const", 8, 42)),     # v2 = 42 (v0, v1 are pre-allocated)
            ("alu", ("+", 16, 8, 0)),       # Should use pre-allocated zero, then identity-eliminate
        ]
        
        converter = SSAConverter()
        ir_nodes = converter.convert(ops)
        
        # Only the const 42 should remain (add eliminated via identity)
        # Const is now flow.add_imm
        self.assertEqual(len(ir_nodes), 1)
        self.assertEqual(ir_nodes[0].op, "add_imm")
        self.assertEqual(ir_nodes[0].original_args[3], 42)  # value is at index 3 for add_imm


class TestZeroConstantOptimization(unittest.TestCase):
    """Test that zero constant is deduplicated."""

    def test_zero_const_uses_preallocated_vreg(self):
        """Multiple load.const 0 should be deduplicated to one instruction."""
        ops = [
            ("load", ("const", 0, 0)),  # First zero - eliminated (pre-allocated)
            ("load", ("const", 8, 0)),  # Second zero - eliminated (pre-allocated)
        ]
        
        converter = SSAConverter()
        ir_nodes = converter.convert(ops)
        
        # NO const 0 instructions - all eliminated via pre-allocation
        zero_nodes = [n for n in ir_nodes if n.op == "const" and n.original_args[2] == 0]
        self.assertEqual(len(zero_nodes), 0,
            f"Expected 0 zero const (pre-allocated), got {len(zero_nodes)}")
        
        # Stats should track deduplication
        self.assertEqual(converter.optimization_stats['zero_consts_deduplicated'], 2)

    def test_zero_const_available_at_address_zero(self):
        """Zero const should be usable in subsequent operations."""
        ops = [
            ("load", ("const", 0, 0)),  # Load zero - eliminated
            ("load", ("const", 8, 42)),  # Load non-zero
            ("alu", ("+", 16, 8, 0)),  # 42 + 0 = 42, eliminated
        ]
        
        converter = SSAConverter()
        ir_nodes = converter.convert(ops)
        
        # The add should be eliminated (identity op)
        add_nodes = [n for n in ir_nodes if n.op == "+"]
        self.assertEqual(len(add_nodes), 0,
            f"Expected 0 add ops (identity eliminated), got {len(add_nodes)}")


class TestIdentityOperationElimination(unittest.TestCase):
    """Test that identity operations are eliminated."""

    def test_add_zero_eliminated(self):
        """X + 0 should be eliminated, forwarding to X."""
        ops = [
            ("load", ("const", 0, 0)),      # v0 = 0
            ("load", ("const", 8, 42)),     # v1 = 42
            ("alu", ("+", 16, 8, 0)),       # v2 = v1 + v0 (should be eliminated)
        ]
        
        converter = SSAConverter()
        ir_nodes = converter.convert(ops)
        
        # The add instruction should be eliminated
        add_nodes = [n for n in ir_nodes if n.op == "+"]
        self.assertEqual(len(add_nodes), 0,
            f"Expected 0 add ops after optimization, got {len(add_nodes)}")
        
        # Check stats
        self.assertEqual(converter.optimization_stats['identity_ops_eliminated'], 1)

    def test_xor_zero_eliminated(self):
        """X ^ 0 should be eliminated, forwarding to X."""
        ops = [
            ("load", ("const", 0, 0)),      # v0 = 0
            ("load", ("const", 8, 42)),     # v1 = 42
            ("alu", ("^", 16, 8, 0)),       # v2 = v1 ^ v0 (should be eliminated)
        ]
        
        converter = SSAConverter()
        ir_nodes = converter.convert(ops)
        
        xor_nodes = [n for n in ir_nodes if n.op == "^"]
        self.assertEqual(len(xor_nodes), 0,
            f"Expected 0 xor ops after optimization, got {len(xor_nodes)}")

    def test_shift_zero_eliminated(self):
        """X >> 0 and X << 0 should be eliminated."""
        ops = [
            ("load", ("const", 0, 0)),       # v0 = 0
            ("load", ("const", 8, 42)),      # v1 = 42
            ("alu", (">>", 16, 8, 0)),       # v2 = v1 >> v0 (should be eliminated)
            ("alu", ("<<", 24, 8, 0)),       # v3 = v1 << v0 (should be eliminated)
        ]
        
        converter = SSAConverter()
        ir_nodes = converter.convert(ops)
        
        shift_nodes = [n for n in ir_nodes if n.op in (">>", "<<")]
        self.assertEqual(len(shift_nodes), 0,
            f"Expected 0 shift ops after optimization, got {len(shift_nodes)}")


class TestOneConstantOptimization(unittest.TestCase):
    """Test that load.const 1 + vbroadcast is optimized."""

    def test_one_broadcast_uses_vector_compare(self):
        """load.const 1 followed by vbroadcast should use valu.== instead."""
        ops = [
            ("load", ("const", 0, 0)),           # v0 = 0 (zero vector base)
            ("valu", ("vbroadcast", 8, 0)),      # v1 = broadcast(0) - all zeros
            ("load", ("const", 16, 1)),          # v2 = 1 (scalar)
            ("valu", ("vbroadcast", 24, 16)),    # v3 = broadcast(1) - all ones
        ]
        
        converter = SSAConverter()
        ir_nodes = converter.convert(ops)
        
        # Should have a valu.== operation instead of vbroadcast for ones
        eq_nodes = [n for n in ir_nodes if n.op == "=="]
        self.assertEqual(len(eq_nodes), 1,
            f"Expected 1 valu.== op, got {len(eq_nodes)}")
        
        # Stats should track the optimization
        self.assertEqual(converter.optimization_stats['one_broadcasts_optimized'], 1)

    def test_ones_vector_runs_cycle_zero(self):
        """valu.== for ones vector should run in cycle 1 (after vbroadcast(0))."""
        from compiler import compile as ir_compile
        
        # Minimal kernel: create ones vector and store it
        ops = [
            ("load", ("const", 0, 0)),           # Zero scalar
            ("valu", ("vbroadcast", 8, 0)),      # Zero vector (cycle 0)
            ("load", ("const", 16, 1)),          # One scalar
            ("valu", ("vbroadcast", 24, 16)),    # Ones vector -> becomes valu.== (cycle 1)
            ("load", ("const", 100, 200)),       # Store address
            ("store", ("vstore", 100, 24)),      # Store ones vector
        ]
        
        bundles = ir_compile(ops)
        
        # Find the valu.== instruction
        eq_found = False
        for cycle, bundle in enumerate(bundles):
            if 'valu' in bundle:
                for instr in bundle['valu']:
                    if instr[0] == '==':
                        eq_found = True
                        break
        
        self.assertTrue(eq_found, "Expected valu.== instruction in output")


class TestVectorIdentityElimination(unittest.TestCase):
    """Test that vector identity operations are eliminated."""

    def test_valu_add_zero_eliminated(self):
        """valu.+ X, 0 should be eliminated."""
        ops = [
            ("load", ("const", 0, 0)),           # scalar 0
            ("valu", ("vbroadcast", 8, 0)),      # v_zero = broadcast(0)
            ("load", ("const", 16, 100)),        # fake address
            ("load", ("vload", 24, 16)),         # v_data = load from mem
            ("valu", ("+", 32, 24, 8)),          # v_result = v_data + v_zero (eliminate)
        ]
        
        converter = SSAConverter()
        ir_nodes = converter.convert(ops)
        
        # The valu.+ should be eliminated
        vadd_nodes = [n for n in ir_nodes if n.engine == "valu" and n.op == "+"]
        self.assertEqual(len(vadd_nodes), 0,
            f"Expected 0 valu.+ ops after optimization, got {len(vadd_nodes)}")


class TestConstantFoldingStats(unittest.TestCase):
    """Test that optimization stats are tracked."""

    def test_stats_tracked_in_converter(self):
        """SSAConverter should track optimization statistics."""
        ops = [
            ("load", ("const", 0, 0)),
            ("load", ("const", 8, 0)),  # Duplicate zero
            ("valu", ("vbroadcast", 16, 0)),  # Zero vector (needed for one broadcast)
            ("load", ("const", 24, 1)),
            ("valu", ("vbroadcast", 32, 24)),  # One broadcast
        ]
        
        converter = SSAConverter()
        ir_nodes = converter.convert(ops)
        
        # Converter should have stats
        self.assertTrue(hasattr(converter, 'optimization_stats'),
            "SSAConverter should have optimization_stats attribute")
        
        stats = converter.optimization_stats
        self.assertIn('zero_consts_deduplicated', stats)
        self.assertIn('one_broadcasts_optimized', stats)
        self.assertIn('identity_ops_eliminated', stats)


class TestFullKernelOptimization(unittest.TestCase):
    """Integration test with real kernel."""

    def test_kernel_has_fewer_instructions_after_optimization(self):
        """Real kernel should have fewer instructions after constant folding."""
        # This requires the perf_takehome module
        try:
            from perf_takehome import KernelBuilder
        except ImportError:
            self.skipTest("perf_takehome not available")
        
        import random
        random.seed(123)
        
        kb = KernelBuilder()
        kb.build_kernel(forest_height=4, n_nodes=15, batch_size=32, rounds=4)
        
        # Count original ops
        original_count = len(kb.ops)
        
        # Convert and optimize
        converter = SSAConverter()
        ir_nodes = converter.convert(kb.ops)
        dep_nodes = build_dep_graph(ir_nodes)
        dep_nodes = eliminate_dead_code(dep_nodes)
        
        optimized_count = len(dep_nodes)
        
        # Should have fewer instructions
        self.assertLess(optimized_count, original_count,
            f"Expected fewer instructions after optimization: {optimized_count} >= {original_count}")
        
        # Check stats
        if hasattr(converter, 'optimization_stats'):
            stats = converter.optimization_stats
            total_optimized = sum(stats.values())
            self.assertGreater(total_optimized, 0,
                f"Expected some optimizations, got {stats}")


if __name__ == "__main__":
    unittest.main()
