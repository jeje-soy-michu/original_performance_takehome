"""Unit tests for hash function multiply_add optimization.

The optimization transforms certain hash stages from 3 ops to 1 op:
  Original: (val op1 const1) op2 (val op3 const2)

For stages where op2 = "+" and op3 = "<<":
  (val + const1) + (val << shift) = val * (1 + 2^shift) + const1

This can be computed with a single multiply_add instruction.

HASH_STAGES from problem.py:
    Stage 0: ("+", 0x7ED55D16, "+", "<<", 12)  -> val * 4097 + 0x7ED55D16
    Stage 1: ("^", 0xC761C23C, "^", ">>", 19)  -> NOT optimizable (XOR)
    Stage 2: ("+", 0x165667B1, "+", "<<", 5)   -> val * 33 + 0x165667B1
    Stage 3: ("+", 0xD3A2646C, "^", "<<", 9)   -> NOT optimizable (XOR as op2)
    Stage 4: ("+", 0xFD7046C5, "+", "<<", 3)   -> val * 9 + 0xFD7046C5
    Stage 5: ("^", 0xB55A4F09, "^", ">>", 16)  -> NOT optimizable (XOR)
"""

import random
import pytest
from problem import HASH_STAGES, myhash


def r(x: int) -> int:
    """Reduce to 32-bit unsigned."""
    return x % (2**32)


def original_stage(val: int, op1: str, val1: int, op2: str, op3: str, val3: int) -> int:
    """Original 3-operation hash stage implementation."""
    fns = {
        "+": lambda x, y: x + y,
        "^": lambda x, y: x ^ y,
        "<<": lambda x, y: x << y,
        ">>": lambda x, y: x >> y,
    }
    return r(fns[op2](r(fns[op1](val, val1)), r(fns[op3](val, val3))))


def optimized_stage(val: int, op1: str, val1: int, op2: str, op3: str, val3: int) -> int:
    """Optimized hash stage using multiply_add where applicable."""
    fns = {
        "+": lambda x, y: x + y,
        "^": lambda x, y: x ^ y,
        "<<": lambda x, y: x << y,
        ">>": lambda x, y: x >> y,
    }

    # Check if this stage can be optimized: op2 == "+" and op3 == "<<"
    if op2 == "+" and op3 == "<<":
        # (val + const1) + (val << shift) = val * (1 + 2^shift) + const1
        multiplier = 1 + (1 << val3)
        return r(val * multiplier + val1)
    else:
        # Fall back to original implementation
        return r(fns[op2](r(fns[op1](val, val1)), r(fns[op3](val, val3))))


class TestHashStageEquivalence:
    """Test that optimized stages produce identical results to original."""

    def test_stage_0_algebraic_identity(self):
        """Stage 0: (val + 0x7ED55D16) + (val << 12) = val * 4097 + 0x7ED55D16"""
        op1, val1, op2, op3, val3 = HASH_STAGES[0]
        assert op2 == "+" and op3 == "<<"
        assert 1 + (1 << val3) == 4097  # 1 + 2^12 = 4097

        for val in [0, 1, 255, 0xFFFFFFFF, 0x12345678, 0xDEADBEEF]:
            original = original_stage(val, op1, val1, op2, op3, val3)
            optimized = optimized_stage(val, op1, val1, op2, op3, val3)
            assert original == optimized, f"Stage 0 mismatch for val={hex(val)}"

    def test_stage_1_not_optimizable(self):
        """Stage 1 uses XOR, should not be optimized but still correct."""
        op1, val1, op2, op3, val3 = HASH_STAGES[1]
        assert op2 == "^"  # XOR - not optimizable

        for val in [0, 1, 255, 0xFFFFFFFF, 0x12345678]:
            original = original_stage(val, op1, val1, op2, op3, val3)
            optimized = optimized_stage(val, op1, val1, op2, op3, val3)
            assert original == optimized

    def test_stage_2_algebraic_identity(self):
        """Stage 2: (val + 0x165667B1) + (val << 5) = val * 33 + 0x165667B1"""
        op1, val1, op2, op3, val3 = HASH_STAGES[2]
        assert op2 == "+" and op3 == "<<"
        assert 1 + (1 << val3) == 33  # 1 + 2^5 = 33

        for val in [0, 1, 255, 0xFFFFFFFF, 0x12345678, 0xDEADBEEF]:
            original = original_stage(val, op1, val1, op2, op3, val3)
            optimized = optimized_stage(val, op1, val1, op2, op3, val3)
            assert original == optimized, f"Stage 2 mismatch for val={hex(val)}"

    def test_stage_3_not_optimizable(self):
        """Stage 3 uses XOR as op2, should not be optimized."""
        op1, val1, op2, op3, val3 = HASH_STAGES[3]
        assert op2 == "^"  # XOR as combining op - not optimizable

        for val in [0, 1, 255, 0xFFFFFFFF, 0x12345678]:
            original = original_stage(val, op1, val1, op2, op3, val3)
            optimized = optimized_stage(val, op1, val1, op2, op3, val3)
            assert original == optimized

    def test_stage_4_algebraic_identity(self):
        """Stage 4: (val + 0xFD7046C5) + (val << 3) = val * 9 + 0xFD7046C5"""
        op1, val1, op2, op3, val3 = HASH_STAGES[4]
        assert op2 == "+" and op3 == "<<"
        assert 1 + (1 << val3) == 9  # 1 + 2^3 = 9

        for val in [0, 1, 255, 0xFFFFFFFF, 0x12345678, 0xDEADBEEF]:
            original = original_stage(val, op1, val1, op2, op3, val3)
            optimized = optimized_stage(val, op1, val1, op2, op3, val3)
            assert original == optimized, f"Stage 4 mismatch for val={hex(val)}"

    def test_stage_5_not_optimizable(self):
        """Stage 5 uses XOR, should not be optimized."""
        op1, val1, op2, op3, val3 = HASH_STAGES[5]
        assert op2 == "^"  # XOR - not optimizable

        for val in [0, 1, 255, 0xFFFFFFFF, 0x12345678]:
            original = original_stage(val, op1, val1, op2, op3, val3)
            optimized = optimized_stage(val, op1, val1, op2, op3, val3)
            assert original == optimized


class TestFullHashEquivalence:
    """Test that the full optimized hash produces identical results."""

    def optimized_hash(self, a: int) -> int:
        """Full hash using optimized stages where applicable."""
        for op1, val1, op2, op3, val3 in HASH_STAGES:
            a = optimized_stage(a, op1, val1, op2, op3, val3)
        return a

    def test_full_hash_equivalence_specific_values(self):
        """Test full hash equivalence on specific values."""
        test_values = [
            0, 1, 2, 255, 256,
            0x12345678, 0xDEADBEEF, 0xCAFEBABE,
            0xFFFFFFFF, 0x80000000, 0x7FFFFFFF,
        ]
        for val in test_values:
            original = myhash(val)
            optimized = self.optimized_hash(val)
            assert original == optimized, f"Full hash mismatch for val={hex(val)}"

    def test_full_hash_equivalence_random(self):
        """Test full hash equivalence on random values."""
        random.seed(42)
        for _ in range(1000):
            val = random.randint(0, 2**32 - 1)
            original = myhash(val)
            optimized = self.optimized_hash(val)
            assert original == optimized, f"Full hash mismatch for val={hex(val)}"


class TestMultiplierCalculation:
    """Verify the multiplier calculations are correct."""

    def test_multiplier_stage_0(self):
        """Stage 0: shift=12, multiplier should be 4097."""
        _, _, _, _, shift = HASH_STAGES[0]
        assert shift == 12
        assert 1 + (1 << shift) == 4097

    def test_multiplier_stage_2(self):
        """Stage 2: shift=5, multiplier should be 33."""
        _, _, _, _, shift = HASH_STAGES[2]
        assert shift == 5
        assert 1 + (1 << shift) == 33

    def test_multiplier_stage_4(self):
        """Stage 4: shift=3, multiplier should be 9."""
        _, _, _, _, shift = HASH_STAGES[4]
        assert shift == 3
        assert 1 + (1 << shift) == 9


class TestOverflowBehavior:
    """Test that 32-bit overflow is handled correctly."""

    def test_overflow_in_multiply(self):
        """Test that large multiplications wrap correctly at 32 bits."""
        # val * 4097 can easily overflow for large val
        val = 0xFFFFFFFF
        op1, val1, op2, op3, val3 = HASH_STAGES[0]

        original = original_stage(val, op1, val1, op2, op3, val3)
        optimized = optimized_stage(val, op1, val1, op2, op3, val3)

        # Both should handle overflow identically
        assert original == optimized
        assert original < 2**32  # Result should be 32-bit

    def test_overflow_in_addition(self):
        """Test that additions wrap correctly at 32 bits."""
        val = 0x80000000  # Large value that will cause overflow when added
        op1, val1, op2, op3, val3 = HASH_STAGES[2]

        original = original_stage(val, op1, val1, op2, op3, val3)
        optimized = optimized_stage(val, op1, val1, op2, op3, val3)

        assert original == optimized
        assert original < 2**32


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
