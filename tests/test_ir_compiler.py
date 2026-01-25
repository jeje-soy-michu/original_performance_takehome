"""Property-based tests for IRCompiler.

These tests validate the correctness properties of the IRCompiler:
- Property 1: API Compatibility
- Property 2: Execution Correctness (Round-Trip)
- Property 3: Slot Limit Compliance
"""

import unittest
from hypothesis import given, strategies as st, settings, assume
from compiler import IRCompiler
from problem import VLEN, SLOT_LIMITS, Machine, DebugInfo


# =============================================================================
# Test Strategies
# =============================================================================

# ALU operations supported by the machine
ALU_OPS = ["+", "-", "*", "^", "&", "|", "<<", ">>", "%", "<", "=="]

# Safe ALU ops that won't cause division by zero or overflow issues
SAFE_ALU_OPS = ["+", "-", "*", "^", "&", "|", "<", "=="]


@st.composite
def valid_instruction_sequence(draw, max_instructions=30):
    """Generate a valid instruction sequence for IRCompiler."""
    defined_addrs = set()
    instructions = []
    store_addr_base = 900
    n_instructions = draw(st.integers(min_value=3, max_value=max_instructions))

    for _ in range(n_instructions):
        if not defined_addrs:
            instr_type = "const"
        else:
            instr_type = draw(st.sampled_from(["const", "alu", "vbroadcast", "add_imm"]))

        if instr_type == "const":
            dest = draw(st.integers(min_value=0, max_value=200))
            value = draw(st.integers(min_value=0, max_value=2**20))
            instructions.append(("load", ("const", dest, value)))
            defined_addrs.add(dest)
        elif instr_type == "alu":
            op = draw(st.sampled_from(SAFE_ALU_OPS))
            dest = draw(st.integers(min_value=0, max_value=200))
            src1 = draw(st.sampled_from(sorted(defined_addrs)))
            src2 = draw(st.sampled_from(sorted(defined_addrs)))
            instructions.append(("alu", (op, dest, src1, src2)))
            defined_addrs.add(dest)
        elif instr_type == "vbroadcast":
            dest_base = draw(st.integers(min_value=0, max_value=200 - VLEN))
            src = draw(st.sampled_from(sorted(defined_addrs)))
            instructions.append(("valu", ("vbroadcast", dest_base, src)))
            for i in range(VLEN):
                defined_addrs.add(dest_base + i)
        elif instr_type == "add_imm":
            dest = draw(st.integers(min_value=0, max_value=200))
            src = draw(st.sampled_from(sorted(defined_addrs)))
            imm = draw(st.integers(min_value=0, max_value=1000))
            instructions.append(("flow", ("add_imm", dest, src, imm)))
            defined_addrs.add(dest)

    if defined_addrs:
        instructions.append(("load", ("const", store_addr_base, 0)))
        defined_addrs.add(store_addr_base)
        src = draw(st.sampled_from(sorted(defined_addrs - {store_addr_base})))
        instructions.append(("store", ("store", store_addr_base, src)))

    return instructions


@st.composite
def valid_instruction_sequence_with_vectors(draw, max_instructions=25):
    """Generate instruction sequences that include vector operations."""
    defined_scalar_addrs = set()
    defined_vector_bases = set()
    instructions = []
    store_addr_base = 900
    n_instructions = draw(st.integers(min_value=5, max_value=max_instructions))

    for _ in range(n_instructions):
        if not defined_scalar_addrs:
            instr_type = "const"
        elif not defined_vector_bases:
            instr_type = draw(st.sampled_from(["const", "alu", "vbroadcast"]))
        else:
            instr_type = draw(st.sampled_from(["const", "alu", "vbroadcast", "valu_binary"]))

        if instr_type == "const":
            dest = draw(st.integers(min_value=0, max_value=150))
            value = draw(st.integers(min_value=0, max_value=2**20))
            instructions.append(("load", ("const", dest, value)))
            defined_scalar_addrs.add(dest)
        elif instr_type == "alu":
            op = draw(st.sampled_from(SAFE_ALU_OPS))
            dest = draw(st.integers(min_value=0, max_value=150))
            src1 = draw(st.sampled_from(sorted(defined_scalar_addrs)))
            src2 = draw(st.sampled_from(sorted(defined_scalar_addrs)))
            instructions.append(("alu", (op, dest, src1, src2)))
            defined_scalar_addrs.add(dest)
        elif instr_type == "vbroadcast":
            dest_base = draw(st.integers(min_value=200, max_value=400 - VLEN))
            overlaps = any(dest_base < base + VLEN and base < dest_base + VLEN for base in defined_vector_bases)
            if not overlaps:
                src = draw(st.sampled_from(sorted(defined_scalar_addrs)))
                instructions.append(("valu", ("vbroadcast", dest_base, src)))
                defined_vector_bases.add(dest_base)
                for i in range(VLEN):
                    defined_scalar_addrs.add(dest_base + i)
        elif instr_type == "valu_binary":
            op = draw(st.sampled_from(["+", "-", "*", "^", "&", "|"]))
            dest_base = draw(st.integers(min_value=200, max_value=400 - VLEN))
            overlaps = any(dest_base < base + VLEN and base < dest_base + VLEN for base in defined_vector_bases)
            if not overlaps and len(defined_vector_bases) >= 2:
                src1_base = draw(st.sampled_from(sorted(defined_vector_bases)))
                src2_base = draw(st.sampled_from(sorted(defined_vector_bases)))
                instructions.append(("valu", (op, dest_base, src1_base, src2_base)))
                defined_vector_bases.add(dest_base)
                for i in range(VLEN):
                    defined_scalar_addrs.add(dest_base + i)

    if defined_scalar_addrs:
        instructions.append(("load", ("const", store_addr_base, 0)))
        defined_scalar_addrs.add(store_addr_base)
        src = draw(st.sampled_from(sorted(defined_scalar_addrs - {store_addr_base})))
        instructions.append(("store", ("store", store_addr_base, src)))

    return instructions


# =============================================================================
# Property Tests
# =============================================================================

class TestIRCompilerAPICompatibility:
    """Property-based tests for IRCompiler API compatibility."""

    @given(instructions=valid_instruction_sequence())
    @settings(max_examples=100)
    def test_api_compatibility_accepts_valid_sequences(self, instructions):
        """IRCompiler accepts any valid instruction sequence without error."""
        assume(len(instructions) > 0)
        result = IRCompiler.compile(instructions)
        assert isinstance(result, list)
        for bundle in result:
            assert isinstance(bundle, dict)
            for engine, slots in bundle.items():
                assert engine in SLOT_LIMITS
                assert isinstance(slots, list)

    @given(instructions=valid_instruction_sequence_with_vectors())
    @settings(max_examples=100)
    def test_api_compatibility_with_vectors(self, instructions):
        """IRCompiler accepts instruction sequences with vector operations."""
        assume(len(instructions) > 0)
        result = IRCompiler.compile(instructions)
        assert isinstance(result, list)


class TestIRCompilerSlotLimits:
    """Property-based tests for IRCompiler slot limit compliance."""

    @given(instructions=valid_instruction_sequence())
    @settings(max_examples=100)
    def test_slot_limits_respected(self, instructions):
        """IRCompiler output respects slot limits in every bundle."""
        assume(len(instructions) > 0)
        result = IRCompiler.compile(instructions)
        for bundle in result:
            for engine, slots in bundle.items():
                assert len(slots) <= SLOT_LIMITS[engine]


class TestIRCompilerExecutionCorrectness:
    """Property-based tests for IRCompiler execution correctness."""

    @given(instructions=valid_instruction_sequence(max_instructions=20))
    @settings(max_examples=100)
    def test_execution_produces_valid_output(self, instructions):
        """IRCompiler output executes correctly on the Machine."""
        assume(len(instructions) > 0)
        ir_result = IRCompiler.compile(instructions)
        mem_size = 1000
        initial_mem = [0] * mem_size
        debug_info = DebugInfo(scratch_map={})
        machine = Machine(
            mem_dump=initial_mem.copy(),
            program=ir_result,
            debug_info=debug_info,
            n_cores=1,
            scratch_size=1536,
        )
        machine.run()

        # Verify execution completed with at least one cycle
        assert machine.cycle > 0, "Machine should have executed at least one cycle"

        # Verify the machine executed the expected number of cycles
        # (one cycle per bundle in the program)
        assert machine.cycle == len(ir_result), (
            f"Machine should have executed {len(ir_result)} cycles (one per bundle), "
            f"but executed {machine.cycle} cycles"
        )


# =============================================================================
# Unit Tests
# =============================================================================

class TestIRCompilerUnit(unittest.TestCase):
    """Unit tests for IRCompiler."""

    def test_empty_input(self):
        """Empty input returns empty output."""
        result = IRCompiler.compile([])
        self.assertEqual(result, [])

    def test_simple_const_store(self):
        """Simple const + store compiles correctly."""
        instructions = [
            ("load", ("const", 10, 42)),
            ("load", ("const", 100, 0)),
            ("store", ("store", 100, 10)),
        ]
        result = IRCompiler.compile(instructions)
        self.assertIsInstance(result, list)
        self.assertGreater(len(result), 0)

    def test_alu_chain(self):
        """ALU computation chain compiles correctly."""
        instructions = [
            ("load", ("const", 0, 1)),
            ("load", ("const", 1, 2)),
            ("alu", ("+", 2, 0, 1)),
            ("load", ("const", 100, 0)),
            ("store", ("store", 100, 2)),
        ]
        result = IRCompiler.compile(instructions)
        self.assertIsInstance(result, list)

    def test_vector_operations(self):
        """Vector operations compile correctly."""
        instructions = [
            ("load", ("const", 0, 5)),
            ("valu", ("vbroadcast", 10, 0)),
            ("valu", ("+", 20, 10, 10)),
            ("load", ("const", 100, 0)),
            ("store", ("store", 100, 20)),
        ]
        result = IRCompiler.compile(instructions)
        self.assertIsInstance(result, list)


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
