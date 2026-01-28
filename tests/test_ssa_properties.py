"""Property-based tests for SSA Converter.

# Feature: ssa-ir-support, Property: SSA Single Assignment
"""

from hypothesis import given, strategies as st, settings
from compiler import SSAConverter, VReg, IRNode
from problem import VLEN


# =============================================================================
# Strategies for generating valid instruction sequences
# =============================================================================


# ALU operations supported by the machine
ALU_OPS = ["+", "-", "*", "//", "^", "&", "|", "<<", ">>", "%", "<", "=="]


@st.composite
def valid_instruction_sequence(draw):
    """Generate a valid instruction sequence with proper def-before-use.

    This strategy ensures:
    1. All reads are from addresses that have been written to
    2. Vector operations use contiguous addresses
    3. The sequence ends with at least one store (to be observable)
    """
    defined_addrs = set()
    defined_vector_bases = set()  # Track vector base addresses
    instructions = []

    # Number of instructions to generate (1-30)
    n_instructions = draw(st.integers(min_value=1, max_value=30))

    # Reserve some addresses for stores
    store_addr_base = 900

    for _ in range(n_instructions):
        # Choose instruction type based on what's available
        if not defined_addrs:
            # Must start with const or coreid (no reads needed)
            instr_type = draw(st.sampled_from(["const", "coreid"]))
        elif not defined_vector_bases:
            # No vectors yet, can't do valu_binary
            instr_type = draw(st.sampled_from([
                "const", "alu", "vbroadcast", "add_imm", "coreid"
            ]))
        else:
            # Can do vector binary ops now
            instr_type = draw(st.sampled_from([
                "const", "alu", "vbroadcast", "valu_binary", "add_imm", "coreid"
            ]))

        if instr_type == "const":
            # const: (op, dest, value)
            dest = draw(st.integers(min_value=0, max_value=200))
            value = draw(st.integers(min_value=0, max_value=2**30))
            instructions.append(("load", ("const", dest, value)))
            defined_addrs.add(dest)

        elif instr_type == "alu":
            # alu: (op, dest, src1, src2)
            op = draw(st.sampled_from(ALU_OPS))
            dest = draw(st.integers(min_value=0, max_value=200))
            src1 = draw(st.sampled_from(sorted(defined_addrs)))
            src2 = draw(st.sampled_from(sorted(defined_addrs)))
            instructions.append(("alu", (op, dest, src1, src2)))
            defined_addrs.add(dest)

        elif instr_type == "vbroadcast":
            # vbroadcast: (op, dest, src) - scalar read, vector write
            dest_base = draw(st.integers(min_value=300, max_value=500 - VLEN))
            # Check for overlap with existing vectors
            overlaps = any(dest_base < base + VLEN and base < dest_base + VLEN
                          for base in defined_vector_bases)
            if not overlaps:
                src = draw(st.sampled_from(sorted(defined_addrs)))
                instructions.append(("valu", ("vbroadcast", dest_base, src)))
                defined_vector_bases.add(dest_base)
                for i in range(VLEN):
                    defined_addrs.add(dest_base + i)

        elif instr_type == "valu_binary":
            # valu binary: (op, dest, src1, src2) - all vectors
            op = draw(st.sampled_from(["+", "-", "*", "^", "&", "|"]))
            dest_base = draw(st.integers(min_value=300, max_value=500 - VLEN))
            # Check for overlap with existing vectors
            overlaps = any(dest_base < base + VLEN and base < dest_base + VLEN
                          for base in defined_vector_bases)
            if not overlaps and len(defined_vector_bases) >= 2:
                src1_base = draw(st.sampled_from(sorted(defined_vector_bases)))
                src2_base = draw(st.sampled_from(sorted(defined_vector_bases)))
                instructions.append(("valu", (op, dest_base, src1_base, src2_base)))
                defined_vector_bases.add(dest_base)
                for i in range(VLEN):
                    defined_addrs.add(dest_base + i)

        elif instr_type == "add_imm":
            # add_imm: (op, dest, src, imm)
            dest = draw(st.integers(min_value=0, max_value=200))
            src = draw(st.sampled_from(sorted(defined_addrs)))
            imm = draw(st.integers(min_value=0, max_value=1000))
            instructions.append(("flow", ("add_imm", dest, src, imm)))
            defined_addrs.add(dest)

        elif instr_type == "coreid":
            # coreid: (op, dest)
            dest = draw(st.integers(min_value=0, max_value=200))
            instructions.append(("flow", ("coreid", dest)))
            defined_addrs.add(dest)

    # Add a store at the end to make the sequence observable
    if defined_addrs:
        # Initialize store address
        instructions.append(("load", ("const", store_addr_base, 0)))
        defined_addrs.add(store_addr_base)

        src = draw(st.sampled_from(sorted(defined_addrs - {store_addr_base})))
        instructions.append(("store", ("store", store_addr_base, src)))

    return instructions


# =============================================================================
# Property Tests
# =============================================================================


class TestSSASingleAssignment:
    """Property tests for SSA single assignment invariant.

    **Property: SSA Single Assignment**
    *For any* instruction sequence, each VReg id appears as dest exactly once.

    **Validates: Requirements 2.1, 2.2**
    """

    @given(instructions=valid_instruction_sequence())
    @settings(max_examples=100)
    def test_ssa_single_assignment(self, instructions):
        """Each VReg id appears as dest exactly once.

        # Feature: ssa-ir-support, Property: SSA Single Assignment
        **Validates: Requirements 2.1, 2.2**
        """
        if not instructions:
            return

        converter = SSAConverter()
        ir_nodes = converter.convert(instructions)

        # Collect all dest VReg ids
        dest_ids = []
        for node in ir_nodes:
            if node.dest is not None:
                dest_ids.append(node.dest.id)

        # Each id should appear exactly once
        seen_ids = set()
        for vreg_id in dest_ids:
            assert vreg_id not in seen_ids, (
                f"VReg id {vreg_id} appears as dest more than once, "
                f"violating SSA single assignment property"
            )
            seen_ids.add(vreg_id)

    @given(instructions=valid_instruction_sequence())
    @settings(max_examples=100)
    def test_vreg_ids_are_sequential(self, instructions):
        """VReg ids are assigned sequentially starting from 0.

        # Feature: ssa-ir-support, Property: SSA Single Assignment
        **Validates: Requirements 2.1, 2.2**
        """
        if not instructions:
            return

        converter = SSAConverter()
        ir_nodes = converter.convert(instructions)

        # Collect all dest VReg ids in order
        dest_ids = []
        for node in ir_nodes:
            if node.dest is not None:
                dest_ids.append(node.dest.id)

        # Ids should be sequential starting from 2 (v0, v1 are pre-allocated)
        for i, vreg_id in enumerate(dest_ids):
            assert vreg_id == i + 2, (
                f"VReg id {vreg_id} at position {i} is not sequential. "
                f"Expected {i + 2} (v0, v1 are pre-allocated zero VRegs)."
            )

    @given(instructions=valid_instruction_sequence())
    @settings(max_examples=100)
    def test_uses_reference_defined_vregs(self, instructions):
        """All VRegs in uses must have been defined earlier.

        # Feature: ssa-ir-support, Property: SSA Single Assignment
        **Validates: Requirements 2.1, 2.2**
        """
        if not instructions:
            return

        converter = SSAConverter()
        ir_nodes = converter.convert(instructions)

        # Track defined VRegs - v0 (zero scalar) and v1 (zero vector) are pre-allocated
        defined_vregs = {0, 1}

        for node in ir_nodes:
            # Check all uses are defined
            for use_vreg in node.uses:
                assert use_vreg.id in defined_vregs, (
                    f"VReg {use_vreg.id} used before definition in {node.op}"
                )

            # Add dest to defined set
            if node.dest is not None:
                defined_vregs.add(node.dest.id)


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
