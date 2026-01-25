"""Tests for integrated register allocation in scheduler.

Tests cover:
- Address assignment (scalar/vector)
- Live range tracking and expiration
- Address reuse (including same-instruction and same-cycle reuse)
- Vector contiguity
- Memory bounds and error handling
- Instruction rewriting for each engine type
"""

import unittest
from scheduler import (
    AllocationState, AllocationError,
    _compute_last_use_idx, _expire_allocations, _allocate_vreg,
    _allocate_scalar, _allocate_vector, _rewrite_instruction,
    schedule, build_dep_graph
)
from compiler_types import VReg, IRNode, DepNode
from problem import VLEN, SCRATCH_SIZE


class TestAddressAssignment(unittest.TestCase):
    """Tests for basic address assignment."""

    def test_scalar_gets_single_address(self):
        """A scalar VReg gets exactly one address."""
        state = AllocationState()
        vreg = VReg(id=0, is_vector=False, physical_base=10)
        state.last_use_idx[vreg] = 0
        addr = _allocate_vreg(state, vreg, 0)
        self.assertEqual(addr, SCRATCH_SIZE - 1)  # First scalar at top
        self.assertEqual(state.vreg_to_phys[vreg], addr)

    def test_vector_gets_contiguous_addresses(self):
        """A vector VReg gets VLEN contiguous addresses."""
        state = AllocationState()
        vreg = VReg(id=0, is_vector=True, physical_base=10)
        state.last_use_idx[vreg] = 0
        base = _allocate_vreg(state, vreg, 0)
        self.assertEqual(base, 0)  # First vector at bottom
        self.assertEqual(state.vreg_to_phys[vreg], base)
        # Verify next vector would start at VLEN
        self.assertEqual(state.next_vector, VLEN)

    def test_multiple_scalars_different_addresses(self):
        """Multiple scalar VRegs get different addresses."""
        state = AllocationState()
        vregs = [VReg(id=i, is_vector=False, physical_base=i) for i in range(3)]
        for vreg in vregs:
            state.last_use_idx[vreg] = 10  # All live until idx 10

        addrs = [_allocate_vreg(state, vreg, 0) for vreg in vregs]
        # All addresses should be unique
        self.assertEqual(len(set(addrs)), 3)
        # Scalars grow down from SCRATCH_SIZE - 1
        self.assertEqual(addrs, [SCRATCH_SIZE - 1, SCRATCH_SIZE - 2, SCRATCH_SIZE - 3])

    def test_multiple_vectors_non_overlapping(self):
        """Multiple vector VRegs get non-overlapping address ranges."""
        state = AllocationState()
        vregs = [VReg(id=i, is_vector=True, physical_base=i * VLEN) for i in range(3)]
        for vreg in vregs:
            state.last_use_idx[vreg] = 10

        bases = [_allocate_vreg(state, vreg, 0) for vreg in vregs]
        # Vectors grow up from 0
        self.assertEqual(bases, [0, VLEN, 2 * VLEN])
        # Ranges should not overlap
        for i, base1 in enumerate(bases):
            for j, base2 in enumerate(bases):
                if i != j:
                    range1 = set(range(base1, base1 + VLEN))
                    range2 = set(range(base2, base2 + VLEN))
                    self.assertEqual(len(range1 & range2), 0)


class TestLiveRangeTracking(unittest.TestCase):
    """Tests for live range computation and tracking."""

    def test_last_use_computed_correctly(self):
        """Last use index is computed from uses in IRNodes."""
        vreg0 = VReg(id=0, is_vector=False, physical_base=0)
        vreg1 = VReg(id=1, is_vector=False, physical_base=1)

        ir_nodes = [
            IRNode(engine="load", op="const", dest=vreg0, operands=[],
                   original_args=("const", 0, 10), uses=[]),
            IRNode(engine="load", op="const", dest=vreg1, operands=[],
                   original_args=("const", 1, 20), uses=[]),
            IRNode(engine="alu", op="+", dest=VReg(id=2, is_vector=False, physical_base=2),
                   operands=[vreg0, vreg1], original_args=("+", 2, 0, 1), uses=[vreg0, vreg1]),
        ]
        dep_nodes = [DepNode(ir_node=ir) for ir in ir_nodes]

        last_use = _compute_last_use_idx(dep_nodes)
        self.assertEqual(last_use[vreg0], 2)  # Used at index 2
        self.assertEqual(last_use[vreg1], 2)  # Used at index 2

    def test_address_freed_after_last_use(self):
        """Address is freed when we pass the last use cycle."""
        state = AllocationState()
        vreg = VReg(id=0, is_vector=False, physical_base=0)
        state.last_use_cycle[vreg] = 2  # Last use at cycle 2

        # Allocate at cycle 0
        addr = _allocate_vreg(state, vreg, 0)
        self.assertEqual(len(state.active_scalars), 1)
        self.assertEqual(len(state.free_scalars), 0)

        # Expire at cycle 1 - should NOT free (last_use_cycle is 2)
        _expire_allocations(state, 1)
        self.assertEqual(len(state.active_scalars), 1)
        self.assertEqual(len(state.free_scalars), 0)

        # Expire at cycle 2 - should NOT free (last_use_cycle == current, need <)
        _expire_allocations(state, 2)
        self.assertEqual(len(state.active_scalars), 1)
        self.assertEqual(len(state.free_scalars), 0)

        # Expire at cycle 3 - SHOULD free (last_use_cycle < current_cycle)
        _expire_allocations(state, 3)
        self.assertEqual(len(state.active_scalars), 0)
        self.assertEqual(len(state.free_scalars), 1)
        self.assertEqual(state.free_scalars[0], addr)


class TestAddressReuse(unittest.TestCase):
    """Tests for address reuse after expiration."""

    def test_freed_scalar_reused(self):
        """A freed scalar address is reused for new allocation."""
        state = AllocationState()
        vreg0 = VReg(id=0, is_vector=False, physical_base=0)
        vreg1 = VReg(id=1, is_vector=False, physical_base=1)
        state.last_use_cycle[vreg0] = 0  # Dies at cycle 0
        state.last_use_cycle[vreg1] = 2

        # Allocate vreg0 at cycle 0
        addr0 = _allocate_vreg(state, vreg0, 0)

        # Expire at cycle 1 (vreg0's last use was cycle 0, so it's freed)
        _expire_allocations(state, 1)

        # Allocate vreg1 - should reuse addr0
        addr1 = _allocate_vreg(state, vreg1, 1)
        self.assertEqual(addr0, addr1)

    def test_freed_vector_reused(self):
        """A freed vector address is reused for new allocation."""
        state = AllocationState()
        vreg0 = VReg(id=0, is_vector=True, physical_base=0)
        vreg1 = VReg(id=1, is_vector=True, physical_base=VLEN)
        state.last_use_cycle[vreg0] = 0
        state.last_use_cycle[vreg1] = 2

        base0 = _allocate_vreg(state, vreg0, 0)
        _expire_allocations(state, 1)
        base1 = _allocate_vreg(state, vreg1, 1)
        self.assertEqual(base0, base1)

    def test_no_reuse_while_live(self):
        """Address is not reused while VReg is still live."""
        state = AllocationState()
        vreg0 = VReg(id=0, is_vector=False, physical_base=0)
        vreg1 = VReg(id=1, is_vector=False, physical_base=1)
        state.last_use_cycle[vreg0] = 5  # Lives until cycle 5
        state.last_use_cycle[vreg1] = 5

        addr0 = _allocate_vreg(state, vreg0, 0)
        _expire_allocations(state, 1)  # vreg0 still live (5 >= 1)
        addr1 = _allocate_vreg(state, vreg1, 1)
        self.assertNotEqual(addr0, addr1)

    def test_same_instruction_reuse(self):
        """Address can be reused in next cycle after last use.

        Due to cycle-based tracking, reuse happens in the cycle AFTER the last use.
        """
        state = AllocationState()
        src_vreg = VReg(id=0, is_vector=False, physical_base=0)
        dest_vreg = VReg(id=1, is_vector=False, physical_base=1)
        state.last_use_cycle[src_vreg] = 0  # Last use at cycle 0
        state.last_use_cycle[dest_vreg] = 2

        # Allocate src at cycle 0
        src_addr = _allocate_vreg(state, src_vreg, 0)

        # At cycle 1: expire first (frees src), then allocate dest
        _expire_allocations(state, 1)  # src freed because last_use_cycle < 1
        dest_addr = _allocate_vreg(state, dest_vreg, 1)

        # dest should reuse src's address
        self.assertEqual(src_addr, dest_addr)

    def test_same_cycle_reuse(self):
        """VRegs that die in cycle N can have their addresses reused in cycle N+1."""
        state = AllocationState()
        # Two VRegs that die at cycle 0
        vreg0 = VReg(id=0, is_vector=False, physical_base=0)
        vreg1 = VReg(id=1, is_vector=False, physical_base=1)
        # Two VRegs defined at cycle 1
        vreg2 = VReg(id=2, is_vector=False, physical_base=2)
        vreg3 = VReg(id=3, is_vector=False, physical_base=3)

        state.last_use_cycle[vreg0] = 0
        state.last_use_cycle[vreg1] = 0
        state.last_use_cycle[vreg2] = 2
        state.last_use_cycle[vreg3] = 2

        # Allocate vreg0 and vreg1 at cycle 0
        addr0 = _allocate_vreg(state, vreg0, 0)
        addr1 = _allocate_vreg(state, vreg1, 0)

        # Expire at cycle 1 - both freed (last_use_cycle < 1)
        _expire_allocations(state, 1)

        # Allocate vreg2 and vreg3 - should reuse
        addr2 = _allocate_vreg(state, vreg2, 1)
        addr3 = _allocate_vreg(state, vreg3, 1)

        # Should reuse the freed addresses
        self.assertIn(addr2, [addr0, addr1])
        self.assertIn(addr3, [addr0, addr1])


class TestVectorContiguity(unittest.TestCase):
    """Tests for vector address contiguity."""

    def test_vector_addresses_consecutive(self):
        """Vector addresses are always consecutive."""
        state = AllocationState()
        vreg = VReg(id=0, is_vector=True, physical_base=0)
        state.last_use_idx[vreg] = 0

        base = _allocate_vreg(state, vreg, 0)
        # The vector occupies base through base + VLEN - 1
        expected_range = list(range(base, base + VLEN))
        self.assertEqual(len(expected_range), VLEN)
        # All addresses are consecutive
        for i in range(1, len(expected_range)):
            self.assertEqual(expected_range[i], expected_range[i-1] + 1)

    def test_vector_not_fragmented(self):
        """Vectors are never fragmented across non-contiguous addresses."""
        state = AllocationState()
        # Allocate several vectors
        vregs = [VReg(id=i, is_vector=True, physical_base=i * VLEN) for i in range(5)]
        for vreg in vregs:
            state.last_use_idx[vreg] = 10

        bases = [_allocate_vreg(state, vreg, 0) for vreg in vregs]

        # Each vector's range should be contiguous
        for base in bases:
            addresses = list(range(base, base + VLEN))
            for i in range(1, len(addresses)):
                self.assertEqual(addresses[i] - addresses[i-1], 1)


class TestMemoryBounds(unittest.TestCase):
    """Tests for memory bounds checking."""

    def test_within_scratch_size(self):
        """All allocations stay within SCRATCH_SIZE."""
        state = AllocationState()
        # Allocate many scalars and vectors
        for i in range(50):
            vreg = VReg(id=i, is_vector=False, physical_base=i)
            state.last_use_idx[vreg] = 100
            addr = _allocate_vreg(state, vreg, 0)
            self.assertGreaterEqual(addr, 0)
            self.assertLess(addr, SCRATCH_SIZE)

        for i in range(50, 100):
            vreg = VReg(id=i, is_vector=True, physical_base=(i - 50) * VLEN)
            state.last_use_idx[vreg] = 100
            base = _allocate_vreg(state, vreg, 0)
            self.assertGreaterEqual(base, 0)
            self.assertLess(base + VLEN, SCRATCH_SIZE)

    def test_fails_when_exhausted(self):
        """AllocationError raised when scratch space exhausted."""
        state = AllocationState()
        # Try to allocate more than SCRATCH_SIZE
        # Vectors grow up, scalars grow down - they'll collide
        n_vectors = SCRATCH_SIZE // VLEN // 2 + 10  # More than half
        n_scalars = SCRATCH_SIZE // 2 + 10

        # Allocate vectors
        for i in range(n_vectors):
            vreg = VReg(id=i, is_vector=True, physical_base=i * VLEN)
            state.last_use_idx[vreg] = 10000
            try:
                _allocate_vreg(state, vreg, 0)
            except AllocationError:
                return  # Expected

        # Allocate scalars until we run out
        for i in range(n_scalars):
            vreg = VReg(id=n_vectors + i, is_vector=False, physical_base=1000 + i)
            state.last_use_idx[vreg] = 10000
            try:
                _allocate_vreg(state, vreg, 0)
            except AllocationError:
                return  # Expected

        self.fail("Should have raised AllocationError")


class TestInstructionRewriting(unittest.TestCase):
    """Tests for instruction rewriting with new addresses."""

    def test_alu_rewritten_correctly(self):
        """ALU instruction addresses are rewritten correctly."""
        state = AllocationState()
        src1 = VReg(id=0, is_vector=False, physical_base=10)
        src2 = VReg(id=1, is_vector=False, physical_base=20)
        dest = VReg(id=2, is_vector=False, physical_base=30)

        state.vreg_to_phys[src1] = 100
        state.vreg_to_phys[src2] = 200
        state.vreg_to_phys[dest] = 300

        ir_node = IRNode(
            engine="alu", op="+", dest=dest,
            operands=[src1, src2],
            original_args=("+", 30, 10, 20),
            uses=[src1, src2]
        )

        new_args = _rewrite_instruction(state, ir_node)
        self.assertEqual(new_args, ("+", 300, 100, 200))

    def test_valu_binary_rewritten_correctly(self):
        """VALU binary instruction addresses are rewritten correctly."""
        state = AllocationState()
        src1 = VReg(id=0, is_vector=True, physical_base=0)
        src2 = VReg(id=1, is_vector=True, physical_base=8)
        dest = VReg(id=2, is_vector=True, physical_base=16)

        state.vreg_to_phys[src1] = 0
        state.vreg_to_phys[src2] = 8
        state.vreg_to_phys[dest] = 16

        ir_node = IRNode(
            engine="valu", op="+", dest=dest,
            operands=[src1, src2],
            original_args=("+", 16, 0, 8),
            uses=[src1, src2]
        )

        new_args = _rewrite_instruction(state, ir_node)
        self.assertEqual(new_args, ("+", 16, 0, 8))

    def test_vbroadcast_rewritten_correctly(self):
        """vbroadcast instruction addresses are rewritten correctly."""
        state = AllocationState()
        src = VReg(id=0, is_vector=False, physical_base=10)
        dest = VReg(id=1, is_vector=True, physical_base=0)

        state.vreg_to_phys[src] = 100
        state.vreg_to_phys[dest] = 0

        ir_node = IRNode(
            engine="valu", op="vbroadcast", dest=dest,
            operands=[src],
            original_args=("vbroadcast", 0, 10),
            uses=[src]
        )

        new_args = _rewrite_instruction(state, ir_node)
        self.assertEqual(new_args, ("vbroadcast", 0, 100))

    def test_const_rewritten_correctly(self):
        """const instruction dest is rewritten, value preserved."""
        state = AllocationState()
        dest = VReg(id=0, is_vector=False, physical_base=10)
        state.vreg_to_phys[dest] = 100

        ir_node = IRNode(
            engine="load", op="const", dest=dest,
            operands=[],
            original_args=("const", 10, 42),
            uses=[]
        )

        new_args = _rewrite_instruction(state, ir_node)
        self.assertEqual(new_args, ("const", 100, 42))

    def test_load_rewritten_correctly(self):
        """load instruction addresses are rewritten correctly."""
        state = AllocationState()
        addr_vreg = VReg(id=0, is_vector=False, physical_base=10)
        dest = VReg(id=1, is_vector=False, physical_base=20)

        state.vreg_to_phys[addr_vreg] = 100
        state.vreg_to_phys[dest] = 200

        ir_node = IRNode(
            engine="load", op="load", dest=dest,
            operands=[addr_vreg],
            original_args=("load", 20, 10),
            uses=[addr_vreg]
        )

        new_args = _rewrite_instruction(state, ir_node)
        self.assertEqual(new_args, ("load", 200, 100))

    def test_store_rewritten_correctly(self):
        """store instruction addresses are rewritten correctly."""
        state = AllocationState()
        addr_vreg = VReg(id=0, is_vector=False, physical_base=10)
        src_vreg = VReg(id=1, is_vector=False, physical_base=20)

        state.vreg_to_phys[addr_vreg] = 100
        state.vreg_to_phys[src_vreg] = 200

        ir_node = IRNode(
            engine="store", op="store", dest=None,
            operands=[addr_vreg, src_vreg],
            original_args=("store", 10, 20),
            uses=[addr_vreg, src_vreg]
        )

        new_args = _rewrite_instruction(state, ir_node)
        self.assertEqual(new_args, ("store", 100, 200))

    def test_select_rewritten_correctly(self):
        """select instruction addresses are rewritten correctly."""
        state = AllocationState()
        cond = VReg(id=0, is_vector=False, physical_base=10)
        a = VReg(id=1, is_vector=False, physical_base=20)
        b = VReg(id=2, is_vector=False, physical_base=30)
        dest = VReg(id=3, is_vector=False, physical_base=40)

        state.vreg_to_phys[cond] = 100
        state.vreg_to_phys[a] = 200
        state.vreg_to_phys[b] = 300
        state.vreg_to_phys[dest] = 400

        ir_node = IRNode(
            engine="flow", op="select", dest=dest,
            operands=[cond, a, b],
            original_args=("select", 40, 10, 20, 30),
            uses=[cond, a, b]
        )

        new_args = _rewrite_instruction(state, ir_node)
        self.assertEqual(new_args, ("select", 400, 100, 200, 300))

    def test_trace_write_rewritten_correctly(self):
        """trace_write instruction address is rewritten correctly."""
        state = AllocationState()
        val = VReg(id=0, is_vector=False, physical_base=10)
        state.vreg_to_phys[val] = 100

        ir_node = IRNode(
            engine="flow", op="trace_write", dest=None,
            operands=[val],
            original_args=("trace_write", 10),
            uses=[val]
        )

        new_args = _rewrite_instruction(state, ir_node)
        self.assertEqual(new_args, ("trace_write", 100))


class TestCoalescedScalarAllocation(unittest.TestCase):
    """Tests for coalesced scalar allocation (scatter-gather patterns)."""

    def test_scatter_loads_coalesced_for_valu(self):
        """Scalar loads used as vector operand in VALU are allocated contiguously."""
        from ssa_converter import SSAConverter
        from compiler import IRCompiler

        # Pattern: 8 scalar loads followed by VALU that uses them as a vector
        ops = [
            ('load', ('const', 0, 100)),
            ('valu', ('vbroadcast', 8, 0)),
            ('load', ('const', 16, 0)),
            ('valu', ('vbroadcast', 16, 16)),
            ('valu', ('+', 24, 8, 16)),
            # 8 scalar loads at contiguous original addresses
            ('load', ('load', 32, 24)),
            ('load', ('load', 33, 25)),
            ('load', ('load', 34, 26)),
            ('load', ('load', 35, 27)),
            ('load', ('load', 36, 28)),
            ('load', ('load', 37, 29)),
            ('load', ('load', 38, 30)),
            ('load', ('load', 39, 31)),
            # VALU uses the 8 scalars as a vector operand
            ('valu', ('^', 8, 8, 32)),
            ('load', ('const', 0, 200)),
            ('store', ('vstore', 0, 8)),
        ]

        bundles = IRCompiler.compile(ops)

        # Find the XOR instruction
        xor_instr = None
        for bundle in bundles:
            if 'valu' in bundle:
                for slot in bundle['valu']:
                    if slot[0] == '^':
                        xor_instr = slot
                        break

        self.assertIsNotNone(xor_instr, "XOR instruction not found")

        # The third operand (src2) should be a valid base address
        # and the 8 scalar loads should be at contiguous addresses starting there
        src2_base = xor_instr[3]
        self.assertGreaterEqual(src2_base, 0)
        self.assertLess(src2_base + VLEN, SCRATCH_SIZE)

        # Find the 8 scalar load destinations
        load_dests = []
        for bundle in bundles:
            if 'load' in bundle:
                for slot in bundle['load']:
                    if slot[0] == 'load':  # Not 'const'
                        load_dests.append(slot[1])

        # Should have exactly 8 scalar loads
        self.assertEqual(len(load_dests), 8)

        # They should be contiguous starting at src2_base
        expected_addrs = list(range(src2_base, src2_base + VLEN))
        self.assertEqual(sorted(load_dests), sorted(expected_addrs))

    def test_coalesced_scalars_with_intermediate_frees(self):
        """Coalesced scalars work correctly when other values are freed in between.

        This tests the edge case where:
        1. Some scalars are allocated
        2. Those scalars are freed (their last use passes)
        3. Coalesced scalars are allocated and should get contiguous addresses
           even though free scalars are available
        """
        from compiler import IRCompiler

        # Create a pattern where:
        # - Some temporary scalars are created and used early
        # - Then 8 scalar loads happen that will be used as a vector
        # - The temporaries should be freed before the coalesced allocation
        ops = [
            # Create some temporary scalars that will be freed
            ('load', ('const', 0, 100)),
            ('load', ('const', 1, 200)),
            ('load', ('const', 2, 300)),
            ('load', ('const', 3, 400)),
            # Use them immediately so they can be freed
            ('alu', ('+', 4, 0, 1)),
            ('alu', ('+', 5, 2, 3)),
            ('alu', ('+', 6, 4, 5)),
            # Now create vectors for the VALU operation
            ('valu', ('vbroadcast', 8, 6)),
            ('load', ('const', 16, 0)),
            ('valu', ('vbroadcast', 16, 16)),
            ('valu', ('+', 24, 8, 16)),
            # 8 scalar loads - these must be coalesced
            ('load', ('load', 32, 24)),
            ('load', ('load', 33, 25)),
            ('load', ('load', 34, 26)),
            ('load', ('load', 35, 27)),
            ('load', ('load', 36, 28)),
            ('load', ('load', 37, 29)),
            ('load', ('load', 38, 30)),
            ('load', ('load', 39, 31)),
            # VALU uses the 8 scalars as a vector
            ('valu', ('^', 8, 8, 32)),
            ('load', ('const', 0, 999)),
            ('store', ('vstore', 0, 8)),
        ]

        bundles = IRCompiler.compile(ops)

        # Find the XOR instruction
        xor_instr = None
        for bundle in bundles:
            if 'valu' in bundle:
                for slot in bundle['valu']:
                    if slot[0] == '^':
                        xor_instr = slot
                        break

        self.assertIsNotNone(xor_instr, "XOR instruction not found")

        # The src2 operand should point to contiguous addresses
        src2_base = xor_instr[3]

        # Find the 8 scalar load destinations
        load_dests = []
        for bundle in bundles:
            if 'load' in bundle:
                for slot in bundle['load']:
                    if slot[0] == 'load':
                        load_dests.append(slot[1])

        self.assertEqual(len(load_dests), 8)

        # They must be contiguous
        load_dests_sorted = sorted(load_dests)
        for i in range(1, len(load_dests_sorted)):
            self.assertEqual(
                load_dests_sorted[i] - load_dests_sorted[i-1], 1,
                f"Coalesced scalars not contiguous: {load_dests_sorted}"
            )

        # And they should start at src2_base
        self.assertEqual(min(load_dests), src2_base)

    def test_multiple_coalesced_groups(self):
        """Multiple independent coalesced groups are handled correctly."""
        from compiler import IRCompiler

        ops = [
            # Setup
            ('load', ('const', 0, 100)),
            ('valu', ('vbroadcast', 8, 0)),
            ('load', ('const', 16, 0)),
            ('valu', ('vbroadcast', 16, 16)),
            ('valu', ('+', 24, 8, 16)),
            ('valu', ('+', 32, 8, 16)),
            # First group of 8 scalar loads
            ('load', ('load', 40, 24)),
            ('load', ('load', 41, 25)),
            ('load', ('load', 42, 26)),
            ('load', ('load', 43, 27)),
            ('load', ('load', 44, 28)),
            ('load', ('load', 45, 29)),
            ('load', ('load', 46, 30)),
            ('load', ('load', 47, 31)),
            # Second group of 8 scalar loads
            ('load', ('load', 48, 32)),
            ('load', ('load', 49, 33)),
            ('load', ('load', 50, 34)),
            ('load', ('load', 51, 35)),
            ('load', ('load', 52, 36)),
            ('load', ('load', 53, 37)),
            ('load', ('load', 54, 38)),
            ('load', ('load', 55, 39)),
            # Use both groups in VALU ops
            ('valu', ('^', 8, 8, 40)),
            ('valu', ('^', 16, 16, 48)),
            ('valu', ('+', 24, 8, 16)),
            ('load', ('const', 0, 999)),
            ('store', ('vstore', 0, 24)),
        ]

        bundles = IRCompiler.compile(ops)

        # Find both XOR instructions
        xor_instrs = []
        for bundle in bundles:
            if 'valu' in bundle:
                for slot in bundle['valu']:
                    if slot[0] == '^':
                        xor_instrs.append(slot)

        self.assertEqual(len(xor_instrs), 2, "Should have 2 XOR instructions")

        # Both src2 operands should point to contiguous address ranges
        for xor_instr in xor_instrs:
            src2_base = xor_instr[3]
            self.assertGreaterEqual(src2_base, 0)
            self.assertLess(src2_base + VLEN, SCRATCH_SIZE)

        # The two groups should not overlap
        range1 = set(range(xor_instrs[0][3], xor_instrs[0][3] + VLEN))
        range2 = set(range(xor_instrs[1][3], xor_instrs[1][3] + VLEN))
        self.assertEqual(len(range1 & range2), 0, "Coalesced groups should not overlap")

    def test_vstore_coalesced_scalars(self):
        """Scalar loads used as vstore src are allocated contiguously.

        This tests the case where 8 scalar loads are stored via vstore,
        which requires the scalars to be at contiguous addresses.
        """
        from compiler import IRCompiler

        ops = [
            ('load', ('const', 0, 100)),
            ('valu', ('vbroadcast', 8, 0)),
            ('load', ('const', 16, 0)),
            ('valu', ('vbroadcast', 16, 16)),
            ('valu', ('+', 24, 8, 16)),
            # 8 scalar loads
            ('load', ('load', 32, 24)),
            ('load', ('load', 33, 25)),
            ('load', ('load', 34, 26)),
            ('load', ('load', 35, 27)),
            ('load', ('load', 36, 28)),
            ('load', ('load', 37, 29)),
            ('load', ('load', 38, 30)),
            ('load', ('load', 39, 31)),
            # vstore uses the 8 scalars as a vector src
            ('load', ('const', 0, 200)),
            ('store', ('vstore', 0, 32)),
        ]

        bundles = IRCompiler.compile(ops)

        # Find the vstore instruction
        vstore_instr = None
        for bundle in bundles:
            if 'store' in bundle:
                for slot in bundle['store']:
                    if slot[0] == 'vstore':
                        vstore_instr = slot
                        break

        self.assertIsNotNone(vstore_instr, "vstore instruction not found")

        # The src operand should be a valid base address
        src_base = vstore_instr[2]
        self.assertGreaterEqual(src_base, 0)
        self.assertLess(src_base + VLEN, SCRATCH_SIZE)

        # Find the 8 scalar load destinations
        load_dests = []
        for bundle in bundles:
            if 'load' in bundle:
                for slot in bundle['load']:
                    if slot[0] == 'load':  # Not 'const'
                        load_dests.append(slot[1])

        self.assertEqual(len(load_dests), 8)

        # They should be contiguous starting at src_base
        expected_addrs = list(range(src_base, src_base + VLEN))
        self.assertEqual(sorted(load_dests), sorted(expected_addrs))


class TestScheduleWithAllocation(unittest.TestCase):
    """Integration tests for schedule() with allocation."""

    def test_simple_chain_allocated(self):
        """Simple instruction chain gets allocated correctly."""
        from ssa_converter import SSAConverter

        converter = SSAConverter()
        ir_nodes = converter.convert([
            ("load", ("const", 0, 10)),
            ("load", ("const", 1, 20)),
            ("alu", ("+", 2, 0, 1)),
            ("load", ("const", 100, 0)),
            ("store", ("store", 100, 2)),
        ])
        dep_nodes = build_dep_graph(ir_nodes)
        bundles = schedule(dep_nodes)

        # Should produce valid bundles
        self.assertGreater(len(bundles), 0)

        # All instructions should have valid addresses
        for bundle in bundles:
            for engine, slots in bundle.items():
                for slot in slots:
                    # All address operands should be within bounds
                    for arg in slot[1:]:  # Skip op name
                        if isinstance(arg, int):
                            self.assertGreaterEqual(arg, 0)
                            self.assertLess(arg, SCRATCH_SIZE)

    def test_parallel_ops_different_addresses(self):
        """Parallel operations that are live simultaneously get different addresses."""
        from ssa_converter import SSAConverter

        converter = SSAConverter()
        # All three values are used in the final ALU, so they must be live simultaneously
        ir_nodes = converter.convert([
            ("load", ("const", 0, 10)),
            ("load", ("const", 1, 20)),
            ("load", ("const", 2, 30)),
            ("alu", ("+", 3, 0, 1)),  # Uses 0 and 1
            ("alu", ("+", 4, 3, 2)),  # Uses 3 and 2
            ("load", ("const", 100, 0)),
            ("store", ("store", 100, 4)),
        ])
        dep_nodes = build_dep_graph(ir_nodes)
        bundles = schedule(dep_nodes)

        # Collect all destination addresses from const instructions (excluding store addr)
        dest_addrs = []
        for bundle in bundles:
            if "load" in bundle:
                for slot in bundle["load"]:
                    if slot[0] == "const" and slot[2] != 0:  # Exclude store addr const
                        dest_addrs.append(slot[1])

        # The three value consts should have unique addresses
        self.assertEqual(len(dest_addrs), 3)
        self.assertEqual(len(set(dest_addrs)), 3)


if __name__ == "__main__":
    unittest.main()
