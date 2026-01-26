"""
Test for coalesced scalar expiration bug.

This test verifies that coalesced scalar groups maintain contiguous allocation
even when individual members have different last-use cycles.

Bug scenario:
1. Coalesced group: VRegs 0-7 allocated at addresses 0-7
2. VReg 0 (base) has last_use_cycle = 10 (max of all members)
3. VReg 3 has last_use_cycle = 5
4. At cycle 6, VReg 3 expires and address 3 is added to free_scalars
5. A new scalar allocation reuses address 3
6. Corruption: The coalesced group is now fragmented!

The fix: Non-base coalesced scalars should NOT be added to active_scalars.
Only the base VReg should manage the entire block's lifetime.
"""

import pytest
from compiler.scheduler import (
    AllocationState,
    _allocate_vreg,
    _expire_allocations,
    _allocate_scalar,
)
from compiler.types import VReg


class TestCoalescedScalarExpiration:
    """Tests for coalesced scalar expiration bug fix."""

    def test_coalesced_member_not_added_to_active_scalars(self):
        """Non-base coalesced scalars should not be tracked in active_scalars.

        This is the core fix: when allocating a non-base member of a coalesced
        group, we should NOT add it to active_scalars because the base VReg
        manages the entire block's lifetime.
        """
        state = AllocationState()

        # Create a coalesced group of 8 VRegs
        vregs = [VReg(id=i, is_vector=False) for i in range(8)]
        base_vreg = vregs[0]

        # Set up coalesced_scalars mapping
        for offset, vreg in enumerate(vregs):
            state.coalesced_scalars[vreg] = (base_vreg, offset)

        # Set up last_use_cycle - base has max, others have earlier cycles
        state.last_use_cycle[base_vreg] = 10  # Base lives until cycle 10
        for i in range(1, 8):
            state.last_use_cycle[vregs[i]] = 5  # Members die at cycle 5

        # Allocate the base VReg first (at cycle 0)
        addr = _allocate_vreg(state, base_vreg, current_cycle=0)
        assert addr == 0  # Should get first vector block

        # Count active_scalars before allocating members
        scalars_before = len(state.active_scalars)
        vectors_before = len(state.active_vectors)

        # Allocate a non-base member
        addr3 = _allocate_vreg(state, vregs[3], current_cycle=0)
        assert addr3 == 3  # Should be base + offset

        # THE BUG: Before fix, this would add vregs[3] to active_scalars
        # After fix, active_scalars should NOT increase
        scalars_after = len(state.active_scalars)

        # This assertion will FAIL before the fix, PASS after
        assert scalars_after == scalars_before, (
            f"Non-base coalesced scalar should NOT be added to active_scalars. "
            f"Before: {scalars_before}, After: {scalars_after}"
        )

        # Vectors should still have just the base
        assert len(state.active_vectors) == vectors_before

    def test_coalesced_group_not_fragmented_by_expiration(self):
        """Coalesced group addresses should not be freed individually.

        This test demonstrates the full bug scenario:
        1. Allocate coalesced group
        2. Expire at a cycle where members (but not base) would expire
        3. Verify no addresses from the group are in free_scalars
        4. Allocate a new scalar
        5. Verify it doesn't reuse an address from the coalesced group
        """
        state = AllocationState()

        # Create a coalesced group of 8 VRegs
        vregs = [VReg(id=i, is_vector=False) for i in range(8)]
        base_vreg = vregs[0]

        # Set up coalesced_scalars mapping
        for offset, vreg in enumerate(vregs):
            state.coalesced_scalars[vreg] = (base_vreg, offset)

        # Set up last_use_cycle - base has max, others have earlier cycles
        state.last_use_cycle[base_vreg] = 10  # Base lives until cycle 10
        for i in range(1, 8):
            state.last_use_cycle[vregs[i]] = 5  # Members "die" at cycle 5

        # Allocate all VRegs in the group at cycle 0
        for vreg in vregs:
            _allocate_vreg(state, vreg, current_cycle=0)

        # Verify allocation is contiguous
        base_addr = state.vreg_to_phys[base_vreg]
        for offset, vreg in enumerate(vregs):
            assert state.vreg_to_phys[vreg] == base_addr + offset

        # Now expire at cycle 6 - members would expire if tracked individually
        _expire_allocations(state, current_cycle=6)

        # THE BUG: Before fix, addresses 1-7 would be in free_scalars
        # After fix, free_scalars should be empty (base manages the block)
        coalesced_addrs = set(range(base_addr, base_addr + 8))
        freed_addrs = set(state.free_scalars)

        fragmented = coalesced_addrs & freed_addrs
        assert not fragmented, (
            f"Coalesced group addresses should NOT be freed individually! "
            f"Freed addresses from group: {fragmented}"
        )

        # Allocate a new scalar - it should NOT get an address from the group
        new_vreg = VReg(id=100, is_vector=False)
        state.last_use_cycle[new_vreg] = 20
        new_addr = _allocate_vreg(state, new_vreg, current_cycle=6)

        assert new_addr not in coalesced_addrs, (
            f"New scalar got address {new_addr} which is inside the coalesced "
            f"group [{base_addr}, {base_addr + 7}]. This would corrupt the group!"
        )

    def test_coalesced_group_expires_together(self):
        """The entire coalesced group should expire when the base expires."""
        state = AllocationState()

        # Create a coalesced group
        vregs = [VReg(id=i, is_vector=False) for i in range(8)]
        base_vreg = vregs[0]

        for offset, vreg in enumerate(vregs):
            state.coalesced_scalars[vreg] = (base_vreg, offset)

        # Base (and thus the whole group) lives until cycle 10
        state.last_use_cycle[base_vreg] = 10
        for i in range(1, 8):
            state.last_use_cycle[vregs[i]] = 5

        # Allocate all
        for vreg in vregs:
            _allocate_vreg(state, vreg, current_cycle=0)

        base_addr = state.vreg_to_phys[base_vreg]

        # Expire at cycle 6 - nothing should be freed yet
        _expire_allocations(state, current_cycle=6)
        assert base_addr not in state.free_vectors, "Group freed too early"

        # Expire at cycle 11 - now the whole group should be freed
        _expire_allocations(state, current_cycle=11)
        assert base_addr in state.free_vectors, (
            "Coalesced group should be freed as a vector block when base expires"
        )

    def test_base_vreg_tracked_in_active_vectors(self):
        """Base VReg of coalesced group should be tracked in active_vectors."""
        state = AllocationState()

        vregs = [VReg(id=i, is_vector=False) for i in range(8)]
        base_vreg = vregs[0]

        for offset, vreg in enumerate(vregs):
            state.coalesced_scalars[vreg] = (base_vreg, offset)

        state.last_use_cycle[base_vreg] = 10

        # Allocate base
        _allocate_vreg(state, base_vreg, current_cycle=0)

        # Base should be in active_vectors (manages the contiguous block)
        # Heap entries are (last_use_cycle, vreg_id, vreg)
        active_vregs = [vreg for _, _, vreg in state.active_vectors]
        assert base_vreg in active_vregs, (
            "Base VReg should be tracked in active_vectors"
        )

        # Base should NOT be in active_scalars
        active_scalar_vregs = [vreg for _, _, vreg in state.active_scalars]
        assert base_vreg not in active_scalar_vregs, (
            "Base VReg should NOT be in active_scalars"
        )


class TestCoalescedScalarAllocationOrder:
    """Tests for allocation order edge cases with coalesced scalars."""

    def test_allocate_member_before_base(self):
        """Allocating a non-base member before base should still work."""
        state = AllocationState()

        vregs = [VReg(id=i, is_vector=False) for i in range(8)]
        base_vreg = vregs[0]

        for offset, vreg in enumerate(vregs):
            state.coalesced_scalars[vreg] = (base_vreg, offset)

        state.last_use_cycle[base_vreg] = 10
        for vreg in vregs[1:]:
            state.last_use_cycle[vreg] = 5

        # Try to allocate member 3 first - base not yet allocated
        # This should trigger base allocation first
        addr3 = _allocate_vreg(state, vregs[3], current_cycle=0)

        # Base should now be allocated
        assert base_vreg in state.vreg_to_phys
        base_addr = state.vreg_to_phys[base_vreg]

        # Member 3 should be at base + 3
        assert addr3 == base_addr + 3

    def test_multiple_coalesced_groups(self):
        """Multiple coalesced groups should be independent."""
        state = AllocationState()

        # Group 1: VRegs 0-7
        group1 = [VReg(id=i, is_vector=False) for i in range(8)]
        base1 = group1[0]
        for offset, vreg in enumerate(group1):
            state.coalesced_scalars[vreg] = (base1, offset)
        state.last_use_cycle[base1] = 5

        # Group 2: VRegs 10-17
        group2 = [VReg(id=i + 10, is_vector=False) for i in range(8)]
        base2 = group2[0]
        for offset, vreg in enumerate(group2):
            state.coalesced_scalars[vreg] = (base2, offset)
        state.last_use_cycle[base2] = 10

        # Allocate both groups
        for vreg in group1:
            _allocate_vreg(state, vreg, current_cycle=0)
        for vreg in group2:
            _allocate_vreg(state, vreg, current_cycle=0)

        addr1 = state.vreg_to_phys[base1]
        addr2 = state.vreg_to_phys[base2]

        # Groups should not overlap
        range1 = set(range(addr1, addr1 + 8))
        range2 = set(range(addr2, addr2 + 8))
        assert not (range1 & range2), "Coalesced groups should not overlap"

        # Expire at cycle 6 - group 1 should be freed, group 2 should not
        _expire_allocations(state, current_cycle=6)

        assert addr1 in state.free_vectors, "Group 1 should be freed"
        assert addr2 not in state.free_vectors, "Group 2 should not be freed yet"
