"""Memory constraint verification for testing.

This module provides test utilities to verify memory constraints are satisfied
after scheduling. These are primarily used by unit tests to catch bugs in the
scheduler or register allocator.

Note: This is a test helper module. The actual memory constraints are enforced
by the register allocator during scheduling, not verified post-hoc in production.

Classes:
    MemoryConstraintVerifier
        Test helper that validates memory constraints:
        - Vector contiguity: All vector operands at contiguous addresses
        - Coalesced scalars: Scatter-gather patterns allocated contiguously

Exceptions:
    MemoryConstraintError
        Raised when a memory constraint is violated in tests.

Memory Constraints (from machine-isa.md):
    1. Vector Contiguity: All vector operations (VLEN=8) require operands
       in contiguous scratch addresses.

    2. Coalesced Scalar Allocation: When multiple scalar loads are used
       together as a vector operand, they MUST be allocated to contiguous
       addresses.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from compiler import DepNode

# Vector length constant
VLEN = 8


class MemoryConstraintError(Exception):
    """Exception raised when memory constraints are violated."""
    pass


class MemoryConstraintVerifier:
    """Test helper for verifying memory layout constraints.

    This class is primarily used by unit tests to validate that the
    scheduler and register allocator produce correct memory layouts.
    It is NOT called in the production compilation pipeline.
    """

    @staticmethod
    def _verify_contiguous_range(base_addr: int, size: int, context: str) -> None:
        """Verify that a range of addresses is valid for contiguous access."""
        from problem import SCRATCH_SIZE

        if base_addr < 0:
            raise MemoryConstraintError(
                f"Vector contiguity violation at {context}: "
                f"negative base address {base_addr}"
            )

        end_addr = base_addr + size - 1
        if end_addr >= SCRATCH_SIZE:
            raise MemoryConstraintError(
                f"Vector contiguity violation at {context}: "
                f"range [{base_addr}, {end_addr}] exceeds scratch size {SCRATCH_SIZE}"
            )

    @staticmethod
    def verify_vector_contiguity(bundles: list[dict[str, list[tuple]]]) -> None:
        """Verify all vector operands are at contiguous addresses."""
        for cycle, bundle in enumerate(bundles):
            # Check VALU instructions
            if "valu" in bundle:
                for slot in bundle["valu"]:
                    op = slot[0]

                    if op == "vbroadcast":
                        dest = slot[1]
                        MemoryConstraintVerifier._verify_contiguous_range(
                            dest, VLEN, f"cycle {cycle} vbroadcast dest"
                        )

                    elif op == "multiply_add":
                        dest, a, b, c = slot[1], slot[2], slot[3], slot[4]
                        MemoryConstraintVerifier._verify_contiguous_range(
                            dest, VLEN, f"cycle {cycle} multiply_add dest"
                        )
                        MemoryConstraintVerifier._verify_contiguous_range(
                            a, VLEN, f"cycle {cycle} multiply_add a"
                        )
                        MemoryConstraintVerifier._verify_contiguous_range(
                            b, VLEN, f"cycle {cycle} multiply_add b"
                        )
                        MemoryConstraintVerifier._verify_contiguous_range(
                            c, VLEN, f"cycle {cycle} multiply_add c"
                        )

                    else:
                        # Binary VALU ops: (op, dest, src1, src2)
                        dest, src1, src2 = slot[1], slot[2], slot[3]
                        MemoryConstraintVerifier._verify_contiguous_range(
                            dest, VLEN, f"cycle {cycle} valu.{op} dest"
                        )
                        MemoryConstraintVerifier._verify_contiguous_range(
                            src1, VLEN, f"cycle {cycle} valu.{op} src1"
                        )
                        MemoryConstraintVerifier._verify_contiguous_range(
                            src2, VLEN, f"cycle {cycle} valu.{op} src2"
                        )

            # Check load instructions (vload)
            if "load" in bundle:
                for slot in bundle["load"]:
                    op = slot[0]
                    if op == "vload":
                        dest = slot[1]
                        MemoryConstraintVerifier._verify_contiguous_range(
                            dest, VLEN, f"cycle {cycle} vload dest"
                        )

            # Check store instructions (vstore)
            if "store" in bundle:
                for slot in bundle["store"]:
                    op = slot[0]
                    if op == "vstore":
                        src = slot[2]
                        MemoryConstraintVerifier._verify_contiguous_range(
                            src, VLEN, f"cycle {cycle} vstore src"
                        )

            # Check flow instructions (vselect)
            if "flow" in bundle:
                for slot in bundle["flow"]:
                    op = slot[0]
                    if op == "vselect":
                        dest, cond, a, b = slot[1], slot[2], slot[3], slot[4]
                        MemoryConstraintVerifier._verify_contiguous_range(
                            dest, VLEN, f"cycle {cycle} vselect dest"
                        )
                        MemoryConstraintVerifier._verify_contiguous_range(
                            cond, VLEN, f"cycle {cycle} vselect cond"
                        )
                        MemoryConstraintVerifier._verify_contiguous_range(
                            a, VLEN, f"cycle {cycle} vselect a"
                        )
                        MemoryConstraintVerifier._verify_contiguous_range(
                            b, VLEN, f"cycle {cycle} vselect b"
                        )

    @staticmethod
    def verify_coalesced_scalars(
        dep_nodes: list["DepNode"],
        bundles: list[dict[str, list[tuple]]],
    ) -> None:
        """Verify scalar loads used as vector operands are contiguous."""
        from compiler import _find_coalesced_scalars

        coalesced_scalars = _find_coalesced_scalars(dep_nodes)

        if not coalesced_scalars:
            return

        # Group coalesced scalars by their base VReg
        groups: dict = {}
        for vreg, (base_vreg, offset) in coalesced_scalars.items():
            if base_vreg not in groups:
                groups[base_vreg] = []
            groups[base_vreg].append((offset, vreg))

        # Build VReg to physical address map
        vreg_to_phys: dict = {}
        for dep_node in dep_nodes:
            ir = dep_node.ir_node
            if ir.dest and dep_node.scheduled_index is not None:
                cycle = dep_node.scheduled_index
                if cycle < len(bundles):
                    bundle = bundles[cycle]
                    engine = ir.engine
                    if engine in bundle:
                        for slot in bundle[engine]:
                            op = slot[0]
                            if op == ir.op:
                                if engine == "load":
                                    if op in ("const", "load", "vload"):
                                        dest_addr = slot[1]
                                        vreg_to_phys[ir.dest] = dest_addr
                                elif engine == "alu":
                                    dest_addr = slot[1]
                                    vreg_to_phys[ir.dest] = dest_addr
                                elif engine == "valu":
                                    if op == "vbroadcast":
                                        dest_addr = slot[1]
                                        vreg_to_phys[ir.dest] = dest_addr
                                    elif op == "multiply_add":
                                        dest_addr = slot[1]
                                        vreg_to_phys[ir.dest] = dest_addr
                                    else:
                                        dest_addr = slot[1]
                                        vreg_to_phys[ir.dest] = dest_addr
                                elif engine == "flow":
                                    if op in ("select", "vselect"):
                                        dest_addr = slot[1]
                                        vreg_to_phys[ir.dest] = dest_addr
                                    elif op == "coreid":
                                        dest_addr = slot[1]
                                        vreg_to_phys[ir.dest] = dest_addr

        # Verify each coalesced group
        for base_vreg, members in groups.items():
            if base_vreg not in vreg_to_phys:
                continue

            base_addr = vreg_to_phys[base_vreg]
            members.sort(key=lambda x: x[0])

            for offset, vreg in members:
                if vreg not in vreg_to_phys:
                    continue

                expected_addr = base_addr + offset
                actual_addr = vreg_to_phys[vreg]

                if actual_addr != expected_addr:
                    raise MemoryConstraintError(
                        f"Coalesced scalar violation: VReg v{vreg.id} "
                        f"(offset {offset} from base v{base_vreg.id}) "
                        f"expected address {expected_addr} but got {actual_addr}. "
                        f"Base address is {base_addr}."
                    )

    @staticmethod
    def verify_all(
        dep_nodes: list["DepNode"],
        bundles: list[dict[str, list[tuple]]],
    ) -> None:
        """Run all memory constraint verifications."""
        MemoryConstraintVerifier.verify_vector_contiguity(bundles)
        MemoryConstraintVerifier.verify_coalesced_scalars(dep_nodes, bundles)
