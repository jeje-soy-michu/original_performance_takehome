"""
Compiler optimization tests using kernel components.

Tests the compiler's instruction scheduling on isolated kernel components
to help debug which part breaks when optimizing. Each test measures cycles
and verifies correctness.
"""

import unittest
import random
from copy import copy

from compiler import IRCompiler
from problem import (
    VLEN,
    HASH_STAGES,
    Machine,
    Tree,
    Input,
    DebugInfo,
    myhash,
    build_mem_image,
    reference_kernel2,
)
from perf_takehome import KernelBuilder


def compile_and_run(ops: list[tuple], mem: list[int] = None, scratch_init: dict[int, int] = None) -> tuple[list[int], list[int], int]:
    """
    Compile and run instructions, returning (scratch, mem, cycles).
    """
    if mem is None:
        mem = [0] * 1000

    instrs = IRCompiler.compile(ops)
    debug_info = DebugInfo(scratch_map={})
    machine = Machine(mem, instrs, debug_info, n_cores=1, trace=False)

    core = machine.cores[0]
    if scratch_init:
        for addr, val in scratch_init.items():
            core.scratch[addr] = val

    while core.pc < len(instrs):
        machine.step(instrs[core.pc], core)
        machine.cycle += 1
        core.pc += 1

    return core.scratch, machine.mem, machine.cycle


class TestHashOnly(unittest.TestCase):
    """Test compiler on hash function in isolation."""

    def test_single_hash_stage(self):
        """Single hash stage: tmp1 = val op1 const1, tmp2 = val op3 const3, val = tmp1 op2 tmp2"""
        kb = KernelBuilder()

        val_addr = kb.alloc_scratch("val", VLEN)
        tmp1 = kb.alloc_scratch("tmp1", VLEN)
        tmp2 = kb.alloc_scratch("tmp2", VLEN)

        test_val = 12345
        kb.ops.append(("load", ("const", val_addr, test_val)))
        kb.ops.append(("valu", ("vbroadcast", val_addr, val_addr)))

        # Single stage
        op1, val1, op2, op3, val3 = HASH_STAGES[0]
        kb.ops.append(("valu", (op1, tmp1, val_addr, kb.scratch_const(val1))))
        kb.ops.append(("valu", (op3, tmp2, val_addr, kb.scratch_const(val3))))
        kb.ops.append(("valu", (op2, val_addr, tmp1, tmp2)))

        kb.ops.append(("load", ("const", 200, 100)))
        kb.ops.append(("store", ("vstore", 200, val_addr)))

        scratch, mem, cycles = compile_and_run(kb.ops)

        # Compute expected
        def r(x): return x % (2**32)
        fns = {"+": lambda a,b: a+b, "^": lambda a,b: a^b, "<<": lambda a,b: a<<b, ">>": lambda a,b: a>>b}
        expected = r(fns[op2](r(fns[op1](test_val, val1)), r(fns[op3](test_val, val3))))

        for i in range(VLEN):
            self.assertEqual(mem[100 + i], expected)

        print(f"\nSingle hash stage: {cycles} cycles")

    def test_full_hash(self):
        """Full hash function (6 stages)."""
        kb = KernelBuilder()

        val_addr = kb.alloc_scratch("val", VLEN)
        tmp1 = kb.alloc_scratch("tmp1", VLEN)
        tmp2 = kb.alloc_scratch("tmp2", VLEN)

        test_val = 12345
        kb.ops.append(("load", ("const", val_addr, test_val)))
        kb.ops.append(("valu", ("vbroadcast", val_addr, val_addr)))

        kb.ops.extend(kb.build_hash(val_addr, tmp1, tmp2))

        kb.ops.append(("load", ("const", 200, 100)))
        kb.ops.append(("store", ("vstore", 200, val_addr)))

        scratch, mem, cycles = compile_and_run(kb.ops)

        expected = myhash(test_val)
        for i in range(VLEN):
            self.assertEqual(mem[100 + i], expected)

        print(f"\nFull hash (6 stages): {cycles} cycles")

    def test_hash_with_xor_input(self):
        """Hash with XOR input: val = myhash(val ^ node_val)."""
        kb = KernelBuilder()

        val_addr = kb.alloc_scratch("val", VLEN)
        node_val_addr = kb.alloc_scratch("node_val", VLEN)
        tmp1 = kb.alloc_scratch("tmp1", VLEN)
        tmp2 = kb.alloc_scratch("tmp2", VLEN)

        test_val = 12345
        node_val = 67890

        kb.ops.append(("load", ("const", val_addr, test_val)))
        kb.ops.append(("valu", ("vbroadcast", val_addr, val_addr)))
        kb.ops.append(("load", ("const", node_val_addr, node_val)))
        kb.ops.append(("valu", ("vbroadcast", node_val_addr, node_val_addr)))

        kb.ops.append(("valu", ("^", val_addr, val_addr, node_val_addr)))
        kb.ops.extend(kb.build_hash(val_addr, tmp1, tmp2))

        kb.ops.append(("load", ("const", 200, 100)))
        kb.ops.append(("store", ("vstore", 200, val_addr)))

        scratch, mem, cycles = compile_and_run(kb.ops)

        expected = myhash(test_val ^ node_val)
        for i in range(VLEN):
            self.assertEqual(mem[100 + i], expected)

        print(f"\nHash with XOR input: {cycles} cycles")


class TestIndexCalculation(unittest.TestCase):
    """Test compiler on index calculation in isolation."""

    def test_index_update_even(self):
        """idx = 2*idx + (1 if val%2==0 else 2) with even val."""
        kb = KernelBuilder()

        zero = kb.scratch_const(0)
        one = kb.scratch_const(1)
        two = kb.scratch_const(2)

        idx_addr = kb.alloc_scratch("idx", VLEN)
        val_addr = kb.alloc_scratch("val", VLEN)
        tmp1 = kb.alloc_scratch("tmp1", VLEN)
        tmp2 = kb.alloc_scratch("tmp2", VLEN)

        kb.ops.append(("load", ("const", idx_addr, 0)))
        kb.ops.append(("valu", ("vbroadcast", idx_addr, idx_addr)))
        kb.ops.append(("load", ("const", val_addr, 100)))  # even
        kb.ops.append(("valu", ("vbroadcast", val_addr, val_addr)))

        kb.ops.append(("valu", ("%", tmp1, val_addr, two)))
        kb.ops.append(("valu", ("==", tmp1, tmp1, zero)))
        kb.ops.append(("flow", ("vselect", tmp2, tmp1, one, two)))
        kb.ops.append(("valu", ("*", idx_addr, idx_addr, two)))
        kb.ops.append(("valu", ("+", idx_addr, idx_addr, tmp2)))

        kb.ops.append(("load", ("const", 200, 100)))
        kb.ops.append(("store", ("vstore", 200, idx_addr)))

        scratch, mem, cycles = compile_and_run(kb.ops)

        # idx=0, val even -> 2*0 + 1 = 1
        for i in range(VLEN):
            self.assertEqual(mem[100 + i], 1)

        print(f"\nIndex update (even): {cycles} cycles")

    def test_index_update_odd(self):
        """idx = 2*idx + (1 if val%2==0 else 2) with odd val."""
        kb = KernelBuilder()

        zero = kb.scratch_const(0)
        one = kb.scratch_const(1)
        two = kb.scratch_const(2)

        idx_addr = kb.alloc_scratch("idx", VLEN)
        val_addr = kb.alloc_scratch("val", VLEN)
        tmp1 = kb.alloc_scratch("tmp1", VLEN)
        tmp2 = kb.alloc_scratch("tmp2", VLEN)

        kb.ops.append(("load", ("const", idx_addr, 0)))
        kb.ops.append(("valu", ("vbroadcast", idx_addr, idx_addr)))
        kb.ops.append(("load", ("const", val_addr, 101)))  # odd
        kb.ops.append(("valu", ("vbroadcast", val_addr, val_addr)))

        kb.ops.append(("valu", ("%", tmp1, val_addr, two)))
        kb.ops.append(("valu", ("==", tmp1, tmp1, zero)))
        kb.ops.append(("flow", ("vselect", tmp2, tmp1, one, two)))
        kb.ops.append(("valu", ("*", idx_addr, idx_addr, two)))
        kb.ops.append(("valu", ("+", idx_addr, idx_addr, tmp2)))

        kb.ops.append(("load", ("const", 200, 100)))
        kb.ops.append(("store", ("vstore", 200, idx_addr)))

        scratch, mem, cycles = compile_and_run(kb.ops)

        # idx=0, val odd -> 2*0 + 2 = 2
        for i in range(VLEN):
            self.assertEqual(mem[100 + i], 2)

        print(f"\nIndex update (odd): {cycles} cycles")

    def test_index_update_from_nonzero(self):
        """Index update starting from idx=3."""
        kb = KernelBuilder()

        zero = kb.scratch_const(0)
        one = kb.scratch_const(1)
        two = kb.scratch_const(2)

        idx_addr = kb.alloc_scratch("idx", VLEN)
        val_addr = kb.alloc_scratch("val", VLEN)
        tmp1 = kb.alloc_scratch("tmp1", VLEN)
        tmp2 = kb.alloc_scratch("tmp2", VLEN)

        kb.ops.append(("load", ("const", idx_addr, 3)))
        kb.ops.append(("valu", ("vbroadcast", idx_addr, idx_addr)))
        kb.ops.append(("load", ("const", val_addr, 100)))  # even
        kb.ops.append(("valu", ("vbroadcast", val_addr, val_addr)))

        kb.ops.append(("valu", ("%", tmp1, val_addr, two)))
        kb.ops.append(("valu", ("==", tmp1, tmp1, zero)))
        kb.ops.append(("flow", ("vselect", tmp2, tmp1, one, two)))
        kb.ops.append(("valu", ("*", idx_addr, idx_addr, two)))
        kb.ops.append(("valu", ("+", idx_addr, idx_addr, tmp2)))

        kb.ops.append(("load", ("const", 200, 100)))
        kb.ops.append(("store", ("vstore", 200, idx_addr)))

        scratch, mem, cycles = compile_and_run(kb.ops)

        # idx=3, val even -> 2*3 + 1 = 7
        for i in range(VLEN):
            self.assertEqual(mem[100 + i], 7)

        print(f"\nIndex update from idx=3: {cycles} cycles")


class TestMemoryAccess(unittest.TestCase):
    """Test compiler on memory access patterns."""

    def test_vload_single(self):
        """Single vload from memory."""
        kb = KernelBuilder()

        addr = kb.alloc_scratch("addr", 1)
        data = kb.alloc_scratch("data", VLEN)

        kb.ops.append(("load", ("const", addr, 100)))
        kb.ops.append(("load", ("vload", data, addr)))
        kb.ops.append(("load", ("const", addr, 200)))
        kb.ops.append(("store", ("vstore", addr, data)))

        mem = [0] * 300
        for i in range(VLEN):
            mem[100 + i] = 1000 + i

        scratch, mem, cycles = compile_and_run(kb.ops, mem=mem)

        for i in range(VLEN):
            self.assertEqual(mem[200 + i], 1000 + i)

        print(f"\nSingle vload: {cycles} cycles")

    def test_scatter_load(self):
        """Scatter load pattern (load from computed addresses)."""
        kb = KernelBuilder()

        base_addr = kb.alloc_scratch("base", 1)
        idx_addr = kb.alloc_scratch("idx", VLEN)
        addr_vec = kb.alloc_scratch("addr_vec", VLEN)
        data = kb.alloc_scratch("data", VLEN)

        # Load from mem[base + idx] for each lane
        kb.ops.append(("load", ("const", base_addr, 100)))
        kb.ops.append(("valu", ("vbroadcast", addr_vec, base_addr)))

        # idx = [0, 0, 0, ...] (all same for simplicity)
        kb.ops.append(("load", ("const", idx_addr, 0)))
        kb.ops.append(("valu", ("vbroadcast", idx_addr, idx_addr)))

        kb.ops.append(("valu", ("+", addr_vec, addr_vec, idx_addr)))

        # Scalar loads for each lane
        for i in range(VLEN):
            kb.ops.append(("load", ("load", data + i, addr_vec + i)))

        kb.ops.append(("load", ("const", base_addr, 200)))
        kb.ops.append(("store", ("vstore", base_addr, data)))

        mem = [0] * 300
        for i in range(VLEN):
            mem[100 + i] = 5000 + i

        scratch, mem, cycles = compile_and_run(kb.ops, mem=mem)

        # All lanes loaded from mem[100] = 5000
        for i in range(VLEN):
            self.assertEqual(mem[200 + i], 5000)

        print(f"\nScatter load: {cycles} cycles")


class TestSingleRound(unittest.TestCase):
    """Test compiler on single round of the algorithm."""

    def _run_single_round(self, forest_height: int, batch_size: int, seed: int = 42):
        """Run kernel with 1 round and return (cycles, correct)."""
        random.seed(seed)
        forest = Tree.generate(forest_height)
        inp = Input.generate(forest, batch_size, rounds=1)
        mem = build_mem_image(forest, inp)

        kb = KernelBuilder()
        kb.build_kernel(forest.height, len(forest.values), len(inp.indices), rounds=1)

        machine = Machine(mem, kb.instrs, kb.debug_info(), n_cores=1, trace=False)

        ref_mem = None
        for ref_mem in reference_kernel2(copy(mem), {}):
            pass

        machine.enable_pause = False
        machine.run()

        inp_values_p = ref_mem[6]
        actual = machine.mem[inp_values_p:inp_values_p + batch_size]
        expected = ref_mem[inp_values_p:inp_values_p + batch_size]

        return machine.cycle, actual == expected

    def test_single_round_tiny(self):
        """1 round, height=1, batch=8."""
        cycles, correct = self._run_single_round(forest_height=1, batch_size=VLEN)
        self.assertTrue(correct)
        print(f"\n1 round, h=1, b=8: {cycles} cycles")

    def test_single_round_small(self):
        """1 round, height=3, batch=8."""
        cycles, correct = self._run_single_round(forest_height=3, batch_size=VLEN)
        self.assertTrue(correct)
        print(f"\n1 round, h=3, b=8: {cycles} cycles")

    def test_single_round_medium(self):
        """1 round, height=5, batch=16."""
        cycles, correct = self._run_single_round(forest_height=5, batch_size=VLEN * 2)
        self.assertTrue(correct)
        print(f"\n1 round, h=5, b=16: {cycles} cycles")

    def test_single_round_large_batch(self):
        """1 round, height=3, batch=64."""
        cycles, correct = self._run_single_round(forest_height=3, batch_size=VLEN * 8)
        self.assertTrue(correct)
        print(f"\n1 round, h=3, b=64: {cycles} cycles")


class TestFewRounds(unittest.TestCase):
    """Test compiler on few rounds."""

    def _run_kernel(self, forest_height: int, rounds: int, batch_size: int, seed: int = 42):
        """Run kernel and return (cycles, correct)."""
        random.seed(seed)
        forest = Tree.generate(forest_height)
        inp = Input.generate(forest, batch_size, rounds)
        mem = build_mem_image(forest, inp)

        kb = KernelBuilder()
        kb.build_kernel(forest.height, len(forest.values), len(inp.indices), rounds)

        machine = Machine(mem, kb.instrs, kb.debug_info(), n_cores=1, trace=False)

        ref_mem = None
        for ref_mem in reference_kernel2(copy(mem), {}):
            pass

        machine.enable_pause = False
        machine.run()

        inp_values_p = ref_mem[6]
        actual = machine.mem[inp_values_p:inp_values_p + batch_size]
        expected = ref_mem[inp_values_p:inp_values_p + batch_size]

        return machine.cycle, actual == expected

    def test_2_rounds(self):
        """2 rounds, height=2, batch=8."""
        cycles, correct = self._run_kernel(forest_height=2, rounds=2, batch_size=VLEN)
        self.assertTrue(correct)
        print(f"\n2 rounds, h=2, b=8: {cycles} cycles")

    def test_4_rounds(self):
        """4 rounds, height=3, batch=8."""
        cycles, correct = self._run_kernel(forest_height=3, rounds=4, batch_size=VLEN)
        self.assertTrue(correct)
        print(f"\n4 rounds, h=3, b=8: {cycles} cycles")

    def test_8_rounds(self):
        """8 rounds, height=4, batch=16."""
        cycles, correct = self._run_kernel(forest_height=4, rounds=8, batch_size=VLEN * 2)
        self.assertTrue(correct)
        print(f"\n8 rounds, h=4, b=16: {cycles} cycles")


class TestWrapAround(unittest.TestCase):
    """Test compiler on wrap-around scenarios."""

    def _run_kernel(self, forest_height: int, rounds: int, batch_size: int, seed: int = 42):
        random.seed(seed)
        forest = Tree.generate(forest_height)
        inp = Input.generate(forest, batch_size, rounds)
        mem = build_mem_image(forest, inp)

        kb = KernelBuilder()
        kb.build_kernel(forest.height, len(forest.values), len(inp.indices), rounds)

        machine = Machine(mem, kb.instrs, kb.debug_info(), n_cores=1, trace=False)

        ref_mem = None
        for ref_mem in reference_kernel2(copy(mem), {}):
            pass

        machine.enable_pause = False
        machine.run()

        inp_values_p = ref_mem[6]
        actual = machine.mem[inp_values_p:inp_values_p + batch_size]
        expected = ref_mem[inp_values_p:inp_values_p + batch_size]

        return machine.cycle, actual == expected

    def test_wrap_at_height_2(self):
        """Wrap happens at round 2 for height=2."""
        # Wrap at round % (height+1) == height, so round 2 for height=2
        cycles, correct = self._run_kernel(forest_height=2, rounds=3, batch_size=VLEN)
        self.assertTrue(correct)
        print(f"\nWrap at h=2, r=3: {cycles} cycles")

    def test_wrap_at_height_3(self):
        """Wrap happens at round 3 for height=3."""
        cycles, correct = self._run_kernel(forest_height=3, rounds=4, batch_size=VLEN)
        self.assertTrue(correct)
        print(f"\nWrap at h=3, r=4: {cycles} cycles")

    def test_multiple_wraps(self):
        """Multiple wrap-arounds."""
        # height=2, rounds=7 -> wraps at rounds 2, 5
        cycles, correct = self._run_kernel(forest_height=2, rounds=7, batch_size=VLEN)
        self.assertTrue(correct)
        print(f"\nMultiple wraps h=2, r=7: {cycles} cycles")


class TestFullKernelSmall(unittest.TestCase):
    """Test full kernel on small inputs for quick iteration."""

    def _run_kernel(self, forest_height: int, rounds: int, batch_size: int, seed: int = 42):
        random.seed(seed)
        forest = Tree.generate(forest_height)
        inp = Input.generate(forest, batch_size, rounds)
        mem = build_mem_image(forest, inp)

        kb = KernelBuilder()
        kb.build_kernel(forest.height, len(forest.values), len(inp.indices), rounds)

        machine = Machine(mem, kb.instrs, kb.debug_info(), n_cores=1, trace=False)

        ref_mem = None
        for ref_mem in reference_kernel2(copy(mem), {}):
            pass

        machine.enable_pause = False
        machine.run()

        inp_values_p = ref_mem[6]
        actual = machine.mem[inp_values_p:inp_values_p + batch_size]
        expected = ref_mem[inp_values_p:inp_values_p + batch_size]

        return machine.cycle, actual == expected

    def test_tiny(self):
        """Tiny: h=1, r=1, b=8."""
        cycles, correct = self._run_kernel(1, 1, VLEN)
        self.assertTrue(correct)
        print(f"\nTiny (h=1,r=1,b=8): {cycles} cycles")

    def test_small(self):
        """Small: h=3, r=4, b=16."""
        cycles, correct = self._run_kernel(3, 4, VLEN * 2)
        self.assertTrue(correct)
        print(f"\nSmall (h=3,r=4,b=16): {cycles} cycles")

    def test_medium(self):
        """Medium: h=5, r=8, b=32."""
        cycles, correct = self._run_kernel(5, 8, VLEN * 4)
        self.assertTrue(correct)
        print(f"\nMedium (h=5,r=8,b=32): {cycles} cycles")

    def test_submission_scale(self):
        """Submission scale: h=10, r=16, b=256."""
        cycles, correct = self._run_kernel(10, 16, 256)
        self.assertTrue(correct)
        print(f"\nSubmission (h=10,r=16,b=256): {cycles} cycles")


class TestBatchSizes(unittest.TestCase):
    """Test compiler with different batch sizes."""

    def _run_kernel(self, batch_size: int, seed: int = 42):
        random.seed(seed)
        forest = Tree.generate(3)
        inp = Input.generate(forest, batch_size, rounds=4)
        mem = build_mem_image(forest, inp)

        kb = KernelBuilder()
        kb.build_kernel(forest.height, len(forest.values), len(inp.indices), rounds=4)

        machine = Machine(mem, kb.instrs, kb.debug_info(), n_cores=1, trace=False)

        ref_mem = None
        for ref_mem in reference_kernel2(copy(mem), {}):
            pass

        machine.enable_pause = False
        machine.run()

        inp_values_p = ref_mem[6]
        actual = machine.mem[inp_values_p:inp_values_p + batch_size]
        expected = ref_mem[inp_values_p:inp_values_p + batch_size]

        return machine.cycle, actual == expected

    def test_batch_8(self):
        """Batch size 8 (1 vector)."""
        cycles, correct = self._run_kernel(VLEN)
        self.assertTrue(correct)
        print(f"\nBatch 8: {cycles} cycles")

    def test_batch_16(self):
        """Batch size 16 (2 vectors)."""
        cycles, correct = self._run_kernel(VLEN * 2)
        self.assertTrue(correct)
        print(f"\nBatch 16: {cycles} cycles")

    def test_batch_32(self):
        """Batch size 32 (4 vectors)."""
        cycles, correct = self._run_kernel(VLEN * 4)
        self.assertTrue(correct)
        print(f"\nBatch 32: {cycles} cycles")

    def test_batch_64(self):
        """Batch size 64 (8 vectors)."""
        cycles, correct = self._run_kernel(VLEN * 8)
        self.assertTrue(correct)
        print(f"\nBatch 64: {cycles} cycles")


if __name__ == "__main__":
    unittest.main()
