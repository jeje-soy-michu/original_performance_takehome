"""
# Anthropic's Original Performance Engineering Take-home (Release version)

Copyright Anthropic PBC 2026. Permission is granted to modify and use, but not
to publish or redistribute your solutions so it's hard to find spoilers.

# Task

- Optimize the kernel (in KernelBuilder.build_kernel) as much as possible in the
  available time, as measured by test_kernel_cycles on a frozen separate copy
  of the simulator.

Validate your results using `python tests/submission_tests.py` without modifying
anything in the tests/ folder.

We recommend you look through problem.py next.
"""

from collections import defaultdict
import random
import unittest

from compiler import IRCompiler
from problem import (
    Engine,
    DebugInfo,
    SLOT_LIMITS,
    VLEN,
    N_CORES,
    SCRATCH_SIZE,
    Machine,
    Tree,
    Input,
    HASH_STAGES,
    reference_kernel,
    build_mem_image,
    reference_kernel2,
)


class KernelBuilder:
    def __init__(self):
        self.ops = []
        self.instrs = []
        self.scratch = {}
        self.scratch_debug = {}
        self.scratch_ptr = 0
        self.const_map = {}

    def debug_info(self):
        return DebugInfo(scratch_map=self.scratch_debug)

    def alloc_scratch(self, name=None, length=1):
        addr = self.scratch_ptr
        if name is not None:
            self.scratch[name] = addr
            self.scratch_debug[addr] = (name, length)
        self.scratch_ptr += length
        assert self.scratch_ptr <= SCRATCH_SIZE, "Out of scratch space"
        return addr

    def scratch_const(self, val, name=None):
        if val not in self.const_map:
            addr = self.alloc_scratch(name, length=VLEN)
            self.ops.append(("load", ("const", addr, val)))
            self.const_map[val] = addr

            self.ops.append(("valu", ("vbroadcast", addr, addr)))

        return self.const_map[val]

    def build_hash(self, val_hash_addr, tmp1, tmp2):
        slots = []

        for op1, val1, op2, op3, val3 in HASH_STAGES:
            # Optimization: For stages where op2="+" and op3="<<":
            # (val + const1) + (val << shift) = val * (1 + 2^shift) + const1
            # This can be done with a single multiply_add instruction
            if op2 == "+" and op3 == "<<":
                multiplier = 1 + (1 << val3)
                slots.append(("valu", ("multiply_add", val_hash_addr, val_hash_addr,
                              self.scratch_const(multiplier), self.scratch_const(val1))))
            else:
                # Original 3-op sequence for XOR stages
                slots.append(("valu", (op1, tmp1, val_hash_addr, self.scratch_const(val1))))
                slots.append(("valu", (op3, tmp2, val_hash_addr, self.scratch_const(val3))))
                slots.append(("valu", (op2, val_hash_addr, tmp1, tmp2)))

        return slots

    def build_kernel(
        self, forest_height: int, n_nodes: int, batch_size: int, rounds: int
    ):
        """
        Like reference_kernel2 but building actual instructions.
        Scalar implementation using only scalar ALU and load/store.
        """
        zero_const = self.scratch_const(0)
        one_const = self.scratch_const(1)
        two_const = self.scratch_const(2)
        tmp1 = self.alloc_scratch("tmp1", length=VLEN)
        tmp2 = self.alloc_scratch("tmp2", length=VLEN)
        tmp3 = self.alloc_scratch("tmp3", length=VLEN)
        # Scratch space addresses
        init_vars = [
            "rounds",
            "n_nodes",
            "batch_size",
            "forest_height",
            "forest_values_p",
            "inp_indices_p",
            "inp_values_p",
        ]
        for v in init_vars:
            self.alloc_scratch(v, 1)
        self.ops.append(("load", ("vload", self.scratch["rounds"], zero_const)))

        vlen_const = self.scratch_const(VLEN)
        body = []  # array of slots

        # Scalar scratch registers
        tmp_idx = self.alloc_scratch("tmp_idx", length=VLEN)
        tmp_val = self.alloc_scratch("tmp_val", length=VLEN)
        tmp_node_val = self.alloc_scratch("tmp_node_val", length=VLEN)

        vec_forest_values_p = self.alloc_scratch("vec_forest_values_p", length=VLEN)
        self.ops.append(("valu", ("vbroadcast", vec_forest_values_p, self.scratch["forest_values_p"])))

        vec_n_nodes = self.alloc_scratch("vec_n_nodes", length=VLEN)
        self.ops.append(("valu", ("vbroadcast", vec_n_nodes, self.scratch["n_nodes"])))

        # Preload forest_values[0..7] as vectors (broadcast once at start)
        # This trades scratch space for VALU cycles in the loop
        preload_base = self.alloc_scratch("preload_base", length=VLEN)
        self.ops.append(("load", ("vload", preload_base, self.scratch["forest_values_p"])))

        # Pre-broadcast values 0, 1, 2 for rounds 0 and 1
        preload_vec_0 = self.alloc_scratch("preload_vec_0", length=VLEN)
        preload_vec_1 = self.alloc_scratch("preload_vec_1", length=VLEN)
        preload_vec_2 = self.alloc_scratch("preload_vec_2", length=VLEN)
        self.ops.append(("valu", ("vbroadcast", preload_vec_0, preload_base + 0)))
        self.ops.append(("valu", ("vbroadcast", preload_vec_1, preload_base + 1)))
        self.ops.append(("valu", ("vbroadcast", preload_vec_2, preload_base + 2)))

        # Pre-broadcast values 3, 4, 5, 6 for round 2
        preload_vec_3 = self.alloc_scratch("preload_vec_3", length=VLEN)
        preload_vec_4 = self.alloc_scratch("preload_vec_4", length=VLEN)
        preload_vec_5 = self.alloc_scratch("preload_vec_5", length=VLEN)
        preload_vec_6 = self.alloc_scratch("preload_vec_6", length=VLEN)
        self.ops.append(("valu", ("vbroadcast", preload_vec_3, preload_base + 3)))
        self.ops.append(("valu", ("vbroadcast", preload_vec_4, preload_base + 4)))
        self.ops.append(("valu", ("vbroadcast", preload_vec_5, preload_base + 5)))
        self.ops.append(("valu", ("vbroadcast", preload_vec_6, preload_base + 6)))

        for i in range(batch_size // VLEN):
            batch_i = self.scratch_const(i * VLEN)
            # idx = mem[inp_indices_p + i]
            body.append(("alu", ("+", tmp_idx, self.scratch["inp_indices_p"], batch_i)))
            body.append(("load", ("vload", tmp_idx, tmp_idx)))
            # val = mem[inp_values_p + i]
            body.append(("alu", ("+", tmp_val, self.scratch["inp_values_p"], batch_i)))
            body.append(("load", ("vload", tmp_val, tmp_val)))
            for round in range(rounds):
                # Compute effective round (accounting for wrap-around)
                effective_round = round % (forest_height + 1)

                if effective_round == 0:
                    # Round 0: All indices are 0, use pre-broadcast vector
                    body.append(("valu", ("+", tmp_node_val, preload_vec_0, zero_const)))
                elif effective_round == 1:
                    # Round 1: Indices can only be 1 or 2
                    # Use pre-broadcast vectors with vselect
                    # When idx=1: idx&1=1 (nonzero) -> pick a (value[1])
                    # When idx=2: idx&1=0 -> pick b (value[2])
                    body.append(("valu", ("&", tmp2, tmp_idx, one_const)))  # tmp2 = idx & 1
                    body.append(("flow", ("vselect", tmp_node_val, tmp2, preload_vec_1, preload_vec_2)))
                elif effective_round == 2:
                    # Round 2: Indices can only be 3, 4, 5, or 6
                    # Tree: 3,4 are children of 1; 5,6 are children of 2
                    # idx & 1 selects within pair: 3 vs 4 (1 vs 0), 5 vs 6 (1 vs 0)
                    # (idx - 3) & 2 selects which pair: 0 for {3,4}, 2 for {5,6}
                    body.append(("valu", ("&", tmp2, tmp_idx, one_const)))  # tmp2 = idx & 1
                    body.append(("flow", ("vselect", tmp_node_val, tmp2, preload_vec_3, preload_vec_4)))  # 3 or 4
                    body.append(("flow", ("vselect", tmp3, tmp2, preload_vec_5, preload_vec_6)))  # 5 or 6
                    body.append(("valu", ("+", tmp2, tmp_idx, self.scratch_const(-3 & 0xFFFFFFFF))))  # tmp2 = idx - 3
                    body.append(("valu", ("&", tmp2, tmp2, two_const)))  # tmp2 = (idx - 3) & 2
                    body.append(("flow", ("vselect", tmp_node_val, tmp2, tmp3, tmp_node_val)))  # final
                else:
                    # Other rounds: Use scatter-gather
                    body.append(
                        ("valu", ("+", tmp_node_val, vec_forest_values_p, tmp_idx))
                    )
                    for j in range(VLEN):
                        body.append(("load", ("load", tmp_node_val + j, tmp_node_val + j)))
                # val = myhash(val ^ node_val)
                body.append(("valu", ("^", tmp_val, tmp_val, tmp_node_val)))
                body.extend(self.build_hash(tmp_val, tmp1, tmp2))
                # idx = 2*idx + (1 if val % 2 == 0 else 2)
                # Rewritten as: idx = 2*idx + 1 + (val & 1)
                body.append(("valu", ("&", tmp1, tmp_val, one_const)))  # tmp1 = val & 1
                body.append(("valu", ("multiply_add", tmp_idx, tmp_idx, two_const, one_const)))  # tmp_idx = 2*idx + 1
                body.append(("valu", ("+", tmp_idx, tmp_idx, tmp1)))  # tmp_idx = tmp_idx + (val & 1)

                # Optimization: we know at compile time when wrapping happens!
                # At round R, we're at level (R % (forest_height + 1))
                # Wrapping only happens when we're at leaves (level == forest_height)
                if round % (forest_height + 1) == forest_height:
                    # idx = 0 if idx >= n_nodes else idx
                    body.append(("valu", ("+", tmp_idx, zero_const, zero_const)))
            # mem[inp_indices_p + i] = idx
            body.append(("alu", ("+", tmp1, self.scratch["inp_values_p"], batch_i)))
            body.append(("store", ("vstore", tmp1, tmp_val)))
            # mem[inp_values_p + i] = val
            body.append(("alu", ("+", tmp1, self.scratch["inp_indices_p"], batch_i)))
            body.append(("store", ("vstore", tmp1, tmp_idx)))

        self.ops.extend(body)
        self.instrs = IRCompiler.compile(self.ops)
        # Required to match with the yield in reference_kernel2
        self.instrs[0]["flow"] = [("pause",)]
        self.instrs[-1]["flow"] = [("pause",)]

BASELINE = 147734

def do_kernel_test(
    forest_height: int,
    rounds: int,
    batch_size: int,
    seed: int = 123,
    trace: bool = False,
    prints: bool = False,
):
    print(f"{forest_height=}, {rounds=}, {batch_size=}")
    random.seed(seed)
    forest = Tree.generate(forest_height)
    inp = Input.generate(forest, batch_size, rounds)
    mem = build_mem_image(forest, inp)

    kb = KernelBuilder()
    kb.build_kernel(forest.height, len(forest.values), len(inp.indices), rounds)
    # print(kb.instrs)

    value_trace = {}
    machine = Machine(
        mem,
        kb.instrs,
        kb.debug_info(),
        n_cores=N_CORES,
        value_trace=value_trace,
        trace=trace,
    )
    machine.prints = prints
    for i, ref_mem in enumerate(reference_kernel2(mem, value_trace)):
        machine.run()
        inp_values_p = ref_mem[6]
        if prints:
            print(machine.mem[inp_values_p : inp_values_p + len(inp.values)])
            print(ref_mem[inp_values_p : inp_values_p + len(inp.values)])
        assert (
            machine.mem[inp_values_p : inp_values_p + len(inp.values)]
            == ref_mem[inp_values_p : inp_values_p + len(inp.values)]
        ), f"Incorrect result on round {i}"
        inp_indices_p = ref_mem[5]
        if prints:
            print(machine.mem[inp_indices_p : inp_indices_p + len(inp.indices)])
            print(ref_mem[inp_indices_p : inp_indices_p + len(inp.indices)])
        # Updating these in memory isn't required, but you can enable this check for debugging
        # assert machine.mem[inp_indices_p:inp_indices_p+len(inp.indices)] == ref_mem[inp_indices_p:inp_indices_p+len(inp.indices)]

    print("CYCLES: ", machine.cycle)
    print("Speedup over baseline: ", BASELINE / machine.cycle)
    return machine.cycle


class Tests(unittest.TestCase):
    def test_ref_kernels(self):
        """
        Test the reference kernels against each other
        """
        random.seed(123)
        for i in range(10):
            f = Tree.generate(4)
            inp = Input.generate(f, 10, 6)
            mem = build_mem_image(f, inp)
            reference_kernel(f, inp)
            for _ in reference_kernel2(mem, {}):
                pass
            assert inp.indices == mem[mem[5] : mem[5] + len(inp.indices)]
            assert inp.values == mem[mem[6] : mem[6] + len(inp.values)]

    def test_kernel_trace(self):
        # Full-scale example for performance testing
        do_kernel_test(10, 16, 256, trace=True, prints=False)

    # Passing this test is not required for submission, see submission_tests.py for the actual correctness test
    # You can uncomment this if you think it might help you debug
    # def test_kernel_correctness(self):
    #     for batch in range(1, 3):
    #         for forest_height in range(3):
    #             do_kernel_test(
    #                 forest_height + 2, forest_height + 4, batch * 16 * VLEN * N_CORES
    #             )

    def test_kernel_cycles(self):
        do_kernel_test(10, 16, 256)


# To run all the tests:
#    python perf_takehome.py
# To run a specific test:
#    python perf_takehome.py Tests.test_kernel_cycles
# To view a hot-reloading trace of all the instructions:  **Recommended debug loop**
# NOTE: The trace hot-reloading only works in Chrome. In the worst case if things aren't working, drag trace.json onto https://ui.perfetto.dev/
#    python perf_takehome.py Tests.test_kernel_trace
# Then run `python watch_trace.py` in another tab, it'll open a browser tab, then click "Open Perfetto"
# You can then keep that open and re-run the test to see a new trace.

# To run the proper checks to see which thresholds you pass:
#    python tests/submission_tests.py

if __name__ == "__main__":
    unittest.main()
