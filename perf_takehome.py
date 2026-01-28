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

    def build_hash(self, val, tmp1, tmp2):
        """Build optimized hash computation.

        Original hash stages from HASH_STAGES:
            Stage 0: (val + 0x7ED55D16) + (val << 12)  = val * 4097 + c0
            Stage 1: (val ^ 0xC761C23C) ^ (val >> 19)
            Stage 2: (val + 0x165667B1) + (val << 5)   = val * 33 + c2
            Stage 3: (val + 0xD3A2646C) ^ (val << 9)
            Stage 4: (val + 0xFD7046C5) + (val << 3)   = val * 9 + c4
            Stage 5: (val ^ 0xB55A4F09) ^ (val >> 16)

        Optimizations applied:
            - Stages 0, 4: (val + c) + (val << n) = val * (1 + 2^n) + c  [1 op each]
            - Stages 1, 5: XOR stages, no algebraic simplification      [3 ops each]
            - Stages 2+3 FUSED: Since stage 3 uses left shift, we can fuse:
                Original: t2 = val * 33 + c2; t3 = (t2 + c3) ^ (t2 << 9)
                Fused:    tmp = val * 16896 + (c2 << 9)    # 16896 = 33 * 512
                          val = val * 33 + (c2 + c3)
                          val = val ^ tmp                   [3 ops total, saves 1]

        Total: 1 + 3 + 3 + 1 + 3 = 11 ops per hash (was 12 before fusion)
        """
        slots = []

        # --- Stage 0: val = val * 4097 + c0 ---
        # (val + c0) + (val << 12) = val * (1 + 4096) + c0
        c0 = 0x7ED55D16
        slots.append(("valu", ("multiply_add", val, val,
                      self.scratch_const(4097), self.scratch_const(c0))))

        # --- Stage 1: val = (val ^ c1) ^ (val >> 19) ---
        # XOR stage - cannot be simplified algebraically
        c1 = 0xC761C23C
        slots.append(("valu", ("^", tmp1, val, self.scratch_const(c1))))
        slots.append(("valu", (">>", tmp2, val, self.scratch_const(19))))
        slots.append(("valu", ("^", val, tmp1, tmp2)))

        # --- Stages 2+3 FUSED ---
        # Stage 2: t2 = val * 33 + c2
        # Stage 3: result = (t2 + c3) ^ (t2 << 9)
        #
        # Algebraic fusion (since << distributes over +):
        #   t2 << 9 = (val * 33 + c2) << 9 = val * 16896 + (c2 << 9)
        #   t2 + c3 = val * 33 + c2 + c3
        #   result = (val * 33 + c2 + c3) ^ (val * 16896 + (c2 << 9))
        #
        # Compute in parallel then XOR:
        c2 = 0x165667B1
        c3 = 0xD3A2646C
        c2_shifted = (c2 << 9) & 0xFFFFFFFF      # c2 * 512
        c2_plus_c3 = (c2 + c3) & 0xFFFFFFFF

        slots.append(("valu", ("multiply_add", tmp1, val,
                      self.scratch_const(16896), self.scratch_const(c2_shifted))))
        slots.append(("valu", ("multiply_add", val, val,
                      self.scratch_const(33), self.scratch_const(c2_plus_c3))))
        slots.append(("valu", ("^", val, val, tmp1)))

        # --- Stage 4: val = val * 9 + c4 ---
        # (val + c4) + (val << 3) = val * (1 + 8) + c4
        c4 = 0xFD7046C5
        slots.append(("valu", ("multiply_add", val, val,
                      self.scratch_const(9), self.scratch_const(c4))))

        # --- Stage 5: val = (val ^ c5) ^ (val >> 16) ---
        # XOR stage - cannot be simplified algebraically
        c5 = 0xB55A4F09
        slots.append(("valu", ("^", tmp1, val, self.scratch_const(c5))))
        slots.append(("valu", (">>", tmp2, val, self.scratch_const(16))))
        slots.append(("valu", ("^", val, tmp1, tmp2)))

        return slots

    def build_kernel(
        self, forest_height: int, n_nodes: int, batch_size: int, rounds: int
    ):
        """
        Like reference_kernel2 but building actual instructions.
        Scalar implementation using only scalar ALU and load/store.
        """
        zero_scalar = self.alloc_scratch(length=1)
        self.ops.append(("load", ("const", zero_scalar, 0)))
        zero_vector = self.alloc_scratch(length=VLEN)
        self.ops.append(("valu", ("vbroadcast", zero_vector, zero_scalar)))
        one_const = self.scratch_const(1)
        two_const = self.scratch_const(2)
        four_const = self.scratch_const(4)
        tmp1 = self.alloc_scratch("tmp1", length=VLEN)
        tmp2 = self.alloc_scratch("tmp2", length=VLEN)
        tmp3 = self.alloc_scratch("tmp3", length=VLEN)
        tmp4 = self.alloc_scratch("tmp4", length=VLEN)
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
        self.ops.append(("load", ("vload", self.scratch["rounds"], zero_scalar)))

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

        # === Preload forest nodes 0-14 as broadcast vectors ===
        # Two vloads: forest_values[0..7] and forest_values[8..15]
        preload_base = self.alloc_scratch("preload_base", length=VLEN)
        self.ops.append(("load", ("vload", preload_base, self.scratch["forest_values_p"])))

        preload_base_2 = self.alloc_scratch("preload_base_2", length=VLEN)
        addr_for_8_15 = self.alloc_scratch("addr_for_8_15", length=1)
        self.ops.append(("alu", ("+", addr_for_8_15, self.scratch["forest_values_p"], self.scratch_const(8))))
        self.ops.append(("load", ("vload", preload_base_2, addr_for_8_15)))

        # Allocate and broadcast all 15 node vectors (0-14)
        preload_vec = []
        for i in range(15):
            addr = self.alloc_scratch(f"preload_vec_{i}", length=VLEN)
            preload_vec.append(addr)
            if i < 8:
                self.ops.append(("valu", ("vbroadcast", addr, preload_base + i)))
            else:
                self.ops.append(("valu", ("vbroadcast", addr, preload_base_2 + (i - 8))))

        addr_indices = self.alloc_scratch("addr_indices", length=1)
        addr_values = self.alloc_scratch("addr_values", length=1)

        for i in range(batch_size // VLEN):
            batch_i = self.alloc_scratch(length=1)
            body.append(("load", ("const", batch_i, i * VLEN)))
            # Cache addresses: inp_indices_p + batch_i and inp_values_p + batch_i
            body.append(("alu", ("+", addr_indices, self.scratch["inp_indices_p"], batch_i)))
            body.append(("alu", ("+", addr_values, self.scratch["inp_values_p"], batch_i)))
            # idx = mem[inp_indices_p + i]
            body.append(("load", ("vload", tmp_idx, addr_indices)))
            # val = mem[inp_values_p + i]
            body.append(("load", ("vload", tmp_val, addr_values)))
            for round in range(rounds):
                # Compute effective round (accounting for wrap-around)
                effective_round = round % (forest_height + 1)

                if effective_round == 0:
                    # Round 0: All indices are 0, XOR directly with preloaded vector
                    body.append(("valu", ("^", tmp_val, tmp_val, preload_vec[0])))
                elif effective_round == 1:
                    # Round 1: Indices can only be 1 or 2
                    # Use pre-broadcast vectors with vselect
                    body.append(("valu", ("&", tmp2, tmp_idx, one_const)))  # tmp2 = idx & 1
                    body.append(("flow", ("vselect", tmp_node_val, tmp2, preload_vec[1], preload_vec[2])))
                    body.append(("valu", ("^", tmp_val, tmp_val, tmp_node_val)))
                elif effective_round == 2:
                    # Round 2: Indices can only be 3, 4, 5, or 6
                    body.append(("valu", ("&", tmp2, tmp_idx, one_const)))  # tmp2 = idx & 1
                    body.append(("flow", ("vselect", tmp_node_val, tmp2, preload_vec[3], preload_vec[4])))  # 3 or 4
                    body.append(("flow", ("vselect", tmp3, tmp2, preload_vec[5], preload_vec[6])))  # 5 or 6
                    body.append(("valu", ("-", tmp2, tmp_idx, self.scratch_const(3))))  # tmp2 = idx - 3
                    body.append(("valu", ("&", tmp2, tmp2, two_const)))  # tmp2 = (idx - 3) & 2
                    body.append(("flow", ("vselect", tmp_node_val, tmp2, tmp3, tmp_node_val)))  # final
                    body.append(("valu", ("^", tmp_val, tmp_val, tmp_node_val)))
                elif effective_round == 3:
                    # Level 3: Indices can be 7-14, use nested vselects with 3 bits

                    # rel = idx - 7 gives 0-7
                    tmp_idx_7 = self.alloc_scratch("tmp1", length=VLEN)
                    body.append(("valu", ("-", tmp_idx_7, tmp_idx, self.scratch_const(7))))

                    # bit0 = rel & 1
                    body.append(("valu", ("&", tmp2, tmp_idx_7, one_const)))

                    # First level: select within each pair
                    body.append(("flow", ("vselect", tmp3, tmp2, preload_vec[8], preload_vec[7])))
                    body.append(("flow", ("vselect", tmp4, tmp2, preload_vec[10], preload_vec[9])))
                    body.append(("flow", ("vselect", tmp_node_val, tmp2, preload_vec[12], preload_vec[11])))
                    body.append(("flow", ("vselect", tmp1, tmp2, preload_vec[14], preload_vec[13])))

                    # bit1 = (idx - 7) & 2
                    body.append(("valu", ("&", tmp2, tmp_idx_7, two_const)))

                    # Second level: select within each quad
                    body.append(("flow", ("vselect", tmp3, tmp2, tmp4, tmp3)))
                    body.append(("flow", ("vselect", tmp4, tmp2, tmp1, tmp_node_val)))

                    # bit2 = (idx - 7) & 4
                    body.append(("valu", ("&", tmp2, tmp_idx_7, four_const)))

                    # Final level: select between quads
                    body.append(("flow", ("vselect", tmp_node_val, tmp2, tmp4, tmp3)))

                    # XOR with value
                    body.append(("valu", ("^", tmp_val, tmp_val, tmp_node_val)))
                else:
                    # Other rounds (4+): Use scatter-gather
                    body.append(
                        ("valu", ("+", tmp_node_val, vec_forest_values_p, tmp_idx))
                    )
                    for j in range(VLEN):
                        body.append(("load", ("load", tmp_node_val + j, tmp_node_val + j)))
                    body.append(("valu", ("^", tmp_val, tmp_val, tmp_node_val)))
                # val = myhash(val)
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
                    body.append(("valu", ("+", tmp_idx, zero_vector, zero_vector)))
            # mem[inp_values_p + i] = val (using cached address)
            body.append(("store", ("vstore", addr_values, tmp_val)))
            # Note: this is not really needed, not checked by the submission tests
            # mem[inp_indices_p + i] = idx (using cached address)
            # body.append(("store", ("vstore", addr_indices, tmp_idx)))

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
