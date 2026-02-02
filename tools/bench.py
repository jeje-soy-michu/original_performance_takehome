#!/usr/bin/env python3
"""Simple benchmark script for comparing CPython vs PyPy compilation time."""
import sys
import time

def main():
    interpreter = "PyPy" if hasattr(sys, 'pypy_version_info') else "CPython"
    print(f"Running compilation benchmark with {interpreter}...")

    # Import and setup
    from perf_takehome import KernelBuilder
    from compiler.ssa import SSAConverter
    from compiler.scheduler import build_dep_graph, eliminate_dead_code
    from compiler.incremental_batch import IncrementalBatchScheduler

    # Build the kernel (this is fast)
    kb = KernelBuilder()
    kb.scratch = {'inp_indices_p': 0, 'inp_values_p': 1, 'forest_values_p': 2, 'n_nodes': 3}
    kb.scratch_ptr = 100
    kb.build_kernel(forest_height=10, n_nodes=2047, rounds=16, batch_size=256)
    ops = kb.ops

    # Time the compilation (SSA + scheduling)
    start = time.perf_counter()

    ir_nodes = SSAConverter().convert(ops)
    dep_nodes = build_dep_graph(ir_nodes)
    dep_nodes = eliminate_dead_code(dep_nodes)

    scheduler = IncrementalBatchScheduler(dep_nodes)
    bundles = scheduler.schedule(debug=False)

    elapsed = time.perf_counter() - start

    print(f"Compiled {len(ops)} ops -> {len(bundles)} cycles")
    print(f"\n{interpreter} Compilation Time: {elapsed:.2f}s")

if __name__ == "__main__":
    main()
