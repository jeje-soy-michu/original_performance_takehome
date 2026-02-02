#!/usr/bin/env python3
"""Schedule analysis and debugging tools.

Provides heatmaps and statistics for understanding scheduler behavior.
"""

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ScheduleStats:
    """Statistics about a schedule."""
    total_cycles: int
    total_ops: int
    ops_by_engine: dict[str, int]
    utilization_by_engine: dict[str, float]
    cycles_by_engine: dict[str, list[int]]  # ops per cycle
    bottleneck_engine: str
    idle_cycles: dict[str, int]


def analyze_schedule(bundles: list[dict]) -> ScheduleStats:
    """Analyze a schedule and compute statistics."""
    ops_by_engine: dict[str, int] = defaultdict(int)
    cycles_by_engine: dict[str, list[int]] = defaultdict(list)
    
    slot_limits = {"alu": 12, "valu": 6, "load": 2, "store": 2, "flow": 1}
    
    for bundle in bundles:
        for engine, ops in bundle.items():
            count = len(ops)
            ops_by_engine[engine] += count
            cycles_by_engine[engine].append(count)
    
    # Pad to same length
    n_cycles = len(bundles)
    for engine in slot_limits:
        while len(cycles_by_engine[engine]) < n_cycles:
            cycles_by_engine[engine].append(0)
    
    # Compute utilization
    utilization = {}
    idle_cycles = {}
    for engine, limit in slot_limits.items():
        total_slots = n_cycles * limit
        used_slots = ops_by_engine[engine]
        utilization[engine] = used_slots / total_slots if total_slots > 0 else 0
        idle_cycles[engine] = sum(1 for c in cycles_by_engine[engine] if c == 0)
    
    # Find bottleneck (highest utilization)
    bottleneck = max(utilization.keys(), key=lambda e: utilization[e])
    
    return ScheduleStats(
        total_cycles=n_cycles,
        total_ops=sum(ops_by_engine.values()),
        ops_by_engine=dict(ops_by_engine),
        utilization_by_engine=utilization,
        cycles_by_engine=dict(cycles_by_engine),
        bottleneck_engine=bottleneck,
        idle_cycles=idle_cycles,
    )


def print_schedule_report(stats: ScheduleStats) -> None:
    """Print a human-readable schedule report."""
    print(f"\n{'='*60}")
    print(f"SCHEDULE ANALYSIS REPORT")
    print(f"{'='*60}")
    print(f"Total cycles: {stats.total_cycles}")
    print(f"Total operations: {stats.total_ops}")
    print(f"Bottleneck: {stats.bottleneck_engine}")
    
    print(f"\n{'Engine':<10} {'Ops':>8} {'Util%':>8} {'Idle':>8}")
    print("-" * 40)
    for engine in ["load", "valu", "alu", "flow", "store"]:
        ops = stats.ops_by_engine.get(engine, 0)
        util = stats.utilization_by_engine.get(engine, 0) * 100
        idle = stats.idle_cycles.get(engine, 0)
        print(f"{engine:<10} {ops:>8} {util:>7.1f}% {idle:>8}")
    
    print(f"\n{'='*60}\n")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    
    # Demo: analyze current schedule
    from compiler import compile
    from perf_takehome import KernelBuilder
    
    kb = KernelBuilder()
    kb.build_kernel(forest_height=10, rounds=16, batch_size=256, n_nodes=2047)
    bundles = compile(kb.ops)
    
    stats = analyze_schedule(bundles)
    print_schedule_report(stats)
