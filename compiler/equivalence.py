"""Equivalence class handling for symmetry breaking.

This module implements the core abstraction for eliminating redundant
permutation exploration in the B&B search.

Key Insight:
    Instructions with the same (depth, engine) tuple are interchangeable
    for scheduling purposes. Their relative ordering does not affect
    schedule length because:
    1. Same priority (same depth = same distance to sink)
    2. Same resource competition (same engine type)
    3. No dependencies between them (all are ready)

Classes:
    EquivalenceClass
        A frozen dataclass representing a group of interchangeable instructions.
        - depth: int - distance to sink in DAG
        - engine: str - engine type (alu, valu, load, store, flow)
        - members: frozenset[int] - instruction indices in this class

        Properties:
        - representative: int - canonical representative (lowest index)
        - size: int - number of instructions in class

        Static methods:
        - from_ready_set(ready, depths, engines) -> list[EquivalenceClass]
          Groups ready instructions into equivalence classes, sorted by priority.

    EquivalenceCache
        Precomputed class membership for O(r) equivalence class construction.
        Avoids recreating (depth, engine) lookups on every call.

Functions:
    schedule_class_canonically(eq_class, state, graph_info) -> list[tuple[int, int]]
        Schedule all members of a class in canonical order (by index).
        Returns (idx, cycle) pairs without modifying state.

Symmetry Breaking Strategy:
    Within each equivalence class, instructions are scheduled in canonical
    order (by index) WITHOUT branching. Branching only occurs when choosing
    between different equivalence classes.

    This reduces exploration from O(N!) to O(1) for N equivalent instructions.

Requirements addressed:
    1.1, 1.2, 1.3, 1.4 - Eliminate intra-class permutation exploration
    2.1, 2.2, 2.3, 2.4 - Simplify equivalence class handling
"""

from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict


@dataclass(frozen=True)
class EquivalenceClass:
    """A group of interchangeable instructions.

    Instructions in the same class have:
    - Same depth (distance to sink in DAG)
    - Same engine type
    - No dependencies between them (all are ready)

    Within a class, instructions are scheduled in canonical order
    (by index) without branching.
    """

    depth: int
    engine: str
    members: frozenset[int]  # Immutable for hashing

    @property
    def representative(self) -> int:
        """Canonical representative: lowest index."""
        return min(self.members)

    @property
    def size(self) -> int:
        """Number of instructions in this class."""
        return len(self.members)

    @staticmethod
    def from_ready_set(
        ready: set[int],
        depths: list[int],
        engines: list[str],
    ) -> list[EquivalenceClass]:
        """Group ready instructions into equivalence classes.

        Args:
            ready: Set of instruction indices that are ready to schedule.
            depths: List where depths[i] is the depth of instruction i.
            engines: List where engines[i] is the engine type of instruction i.

        Returns:
            List of EquivalenceClass objects sorted by priority:
            1. Highest depth first (critical path priority)
            2. Engine name for deterministic tie-breaking
        """
        if not ready:
            return []

        # Group by (depth, engine)
        groups: dict[tuple[int, str], set[int]] = {}
        for idx in ready:
            key = (depths[idx], engines[idx])
            if key not in groups:
                groups[key] = set()
            groups[key].add(idx)

        # Create EquivalenceClass objects
        classes = [
            EquivalenceClass(depth=d, engine=e, members=frozenset(m))
            for (d, e), m in groups.items()
        ]

        # Sort by priority: highest depth first, then engine name for determinism
        classes.sort(key=lambda c: (-c.depth, c.engine))

        return classes


class EquivalenceCache:
    """Precomputed class membership for efficient equivalence class construction.

    This cache precomputes the (depth, engine) key for each instruction once,
    avoiding repeated lookups during search. The get_classes() method is O(r)
    where r is the size of the ready set, compared to the original O(r log r)
    due to sorting.

    Usage:
        cache = EquivalenceCache(depths, engines)
        classes = cache.get_classes(ready_set)
    """

    def __init__(self, depths: list[int], engines: list[str]):
        """Initialize cache with precomputed class keys.

        Args:
            depths: List where depths[i] is the depth of instruction i.
            engines: List where engines[i] is the engine type of instruction i.
        """
        # Precompute (depth, engine) key for each instruction
        self.class_key: list[tuple[int, str]] = [
            (depths[i], engines[i]) for i in range(len(depths))
        ]

        # Precompute all unique keys sorted by priority for consistent ordering
        unique_keys = set(self.class_key)
        # Sort: highest depth first, then engine name
        self.sorted_keys: list[tuple[int, str]] = sorted(
            unique_keys, key=lambda k: (-k[0], k[1])
        )
        # Map key to its priority index for O(1) lookup
        self.key_priority: dict[tuple[int, str], int] = {
            k: i for i, k in enumerate(self.sorted_keys)
        }

    def get_classes(self, ready: set[int]) -> list[EquivalenceClass]:
        """Build equivalence classes from ready set using precomputed keys.

        This is O(r) where r = len(ready), plus O(c log c) for sorting
        where c = number of distinct classes (typically small, ≤ 5 engines × depths).

        Args:
            ready: Set of instruction indices that are ready to schedule.

        Returns:
            List of EquivalenceClass objects sorted by priority.
        """
        if not ready:
            return []

        # Group by precomputed key - O(r)
        groups: dict[tuple[int, str], set[int]] = defaultdict(set)
        for idx in ready:
            key = self.class_key[idx]
            groups[key].add(idx)

        # Create classes sorted by precomputed priority - O(c log c)
        classes = [
            EquivalenceClass(depth=k[0], engine=k[1], members=frozenset(members))
            for k, members in sorted(groups.items(), key=lambda x: self.key_priority[x[0]])
        ]

        return classes
