"""Per-item reputations of one server, as levels: (value, item mask) pairs with distinct values,
disjoint non-empty masks, sorted by value.

EdgeBatch keeps reputations in multiples of 0.5 between 0 and 10, so a server has at most 21
levels, and every sum here is exact in floating point: the port reproduces the original's
numbers bit for bit (with other constants, sums could differ in the last bit). An item without
an entry takes a default, as `data_reputation.get(d, default)` does in the original: 1.0 in the
selection and the objective, 0 in the assignment.
"""
from __future__ import annotations

from collections.abc import Iterable

from vbsim.bits import bits_of

Levels = tuple[tuple[float, int], ...]


def _normalize(pairs: Iterable[tuple[float, int]]) -> Levels:
    merged: dict[float, int] = {}
    for value, mask in pairs:
        if mask < 0:
            raise ValueError(f"an item mask must be non-negative, got {mask}")
        if mask:
            merged[value] = merged.get(value, 0) | mask
    return tuple(sorted(merged.items()))


def initial_levels(items: int, value: float) -> Levels:
    return _normalize(((value, items),))


def levels_from_values(pairs: Iterable[tuple[int, float]]) -> Levels:
    """Levels from (item, reputation) pairs."""
    return _normalize((value, 1 << item) for item, value in pairs)


def values_of(levels: Levels) -> dict[int, float]:
    return {item: value for value, mask in levels for item in bits_of(mask)}


def value_of(levels: Levels, item: int, default: float) -> float:
    for value, mask in levels:
        if mask >> item & 1:
            return value
    return default


def lookup_sum(levels: Levels, items: int, default: float) -> float:
    """Sum of the reputations of the given items."""
    total, seen = 0.0, 0
    for value, mask in levels:
        hit = items & mask
        total += value * hit.bit_count()
        seen |= hit
    return total + default * (items & ~seen).bit_count()


def restricted(levels: Levels, items: int, default: float) -> Levels:
    """The levels of the given items only, items without an entry at the default."""
    seen = 0
    pairs = []
    for value, mask in levels:
        hit = items & mask
        pairs.append((value, hit))
        seen |= hit
    pairs.append((default, items & ~seen))
    return _normalize(pairs)


def _clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


def adjust(levels: Levels, items: int, delta: float, low: float, high: float, default: float) -> Levels:
    """Adds delta to the reputation of each given item, clamped to [low, high]; an item without an
    entry starts from the default."""
    if not items:
        return levels
    seen = 0
    pairs = []
    for value, mask in levels:
        hit = mask & items
        pairs.append((value, mask & ~items))
        pairs.append((_clamp(value + delta, low, high), hit))
        seen |= hit
    pairs.append((_clamp(default + delta, low, high), items & ~seen))
    return _normalize(pairs)
