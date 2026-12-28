"""Allocations of items to validators (Section II-A of the paper).

The holders of item j form a bitmask over validators. `uniform` is the placement of the
experiments (r distinct holders per item, uniformly at random); `zipf_replication` is the
demand-driven replication of Section VI-C.
"""
from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

from vbsim.bits import mask_of, transpose

_BISECTION_STEPS = 100


@dataclass(frozen=True)
class Allocation:
    n: int
    holders: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError(f"an allocation needs at least one validator, got n = {self.n}")
        if not self.holders:
            raise ValueError("an allocation needs at least one item")
        limit = 1 << self.n
        bad = next((j for j, h in enumerate(self.holders) if not 0 < h < limit), None)
        if bad is not None:
            raise ValueError(f"item {bad}: the holder set must be non-empty and within 0..{self.n - 1}")

    @property
    def m(self) -> int:
        return len(self.holders)


def _check_replication(n: int, r: int) -> None:
    if not 1 <= r <= n:
        raise ValueError(f"a replication factor must lie in 1..{n}, got {r}")


def uniform(rng: random.Random, n: int, m: int, r: int) -> Allocation:
    if m < 1:
        raise ValueError(f"the dataset needs at least one item, got M = {m}")
    _check_replication(n, r)
    return Allocation(n, tuple(mask_of(rng.sample(range(n), r)) for _ in range(m)))


def with_replication(rng: random.Random, n: int, reps: Sequence[int]) -> Allocation:
    if not reps:
        raise ValueError("the dataset needs at least one item")
    for r in reps:
        _check_replication(n, r)
    return Allocation(n, tuple(mask_of(rng.sample(range(n), r)) for r in reps))


def zipf_replication(n: int, m: int, budget: int, s: float) -> tuple[int, ...]:
    """r_j proportional to the Zipf popularity 1/(j+1)^s, rounded and kept in 1..n, within budget."""
    if n < 1 or m < 1:
        raise ValueError(f"need n >= 1 and M >= 1, got n = {n}, M = {m}")
    if budget < m:
        raise ValueError(f"a budget of {budget} replicas cannot give each of {m} items a holder")
    if s < 0:
        raise ValueError(f"the Zipf exponent must be non-negative, got {s}")
    popularity = [1 / (j + 1) ** s for j in range(m)]
    lo, hi = 0.0, float(budget) * 10
    for _ in range(_BISECTION_STEPS):
        mid = (lo + hi) / 2
        total = sum(min(n, max(1, round(mid * p))) for p in popularity)
        lo, hi = (mid, hi) if total < budget else (lo, mid)
    reps = tuple(min(n, max(1, round(lo * p))) for p in popularity)
    if sum(reps) > budget:
        raise ValueError(f"the fitted replication uses {sum(reps)} replicas, over the budget {budget}")
    return reps


def with_floor(reps: Sequence[int], floor: int, n: int) -> tuple[int, ...]:
    """Raise every replication factor to at least r_min = floor (verification replicas)."""
    if not 0 <= floor <= n:
        raise ValueError(f"a floor must lie in 0..{n}, got {floor}")
    return tuple(max(r, floor) for r in reps)


def server_items(alloc: Allocation) -> tuple[int, ...]:
    """For each validator, the bitmask over items of S_i."""
    return transpose(alloc.holders, alloc.n)
