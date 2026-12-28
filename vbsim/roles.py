"""Byzantine and corrupted validators (fault model of Section VII-A of the paper).

Two disjoint sets: f Byzantine validators, chosen independently of the allocation
(`oblivious`) or by the local search of Section VI-A (`aware`), and c corrupted validators,
which follow the protocol but hold corrupted replicas, chosen uniformly among the others.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from vbsim.allocation import Allocation
from vbsim.bits import full_mask, mask_of
from vbsim.search import best_byzantine_set, not_regular_count

__all__ = ["Roles", "aware", "not_regular_count", "oblivious"]


@dataclass(frozen=True)
class Roles:
    n: int
    byzantine: int
    corrupted: int

    def __post_init__(self) -> None:
        limit = 1 << self.n
        if self.n < 1 or not (0 <= self.byzantine < limit and 0 <= self.corrupted < limit):
            raise ValueError(f"role masks must name validators 0..{self.n - 1}")
        if self.byzantine & self.corrupted:
            raise ValueError("Byzantine and corrupted validators must be disjoint")
        if 3 * self.f + 1 > self.n:
            raise ValueError(f"n = {self.n} tolerates at most {(self.n - 1) // 3} Byzantine validators, got {self.f}")

    @property
    def f(self) -> int:
        return self.byzantine.bit_count()

    @property
    def c(self) -> int:
        return self.corrupted.bit_count()

    @property
    def honest(self) -> int:
        return full_mask(self.n) ^ self.byzantine


def _check_sizes(n: int, f: int, c: int) -> None:
    if f < 0 or c < 0 or f + c > n:
        raise ValueError(f"cannot draw {f} Byzantine and {c} corrupted validators out of {n}")


def oblivious(rng: random.Random, n: int, f: int, c: int) -> Roles:
    _check_sizes(n, f, c)
    chosen = rng.sample(range(n), f + c)
    return Roles(n, mask_of(chosen[:f]), mask_of(chosen[f:]))


def aware(rng: random.Random, alloc: Allocation, f: int, c: int, restarts: int = 4) -> Roles:
    _check_sizes(alloc.n, f, c)
    byzantine = best_byzantine_set(rng, alloc, f, restarts)
    others = [v for v in range(alloc.n) if not byzantine >> v & 1]
    return Roles(alloc.n, byzantine, mask_of(rng.sample(others, c)))
