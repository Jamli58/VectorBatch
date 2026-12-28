"""The hull-greedy allocation of Section VI-C (Eq. optimization and Proposition 3).

Minimize sum_j w_j P_viol(n_j) subject to sum_j n_j <= B and L_j <= n_j <= n. Item j starts at L_j and
moves along the vertices of the lower convex hull of (r, P_viol(r)), L_j <= r <= n; the greedy always
makes the move with the largest risk reduction per replica and skips moves above the remaining budget.
"""
from __future__ import annotations

import heapq
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from math import fsum

from vbsim.exact import p_viol


@dataclass(frozen=True)
class Problem:
    n: int
    f: int
    weights: tuple[float, ...]
    lower: tuple[int, ...]
    budget: int

    def __post_init__(self) -> None:
        if not self.weights or len(self.weights) != len(self.lower):
            raise ValueError(f"need one lower bound per weight, got {len(self.weights)} and {len(self.lower)}")
        if min(self.weights) <= 0:
            raise ValueError("every weight must be positive")
        if not all(1 <= low <= self.n for low in self.lower):
            raise ValueError(f"every lower bound must lie in 1..{self.n}")
        if sum(self.lower) > self.budget:
            raise ValueError(f"the lower bounds need {sum(self.lower)} replicas, over the budget {self.budget}")


@dataclass(frozen=True)
class Skip:
    """The first skipped move: its risk reduction and cost, the replicas left, the risk before it."""
    gain: float
    cost: int
    left: int
    before: float

    @property
    def slack(self) -> float:
        """The gap that Proposition 3 allows, below the gain of the skipped move."""
        return self.gain * self.left / self.cost


@dataclass(frozen=True)
class Allocated:
    reps: tuple[int, ...]
    risk: float
    skip: Skip | None

    @property
    def lower_bound(self) -> float:
        """W*, the optimum of the fractional relaxation, a lower bound on every allocation's risk."""
        return self.risk if self.skip is None else self.skip.before - self.skip.slack


@lru_cache(maxsize=None)
def _risk(n: int, f: int, r: int) -> float:
    return p_viol(n, f, r)


@lru_cache(maxsize=None)
def hull(n: int, f: int, low: int) -> tuple[int, ...]:
    """Vertices of the lower convex hull of (r, P_viol(r)), low <= r <= n, without collinear points."""
    points: tuple[int, ...] = ()
    for r in range(low, n + 1):
        while len(points) >= 2:
            a, b = points[-2:]
            to_b, to_r = _risk(n, f, b) - _risk(n, f, a), _risk(n, f, r) - _risk(n, f, a)
            if to_b * (r - a) < to_r * (b - a):
                break
            points = points[:-1]
        points += (r,)
    return points


def weighted_risk(p: Problem, reps: Sequence[int]) -> float:
    return fsum(w * _risk(p.n, p.f, r) for w, r in zip(p.weights, reps, strict=True))


def _move(p: Problem, j: int, level: int) -> tuple[float, int]:
    """(risk reduction, cost) of moving item j from vertex `level` to the next; (0, 1) if there is none."""
    vertices = hull(p.n, p.f, p.lower[j])
    if level + 1 >= len(vertices):
        return 0.0, 1
    a, b = vertices[level], vertices[level + 1]
    return p.weights[j] * (_risk(p.n, p.f, a) - _risk(p.n, p.f, b)), b - a


def _entry(p: Problem, j: int, level: int) -> tuple[float, int]:
    gain, cost = _move(p, j, level)
    return -gain / cost, j


def greedy(p: Problem) -> Allocated:
    """The greedy allocation; moves that reduce no risk are never made."""
    left, current, skip = p.budget - sum(p.lower), weighted_risk(p, p.lower), None
    levels = [0] * len(p.lower)
    heap = [entry for entry in (_entry(p, j, 0) for j in range(len(levels))) if entry[0] < 0]
    heapq.heapify(heap)
    while heap:
        _, j = heapq.heappop(heap)
        gain, cost = _move(p, j, levels[j])
        if cost > left:
            skip = skip or Skip(gain, cost, left, current)
            continue
        left, current, levels[j] = left - cost, current - gain, levels[j] + 1
        following = _entry(p, j, levels[j])
        if following[0] < 0:
            heapq.heappush(heap, following)
    reps = tuple(hull(p.n, p.f, low)[level] for low, level in zip(p.lower, levels))
    return Allocated(reps, weighted_risk(p, reps), skip)
