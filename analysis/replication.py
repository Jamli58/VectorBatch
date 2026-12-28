"""python3 -m analysis.replication: Table IV and the replication numbers of Sections VI-A to VI-C, exactly.

Levels of Corollary 2 for an item with n_j holders, f_j of them Byzantine: (i) f_j < ceil(2 n_j / 3),
(ii) f_j < floor(n_j / 3) + 1, (iii) the item is regular, f_j < ceil(n_j / 3).
"""
from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass
from math import fsum

from vbsim.allocation import with_floor, zipf_replication
from vbsim.exact import expected_not_regular, hypergeom, p_viol
from vbsim.tally import q_item

LOG = logging.getLogger("analysis.replication")
M, TARGET = 400, 0.01
SIZES, PERCENTAGES = (60, 100, 200, 500, 1000), (10, 15, 20, 25)
ZIPF_N, ZIPF_F, ZIPF_BUDGET, FLOORS = 60, 9, 8000, (20, 28)
Probability = Callable[[int, int, int], float]


@dataclass(frozen=True)
class FloorCost:
    floor: int
    extra: int
    expected: float


@dataclass(frozen=True)
class FloorCosts:
    uniform: float
    zipf: float
    below_ten: int
    floors: tuple[FloorCost, ...]


def aware_threshold(level: int, f: int) -> int:
    """Proposition 1: the fewest holders that keep an item at the level (1, 2, 3) against every set of f >= 1."""
    if f < 1 or level not in (1, 2, 3):
        raise ValueError(f"need f >= 1 and a level 1, 2 or 3, got f = {f}, level {level}")
    return {1: 3 * f // 2 + 1, 2: 3 * f, 3: 3 * f + 1}[level]


def below_level_i(n: int, f: int, r: int) -> float:
    """Probability that an item with r holders is below level (i) when the f are chosen independently."""
    return fsum(hypergeom(n, f, r, i) for i in range(q_item(r), min(f, r) + 1))


def required_r(n: int, f: int, m: int, target: float, p_viol: Probability = p_viol) -> int:
    """The smallest uniform r that leaves at most `target` of the m items expected beyond the level."""
    found = next((r for r in range(1, n + 1) if m * p_viol(n, f, r) <= target), None)
    if found is None:
        raise ValueError(f"no r <= {n} reaches {target} expected items for f = {f}")
    return found


def byzantine_count(n: int, percent: int) -> int:
    """The Byzantine ratios of Table IV give whole numbers of validators at every n of the table."""
    if n * percent % 100:
        raise ValueError(f"{percent}% of {n} validators is not a whole number")
    return n * percent // 100


def required_table() -> dict[int, tuple[tuple[int, int], ...]]:
    """Table IV: per n, (percentage of Byzantine validators, smallest r)."""
    return {n: tuple((p, required_r(n, byzantine_count(n, p), M, TARGET)) for p in PERCENTAGES) for n in SIZES}


def percent(r: int, n: int) -> int:
    """r / n in percent, rounded half up."""
    return (200 * r + n) // (2 * n)


def max_level_i_replication() -> int:
    return max(required_r(n, byzantine_count(n, p), M, TARGET, below_level_i) for n in SIZES for p in PERCENTAGES)


def floor_costs() -> FloorCosts:
    """Section VI-C: Zipf-1 demand with a budget of 8000 replicas, and the floors r_min = 20 and 28."""
    reps = zipf_replication(ZIPF_N, M, ZIPF_BUDGET, 1.0)
    raised = tuple((floor, with_floor(reps, floor, ZIPF_N)) for floor in FLOORS)
    return FloorCosts(expected_not_regular(ZIPF_N, ZIPF_F, (ZIPF_BUDGET // M,) * M),
                      expected_not_regular(ZIPF_N, ZIPF_F, reps), sum(r < 10 for r in reps),
                      tuple(FloorCost(floor, sum(up) - sum(reps), expected_not_regular(ZIPF_N, ZIPF_F, up))
                            for floor, up in raised))


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    LOG.info("Table IV: smallest r with at most %s expected items not regular, M = %d", TARGET, M)
    LOG.info("%5s %s", "n", " ".join(f"{p:>10d}%" for p in PERCENTAGES))
    for n, row in required_table().items():
        LOG.info("%5d %s", n, " ".join(f"{r:>5d} ({percent(r, n):2d}%)" for _, r in row))
    LOG.info("level (i) needs at most r = %d in every cell", max_level_i_replication())
    LOG.info("n = 22, f = 7, r = 10: level (i) needs %d and level (iii) %d holders if the adversary knows the "
             "allocation; otherwise P(not regular) = %.3f, P(below level (i)) = %.1e", aware_threshold(1, 7),
             aware_threshold(3, 7), p_viol(22, 7, 10), below_level_i(22, 7, 10))
    costs = floor_costs()
    LOG.info("n = 60, f = 9, 8000 replicas: uniform r = 20 leaves %.1f items not regular, Zipf-1 %.1f, with %d items "
             "below 10 holders", costs.uniform, costs.zipf, costs.below_ten)
    for cost in costs.floors:
        LOG.info("floor r_min = %d: %d more replicas (%.0f%%), %.1f items not regular", cost.floor, cost.extra,
                 100 * cost.extra / ZIPF_BUDGET, cost.expected)
    return 0


if __name__ == "__main__":
    sys.exit(main())
