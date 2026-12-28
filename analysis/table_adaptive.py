"""python3 -m analysis.table_adaptive: Table V and the numbers of the text around it (Section VI-C).

n = 60 validators, M = 400 items, a budget of mean_replicas * M replicas; 40 critical items have weight
10, the others weight 1. Uniform gives every item mean_replicas holders; Adaptive is the hull-greedy
allocation with L_j = 1; Adaptive* sets L_j = 3f + 1 for the critical items. Computed exactly.
"""
from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from math import fsum

from analysis.greedy import Allocated, Problem, greedy, weighted_risk
from vbsim.exact import p_viol

LOG = logging.getLogger("analysis.table_adaptive")
N, M, CRITICAL, WEIGHT = 60, 400, 40, 10.0
ROWS = ((9, 40), (9, 20), (12, 30), (15, 40))


@dataclass(frozen=True)
class Row:
    f: int
    mean_replicas: int
    uniform: float
    adaptive: Allocated
    floored: Allocated


def instance(f: int, mean_replicas: int, critical_floor: bool, weighted: bool = True) -> Problem:
    critical = tuple(j < CRITICAL for j in range(M))
    weights = tuple(WEIGHT if weighted and c else 1.0 for c in critical)
    lower = tuple(3 * f + 1 if critical_floor and c else 1 for c in critical)
    return Problem(N, f, weights, lower, mean_replicas * M)


def table_row(f: int, mean_replicas: int) -> Row:
    problem = instance(f, mean_replicas, critical_floor=False)
    return Row(f, mean_replicas, weighted_risk(problem, (mean_replicas,) * M), greedy(problem),
               greedy(instance(f, mean_replicas, critical_floor=True)))


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    LOG.info("Table V: expected weighted items that are not regular\n%3s %5s %8s %9s %10s", "f", "mean", "Uniform",
             "Adaptive", "Adaptive*")
    for f, mean_replicas in ROWS:
        row = table_row(f, mean_replicas)
        LOG.info("%3d %5d %8.2f %9.2f %10.2f   factors: Adaptive %s, Adaptive* %s; W* = %.4f", f, mean_replicas,
                 row.uniform, row.adaptive.risk, row.floored.risk, sorted(set(row.adaptive.reps)),
                 sorted(set(row.floored.reps)), row.adaptive.lower_bound)
    equal = greedy(instance(9, 20, critical_floor=False, weighted=False))
    LOG.info("equal weights, f = 9, mean 20: factors %s, expected items not regular %.2f -> %.2f",
             sorted(set(equal.reps)), M * p_viol(N, 9, 20), equal.risk)
    high = table_row(15, 40)
    LOG.info("f = 15, mean 40: critical items get %s replicas, expected items not regular %.2f -> %.2f",
             sorted(set(high.adaptive.reps[:CRITICAL])), M * p_viol(N, 15, 40),
             fsum(p_viol(N, 15, r) for r in high.adaptive.reps))
    return 0


if __name__ == "__main__":
    sys.exit(main())
