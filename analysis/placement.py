"""python3 -m analysis.placement: independent against load-balanced placement (Section VI-B and Section S-III).

2000 tasks per case with n = 60, M = 400, r = 40 and f = 15 or 18 Byzantine validators drawn uniformly:
the mean number of items that are not regular and the share of tasks without any, against
Proposition 2. Balanced placement gives each item to the r least-loaded validators, ties at random.
"""
from __future__ import annotations

import logging
import random
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import fmean

from vbsim.bits import mask_of
from vbsim.exact import p_viol
from vbsim.tally import regular

LOG = logging.getLogger("analysis.placement")
N, M, R, FS, TASKS, SEED = 60, 400, 40, (15, 18), 2000, 20261205


@dataclass(frozen=True)
class Result:
    placement: str
    f: int
    mean: float
    all_regular: float
    expected: float
    expected_all: float


def independent(rng: random.Random, n: int, r: int, m: int) -> tuple[int, ...]:
    return tuple(mask_of(rng.sample(range(n), r)) for _ in range(m))


def balanced(rng: random.Random, n: int, r: int, m: int) -> tuple[int, ...]:
    loads, holders = (0,) * n, []
    for _ in range(m):
        chosen = frozenset(sorted(range(n), key=lambda v: (loads[v], rng.random()))[:r])
        loads = tuple(load + (v in chosen) for v, load in enumerate(loads))
        holders.append(mask_of(chosen))
    return tuple(holders)


PLACEMENTS: dict[str, Callable[[random.Random, int, int, int], tuple[int, ...]]] = {
    "independent": independent, "balanced": balanced}


def not_regular_items(holders: Sequence[int], byzantine: int) -> int:
    return sum(not regular(h.bit_count(), (h & byzantine).bit_count()) for h in holders)


def placement_check(rng: random.Random, placement: str, f: int, tasks: int = TASKS) -> Result:
    place = PLACEMENTS[placement]
    counts = tuple(not_regular_items(place(rng, N, R, M), mask_of(rng.sample(range(N), f))) for _ in range(tasks))
    p = p_viol(N, f, R)
    return Result(placement, f, fmean(counts), sum(c == 0 for c in counts) / tasks, M * p, (1 - p) ** M)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    rng = random.Random(SEED)
    for f in FS:
        for name in PLACEMENTS:
            r = placement_check(rng, name, f)
            LOG.info("f = %d, %-11s: %6.2f items not regular per task (exact %.2f), all regular in %.4f of the tasks "
                     "(independent placement: %.4f)", f, name, r.mean, r.expected, r.all_regular, r.expected_all)
    return 0


if __name__ == "__main__":
    sys.exit(main())
