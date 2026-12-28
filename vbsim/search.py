"""Allocation-aware choice of the Byzantine set (Section VI-A of the paper).

Hill climbing by single swaps on a smoothed count of the items that are not regular,
for items with different replication factors:
item j is not regular once it has t_j = ceil(n_j / 3) Byzantine holders, and it contributes
weight(f_j, t_j) = 1 if f_j >= t_j, else 0.25^(t_j - f_j), so that items close to the
threshold attract the search.
"""
from __future__ import annotations

import logging
import random

from vbsim.allocation import Allocation, server_items
from vbsim.bits import bits_of, mask_of, masks_by_label
from vbsim.tally import regular

LOG = logging.getLogger(__name__)
_EPS = 1e-9
_MAX_SWAPS_PER_VALIDATOR = 20
Levels = dict[int, tuple[int, ...]]


def not_regular_count(alloc: Allocation, byzantine: int) -> int:
    return sum(not regular(h.bit_count(), (h & byzantine).bit_count()) for h in alloc.holders)


def weight(x: int, t: int) -> float:
    return 1.0 if x >= t else 0.25 ** (t - x)


def _levels(alloc: Allocation, byzantine: int, t_of: tuple[int, ...], f: int) -> Levels:
    """For each threshold t, the masks of the items with that threshold and f_j = 0..f."""
    labels = [(t, (h & byzantine).bit_count()) for t, h in zip(t_of, alloc.holders)]
    by_label = masks_by_label(labels)
    return {t: tuple(by_label.get((t, x), 0) for x in range(f + 1)) for t in set(t_of)}


def _swap_gain(levels: Levels, gain: int, loss: int, f: int) -> float:
    total = 0.0
    for t, level in levels.items():
        for x in range(f):
            total += (gain & level[x]).bit_count() * (weight(x + 1, t) - weight(x, t))
        for x in range(1, f + 1):
            total += (loss & level[x]).bit_count() * (weight(x - 1, t) - weight(x, t))
    return total


def climb(alloc: Allocation, items_of: tuple[int, ...], start: frozenset[int]) -> int:
    """Swap one Byzantine validator for an honest one while the smoothed count improves."""
    t_of = tuple(-(-h.bit_count() // 3) for h in alloc.holders)
    current, f = start, len(start)
    for _ in range(_MAX_SWAPS_PER_VALIDATOR * alloc.n):
        levels = _levels(alloc, mask_of(current), t_of, f)
        best = max(
            ((_swap_gain(levels, items_of[w] & ~items_of[u], items_of[u] & ~items_of[w], f), u, w)
             for u in sorted(current) for w in range(alloc.n) if w not in current),
            default=(0.0, -1, -1),
        )
        if best[0] <= _EPS:
            return mask_of(current)
        current = (current - {best[1]}) | {best[2]}
    LOG.warning("local search stopped after %d swaps without converging", _MAX_SWAPS_PER_VALIDATOR * alloc.n)
    return mask_of(current)


def _start(rng: random.Random, alloc: Allocation, f: int) -> frozenset[int]:
    """f holders of a random item, topped up with random validators if it has fewer holders."""
    holders = list(bits_of(alloc.holders[rng.randrange(alloc.m)]))
    if f <= len(holders):
        return frozenset(rng.sample(holders, f))
    others = [v for v in range(alloc.n) if v not in set(holders)]
    return frozenset(holders + rng.sample(others, f - len(holders)))


def best_byzantine_set(rng: random.Random, alloc: Allocation, f: int, restarts: int) -> int:
    if restarts < 1:
        raise ValueError(f"the search needs at least one restart, got {restarts}")
    if not 0 <= f <= alloc.n:
        raise ValueError(f"cannot choose {f} of {alloc.n} validators")
    if f == 0:
        return 0
    items_of = server_items(alloc)
    masks = [climb(alloc, items_of, _start(rng, alloc, f)) for _ in range(restarts)]
    return max(masks, key=lambda mask: (not_regular_count(alloc, mask), -mask))
