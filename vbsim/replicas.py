"""States of the replicas: for each item, the mask of holders whose replica is corrupted.

`independent`: each replica on a corrupted validator is corrupted with probability eta (the
corruption density), each replica on a Byzantine validator with probability eta_byz (used
only to score self-reports, which no self-check can certify).
`correlated`: targeted corruption (B3) of chosen items on a fraction rho of their honest
holders, e.g. after an incomplete update.
"""
from __future__ import annotations

import random
from collections.abc import Iterable
from dataclasses import dataclass

from vbsim.allocation import Allocation
from vbsim.bits import bits_of, mask_of
from vbsim.roles import Roles


@dataclass(frozen=True)
class ReplicaStates:
    bad: tuple[int, ...]


def _check_probability(name: str, p: float) -> None:
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1], got {p}")


def _draw(rng: random.Random, candidates: int, p: float) -> int:
    if p == 0.0 or candidates == 0:
        return 0
    if p == 1.0:
        return candidates
    return mask_of(v for v in bits_of(candidates) if rng.random() < p)


def independent(rng: random.Random, alloc: Allocation, roles: Roles, eta: float,
                eta_byz: float = 1.0) -> ReplicaStates:
    _check_probability("eta", eta)
    _check_probability("eta_byz", eta_byz)
    if roles.n != alloc.n:
        raise ValueError(f"roles for {roles.n} validators do not fit an allocation over {alloc.n}")
    return ReplicaStates(tuple(
        _draw(rng, h & roles.corrupted, eta) | _draw(rng, h & roles.byzantine, eta_byz)
        for h in alloc.holders
    ))


def correlated(rng: random.Random, alloc: Allocation, roles: Roles, base: ReplicaStates,
               targets: Iterable[int], rho: float) -> ReplicaStates:
    _check_probability("rho", rho)
    chosen = frozenset(targets)
    outside = sorted(j for j in chosen if not 0 <= j < alloc.m)
    if outside:
        raise ValueError(f"target items {outside} are not in 0..{alloc.m - 1}")
    if len(base.bad) != alloc.m:
        raise ValueError(f"base states cover {len(base.bad)} items, the allocation {alloc.m}")
    return ReplicaStates(tuple(
        bad | _draw(rng, h & roles.honest, rho) if j in chosen else bad
        for j, (h, bad) in enumerate(zip(alloc.holders, base.bad))
    ))
