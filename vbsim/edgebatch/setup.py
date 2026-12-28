"""EdgeBatch's own placement and corruption model (GenRanData.py of its authors' public code)."""
from __future__ import annotations

import random

from vbsim.allocation import Allocation, server_items
from vbsim.bits import bits_of
from vbsim.replicas import ReplicaStates, independent
from vbsim.roles import Roles


def _set(rows: list[bytearray], item: int, server: int) -> None:
    rows[item][server >> 3] |= 1 << (server & 7)


def edgebatch_allocation(rng: random.Random, n: int, m: int, low: float = 0.4, high: float = 0.7) -> Allocation:
    """Each server caches a uniformly random set of randint(int(low M), int(high M)) items, at least
    one, as create_directories does. vbsim needs a holder for every item, so an item that no server
    drew goes to one server chosen uniformly at random (at n = 60 the chance that some item of
    M = 10^5 has no holder is below 1e-8)."""
    if n < 1 or m < 1 or not 0.0 <= low <= high <= 1.0:
        raise ValueError(f"need n, M >= 1 and 0 <= low <= high <= 1, got {n}, {m}, {low}, {high}")
    rows = [bytearray((n + 7) // 8) for _ in range(m)]
    for server in range(n):
        size = max(1, rng.randint(int(m * low), int(m * high)))
        for item in rng.sample(range(m), size):
            _set(rows, item, server)
    for item, row in enumerate(rows):
        if not any(row):
            _set(rows, item, rng.randrange(n))
    return Allocation(n, tuple(int.from_bytes(bytes(row), "little") for row in rows))


def fixed_fraction_states(rng: random.Random, alloc: Allocation, roles: Roles, fraction: float,
                          eta_byz: float) -> ReplicaStates:
    """Each corrupted server has exactly max(1, int(fraction |S_i|)) corrupted replicas, chosen
    uniformly (GenRanData, corrupted_data_ratio); replicas of Byzantine servers are corrupted
    independently with probability eta_byz, as in replicas.independent."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"the fraction must lie in [0, 1], got {fraction}")
    rows = [bytearray((alloc.n + 7) // 8) for _ in range(alloc.m)]
    holdings = server_items(alloc)
    for server in bits_of(roles.corrupted):
        items = list(bits_of(holdings[server]))
        if items:
            for item in rng.sample(items, max(1, int(fraction * len(items)))):
                _set(rows, item, server)
    byzantine = independent(rng, alloc, roles, 0.0, eta_byz)
    return ReplicaStates(tuple(int.from_bytes(bytes(row), "little") | extra
                               for row, extra in zip(rows, byzantine.bad)))
