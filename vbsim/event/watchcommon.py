"""Pieces of EdgeWatch's event model (watchflow.py; DESIGN.md, Section 10.3) that its behaviors
share: the timing, the setup of a sweep, the content of an IRM, a server's state, and the rule of
Section 3 of li2022edgewatch that counts honest results (Eq. 4)."""
from __future__ import annotations

import math
from dataclasses import dataclass

from vbsim.allocation import Allocation, server_items
from vbsim.bits import bits_of, mask_of, masks_by_label, transpose
from vbsim.bitslice import Counts, at_least, threshold_slices
from vbsim.edgewatch import conclusion_threshold
from vbsim.event.cpu import CpuCosts
from vbsim.event.vbcommon import DEFAULT_ITEM_BYTES
from vbsim.event.vbrun import split_group_a
from vbsim.replicas import ReplicaStates
from vbsim.roles import Roles


@dataclass(frozen=True)
class WatchTiming:
    """candidates: phi (20 in Section 5.1.4); wait: the deadline after a server's start (s, inf:
    none); delta: how long a server collects tickets (s); skew: start times U(0, skew)."""
    candidates: int = 20
    wait: float = math.inf
    delta: float = 0.0
    item_bytes: int = DEFAULT_ITEM_BYTES
    skew: float = 0.0

    def __post_init__(self) -> None:
        if self.candidates < 1 or not self.wait > 0 or not 0 <= self.delta < math.inf:
            raise ValueError(f"need candidates >= 1, wait > 0 and a finite delta >= 0, got {self}")
        if self.item_bytes < 0 or not 0 <= self.skew < math.inf:
            raise ValueError(f"need item_bytes >= 0 and a finite skew >= 0, got {self}")


def eq4_checks(alloc: Allocation) -> tuple[int, ...]:
    """Eq. 4 checks of each server in a sweep: sum_j (n_j - [it holds j]) (n_j - 1)."""
    sizes = [holders.bit_count() for holders in alloc.holders]
    total = sum(size * (size - 1) for size in sizes)
    return tuple(total - sum(sizes[j] - 1 for j in bits_of(held)) for held in server_items(alloc))


@dataclass(frozen=True)
class WatchSetup:
    """What every server knows: the allocation (held and shared items), the per-item thresholds
    ceil(2 n_j / 3) bit-sliced, the rewarded-bitmap bytes per item, the candidates and the leader;
    `bad` (corrupted items per server) drives the simulation only."""
    n: int
    m: int
    held: tuple[int, ...]
    bad: tuple[int, ...]
    shared: tuple[tuple[int, ...], ...]
    q: tuple[int, ...]
    reward_masks: tuple[tuple[int, int], ...]
    group_b: int
    candidates: frozenset[int]
    leader: int
    timing: WatchTiming
    costs: CpuCosts

    @property
    def q2n(self) -> int:
        return -(-2 * self.n // 3)

    def others(self, me: int) -> tuple[int, ...]:
        return tuple((me + k) % self.n for k in range(1, self.n))

    def sharing(self, me: int) -> int:
        return mask_of(k for k in range(self.n) if k != me and self.shared[me][k])

    def prepare(self, me: int) -> float:
        """Hash and sign each replica of `me`, once."""
        held = self.held[me].bit_count()
        return held * (self.timing.item_bytes * self.costs.hash_byte + self.costs.sign)


@dataclass(frozen=True)
class IrmBody:
    """An IRM's content: the items whose root the sender signed correctly, its true results per
    owner, and the owners it validated."""
    signed: int
    results: tuple[int, ...]
    covered: int


@dataclass(frozen=True)
class WatchState:
    """A server's state: its results per owner, the owners each IRM sender covered, the IRMs in;
    its integrity phase (true and false honest results on its items, open, valid and corrupt
    items); its block phase (the block's entries, votes as the leader); the leader keeps the IRMs."""
    results: tuple[int, ...]
    covers: tuple[int, ...]
    received: int
    prepared: bool = False
    responded: int = 0
    sent_irm: bool = False
    true: Counts = Counts(())
    false: Counts = Counts(())
    open: int = 0
    valid: int = 0
    corrupt: int = 0
    over: bool = False
    block: int | None = None
    confirmed: bool = False
    votes: tuple[int, int] = (0, 0)
    bodies: tuple[tuple[int, IrmBody], ...] = ()


def tally(s: WatchSetup, owner: int, sender: int, body: IrmBody, true: Counts, false: Counts) -> tuple[Counts, Counts]:
    """Add the honest results of `sender` on `owner`'s items: a result is honest iff it is true and
    Eq. 4 holds, or false and Eq. 4 fails; Eq. 4 holds iff both replicas are correct (corrupted
    replicas have distinct random roots) and the sender signed its correct root."""
    if not body.covered >> owner & 1 or sender == owner:
        return true, false
    items = s.held[owner] & s.held[sender]
    says = body.results[owner]
    eq4 = items & ~s.bad[owner] & body.signed
    return true.add(says & eq4), false.add(items & ~says & ~eq4)


def concluded(s: WatchSetup, bodies: tuple[tuple[int, IrmBody], ...]) -> tuple[int, int]:
    """(investigations concluded, bytes of their rewarded-validator bitmaps) in the leader's view; an
    owner nobody validated (a silent one) has none."""
    count = rewarded = 0
    for owner in range(s.n):
        true = false = Counts(())
        for sender, body in bodies:
            true, false = tally(s, owner, sender, body, true, false)
        done = at_least(true, s.q, s.held[owner]) | at_least(false, s.q, s.held[owner])
        count += done.bit_count()
        rewarded += sum(size * (done & mask).bit_count() for size, mask in s.reward_masks)
    return count, rewarded


def watch_setup(alloc: Allocation, roles: Roles, states: ReplicaStates, timing: WatchTiming, costs: CpuCosts,
                candidates: frozenset[int], leader: int) -> WatchSetup:
    """The setup of a sweep."""
    n = alloc.n
    held = server_items(alloc)
    shared = tuple(tuple((held[i] & held[k]).bit_count() if i != k else 0 for k in range(n)) for i in range(n))
    sizes = [holders.bit_count() for holders in alloc.holders]
    rewards = masks_by_label([-(-size // 8) for size in sizes])
    group_b = roles.honest & ~split_group_a(tuple(bits_of(roles.honest)))
    thresholds = threshold_slices([conclusion_threshold(size) for size in sizes])
    return WatchSetup(n, alloc.m, held, transpose(states.bad, n), shared, thresholds, tuple(rewards.items()),
                      group_b, candidates, leader, timing, costs)
