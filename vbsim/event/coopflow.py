"""Event model of CooperEDI (li2021cooperative: Li et al., IEEE TIFS 16, 2021) over every item at
once; DESIGN.md, Section 10.2. The vote level (cooperedi.py) gives the verdicts when Byzantine
messages arrive first; this module adds when each verdict comes, what it costs, and the bytes sent.

Nodes 0..n-1 are the servers, one per host. The messages are unsigned, as in the paper (a 47-byte
header: type, TaskID, length and the sender as a 2-byte index), and batched per pair of servers
(processes for different data "can be carried out individually or as a whole", end of Section II-A):
  GTREQ  Ground-truth Request (Pseudocode 1, lines 1-8): a bitmap over the items the two servers
         share, marking those requested, and the requester's digest of each (32 B);
  GTRES  Ground-truth Response (lines 9-15): one bit per requested item, equal or not;
  DIM    Data Inspection Message (Pseudocode 2, lines 1-16): a bitmap over the shared items marking
         those the sender manages, an isCorrupted bit per marked item, and the sender's digest of
         each item marked corrupted.
A server starts after U(0, t1) (Phase 1: t1 = 0.2 s in Section IV-A), on top of its clock's offset
U(0, skew), and requests every item it has no verdict on. It manages an item once ceil((n_j + 1)/2)
replicas equal its own, its own included (Pseudocode 1, lines 16-29), and gives the item up, taking
its replica as corrupted (line 26), once that count is out of reach. vbsim's choice: at a deadline
`wait` after its requests, the items still open are given up (a crashed or silent server never
answers; the paper decides on the set of answers received). Once every item it requested is managed
or given up, a manager sends each holder of its items one DIM, isCorrupted false where the holder
answered equal, else (also where its answer has not come yet) true with the digest (Pseudocode 2,
lines 6-13). The first DIM on an item gives its holder the verdict (valid if not marked, else its
digest against the sender's: localization) and cancels its own determination of the item (Section
III-B); its own determination gives the verdict when it comes first. Repair (Phase 4) is not
simulated.

Costs: each server hashes each of its replicas once, when it first needs the digests (the pseudocode
hashes for every request; caching is to CooperEDI's advantage), and spends `entry` seconds per item
entry of a message it writes or reads. Byzantine servers: `truthful` runs the honest code on its own
replicas, `silent` sends nothing, and `promote`, `demote` and `split` send their DIMs at time 0 to
every other holder of their items (cooperedi.py) and answer every request with 'equal' (promote),
'not equal' (demote), or by the requester's group (split).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace

from vbsim.allocation import Allocation, server_items
from vbsim.bits import bits_of, transpose
from vbsim.bitslice import Counts, at_least, threshold_slices
from vbsim.cooperedi import ACTIVE, manager_threshold
from vbsim.encoding import HEADER_FIELDS, INDEX_BYTES
from vbsim.event.byzantine import Silent
from vbsim.event.cpu import CpuCosts
from vbsim.event.engine import Behavior, Message, Note, RunLog, Send, SetTimer, Step, chain, simulate
from vbsim.event.network import NetworkConfig
from vbsim.event.vbcommon import DEFAULT_ITEM_BYTES
from vbsim.event.vbrun import split_group_a
from vbsim.peerscore import ReplicaVerdicts
from vbsim.replicas import ReplicaStates
from vbsim.roles import Roles
from vbsim.strategies import STRATEGIES

GTREQ, GTRES, DIM = "GTREQ", "GTRES", "DIM"
WAIT, DECIDED = "wait", "decided"
COOP_HEADER = sum(size for _, size in HEADER_FIELDS) + INDEX_BYTES
DIGEST_BYTES = 32


def _bitmap(count: int) -> int:
    return -(-count // 8)


def request_size(shared: int, requested: int) -> int:
    if not 0 < requested <= shared:
        raise ValueError(f"a request names 1 to {shared} shared items, got {requested}")
    return COOP_HEADER + _bitmap(shared) + DIGEST_BYTES * requested


def response_size(requested: int) -> int:
    if requested < 1:
        raise ValueError(f"a response answers at least one item, got {requested}")
    return COOP_HEADER + _bitmap(requested)


def inspection_size(shared: int, managed: int, flagged: int) -> int:
    if not 0 <= flagged <= managed <= shared or managed == 0:
        raise ValueError(f"need 0 <= flagged <= managed <= shared and managed > 0, got {flagged}, {managed}, {shared}")
    return COOP_HEADER + _bitmap(shared) + _bitmap(managed) + DIGEST_BYTES * flagged


@dataclass(frozen=True)
class CoopTiming:
    """t1: the start window (s); wait: the deadline for answers after a server's requests (s, inf:
    none); item_bytes: the size of an item; skew: the clock offsets U(0, skew) (s)."""
    t1: float = 0.2
    wait: float = math.inf
    item_bytes: int = DEFAULT_ITEM_BYTES
    skew: float = 0.0

    def __post_init__(self) -> None:
        if not 0 <= self.t1 < math.inf or not self.wait > 0 or self.item_bytes < 0:
            raise ValueError(f"need a finite t1 >= 0, wait > 0 and item_bytes >= 0, got {self}")
        if not 0 <= self.skew < math.inf:
            raise ValueError(f"need a finite skew >= 0, got {self.skew}")


@dataclass(frozen=True)
class _Setup:
    """What every server knows: the allocation and the thresholds; its own replica states (bad)."""
    n: int
    held: tuple[int, ...]
    bad: tuple[int, ...]
    manage: tuple[int, ...]
    give_up: tuple[int, ...]
    group_b: int
    timing: CoopTiming
    costs: CpuCosts

    def others(self, me: int) -> tuple[int, ...]:
        return tuple((me + k) % self.n for k in range(1, self.n))

    def hashing(self, me: int) -> float:
        return self.held[me].bit_count() * self.timing.item_bytes * self.costs.hash_byte


def _setup(alloc: Allocation, roles: Roles, states: ReplicaStates, timing: CoopTiming, costs: CpuCosts) -> _Setup:
    sizes = [holders.bit_count() for holders in alloc.holders]
    manage = [manager_threshold(size) for size in sizes]
    give_up = [size - q + 1 for size, q in zip(sizes, manage)]
    group_b = roles.honest & ~split_group_a(tuple(bits_of(roles.honest)))
    return _Setup(alloc.n, server_items(alloc), transpose(states.bad, alloc.n), threshold_slices(manage),
                  threshold_slices(give_up), group_b, timing, costs)


@dataclass(frozen=True)
class _State:
    """A server's verdicts (valid, corrupt), its open determinations (pending), the items it
    manages, the counts of 'equal' (its own replica included) and 'not equal' answers on the open
    items, per server the items it answered 'equal' on, and whether its DIMs are out."""
    equivalent: tuple[int, ...]
    hashed: bool = False
    valid: int = 0
    corrupt: int = 0
    pending: int = 0
    managed: int = 0
    equal: Counts = Counts(())
    unequal: Counts = Counts(())
    informed: bool = False

    @property
    def decided(self) -> int:
        return self.valid | self.corrupt


class _Honest:
    def __init__(self, setup: _Setup, me: int) -> None:
        self.s, self.me = setup, me

    def _hash(self, state: _State) -> tuple[_State, float]:
        return (state, 0.0) if state.hashed else (replace(state, hashed=True), self.s.hashing(self.me))

    def start(self, state: _State, now: float) -> Step:
        state, cost = self._hash(state)
        s, me = self.s, self.me
        wanted = s.held[me] & ~state.decided
        if not wanted:
            return Step(state, cost)
        sends, entries = [], 0
        for k in s.others(me):
            shared = s.held[me] & s.held[k]
            asked = shared & wanted
            if asked:
                size = request_size(shared.bit_count(), asked.bit_count())
                sends.append(Send(Message(GTREQ, me, size, (asked, asked & s.bad[me])), (k,)))
                entries += asked.bit_count()
        timer = (SetTimer(WAIT, s.timing.wait),) if math.isfinite(s.timing.wait) else ()
        opened = replace(state, pending=wanted, equal=Counts(()).add(wanted), unequal=Counts(()))
        return chain(Step(opened, cost + entries * s.costs.entry, tuple(sends) + timer), self._settle)

    def receive(self, state: _State, message: Message, now: float) -> Step:
        if message.kind == GTREQ:
            return self._answer(state, message)
        if message.kind == GTRES:
            return self._count(state, message)
        if message.kind == DIM:
            return self._inspect(state, message)
        raise ValueError(f"server {self.me} got an unexpected {message.kind}")

    def timer(self, state: _State, name: str, now: float) -> Step:
        if name != WAIT:
            raise ValueError(f"server {self.me} set no timer {name!r}")
        if not state.pending:
            return Step(state)
        expired = replace(state, corrupt=state.corrupt | state.pending, pending=0)
        return chain(Step(expired, 0.0, (Note(DECIDED, state.pending.bit_count()),)), self._inform)

    def _answer(self, state: _State, message: Message) -> Step:
        state, cost = self._hash(state)
        asked, their_bad = message.body
        equal = asked & ~their_bad & ~self.s.bad[self.me]
        reply = Message(GTRES, self.me, response_size(asked.bit_count()), (asked, equal))
        return Step(state, cost + 2 * asked.bit_count() * self.s.costs.entry, (Send(reply, (message.sender,)),))

    def _count(self, state: _State, message: Message) -> Step:
        asked, equal = message.body
        k, wanted = message.sender, state.pending
        equivalent = state.equivalent[:k] + (state.equivalent[k] | equal,) + state.equivalent[k + 1:]
        counted = replace(state, equal=state.equal.add(equal & wanted),
                          unequal=state.unequal.add(asked & ~equal & wanted), equivalent=equivalent)
        return chain(Step(counted, asked.bit_count() * self.s.costs.entry), self._settle)

    def _inspect(self, state: _State, message: Message) -> Step:
        items, flagged, true_digest = message.body
        fresh = items & ~state.decided
        state, cost = self._hash(state) if fresh & flagged else (state, 0.0)
        corrupted = fresh & flagged & ~(true_digest & ~self.s.bad[self.me])
        inspected = replace(state, valid=state.valid | (fresh & ~corrupted), corrupt=state.corrupt | corrupted,
                            pending=state.pending & ~items)
        notes = (Note(DECIDED, fresh.bit_count()),) if fresh else ()
        return chain(Step(inspected, cost + items.bit_count() * self.s.costs.entry, notes), self._inform)

    def _settle(self, state: _State) -> Step:
        managing = at_least(state.equal, self.s.manage, state.pending)
        giving_up = at_least(state.unequal, self.s.give_up, state.pending) & ~managing
        if not managing | giving_up:
            return self._inform(state)
        settled = replace(state, valid=state.valid | managing, corrupt=state.corrupt | giving_up,
                          managed=state.managed | managing, pending=state.pending & ~(managing | giving_up))
        return chain(Step(settled, 0.0, (Note(DECIDED, (managing | giving_up).bit_count()),)), self._inform)

    def _inform(self, state: _State) -> Step:
        """A manager's DIMs, once every item it requested is managed, given up or decided by a DIM."""
        if state.pending or not state.managed or state.informed:
            return Step(state)
        s, me = self.s, self.me
        sends, entries = [], 0
        for k in s.others(me):
            items = state.managed & s.held[k]
            if items:
                flagged = items & ~state.equivalent[k]
                size = inspection_size((s.held[me] & s.held[k]).bit_count(), items.bit_count(), flagged.bit_count())
                sends.append(Send(Message(DIM, me, size, (items, flagged, flagged & ~s.bad[me])), (k,)))
                entries += items.bit_count()
        return Step(replace(state, informed=True), entries * s.costs.entry, tuple(sends))


class _Scripted(Silent):
    """promote, demote or split: DIMs at time 0 to every other holder of its items, answers by rule."""

    def __init__(self, setup: _Setup, me: int, strategy: str) -> None:
        self.s, self.me, self.strategy = setup, me, strategy

    def _promotes(self, k: int) -> bool:
        return self.strategy == "promote" or (self.strategy == "split" and not self.s.group_b >> k & 1)

    def start(self, state: object, now: float) -> Step:
        sends = []
        for k in self.s.others(self.me):
            shared = self.s.held[self.me] & self.s.held[k]
            if shared:
                flagged = 0 if self._promotes(k) else shared
                size = inspection_size(shared.bit_count(), shared.bit_count(), flagged.bit_count())
                sends.append(Send(Message(DIM, self.me, size, (shared, flagged, 0)), (k,)))
        return Step(state, 0.0, tuple(sends))

    def receive(self, state: object, message: Message, now: float) -> Step:
        if message.kind != GTREQ:
            return Step(state)
        asked, _ = message.body
        equal = asked if self._promotes(message.sender) else 0
        reply = Message(GTRES, self.me, response_size(asked.bit_count()), (asked, equal))
        return Step(state, 0.0, (Send(reply, (message.sender,)),))


@dataclass(frozen=True)
class CoopReport:
    """Verdicts on the replicas of honest servers, the run's log, the honest servers and the items
    each server holds."""
    verdicts: ReplicaVerdicts
    log: RunLog
    honest: tuple[int, ...]
    held: tuple[int, ...]

    @property
    def latency(self) -> float:
        """When the last honest server got its last verdict (0 if none came)."""
        times = [r.time for r in self.log.records if r.key == DECIDED and r.node in self.honest]
        return max(times, default=0.0)

    @property
    def finished(self) -> float:
        """Share of the honest servers with a verdict on each of their replicas."""
        return sum(self.log.states[i].decided == self.held[i] for i in self.honest) / len(self.honest)


def _behavior(setup: _Setup, roles: Roles, strategy: str, i: int) -> Behavior:
    if not roles.byzantine >> i & 1 or strategy == "truthful":
        return _Honest(setup, i)
    return _Scripted(setup, i, strategy) if strategy in ACTIVE else Silent()


def start_times(roles: Roles, strategy: str, timing: CoopTiming, rng: random.Random) -> tuple[float | None, ...]:
    """U(0, t1) per server, drawn for every server in order, plus U(0, skew) when skew > 0, drawn
    after; scripted Byzantine servers start at 0, silent ones never."""
    window = [timing.t1 * rng.random() for _ in range(roles.n)]
    offsets = [timing.skew * rng.random() for _ in range(roles.n)] if timing.skew else [0.0] * roles.n
    drawn = [w + o for w, o in zip(window, offsets)]
    if strategy == "truthful":
        return tuple(drawn)
    scripted = 0.0 if strategy in ACTIVE else None
    return tuple(scripted if roles.byzantine >> i & 1 else t for i, t in enumerate(drawn))


def run_coop(alloc: Allocation, roles: Roles, states: ReplicaStates, strategy: str, timing: CoopTiming,
             network: NetworkConfig, costs: CpuCosts, rng: random.Random,
             starts: tuple[float | None, ...] | None = None) -> CoopReport:
    """One assurance process over every item; rng draws the start times (unless given), then the links."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; choose one of {STRATEGIES}")
    if len(states.bad) != alloc.m or roles.n != alloc.n:
        raise ValueError("the roles and the replica states must fit the allocation")
    begin = start_times(roles, strategy, timing, rng) if starts is None else tuple(starts)
    if len(begin) != alloc.n:
        raise ValueError(f"need one start time per server, got {len(begin)} for {alloc.n}")
    setup = _setup(alloc, roles, states, timing, costs)
    behaviors = tuple(_behavior(setup, roles, strategy, i) for i in range(alloc.n))
    initial = tuple(_State((0,) * alloc.n) for _ in range(alloc.n))
    log = simulate(behaviors, initial, begin, network, rng)
    honest = tuple(bits_of(roles.honest))
    per_server = [(log.states[i].corrupt, log.states[i].valid) if roles.honest >> i & 1 else (0, 0)
                  for i in range(alloc.n)]
    flagged = transpose([f for f, _ in per_server], alloc.m)
    cleared = transpose([c for _, c in per_server], alloc.m)
    return CoopReport(ReplicaVerdicts(flagged, cleared), log, honest, setup.held)
