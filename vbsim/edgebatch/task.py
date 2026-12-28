"""One EdgeBatch verification task, its settlement, and rounds of tasks (EdgeBatch.py: Initiator,
execute_verification, apply_settlement), with Byzantine servers added (DESIGN.md, Section 3.4).

The initiator proves every item it caches: its proof is the sum modulo rho of the hashes of its
replicas. The other servers answer the invitation with the target items they cache; the contract
selects up to k disjoint combinations (csa.py) and tries them in order of their objective. Each
member proves the items assigned to it, and the first combination whose proofs sum to the
initiator's proof ends the task in success; if none does, the initiator is declared corrupt, and
if no combination covers the target, the task ends unverified (the original then stops without
settlement). The hash of an intact replica of item j is fixed per run; a corrupted replica has an
independent random 256-bit hash, as overwriting it with random bytes does in the original.

vbsim adds Byzantine servers, which the original does not model: under `disrupt`, a Byzantine
member of a tried combination submits a random proof; under `collude`, it submits the value that
makes the combination match, which needs only the initiator's proof and the other members' proofs
(public on the chain), and so hides any corruption. With `overclaim`, Byzantine servers answer
every invitation with the whole target, to enter combinations more often. Timeliness is
1 / (1 + tasks since the server was last in a matching combination), 0 before that; the original
counts wall-clock seconds from the epoch, which gives about 6e-10 before the first match.
"""
from __future__ import annotations

import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from vbsim.allocation import Allocation
from vbsim.bits import bits_of
from vbsim.edgebatch.csa import Candidate, View, assign, select
from vbsim.edgebatch.params import EdgeParams
from vbsim.edgebatch.reputation import Levels, adjust, initial_levels
from vbsim.replicas import ReplicaStates

STRATEGIES = ("honest", "disrupt", "collude")


@dataclass(frozen=True)
class Adversary:
    byzantine: int = 0
    strategy: str = "honest"
    overclaim: bool = False

    def __post_init__(self) -> None:
        if self.byzantine < 0 or self.strategy not in STRATEGIES:
            raise ValueError(f"need a non-negative mask and a strategy in {STRATEGIES}, got {self.strategy!r}")
        if self.overclaim and self.strategy == "honest":
            raise ValueError("overclaiming needs the disrupt or collude strategy")

    def deviates(self, server: int) -> bool:
        return self.strategy != "honest" and bool(self.byzantine >> server & 1)


@dataclass(frozen=True)
class Proofs:
    """Hash residues modulo rho: true[j] for an intact replica of item j, corrupt[(server, j)] for a
    corrupted one."""
    rho: int
    true: tuple[int, ...]
    corrupt: Mapping[tuple[int, int], int]

    def proof(self, server: int, items: int) -> int:
        total = 0
        for j in bits_of(items):
            total = (total + self.corrupt.get((server, j), self.true[j])) % self.rho
        return total


def make_proofs(rng: random.Random, alloc: Allocation, states: ReplicaStates, rho: int) -> Proofs:
    if rho < 2 or len(states.bad) != alloc.m:
        raise ValueError(f"need rho >= 2 and one replica state per item, got rho = {rho}, "
                         f"{len(states.bad)} states for {alloc.m} items")
    true = tuple(rng.getrandbits(256) % rho for _ in range(alloc.m))
    corrupt = {(s, j): rng.getrandbits(256) % rho for j, mask in enumerate(states.bad) for s in bits_of(mask)}
    return Proofs(rho, true, MappingProxyType(corrupt))


@dataclass(frozen=True)
class EdgeState:
    """Carried from task to task: reputations, the task in which each server was last in a
    matching combination (None if never), and the index of the next task."""
    reputation: tuple[Levels, ...]
    last_verified: tuple[int | None, ...]
    now: int


def initial_state(holdings: Sequence[int], params: EdgeParams) -> EdgeState:
    return EdgeState(tuple(initial_levels(h, params.rep_init) for h in holdings), (None,) * len(holdings), 0)


def view_of(state: EdgeState) -> View:
    timeliness = tuple(0.0 if last is None else 1.0 / (1.0 + (state.now - last)) for last in state.last_verified)
    return View(state.reputation, timeliness, len(state.reputation))


def responses(holdings: Sequence[int], target: int, initiator: int, adversary: Adversary) -> tuple[Candidate, ...]:
    """The servers other than the initiator that cover some target item, in server order."""
    pool = []
    for server, held in enumerate(holdings):
        overclaims = adversary.overclaim and adversary.byzantine >> server & 1
        coverage = target if overclaims else held & target
        if server != initiator and coverage:
            pool.append(Candidate(server, coverage))
    return tuple(pool)


@dataclass(frozen=True)
class EdgeCounts:
    """Servers that answered, combinations found and tried, proofs submitted by verifiers, and items
    hashed by the initiator and the members that computed their proofs."""
    responses: int
    combinations: int
    tried: int
    verifier_proofs: int
    hashed_items: int


@dataclass(frozen=True)
class EdgeTask:
    """The combinations found, best first, as server tuples; assignments[l][i] is the mask of the
    items that member i of combination l proves (assign in csa.py)."""
    initiator: int
    combinations: tuple[tuple[int, ...], ...]
    matched: int | None
    counts: EdgeCounts
    assignments: tuple[tuple[int, ...], ...] = ()

    @property
    def verdict(self) -> str:
        if not self.combinations:
            return "unverified"
        return "corrupt" if self.matched is None else "intact"


def settle(state: EdgeState, initiator: int, target: int, combos: Sequence[Sequence[Candidate]],
           assignments: Sequence[Sequence[int]], matched: int | None, params: EdgeParams) -> EdgeState:
    """apply_settlement: success raises the initiator's and the matching members' reputations and
    lowers those of the members of the combinations tried before; failure lowers the initiator's."""
    if not combos:
        return EdgeState(state.reputation, state.last_verified, state.now + 1)
    rep, last = list(state.reputation), list(state.last_verified)

    def change(server: int, items: int, delta: float) -> None:
        rep[server] = adjust(rep[server], items, delta, 0.0, params.rep_max, params.rep_init)

    if matched is None:
        change(initiator, target, -params.dec_initiator)
    else:
        change(initiator, target, params.inc_success)
        for member, items in zip(combos[matched], assignments[matched]):
            last[member.server] = state.now
            change(member.server, items, params.inc_success)
        for index in range(matched):
            for member, items in zip(combos[index], assignments[index]):
                change(member.server, items, -params.dec_mismatch)
    return EdgeState(tuple(rep), tuple(last), state.now + 1)


def _try(rng: random.Random, proofs: Proofs, combo: Sequence[Candidate], assigned: Sequence[int],
         initiator_proof: int, adversary: Adversary) -> tuple[bool, int, int]:
    """Whether the combination matches, the proofs its members submit, and the items they hash."""
    total = submitted = hashed = 0
    forced = False
    for member, items in zip(combo, assigned):
        if not items:
            continue
        submitted += 1
        if not adversary.deviates(member.server):
            hashed += items.bit_count()
            total = (total + proofs.proof(member.server, items)) % proofs.rho
        elif adversary.strategy == "disrupt":
            total = (total + rng.randrange(proofs.rho)) % proofs.rho
        else:
            forced = True
    return forced or total == initiator_proof, submitted, hashed


def run_task(rng: random.Random, holdings: Sequence[int], proofs: Proofs, state: EdgeState, initiator: int,
             adversary: Adversary, params: EdgeParams) -> tuple[EdgeTask, EdgeState]:
    if not 0 <= initiator < len(holdings) or len(holdings) != len(state.reputation):
        raise ValueError(f"initiator {initiator} is not one of the {len(holdings)} servers of the state")
    target = holdings[initiator]
    view = view_of(state)
    pool = responses(holdings, target, initiator, adversary) if target else ()
    combos = select(pool, target, view, params) if target else ()
    assignments = tuple(assign(combo, target, view) for combo in combos)
    initiator_proof = proofs.proof(initiator, target)
    matched, tried, submitted, hashed = None, 0, 0, target.bit_count()
    for index, (combo, assigned) in enumerate(zip(combos, assignments)):
        tried += 1
        ok, n_proofs, n_hashed = _try(rng, proofs, combo, assigned, initiator_proof, adversary)
        submitted, hashed = submitted + n_proofs, hashed + n_hashed
        if ok:
            matched = index
            break
    counts = EdgeCounts(len(pool), len(combos), tried, submitted, hashed)
    task = EdgeTask(initiator, tuple(tuple(m.server for m in combo) for combo in combos), matched, counts,
                    assignments)
    return task, settle(state, initiator, target, combos, assignments, matched, params)


def run_round(rng: random.Random, holdings: Sequence[int], proofs: Proofs, state: EdgeState,
              order: Iterable[int], adversary: Adversary, params: EdgeParams) -> tuple[tuple[EdgeTask, ...], EdgeState]:
    """One task per initiator in `order`, reputations carried from task to task."""
    tasks = []
    for initiator in order:
        task, state = run_task(rng, holdings, proofs, state, initiator, adversary, params)
        tasks.append(task)
    return tuple(tasks), state
