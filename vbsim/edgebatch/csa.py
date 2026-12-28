"""EdgeBatch's combination selection (CSA), objective and assignment, on bitmasks.

Ported from SmartContract in the authors' EdgeBatch.py (csa_main, find_single_combination,
optimize_combination, calculate_objective_score, assign_data_items). tests/edgebatch_reference.py
transcribes those methods line by line, and the tests check that both give the same combinations,
the same scores and the same assignments. Pools are in increasing server order, as the original
iterates its servers, and ties go to the earlier candidate, as there.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from vbsim.edgebatch.params import EdgeParams
from vbsim.edgebatch.reputation import Levels, lookup_sum, restricted

SELECT_DEFAULT = 1.0   # data_reputation.get(d, 1.0) in the selection and the objective
ASSIGN_DEFAULT = 0.0   # data_reputation.get(item, 0) in the assignment


@dataclass(frozen=True)
class Candidate:
    """A server that answered the invitation, with the target items it claims to cover."""
    server: int
    coverage: int


@dataclass(frozen=True)
class View:
    """What the contract sees: the reputations, the timeliness scores, the number of servers."""
    reputation: tuple[Levels, ...]
    timeliness: tuple[float, ...]
    servers: int

    def __post_init__(self) -> None:
        if not self.servers >= 1 or len(self.reputation) != self.servers or len(self.timeliness) != self.servers:
            raise ValueError(f"need one reputation and one timeliness per server ({self.servers} servers)")


def _union(combo: Sequence[Candidate]) -> int:
    covered = 0
    for member in combo:
        covered |= member.coverage
    return covered


def greedy_combination(pool: Sequence[Candidate], target: int, view: View,
                       beta: float) -> tuple[Candidate, ...] | None:
    """find_single_combination: add the candidate with the best beta |delta| + (1 - beta) sum of its
    reputations over delta, delta being the target items it covers that are still uncovered."""
    combo: list[Candidate] = []
    remaining, working = target, list(pool)
    while remaining and working:
        best, best_score = None, -1.0
        for candidate in working:
            delta = candidate.coverage & remaining
            if not delta:
                continue
            rep_sum = lookup_sum(view.reputation[candidate.server], delta, SELECT_DEFAULT)
            score = beta * delta.bit_count() + (1 - beta) * rep_sum
            if score > best_score:
                best, best_score = candidate, score
        if best is None:
            break
        combo.append(best)
        remaining &= ~best.coverage
        working.remove(best)
    return tuple(combo) if not remaining else None


def _best_reputation_sum(combo: Sequence[Candidate], target: int, view: View) -> float:
    """Sum over the target items of the highest reputation among the members covering them."""
    pairs = [pair for member in combo
             for pair in restricted(view.reputation[member.server], member.coverage & target, SELECT_DEFAULT)]
    total, done = 0.0, 0
    for value, mask in sorted(pairs, key=lambda pair: -pair[0]):
        fresh = mask & ~done
        total += value * fresh.bit_count()
        done |= fresh
    return total


def objective(combo: Sequence[Candidate], target: int, view: View, beta: float) -> float:
    """calculate_objective_score: beta h_score + (1 - beta) r_score."""
    if not combo:
        return 0
    n_size = len(combo)
    h_score = 1.0 - (n_size - 1) / max(1, (view.servers - 1))
    avg_timeliness = sum(view.timeliness[member.server] for member in combo) / n_size
    r_score = (avg_timeliness + (_best_reputation_sum(combo, target, view) / target.bit_count())) / 2.0
    return beta * h_score + (1 - beta) * r_score


def optimize(combo: Sequence[Candidate], target: int, view: View, beta: float) -> tuple[Candidate, ...]:
    """optimize_combination: drop a member while the rest still covers the target and scores higher."""
    optimized = list(combo)
    changed = True
    while changed:
        changed = False
        for member in optimized:
            rest = [other for other in optimized if other.server != member.server]
            if target & ~_union(rest) == 0 and \
                    objective(rest, target, view, beta) > objective(optimized, target, view, beta):
                optimized = rest
                changed = True
                break
    return tuple(optimized)


def select(pool: Sequence[Candidate], target: int, view: View, params: EdgeParams) -> tuple[tuple[Candidate, ...], ...]:
    """csa_main: up to k disjoint combinations covering the target, best objective first."""
    remaining = [candidate for candidate in pool if candidate.coverage]
    found: list[tuple[Candidate, ...]] = []
    for _ in range(params.k):
        raw = greedy_combination(remaining, target, view, params.beta)
        if not raw:
            break
        combo = optimize(raw, target, view, params.beta)
        found.append(combo)
        used = {member.server for member in combo}
        remaining = [candidate for candidate in remaining if candidate.server not in used]
        if not remaining:
            break
    return tuple(sorted(found, key=lambda combo: objective(combo, target, view, params.beta), reverse=True))


def assign(combo: Sequence[Candidate], target: int, view: View) -> tuple[int, ...]:
    """assign_data_items: each target item goes to the covering member with the highest reputation
    for it, the earliest member on ties; returns the items of each member, in combination order."""
    levels = [dict(restricted(view.reputation[m.server], m.coverage & target, ASSIGN_DEFAULT)) for m in combo]
    assigned = [0] * len(combo)
    done = 0
    for value in sorted({v for member in levels for v in member}, reverse=True):
        for index, member in enumerate(levels):
            fresh = member.get(value, 0) & ~done
            assigned[index] |= fresh
            done |= fresh
    return tuple(assigned)
