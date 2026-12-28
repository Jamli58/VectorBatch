"""Item-level outcome matrix and replica-level confusion counts (DESIGN.md, Section 3.5)."""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from vbsim.allocation import Allocation
from vbsim.replicas import ReplicaStates
from vbsim.roles import Roles
from vbsim.strategies import Plan
from vbsim.tally import Verdict, safety_bound_holds
from vbsim.truth import ItemTruth
from vbsim.votelevel import TaskOutcome

ORDER = (Verdict.CORRECT, Verdict.CORRUPTED, Verdict.INCONCLUSIVE)
SCOPES = ("honest", "all")


@dataclass(frozen=True)
class ItemCounts:
    """matrix[b_j][outcome]: rows correct / corrupted / not decisive, columns decided correct /
    decided corrupted / unverified, all in the order of ORDER."""
    matrix: tuple[tuple[int, ...], ...]
    partial: int
    conflicts: int
    bound_violations: int
    not_regular: int

    def cell(self, truth: Verdict, outcome: Verdict) -> int:
        return self.matrix[ORDER.index(truth)][ORDER.index(outcome)]


def item_counts(truths: tuple[ItemTruth, ...], outcome: TaskOutcome) -> ItemCounts:
    columns = tuple(tuple(d[j] for d in outcome.decisions) for j in range(len(truths)))
    return item_counts_by_item(truths, columns)


def item_counts_by_item(truths: tuple[ItemTruth, ...], columns: Sequence[Iterable[Verdict]]) -> ItemCounts:
    """The counts when the validators that learn an item differ from item to item: columns[j]
    holds the verdicts on item j of the honest validators that learn it (INCONCLUSIVE for one
    that did not decide it); in design (a) these are its honest holders."""
    if len(columns) != len(truths):
        raise ValueError(f"need one column per item ({len(truths)}), got {len(columns)}")
    cells: Counter[tuple[Verdict, Verdict]] = Counter()
    partial = conflicts = violations = 0
    for truth, column in zip(truths, columns):
        seen = set(column)
        values = seen - {Verdict.INCONCLUSIVE}
        conflicts += len(values) > 1
        result = next(iter(values)) if len(values) == 1 else Verdict.INCONCLUSIVE
        partial += len(values) == 1 and Verdict.INCONCLUSIVE in seen
        violations += not safety_bound_holds(result, truth.n_j, truth.f_j, truth.h_plus, truth.h_minus)
        cells[(truth.b, result)] += 1
    matrix = tuple(tuple(cells[(b, o)] for o in ORDER) for b in ORDER)
    return ItemCounts(matrix, partial, conflicts, violations, sum(not t.regular for t in truths))


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else math.nan


@dataclass(frozen=True)
class Confusion:
    """Positives are corrupted replicas."""
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def __add__(self, other: Confusion) -> Confusion:
        return Confusion(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn, self.tn + other.tn)

    @property
    def precision(self) -> float:
        return _ratio(self.tp, self.tp + self.fp)

    @property
    def recall(self) -> float:
        return _ratio(self.tp, self.tp + self.fn)

    @property
    def f1(self) -> float:
        return _ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn)

    @property
    def fnr(self) -> float:
        return _ratio(self.fn, self.tp + self.fn)


def _byzantine_score(holders: int, bad: int, reported: int, byzantine: int) -> Confusion:
    mine = holders & byzantine
    truth, said = bad & mine, reported & mine
    return Confusion((truth & said).bit_count(), (said & ~truth).bit_count(),
                     (truth & ~said).bit_count(), (mine & ~truth & ~said).bit_count())


def replica_confusion(alloc: Allocation, roles: Roles, states: ReplicaStates, plan: Plan,
                      scope: str) -> Confusion:
    """Honest holders report the state of their replica exactly (Properties 1 and 2); with scope
    'all', each Byzantine holder is scored by the report the owner retrieves."""
    if scope not in SCOPES:
        raise ValueError(f"unknown scope {scope!r}; choose one of {SCOPES}")
    pairs = tuple(zip(alloc.holders, states.bad))
    tp = sum((bad & holders & roles.honest).bit_count() for holders, bad in pairs)
    tn = sum((holders & roles.honest & ~bad).bit_count() for holders, bad in pairs)
    extra = byzantine_confusion(alloc, roles, states, plan) if scope == "all" else Confusion()
    return Confusion(tp=tp, tn=tn) + extra


def byzantine_confusion(alloc: Allocation, roles: Roles, states: ReplicaStates, plan: Plan) -> Confusion:
    """The replicas of Byzantine holders, each scored by the report the owner retrieves
    (plan.reported_bad): no other validator can certify them, in any of the systems compared."""
    total = Confusion()
    for holders, bad, reported in zip(alloc.holders, states.bad, plan.reported_bad):
        total = total + _byzantine_score(holders, bad, reported, roles.byzantine)
    return total
