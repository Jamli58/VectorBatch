"""Per-replica verdicts of CooperEDI and EdgeWatch, and their scores (DESIGN.md, Sections 3.5 and 10).

Both systems judge replicas one by one: per item, `flagged` holds the honest holders whose replica
was judged corrupted and `cleared` those whose replica was judged correct; a holder in neither got
no verdict. Positives are corrupted replicas, as for VectorBatch and EdgeBatch; a replica without a
verdict counts as not flagged. Scope 'honest' scores the replicas of honest servers; 'all' adds the
replicas of Byzantine servers, scored by the report of the strategy (metrics.byzantine_confusion).
An item's verdicts conflict when no reference copy agrees with them all, that is, equals every cleared
replica and differs from every flagged one (corrupted replicas differ from each other and from the
correct one).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from vbsim.allocation import Allocation
from vbsim.bits import bits_of
from vbsim.event.vbrun import split_group_a
from vbsim.metrics import SCOPES, Confusion, byzantine_confusion
from vbsim.replicas import ReplicaStates
from vbsim.roles import Roles
from vbsim.strategies import STRATEGIES, Plan

ItemRule = Callable[[int, int, Roles, str, int], tuple[int, int]]


@dataclass(frozen=True)
class ReplicaVerdicts:
    flagged: tuple[int, ...]
    cleared: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.flagged) != len(self.cleared):
            raise ValueError(f"need one flagged and one cleared mask per item, got {len(self.flagged)} "
                             f"and {len(self.cleared)}")
        for j, (flagged, cleared) in enumerate(zip(self.flagged, self.cleared)):
            if flagged < 0 or cleared < 0 or flagged & cleared:
                raise ValueError(f"item {j}: a replica is flagged and cleared, or a mask is negative")


def item_by_item(alloc: Allocation, roles: Roles, states: ReplicaStates, strategy: str,
                 rule: ItemRule) -> ReplicaVerdicts:
    """Verdicts from rule(holders, bad, roles, strategy, group_a) -> (flagged, cleared), item by item;
    group_a is group A of the split strategy (split_group_a)."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; choose one of {STRATEGIES}")
    if len(states.bad) != alloc.m or roles.n != alloc.n:
        raise ValueError("the roles and the replica states must fit the allocation")
    group_a = split_group_a(tuple(bits_of(roles.honest)))
    pairs = tuple(rule(holders, bad, roles, strategy, group_a) for holders, bad in zip(alloc.holders, states.bad))
    return ReplicaVerdicts(tuple(f for f, _ in pairs), tuple(c for _, c in pairs))


def check_verdicts(alloc: Allocation, roles: Roles, verdicts: ReplicaVerdicts) -> None:
    """Verdicts must cover the items of the allocation and only their honest holders."""
    if len(verdicts.flagged) != alloc.m:
        raise ValueError(f"verdicts cover {len(verdicts.flagged)} items, the allocation {alloc.m}")
    for j, (holders, flagged, cleared) in enumerate(zip(alloc.holders, verdicts.flagged, verdicts.cleared)):
        if (flagged | cleared) & ~(holders & roles.honest):
            raise ValueError(f"item {j}: a verdict concerns a validator that is not an honest holder")


def _check(alloc: Allocation, roles: Roles, states: ReplicaStates, verdicts: ReplicaVerdicts) -> None:
    if len(states.bad) != alloc.m:
        raise ValueError(f"replica states cover {len(states.bad)} items, the allocation {alloc.m}")
    check_verdicts(alloc, roles, verdicts)


def judged_confusion(alloc: Allocation, roles: Roles, states: ReplicaStates, verdicts: ReplicaVerdicts,
                     plan: Plan | None, scope: str) -> Confusion:
    if scope not in SCOPES:
        raise ValueError(f"unknown scope {scope!r}; choose one of {SCOPES}")
    if scope == "all" and plan is None:
        raise ValueError("scope 'all' scores the Byzantine replicas by a strategy's plan; none was given")
    _check(alloc, roles, states, verdicts)
    tp = fp = fn = tn = 0
    for holders, bad, flagged in zip(alloc.holders, states.bad, verdicts.flagged):
        mine = holders & roles.honest
        tp += (mine & bad & flagged).bit_count()
        fp += (mine & ~bad & flagged).bit_count()
        fn += (mine & bad & ~flagged).bit_count()
        tn += (mine & ~bad & ~flagged).bit_count()
    honest = Confusion(tp, fp, fn, tn)
    return honest + byzantine_confusion(alloc, roles, states, plan) if scope == "all" else honest


def unjudged(alloc: Allocation, roles: Roles, verdicts: ReplicaVerdicts) -> int:
    """Replicas of honest servers that got no verdict."""
    check_verdicts(alloc, roles, verdicts)
    return sum((holders & roles.honest & ~(flagged | cleared)).bit_count()
               for holders, flagged, cleared in zip(alloc.holders, verdicts.flagged, verdicts.cleared))


def _contradicts(bad: int, flagged: int, cleared: int) -> bool:
    if not cleared:
        return False
    if cleared & bad:
        return cleared.bit_count() > 1
    return bool(flagged & ~bad)


def conflicting_items(alloc: Allocation, roles: Roles, states: ReplicaStates, verdicts: ReplicaVerdicts) -> int:
    """Items whose verdicts on honest replicas contradict each other."""
    _check(alloc, roles, states, verdicts)
    return sum(_contradicts(bad, flagged, cleared)
               for bad, flagged, cleared in zip(states.bad, verdicts.flagged, verdicts.cleared))
