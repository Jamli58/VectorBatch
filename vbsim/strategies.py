"""Byzantine strategies at vote level (DESIGN.md, Section 3.4).

After GST every honest message arrives before the timers expire, so honest validators that
receive the same Byzantine messages compute the same verdict list. A strategy therefore
splits the honest validators into at most two groups and fixes, per group and item, how many
Byzantine Data Votes say 1 or 0 and how many Byzantine Commit Votes say correct or corrupted.
`reported_bad` records, per item, the Byzantine holders whose Data Vote (as the task owner
retrieves it) reports a corrupted replica.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from vbsim.allocation import Allocation
from vbsim.replicas import ReplicaStates
from vbsim.roles import Roles
from vbsim.tally import Verdict, tally
from vbsim.truth import ItemTruth

STRATEGIES = ("truthful", "silent", "promote", "demote", "split")


@dataclass(frozen=True)
class GroupInput:
    size: int
    dv_ones: tuple[int, ...]
    dv_zeros: tuple[int, ...]
    cv_correct: tuple[int, ...]
    cv_corrupted: tuple[int, ...]


@dataclass(frozen=True)
class Plan:
    strategy: str
    byzantine: int
    groups: tuple[GroupInput, ...]
    reported_bad: tuple[int, ...]


@dataclass(frozen=True)
class _Context:
    alloc: Allocation
    roles: Roles
    states: ReplicaStates
    truths: tuple[ItemTruth, ...]

    @property
    def honest_count(self) -> int:
        return self.roles.n - self.roles.f

    @property
    def zeros(self) -> tuple[int, ...]:
        return (0,) * self.alloc.m

    @property
    def everyone(self) -> tuple[int, ...]:
        return (self.roles.f,) * self.alloc.m

    @property
    def f_js(self) -> tuple[int, ...]:
        return tuple(t.f_j for t in self.truths)


def _silent(k: _Context) -> Plan:
    group = GroupInput(k.honest_count, k.zeros, k.zeros, k.zeros, k.zeros)
    return Plan("silent", k.roles.f, (group,), k.zeros)


def _promote(k: _Context) -> Plan:
    group = GroupInput(k.honest_count, k.f_js, k.zeros, k.everyone, k.zeros)
    return Plan("promote", k.roles.f, (group,), k.zeros)


def _demote(k: _Context) -> Plan:
    group = GroupInput(k.honest_count, k.zeros, k.f_js, k.zeros, k.everyone)
    return Plan("demote", k.roles.f, (group,), tuple(h & k.roles.byzantine for h in k.alloc.holders))


def _truthful(k: _Context) -> Plan:
    zeros = tuple((bad & k.roles.byzantine).bit_count() for bad in k.states.bad)
    ones = tuple(t.f_j - z for t, z in zip(k.truths, zeros))
    gammas = tuple(tally(t.h_plus + o, t.h_minus + z, t.n_j) for t, o, z in zip(k.truths, ones, zeros))
    cv_correct = tuple(k.roles.f if g is Verdict.CORRECT else 0 for g in gammas)
    cv_corrupted = tuple(k.roles.f if g is Verdict.CORRUPTED else 0 for g in gammas)
    group = GroupInput(k.honest_count, ones, zeros, cv_correct, cv_corrupted)
    return Plan("truthful", k.roles.f, (group,), tuple(bad & k.roles.byzantine for bad in k.states.bad))


def _split(k: _Context) -> Plan:
    half = k.honest_count // 2
    group_a = GroupInput(k.honest_count - half, k.f_js, k.zeros, k.everyone, k.zeros)
    group_b = GroupInput(half, k.zeros, k.f_js, k.zeros, k.everyone)
    groups = tuple(g for g in (group_a, group_b) if g.size > 0)
    return Plan("split", k.roles.f, groups, k.zeros)


_BUILDERS: dict[str, Callable[[_Context], Plan]] = {
    "truthful": _truthful, "silent": _silent, "promote": _promote, "demote": _demote, "split": _split,
}


def make_plan(strategy: str, alloc: Allocation, roles: Roles, states: ReplicaStates,
              truths: tuple[ItemTruth, ...]) -> Plan:
    builder = _BUILDERS.get(strategy)
    if builder is None:
        raise ValueError(f"unknown strategy {strategy!r}; choose one of {STRATEGIES}")
    if not len(truths) == len(states.bad) == alloc.m:
        raise ValueError("allocation, replica states and item truths must cover the same items")
    return builder(_Context(alloc, roles, states, truths))
