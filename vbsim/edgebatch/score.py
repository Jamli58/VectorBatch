"""Replica- and server-level scores of EdgeBatch's verdicts (DESIGN.md, Section 3.5).

A task scores the replicas of its initiator: all of them are flagged if the initiator is declared
corrupt, none if it is verified or cannot be verified. Positives are corrupted replicas (servers
holding at least one). Scope 'honest' scores the tasks whose initiator is not Byzantine, 'all'
every task.
"""
from __future__ import annotations

from collections.abc import Sequence

from vbsim.allocation import Allocation, server_items
from vbsim.bits import transpose
from vbsim.edgebatch.task import EdgeTask
from vbsim.metrics import SCOPES, Confusion
from vbsim.replicas import ReplicaStates


def _scored(tasks: Sequence[EdgeTask], byzantine: int, scope: str) -> list[EdgeTask]:
    if scope not in SCOPES:
        raise ValueError(f"unknown scope {scope!r}; choose one of {SCOPES}")
    return [t for t in tasks if scope == "all" or not byzantine >> t.initiator & 1]


def _replicas(alloc: Allocation, states: ReplicaStates) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if len(states.bad) != alloc.m:
        raise ValueError(f"need one replica state per item: {len(states.bad)} for {alloc.m} items")
    return server_items(alloc), transpose(states.bad, alloc.n)


def replica_confusion(alloc: Allocation, states: ReplicaStates, tasks: Sequence[EdgeTask], byzantine: int,
                      scope: str) -> Confusion:
    holdings, bad = _replicas(alloc, states)
    total = Confusion()
    for task in _scored(tasks, byzantine, scope):
        held = holdings[task.initiator]
        wrong = bad[task.initiator] & held
        right = held & ~wrong
        if task.verdict == "corrupt":
            total = total + Confusion(tp=wrong.bit_count(), fp=right.bit_count())
        else:
            total = total + Confusion(fn=wrong.bit_count(), tn=right.bit_count())
    return total


def server_confusion(alloc: Allocation, states: ReplicaStates, tasks: Sequence[EdgeTask], byzantine: int,
                     scope: str) -> Confusion:
    holdings, bad = _replicas(alloc, states)
    total = Confusion()
    for task in _scored(tasks, byzantine, scope):
        positive = bool(bad[task.initiator] & holdings[task.initiator])
        flagged = task.verdict == "corrupt"
        total = total + Confusion(tp=int(positive and flagged), fp=int(flagged and not positive),
                                  fn=int(positive and not flagged), tn=int(not positive and not flagged))
    return total
