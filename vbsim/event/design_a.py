"""Design (a) of Section III-C of the paper: one consensus instance per item among its holders.

The n_j holders of item j run their own PBFT or HotStuff instance (tolerance floor((n_j - 1)/3),
quorum floor(2 n_j / 3) + 1): each holder checks its replica, signs its vote (one bit) and sends it
to the instance's leader, which proposes, once tau_collect has passed, the votes it holds (after
a view change, the new leader, which receives the votes only with the view changes, waits
2 tau_collect from its entry into the view; consensus.py); each holder then tallies the agreed votes
(Definition 2). The leader of view v is the holder at position (j + v) mod n_j, so that
leadership spreads over the validators. Every holder of every item is its own engine node,
placed on its validator's host: the instances share each validator's CPU, uplink and downlink,
and every message is signed on its own (unbundled; the bundled count of Section III-C stays
analytic). Only the holders of an item learn its outcome.
Byzantine validators follow baseline.py; under split, a vote goes to the leader as promote's if
the leader of view 0 is in group A, and as demote's otherwise.
"""
from __future__ import annotations

import random
from collections.abc import Callable
from types import MappingProxyType
from typing import Any

from vbsim.allocation import Allocation
from vbsim.bits import bits_of
from vbsim.encoding import index_bytes
from vbsim.event.baseline import (BaselineReport, BaselineScenario, Tallying, agreed, byzantine_replica, decide_times,
                                  hides, replica, replica_state, start_times)
from vbsim.event.byzantine import Silent
from vbsim.event.consensus import Instance, WireSizes, make_instance, wire_for
from vbsim.event.cpu import local_check_cost
from vbsim.event.engine import Behavior, RunLog, simulate
from vbsim.event.vbrun import split_group_a
from vbsim.tally import Verdict, q_commit, tally


def layout(alloc: Allocation) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...]]:
    """Per item, the engine nodes of its holders in increasing validator order; per engine node,
    its host (the validator)."""
    nodes: list[tuple[int, ...]] = []
    hosts: list[int] = []
    for holders in alloc.holders:
        members = tuple(bits_of(holders))
        nodes.append(tuple(range(len(hosts), len(hosts) + len(members))))
        hosts.extend(members)
    return tuple(nodes), tuple(hosts)


def _one_byte(pos: int, value: Any) -> int:
    return 1


def _is_vote(pos: int, value: Any) -> bool:
    return value in (0, 1)


def make_instance_a(s: BaselineScenario, item: int, nodes: tuple[int, ...], wire: WireSizes) -> Instance:
    n_j = len(nodes)
    tolerance = (n_j - 1) // 3
    return make_instance(nodes, quorum=q_commit(n_j), needed=n_j - tolerance, tolerance=tolerance,
                         tau_collect=s.config.tau_collect, tau_view=s.config.tau_view, wire=wire, costs=s.costs,
                         input_size=_one_byte, input_valid=_is_vote, leader_offset=item % n_j)


def _vote(strategy: str, byzantine: bool, bad: bool, leader_in_b: bool) -> int:
    if not byzantine or strategy == "truthful":
        return 0 if bad else 1
    if strategy == "split":
        return 0 if leader_in_b else 1
    return 0 if strategy == "demote" else 1


def _favour(strategy: str) -> Callable[[int], int]:
    return (lambda vote: 1 - vote) if hides(strategy) else (lambda vote: vote)


class _Builder:
    """The engine nodes of every instance, built item by item."""

    def __init__(self, s: BaselineScenario) -> None:
        self.s = s
        self.group_b = s.roles.honest & ~split_group_a(tuple(bits_of(s.roles.honest)))
        self.check = local_check_cost(s.costs, 1, s.alloc.m, s.config.item_bytes)
        self.wire = wire_for(s.config.suite, instance=index_bytes(s.alloc.m))
        self.cost = lambda state: (len(state.decided.senders) + 1) * s.costs.entry

    def item(self, j: int, nodes: tuple[int, ...], members: tuple[int, ...]) -> tuple[list[Behavior], list[Any]]:
        s = self.s
        inst = make_instance_a(s, j, nodes, self.wire)
        coalition = frozenset(k for k, v in enumerate(members) if s.roles.byzantine >> v & 1)
        honest_node = Tallying(replica(s.config.protocol, inst), self.cost)
        liar = Tallying(byzantine_replica(s.config, inst, coalition, _favour(s.strategy)), self.cost)
        leader_in_b = bool(self.group_b >> members[inst.leader(0)] & 1)
        behaviors: list[Behavior] = []
        states: list[Any] = []
        for k, v in enumerate(members):
            lying = k in coalition
            if lying and s.strategy == "silent":
                behaviors.append(Silent())
                states.append(None)
                continue
            bad = bool(s.states.bad[j] >> v & 1)
            vote = _vote(s.strategy, lying, bad, leader_in_b)
            states.append(replica_state(s.config.protocol, inst, k, vote, self.check))
            behaviors.append(liar if lying else honest_node)
        return behaviors, states


def _report(s: BaselineScenario, nodes: tuple[tuple[int, ...], ...], hosts: tuple[int, ...],
            log: RunLog) -> BaselineReport:
    honest = tuple(bits_of(s.roles.honest))
    times = decide_times(log)
    finishes: dict[int, float | None] = {i: 0.0 for i in honest}
    learners, outcome, decided = [], [], []
    for j, item_nodes in enumerate(nodes):
        mine = tuple(node for node in item_nodes if s.roles.honest >> hosts[node] & 1)
        proposals = {node: log.states[node].decided for node in mine if log.states[node].decided is not None}
        proposal = agreed(proposals, f"design (a), item {j}")
        votes = proposal.values if proposal is not None else ()
        verdict = (tally(sum(votes), len(votes) - sum(votes), len(item_nodes)) if proposal is not None
                   else Verdict.INCONCLUSIVE)
        learners.append(tuple(hosts[node] for node in mine))
        outcome.append(verdict)
        decided.append(MappingProxyType({hosts[node]: times[node] for node in proposals}))
        for node in mine:
            v, done = hosts[node], finishes[hosts[node]]
            finishes[v] = None if done is None or node not in proposals else max(done, times[node])
    return BaselineReport(s.alloc.m, log, honest, tuple(learners), tuple(outcome), tuple(decided),
                          MappingProxyType(finishes))


def run_design_a(s: BaselineScenario, rng: random.Random) -> BaselineReport:
    nodes, hosts = layout(s.alloc)
    builder = _Builder(s)
    behaviors: list[Behavior] = []
    states: list[Any] = []
    for j, item_nodes in enumerate(nodes):
        item_behaviors, item_states = builder.item(j, item_nodes, tuple(hosts[node] for node in item_nodes))
        behaviors.extend(item_behaviors)
        states.extend(item_states)
    validator_starts = start_times(s, rng)
    starts = [validator_starts[host] for host in hosts]
    log = simulate(behaviors, states, starts, s.network, rng, until=s.config.deadline, hosts=hosts)
    return _report(s, nodes, hosts, log)
