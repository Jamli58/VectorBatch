"""Design (b) of Section III-C of the paper: agreement on a set of signed Data Votes.

Every validator checks S_i (Phase 1), broadcasts its signed Data Vote as in Phase 2, and the
validators agree with PBFT or HotStuff on a set of at least n - f of them: the leader proposes,
once tau_collect has passed (tau2 in a comparison with VectorBatch), all the Data Votes it holds.
Each validator then tallies the agreed set (Definition 2), so every item gets an agreed outcome,
possibly inconclusive. Byzantine validators follow baseline.py.
"""
from __future__ import annotations

import random
from collections.abc import Callable
from types import MappingProxyType
from typing import Any

from vbsim.bits import bits_of, transpose
from vbsim.encoding import header_bytes
from vbsim.event.baseline import (BaselineReport, BaselineScenario, OwnInputs, Tallying, agreed, byzantine_replica,
                                  decide_times, hides, replica, replica_state, start_times)
from vbsim.event.byzantine import Silent
from vbsim.event.consensus import IN, Instance, input_bytes, make_instance, wire_for
from vbsim.event.cpu import local_check_cost
from vbsim.event.engine import Behavior, Message, Send, simulate
from vbsim.event.vbcommon import (DataVote, Shared, data_vote_size, make_shared, tally_votes, valid_data_vote,
                                  verdict_list)
from vbsim.event.vbrun import split_group_a
from vbsim.tally import Verdict, q_commit


def make_instance_b(s: BaselineScenario, shared: Shared) -> Instance:
    n, c = s.alloc.n, s.config
    header = header_bytes(c.suite)
    return make_instance(tuple(range(n)), quorum=q_commit(n), needed=n - c.f, tolerance=c.f,
                         tau_collect=c.tau_collect, tau_view=c.tau_view, wire=wire_for(c.suite), costs=s.costs,
                         input_size=lambda p, v: data_vote_size(shared, p, v) - header,
                         input_valid=lambda p, v: valid_data_vote(shared, p, v), broadcast_inputs=True)


def tally_cost(shared: Shared) -> Callable[[Any], float]:
    def cost(state: Any) -> float:
        entries = sum(shared.held_sizes[p] for p in state.decided.senders) + shared.m
        return entries * shared.costs.entry
    return cost


def favour(strategy: str) -> Callable[[DataVote], int]:
    if hides(strategy):
        return lambda vote: vote.zeros.bit_count()
    return lambda vote: vote.ones.bit_count()


def data_vote(shared: Shared, strategy: str, i: int, bad: int, byzantine: bool) -> DataVote:
    held = shared.held[i]
    if not byzantine or strategy == "truthful":
        return DataVote(held & ~bad, bad)
    return DataVote(0, held) if strategy == "demote" else DataVote(held, 0)   # split: group A's vote


def _split_sends(shared: Shared, inst: Instance, i: int, group_b: int) -> tuple[Send, ...]:
    held, others = shared.held[i], inst.others(i)
    plan = ((DataVote(held, 0), tuple(k for k in others if not group_b >> k & 1)),
            (DataVote(0, held), tuple(k for k in others if group_b >> k & 1)))
    return tuple(Send(Message(IN, i, input_bytes(inst, i, vote), vote), to) for vote, to in plan if to)


def _nodes(s: BaselineScenario, shared: Shared, inst: Instance) -> tuple[list[Behavior], list[Any]]:
    cost = tally_cost(shared)
    honest_node = Tallying(replica(s.config.protocol, inst), cost)
    coalition = frozenset(bits_of(s.roles.byzantine))
    liar = Tallying(byzantine_replica(s.config, inst, coalition, favour(s.strategy)), cost)
    group_b = s.roles.honest & ~split_group_a(tuple(bits_of(s.roles.honest)))
    bad = transpose(s.states.bad, s.alloc.n)
    behaviors: list[Behavior] = []
    states: list[Any] = []
    for i in range(s.alloc.n):
        byzantine = bool(s.roles.byzantine >> i & 1)
        if byzantine and s.strategy == "silent":
            behaviors.append(Silent())
            states.append(None)
            continue
        setup = local_check_cost(s.costs, shared.held_sizes[i], shared.m, s.config.item_bytes)
        states.append(replica_state(s.config.protocol, inst, i, data_vote(shared, s.strategy, i, bad[i], byzantine),
                                    setup))
        node = liar if byzantine else honest_node
        if byzantine and s.strategy == "split":
            node = OwnInputs(node, _split_sends(shared, inst, i, group_b), s.costs.sign)
        behaviors.append(node)
    return behaviors, states


def report_b(s: BaselineScenario, shared: Shared, log: Any) -> BaselineReport:
    honest = tuple(bits_of(s.roles.honest))
    times = decide_times(log)
    proposals = {i: log.states[i].decided for i in honest if log.states[i].decided is not None}
    proposal = agreed(proposals, "design (b)")
    if proposal is None:
        outcome = (Verdict.INCONCLUSIVE,) * shared.m
    else:
        gamma = tally_votes(shared, proposal.values)
        outcome = verdict_list(shared.m, gamma.correct, gamma.corrupted)
    decided = MappingProxyType({i: times[i] for i in proposals})
    finishes = MappingProxyType({i: decided.get(i) for i in honest})
    return BaselineReport(shared.m, log, honest, (honest,) * shared.m, outcome, (decided,) * shared.m, finishes)


def run_design_b(s: BaselineScenario, rng: random.Random) -> BaselineReport:
    shared = make_shared(s.alloc, s.config.vb_config(), s.costs)
    inst = make_instance_b(s, shared)
    behaviors, states = _nodes(s, shared, inst)
    log = simulate(behaviors, states, start_times(s, rng), s.network, rng, until=s.config.deadline)
    return report_b(s, shared, log)
