"""Design (b) on a DAG (DESIGN.md, Section 11): agreement on a set of signed Data Votes, ordered by
the partially synchronous Bullshark over a Narwhal DAG instead of PBFT or HotStuff.

Every validator checks S_i (Phase 1) and puts its signed Data Vote in its round-1 vertex; the agreed
set holds the Data Votes delivered up to the first committed leader that brings them to n - f or
more (dagnode.py). Each validator then tallies the agreed set (Definition 2), as in design_b.py. The
round timer is the configuration's tau_view; tau_collect is not used. Byzantine validators follow
baseline.py, applied to the DAG (DESIGN.md, Section 11.6).
"""
from __future__ import annotations

import random
from typing import Any

from vbsim.bits import bits_of, transpose
from vbsim.encoding import header_bytes
from vbsim.event.baseline import BaselineReport, BaselineScenario, Tallying, start_times
from vbsim.event.byzantine import Silent
from vbsim.event.consensus import wire_for
from vbsim.event.cpu import local_check_cost
from vbsim.event.dagnode import DagNode
from vbsim.event.dagplan import SELECT, Plan
from vbsim.event.dagstate import DagConfig, dag_state
from vbsim.event.design_b import data_vote, favour, report_b, tally_cost
from vbsim.event.engine import Behavior, simulate
from vbsim.event.vbcommon import DataVote, Shared, data_vote_size, make_shared, valid_data_vote
from vbsim.event.vbrun import split_group_a
from vbsim.tally import q_commit


def dag_config(s: BaselineScenario, shared: Shared) -> DagConfig:
    n, c = s.alloc.n, s.config
    header = header_bytes(c.suite)
    return DagConfig(n, q_commit(n), n - c.f, c.tau_view, wire_for(c.suite), s.costs,
                     block_size=lambda p, v: data_vote_size(shared, p, v) - header,
                     block_valid=lambda p, v: valid_data_vote(shared, p, v))


def _plan(s: BaselineScenario, shared: Shared, config: DagConfig, i: int, group_b: int) -> Plan:
    """A Byzantine validator's plan: under split, promote's Data Vote to group A and the coalition
    and demote's to group B; as a leader, the configuration's leader fault."""
    if not s.roles.byzantine >> i & 1:
        return Plan()
    held, others = shared.held[i], config.others(i)
    split = () if s.strategy != "split" else (
        (DataVote(held, 0), tuple(k for k in others if not group_b >> k & 1)),
        (DataVote(0, held), tuple(k for k in others if group_b >> k & 1)))
    fault = s.config.leader_fault
    return Plan(split, fault, frozenset(bits_of(s.roles.byzantine)), favour(s.strategy) if fault == SELECT else None)


def _nodes(s: BaselineScenario, shared: Shared, config: DagConfig) -> tuple[list[Behavior], list[Any]]:
    node = Tallying(DagNode(config), tally_cost(shared))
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
        vote = data_vote(shared, s.strategy, i, bad[i], byzantine)
        behaviors.append(node)
        states.append(dag_state(config.n, i, vote, _plan(s, shared, config, i, group_b), setup))
    return behaviors, states


def run_design_dag(s: BaselineScenario, rng: random.Random) -> BaselineReport:
    if s.config.design != "b" or s.config.protocol != "dag":
        raise ValueError("run_design_dag runs design (b) with protocol dag")
    shared = make_shared(s.alloc, s.config.vb_config(), s.costs)
    config = dag_config(s, shared)
    behaviors, states = _nodes(s, shared, config)
    log = simulate(behaviors, states, start_times(s, rng), s.network, rng, until=s.config.deadline)
    return report_b(s, shared, log)
