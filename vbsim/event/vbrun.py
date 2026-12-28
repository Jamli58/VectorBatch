"""One VectorBatch task at event level: the scenario, the run, and its report.

A scenario fixes the allocation, the roles, the replica states, the Byzantine strategy, the
protocol parameters, the network and the CPU costs. Validator i reaches the task at schedule[i]
(default 0) plus a clock skew drawn from U(0, skew); under message-based start that is when it
sends INIT. The report reads the honest validators' final states and notes: tally gamma_i,
decisions, and the times of the notes `start`, `tally`, `decide`, `complete`, `expire`. A note
carries the time at which its event's CPU work ends: `start` marks the end of Phase 1, when
the Data Vote leaves.
`outcome()` gives one TaskOutcome group per honest validator, so that metrics.item_counts
scores the run exactly as it scores the vote level.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

from vbsim.allocation import Allocation
from vbsim.bits import bits_of, mask_of, transpose
from vbsim.event.byzantine import Silent, scripted
from vbsim.event.cpu import CpuCosts
from vbsim.event.engine import Behavior, RunLog, simulate
from vbsim.event.honest import HonestValidator, NodeState, initial_node_state
from vbsim.event.network import NetworkConfig
from vbsim.event.vbcommon import Shared, VBConfig, make_shared, verdict_list
from vbsim.replicas import ReplicaStates
from vbsim.roles import Roles
from vbsim.strategies import STRATEGIES
from vbsim.tally import Verdict
from vbsim.votelevel import TaskOutcome


@dataclass(frozen=True)
class Scenario:
    alloc: Allocation
    roles: Roles
    states: ReplicaStates
    strategy: str
    config: VBConfig
    network: NetworkConfig
    costs: CpuCosts
    schedule: tuple[float, ...] | None = None
    byz_delay: float = 0.0

    def __post_init__(self) -> None:
        if self.roles.n != self.alloc.n or len(self.states.bad) != self.alloc.m:
            raise ValueError("roles, replica states and allocation must describe the same validators and items")
        if self.strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {self.strategy!r}; choose one of {STRATEGIES}")
        if self.schedule is not None and (len(self.schedule) != self.alloc.n
                                          or not all(0 <= t < math.inf for t in self.schedule)):
            raise ValueError(f"the schedule needs one finite, non-negative time per validator ({self.alloc.n})")
        if not 0 <= self.byz_delay < math.inf:
            raise ValueError(f"the Byzantine send delay must be finite and non-negative, got {self.byz_delay}")


@dataclass(frozen=True)
class EventReport:
    m: int
    log: RunLog
    honest: tuple[int, ...]
    group_a: int

    def times(self, node: int, key: str) -> tuple[float, ...]:
        return tuple(r.time for r in self.log.records if r.node == node and r.key == key)

    def _state(self, node: int) -> NodeState:
        state = self.log.states[node]
        if not isinstance(state, NodeState):
            raise ValueError(f"validator {node} did not run the protocol")
        return state

    def gamma(self, node: int) -> tuple[Verdict, ...] | None:
        """The tally of validator `node`, or None if it never tallied."""
        gamma = self._state(node).gamma
        return None if gamma is None else verdict_list(self.m, gamma.correct, gamma.corrupted)

    def verdicts(self, node: int) -> tuple[Verdict, ...]:
        """Per item, what validator `node` decided; INCONCLUSIVE stands for unverified."""
        state = self._state(node)
        return verdict_list(self.m, state.decided_correct, state.decided_corrupted)

    def outcome(self) -> TaskOutcome:
        undecided = (Verdict.INCONCLUSIVE,) * self.m
        gammas = tuple(self.gamma(i) or undecided for i in self.honest)
        return TaskOutcome((1,) * len(self.honest), gammas, tuple(self.verdicts(i) for i in self.honest))


def split_group_a(honest: tuple[int, ...]) -> int:
    """Group A of the split strategy: the first ceil(h/2) honest validators by index."""
    return mask_of(honest[:len(honest) - len(honest) // 2])


def _node(s: Scenario, shared: Shared, honest_node: HonestValidator, bad: int, group_b: int,
          i: int) -> tuple[Behavior, object]:
    if not s.roles.byzantine >> i & 1 or s.strategy == "truthful":
        return honest_node, initial_node_state(shared, i, bad)
    if s.strategy == "silent":
        return Silent(), None
    return scripted(shared, i, s.strategy, group_b, s.byz_delay), None


def _nodes(s: Scenario, shared: Shared, group_b: int) -> tuple[tuple[Behavior, ...], tuple[object, ...]]:
    bad = transpose(s.states.bad, s.alloc.n)
    honest_node = HonestValidator(shared)
    pairs = tuple(_node(s, shared, honest_node, bad[i], group_b, i) for i in range(s.alloc.n))
    return tuple(b for b, _ in pairs), tuple(state for _, state in pairs)


def start_times(s: Scenario, rng: random.Random) -> tuple[float, ...]:
    schedule = s.schedule if s.schedule is not None else (0.0,) * s.alloc.n
    skew = s.config.skew
    return tuple(t + skew * rng.random() if skew else t for t in schedule)


def run_event_task(scenario: Scenario, rng: random.Random, until: float = math.inf) -> EventReport:
    s = scenario
    shared = make_shared(s.alloc, s.config, s.costs)
    honest = tuple(bits_of(s.roles.honest))
    group_a = split_group_a(honest) if s.strategy == "split" else s.roles.honest
    behaviors, states = _nodes(s, shared, s.roles.honest & ~group_a)
    log = simulate(behaviors, states, start_times(s, rng), s.network, rng, until=until)
    return EventReport(s.alloc.m, log, honest, group_a)
