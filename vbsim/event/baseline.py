"""What designs (a) and (b) of Section III-C of the paper share: the leader-based baselines.

(a) runs one consensus instance per item among its holders (design_a.py); (b) runs one instance
on a set of at least n - f signed Data Votes (design_b.py). Both use PBFT or HotStuff (pbft.py,
hotstuff.py); (b) also runs on a DAG (design_dag.py), with the strategies and leader faults below
applied to its vertices (DESIGN.md, Section 11.6). Once a validator's instance decides, it applies
the tally rule (Definition 2) to the agreed votes, at the cost `entry` per vote entry counted and
per item, as in VectorBatch; the decision time recorded includes that tally.

Byzantine validators: under `silent` they send nothing at all. Otherwise they check their
replicas as honest validators do (Phase 1, at the same CPU cost, so that a Byzantine leader that
follows the protocol opens its collect window when an honest leader would) and sign the inputs
of the strategy (strategies.py): truthful the states of their own replicas, promote 1 on every
held item, demote 0, split promote's input for group A and demote's for group B, and they take
part in the agreement as the protocol says, except as leaders, where `leader_fault` applies:
  follow      propose as the protocol says;
  equivocate  two different valid proposals to the two halves of the others, then silence;
  select      a proposal of exactly `needed` inputs: the coalition's own first, then the honest
              inputs that suit the strategy best (under demote those reporting the fewest
              correct replicas, otherwise those reporting the fewest corrupted ones).
A run stops at `deadline`; an item that a validator has not decided by then stays unverified
there.
"""
from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from vbsim.allocation import Allocation
from vbsim.encoding import RSA2048_PK, Suite
from vbsim.event.consensus import EQUIVOCATE, HONEST, IN, Instance, Proposal, make_proposal
from vbsim.event.cpu import CpuCosts
from vbsim.event.engine import Behavior, Message, Note, RunLog, Send, Step
from vbsim.event.hotstuff import HotStuffReplica, hotstuff_state
from vbsim.event.network import NetworkConfig
from vbsim.event.pbft import PbftReplica, pbft_state
from vbsim.event.vbcommon import DEFAULT_ITEM_BYTES, VBConfig
from vbsim.replicas import ReplicaStates
from vbsim.roles import Roles
from vbsim.strategies import STRATEGIES
from vbsim.tally import Verdict

DESIGNS = ("a", "b")
PROTOCOLS = ("pbft", "hotstuff", "dag")
LEADER_FAULTS = ("follow", "equivocate", "select")


@dataclass(frozen=True)
class BaselineConfig:
    """design a or b; protocol pbft or hotstuff, or dag for design (b) on a DAG (design_dag.py:
    Bullshark over a Narwhal DAG, whose round timer is tau_view and which ignores tau_collect); f:
    the tolerance of design (b) (sets of n - f Data Votes); the timers and the deadline in seconds
    from the task start."""
    design: str
    protocol: str
    f: int
    tau_collect: float
    tau_view: float
    deadline: float
    leader_fault: str = "follow"
    skew: float = 0.0
    encoding: str = "positional"
    suite: Suite = RSA2048_PK
    item_bytes: int = DEFAULT_ITEM_BYTES

    def __post_init__(self) -> None:
        for name, value, allowed in (("design", self.design, DESIGNS), ("protocol", self.protocol, PROTOCOLS),
                                     ("leader fault", self.leader_fault, LEADER_FAULTS)):
            if value not in allowed:
                raise ValueError(f"unknown {name} {value!r}; choose one of {allowed}")
        if self.design == "a" and self.protocol == "dag":
            raise ValueError("design (a) runs PBFT or HotStuff; the DAG runs design (b) only")
        if not 0 <= self.tau_collect < self.tau_view < math.inf:
            raise ValueError(f"need 0 <= tau_collect < tau_view < inf, got {self.tau_collect}, {self.tau_view}")
        if not 0 < self.deadline < math.inf:
            raise ValueError(f"the deadline must be positive and finite, got {self.deadline}")
        self.vb_config()

    def vb_config(self) -> VBConfig:
        """What make_shared needs (S_k, thresholds, sizes); VBConfig checks f, skew, encoding and
        item size. Its tau3 is not used by the baselines."""
        return VBConfig(self.f, self.tau_collect, 0.0, skew=self.skew, encoding=self.encoding, suite=self.suite,
                        item_bytes=self.item_bytes)


@dataclass(frozen=True)
class BaselineScenario:
    alloc: Allocation
    roles: Roles
    states: ReplicaStates
    strategy: str
    config: BaselineConfig
    network: NetworkConfig
    costs: CpuCosts
    schedule: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        n = self.alloc.n
        if self.roles.n != n or len(self.states.bad) != self.alloc.m:
            raise ValueError("roles, replica states and allocation must describe the same validators and items")
        if self.strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {self.strategy!r}; choose one of {STRATEGIES}")
        if 3 * self.config.f + 1 > n:
            raise ValueError(f"n = {n} validators cannot run with f = {self.config.f}: need n >= 3f + 1")
        if self.schedule is not None and (len(self.schedule) != n or not all(0 <= t < math.inf for t in self.schedule)):
            raise ValueError(f"the schedule needs one finite, non-negative time per validator ({n})")


def start_times(s: BaselineScenario, rng: random.Random) -> tuple[float, ...]:
    """Validator i starts at schedule[i] (default 0) plus U(0, skew), as in vbrun.py."""
    schedule = s.schedule if s.schedule is not None else (0.0,) * s.alloc.n
    skew = s.config.skew
    return tuple(t + skew * rng.random() if skew else t for t in schedule)


# Replicas ---------------------------------------------------------------------------------------

def replica(protocol: str, inst: Instance, policy: str = HONEST,
            select: Callable[[Instance, Proposal], Proposal] | None = None) -> Behavior:
    return (PbftReplica if protocol == "pbft" else HotStuffReplica)(inst, policy, select)


def replica_state(protocol: str, inst: Instance, pos: int, value: Any, setup_cost: float) -> Any:
    return (pbft_state if protocol == "pbft" else hotstuff_state)(inst, pos, value, setup_cost)


def biased_select(coalition: frozenset[int],
                  favour: Callable[[Any], int]) -> Callable[[Instance, Proposal], Proposal]:
    """A Byzantine leader's choice of exactly `needed` inputs: the coalition's first, then the
    honest inputs with the lowest `favour`, ties by position."""
    def select(inst: Instance, full: Proposal) -> Proposal:
        ranked = sorted(range(len(full.senders)),
                        key=lambda k: (full.senders[k] not in coalition, favour(full.values[k]), full.senders[k]))
        keep = sorted(ranked[:inst.needed])
        return make_proposal([full.senders[k] for k in keep], [full.values[k] for k in keep])
    return select


def byzantine_replica(config: BaselineConfig, inst: Instance, coalition: frozenset[int],
                      favour: Callable[[Any], int]) -> Behavior:
    policy = EQUIVOCATE if config.leader_fault == "equivocate" else HONEST
    select = biased_select(coalition, favour) if config.leader_fault == "select" else None
    return replica(config.protocol, inst, policy, select)


def hides(strategy: str) -> bool:
    """The aim of a Byzantine leader's selection: hide corrupted replicas, unless it accuses."""
    return strategy != "demote"


class Tallying:
    """Adds the tally of the agreed votes to the CPU time of the event in which the instance
    decides, so that the decision note carries the time at which the verdicts are known."""

    def __init__(self, inner: Behavior, cost: Callable[[Any], float]) -> None:
        self.inner, self.cost = inner, cost

    def start(self, state: Any, now: float) -> Step:
        return self._charged(self.inner.start(state, now))

    def receive(self, state: Any, message: Message, now: float) -> Step:
        return self._charged(self.inner.receive(state, message, now))

    def timer(self, state: Any, name: str, now: float) -> Step:
        return self._charged(self.inner.timer(state, name, now))

    def _charged(self, step: Step) -> Step:
        if not any(isinstance(e, Note) and e.key == "decide" for e in step.effects):
            return step
        return Step(step.state, step.cost + self.cost(step.state), step.effects)


class OwnInputs:
    """Replaces the input that a replica sends at its start by `sends`, which cost `cost` more
    to sign: a Byzantine validator under split signs one input per group."""

    def __init__(self, inner: Behavior, sends: tuple[Send, ...], cost: float) -> None:
        self.inner, self.sends, self.cost = inner, sends, cost

    def start(self, state: Any, now: float) -> Step:
        step = self.inner.start(state, now)
        kept = tuple(e for e in step.effects if not (isinstance(e, Send) and e.message.kind == IN))
        return Step(step.state, step.cost + self.cost, self.sends + kept)

    def receive(self, state: Any, message: Message, now: float) -> Step:
        return self.inner.receive(state, message, now)

    def timer(self, state: Any, name: str, now: float) -> Step:
        return self.inner.timer(state, name, now)


# Report -----------------------------------------------------------------------------------------

def decide_times(log: RunLog) -> dict[int, float]:
    """The time of each engine node's decision note."""
    times: dict[int, float] = {}
    for record in log.records:
        if record.key == "decide":
            times.setdefault(record.node, record.time)
    return times


@dataclass(frozen=True)
class BaselineReport:
    """Per item: the honest validators that learn its outcome (all honest ones in (b), its honest
    holders in (a)), the outcome they agreed on (INCONCLUSIVE also when nobody decided), and the
    time at which each of them decided it. `finishes` gives, per honest validator, when it had
    decided every item it learns (None if it had not by the deadline)."""
    m: int
    log: RunLog
    honest: tuple[int, ...]
    learners: tuple[tuple[int, ...], ...]
    outcome: tuple[Verdict, ...]
    decided: tuple[Mapping[int, float], ...]
    finishes: Mapping[int, float | None]

    def columns(self) -> tuple[tuple[Verdict, ...], ...]:
        """Per item, the verdict of each learner, INCONCLUSIVE where it did not decide."""
        return tuple(tuple(verdict if i in times else Verdict.INCONCLUSIVE for i in learners)
                     for learners, verdict, times in zip(self.learners, self.outcome, self.decided))

    def finish(self, validator: int) -> float | None:
        if validator not in self.finishes:
            raise ValueError(f"validator {validator} is not honest")
        return self.finishes[validator]


def agreed(proposals: Mapping[int, Proposal], where: str) -> Proposal | None:
    """The one proposal that honest replicas decided, if any; two would break agreement."""
    digests = {p.digest for p in proposals.values()}
    if len(digests) > 1:
        raise RuntimeError(f"{where}: honest validators decided different proposals")
    return next(iter(proposals.values()), None)
