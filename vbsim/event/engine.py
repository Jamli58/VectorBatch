"""Discrete-event engine of the event-level simulator (DESIGN.md, Section 2).

Nodes are pure state machines (Behavior): given their state and an event, they return a Step
holding the new state, the CPU time the event costs, and effects: messages to send, timers to
set, notes to record. Each node has one first-in-first-out CPU: an event starts when the CPU is
free, and its effects take place once its CPU time has elapsed. A broadcast leaves the sender's
uplink one copy at a time, in the order of `to`; each copy crosses its link (network.py) and the
receiver's downlink, first come first served. Several nodes can run on one host (the
validator machine): they share its CPU, uplink and downlink, and the RunLog counts CPU time and
bytes per host; nodes on one host never message each other. The mutable bookkeeping stays
inside `simulate`, which returns an immutable RunLog.
"""
from __future__ import annotations

import heapq
import itertools
import math
import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Protocol, Union

from vbsim.event.network import NetworkConfig, propagation

START, ARRIVE, DELIVER, TIMER = range(4)


@dataclass(frozen=True)
class Message:
    kind: str
    sender: int
    size: int
    body: object = None


@dataclass(frozen=True)
class Send:
    """Copies of `message` to each node of `to`, entering the uplink `delay` seconds after the
    event's CPU time (a delay lets Byzantine nodes send late)."""
    message: Message
    to: tuple[int, ...]
    delay: float = 0.0


@dataclass(frozen=True)
class SetTimer:
    name: str
    delay: float


@dataclass(frozen=True)
class Note:
    key: str
    value: object = None


Effect = Union[Send, SetTimer, Note]


@dataclass(frozen=True)
class Step:
    state: Any
    cost: float = 0.0
    effects: tuple[Effect, ...] = ()


def chain(first: Step, follow: Callable[[Any], Step]) -> Step:
    """Runs `follow` on the state that `first` leaves; CPU costs add up, effects keep their order."""
    second = follow(first.state)
    return Step(second.state, first.cost + second.cost, first.effects + second.effects)


class Behavior(Protocol):
    def start(self, state: Any, now: float) -> Step: ...

    def receive(self, state: Any, message: Message, now: float) -> Step: ...

    def timer(self, state: Any, name: str, now: float) -> Step: ...


@dataclass(frozen=True)
class Record:
    node: int
    time: float
    key: str
    value: object


@dataclass(frozen=True)
class RunLog:
    """states and records per node; sent bytes and messages (by kind) and CPU time per host."""
    states: tuple[Any, ...]
    records: tuple[Record, ...]
    sent_bytes: tuple[Mapping[str, int], ...]
    sent_messages: tuple[Mapping[str, int], ...]
    cpu_busy: tuple[float, ...]
    end_time: float
    events: int


class _Run:
    """Bookkeeping of one simulation; used only inside simulate()."""

    def __init__(self, behaviors: Sequence[Behavior], states: Sequence[Any], network: NetworkConfig,
                 rng: random.Random, hosts: tuple[int, ...]) -> None:
        h = max(hosts, default=-1) + 1
        self.behaviors, self.states, self.network, self.rng = behaviors, list(states), network, rng
        self.hosts = hosts
        self.queue: list[tuple[float, int, int, int, Any]] = []
        self.seq = itertools.count()
        self.cpu_free, self.cpu_busy = [0.0] * h, [0.0] * h
        self.uplink_free, self.downlink_free = [0.0] * h, [0.0] * h
        self.bytes: list[Counter[str]] = [Counter() for _ in range(h)]
        self.messages: list[Counter[str]] = [Counter() for _ in range(h)]
        self.records: list[Record] = []
        self.events, self.last = 0, 0.0

    def push(self, time: float, kind: int, node: int, payload: Any = None) -> None:
        heapq.heappush(self.queue, (time, next(self.seq), kind, node, payload))

    def handle(self, time: float, kind: int, node: int, payload: Any) -> None:
        host = self.hosts[node]
        if kind == ARRIVE:
            done = max(time, self.downlink_free[host]) + payload.size / self.network.downlink
            self.downlink_free[host] = done
            self.push(done, DELIVER, node, payload)
            return
        behavior, state = self.behaviors[node], self.states[node]
        start = max(time, self.cpu_free[host])
        if kind == START:
            step = behavior.start(state, start)
        elif kind == DELIVER:
            step = behavior.receive(state, payload, start)
        else:
            step = behavior.timer(state, payload, start)
        self.apply(node, start, step)

    def apply(self, node: int, start: float, step: Step) -> None:
        if not step.cost >= 0:
            raise ValueError(f"node {node} returned a negative CPU cost {step.cost}")
        finish = start + step.cost
        host = self.hosts[node]
        self.states[node] = step.state
        self.cpu_free[host] = finish
        self.cpu_busy[host] += step.cost
        for effect in step.effects:
            if isinstance(effect, Send):
                self.send(node, finish, effect)
            elif isinstance(effect, SetTimer):
                self.push(finish + effect.delay, TIMER, node, effect.name)
            elif isinstance(effect, Note):
                self.records.append(Record(node, finish, effect.key, effect.value))
            else:
                raise TypeError(f"node {node} returned an unknown effect {effect!r}")

    def send(self, node: int, finish: float, effect: Send) -> None:
        message, host, hosts = effect.message, self.hosts[node], self.hosts
        if (message.size < 0 or effect.delay < 0
                or any(not 0 <= d < len(self.states) or hosts[d] == host for d in effect.to)):
            raise ValueError(f"node {node} sent an invalid message {message.kind} to {effect.to}")
        if not effect.to:
            return
        per_copy = message.size / self.network.uplink
        direct = math.isinf(self.network.downlink)
        clock = max(finish + effect.delay, self.uplink_free[host])
        for dest in effect.to:
            clock += per_copy
            self.push(propagation(self.network, self.rng, host, hosts[dest], clock), DELIVER if direct else ARRIVE,
                      dest, message)
        self.uplink_free[host] = clock
        self.bytes[host][message.kind] += message.size * len(effect.to)
        self.messages[host][message.kind] += len(effect.to)

    def log(self) -> RunLog:
        return RunLog(tuple(self.states), tuple(sorted(self.records, key=lambda r: r.time)),
                      tuple(MappingProxyType(dict(c)) for c in self.bytes),
                      tuple(MappingProxyType(dict(c)) for c in self.messages),
                      tuple(self.cpu_busy), max([self.last] + self.cpu_free), self.events)


def simulate(behaviors: Sequence[Behavior], states: Sequence[Any], starts: Sequence[float | None],
             network: NetworkConfig, rng: random.Random, until: float = math.inf,
             max_events: int = 100_000_000, hosts: Sequence[int] | None = None) -> RunLog:
    """Runs until no event is left or the next one is later than `until`; starts[i] is the time
    at which node i starts (None: never); hosts[i] is the host that node i runs on (default: its
    own, hosts 0..n-1)."""
    if not len(behaviors) == len(states) == len(starts):
        raise ValueError("need one behavior, one state and one start time per node")
    placement = tuple(range(len(behaviors))) if hosts is None else tuple(hosts)
    if len(placement) != len(behaviors) or min(placement, default=0) < 0:
        raise ValueError("need one non-negative host per node")
    run = _Run(behaviors, states, network, rng, placement)
    for node, at in enumerate(starts):
        if at is not None:
            if at < 0:
                raise ValueError(f"start times must be non-negative, got {at} for node {node}")
            run.push(at, START, node)
    while run.queue and run.queue[0][0] <= until:
        time, _, kind, node, payload = heapq.heappop(run.queue)
        run.events += 1
        if run.events > max_events:
            raise RuntimeError(f"more than {max_events} events; the protocol does not seem to end")
        run.last = time
        run.handle(time, kind, node, payload)
    return run.log()
