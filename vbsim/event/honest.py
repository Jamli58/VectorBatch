"""The honest validator of VectorBatch at event level (Algorithm 1 of the paper).

Phase 1 checks the replicas of S_i; the validator then broadcasts its Data Vote and starts tau2.
It keeps the first valid Data Vote of each sender and tallies once, when tau2 has expired and
it holds at least n - f Data Votes, its own included; it then broadcasts its Commit Vote and
starts tau3. It decides (j, b) as soon as q_c Commit Votes, its own included, agree on
gamma[j] = b, before or after its own tally. When tau3 expires, undecided items stay unverified.
Equivocation: the first valid Data Vote and Commit Vote of each sender count; a later conflicting
one is rejected and logged (note "equivocation"). Honest validators do not relay.

The task ends at a validator once it has sent its Commit Vote and decided every item, or when
tau3 expires; it drops later messages unread. Every message it reads costs one signature check,
counted even when the message turns out to be invalid or redundant.

Start (the runner offsets each scheduled time by the clock skew): clock-based, at the
scheduled time; or message-based: at the scheduled time the validator sends INIT, on f + 1
INITs it sends its own if it has not, on 2f + 1 INITs (its own included) it starts.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from vbsim.bitslice import Counts, at_least_value
from vbsim.event.cpu import local_check_cost
from vbsim.event.engine import Message, Note, Send, SetTimer, Step, chain
from vbsim.event.vbcommon import (CV, DV, INIT, TAU2, TAU3, CommitVote, DataVote, Shared, commit_vote_size,
                                  data_vote_size, init_size, tally_votes, valid_commit_vote, valid_data_vote)


@dataclass(frozen=True)
class NodeState:
    index: int
    bad: int
    votes: tuple[DataVote | None, ...]
    commits: tuple[CommitVote | None, ...]
    inits: int = 0
    init_sent: bool = False
    started: bool = False
    tau2_expired: bool = False
    gamma: CommitVote | None = None
    correct_counts: Counts = Counts(())
    corrupted_counts: Counts = Counts(())
    decided_correct: int = 0
    decided_corrupted: int = 0
    done: bool = False

    @property
    def decided(self) -> int:
        return self.decided_correct | self.decided_corrupted


def initial_node_state(shared: Shared, index: int, bad: int) -> NodeState:
    """State of validator `index` before the task; `bad` is the mask of its corrupted replicas."""
    if not 0 <= index < shared.n:
        raise ValueError(f"validator {index} is not in 0..{shared.n - 1}")
    if bad & ~shared.held[index]:
        raise ValueError(f"validator {index} can only hold corrupted replicas of items in S_{index}")
    return NodeState(index, bad, (None,) * shared.n, (None,) * shared.n)


def _put(row: tuple[Any, ...], index: int, value: Any) -> tuple[Any, ...]:
    return row[:index] + (value,) + row[index + 1:]


def _noted(state: NodeState, key: str, value: object = None) -> Step:
    return Step(state, effects=(Note(key, value),))


class HonestValidator:
    """Stateless apart from the shared setup: one instance can serve every honest validator."""

    def __init__(self, shared: Shared) -> None:
        self.shared = shared
        self._handlers: dict[str, Callable[[NodeState, Message], Step]] = {
            INIT: self._on_init, DV: self._on_data_vote, CV: self._on_commit_vote}

    def start(self, state: NodeState, now: float) -> Step:
        if self.shared.config.start == "message":
            return self._send_init(state)
        return self._begin(state)

    def receive(self, state: NodeState, message: Message, now: float) -> Step:
        if state.done:
            return Step(state)
        read = Step(state, self.shared.costs.verify)
        handler = self._handlers.get(message.kind)
        if handler is None or not 0 <= message.sender < self.shared.n or message.sender == state.index:
            return chain(read, lambda s: _noted(s, "invalid", (message.kind, message.sender)))
        return chain(read, lambda s: handler(s, message))

    def timer(self, state: NodeState, name: str, now: float) -> Step:
        if state.done:
            return Step(state)
        if name == TAU2:
            return self._maybe_tally(replace(state, tau2_expired=True))
        if name == TAU3:
            undecided = self.shared.universe & ~state.decided
            return _noted(replace(state, done=True), "expire", undecided)
        raise ValueError(f"validator {state.index}: unknown timer {name!r}")

    # Start ---------------------------------------------------------------------------------------

    def _begin(self, state: NodeState) -> Step:
        s, i = self.shared, state.index
        vote = DataVote(s.held[i] & ~state.bad, state.bad)
        message = Message(DV, i, data_vote_size(s, i, vote), vote)
        cost = local_check_cost(s.costs, s.held_sizes[i], s.m, s.config.item_bytes) + s.costs.sign
        began = replace(state, started=True, votes=_put(state.votes, i, vote))
        return Step(began, cost, (Note("start"), Send(message, s.others(i)), SetTimer(TAU2, s.config.tau2)))

    def _send_init(self, state: NodeState) -> Step:
        if state.init_sent:
            return Step(state)
        s, i = self.shared, state.index
        sent = replace(state, init_sent=True, inits=state.inits | 1 << i)
        step = Step(sent, s.costs.sign, (Send(Message(INIT, i, init_size(s.config)), s.others(i)),))
        return chain(step, self._maybe_begin)

    def _maybe_begin(self, state: NodeState) -> Step:
        if state.started or state.inits.bit_count() < 2 * self.shared.config.f + 1:
            return Step(state)
        return self._begin(state)

    def _on_init(self, state: NodeState, message: Message) -> Step:
        if self.shared.config.start != "message":
            return Step(state)
        seen = replace(state, inits=state.inits | 1 << message.sender)
        step = self._send_init(seen) if seen.inits.bit_count() >= self.shared.config.f + 1 else Step(seen)
        return chain(step, self._maybe_begin)

    # Data Votes and the tally --------------------------------------------------------------------

    def _on_data_vote(self, state: NodeState, message: Message) -> Step:
        sender, body = message.sender, message.body
        if not valid_data_vote(self.shared, sender, body):
            return _noted(state, "invalid", (DV, sender))
        current = state.votes[sender]
        if current is not None:
            return self._repeated(state, message, current)
        if state.gamma is not None:
            return Step(state)
        return self._maybe_tally(replace(state, votes=_put(state.votes, sender, body)))

    @staticmethod
    def _repeated(state: NodeState, message: Message, first: DataVote | CommitVote) -> Step:
        """A second vote of one kind: a copy of the first is ignored, a conflicting one rejected and logged."""
        if message.body == first:
            return Step(state)
        return _noted(state, "equivocation", (message.kind, message.sender))

    def _maybe_tally(self, state: NodeState) -> Step:
        s = self.shared
        if state.gamma is not None or not state.tau2_expired:
            return Step(state)
        present = [k for k, vote in enumerate(state.votes) if vote is not None]
        if len(present) < s.n - s.config.f:
            return Step(state)
        gamma = tally_votes(s, [state.votes[k] for k in present])
        entries = sum(s.held_sizes[k] for k in present) + s.m
        message = Message(CV, state.index, commit_vote_size(s, gamma), gamma)
        tallied = self._count(replace(state, gamma=gamma), state.index, gamma)
        step = Step(tallied, entries * s.costs.entry + s.costs.sign,
                    (Note("tally"), Send(message, s.others(state.index)), SetTimer(TAU3, s.config.tau3)))
        return chain(step, self._decide)

    # Commit Votes and decisions ------------------------------------------------------------------

    def _on_commit_vote(self, state: NodeState, message: Message) -> Step:
        sender, body = message.sender, message.body
        if not valid_commit_vote(self.shared, body):
            return _noted(state, "invalid", (CV, sender))
        current = state.commits[sender]
        if current is not None:
            return self._repeated(state, message, current)
        counted = self._count(state, sender, body)
        return chain(Step(counted, self.shared.m * self.shared.costs.entry), self._decide)

    @staticmethod
    def _count(state: NodeState, sender: int, vote: CommitVote) -> NodeState:
        return replace(state, commits=_put(state.commits, sender, vote),
                       correct_counts=state.correct_counts.add(vote.correct),
                       corrupted_counts=state.corrupted_counts.add(vote.corrupted))

    def _decide(self, state: NodeState) -> Step:
        s = self.shared
        correct = at_least_value(state.correct_counts, s.qc, s.universe)
        corrupted = at_least_value(state.corrupted_counts, s.qc, s.universe)
        if correct & corrupted:
            raise RuntimeError(f"validator {state.index} holds two certificates for one item: "
                               "quorum intersection failed")
        fresh = (correct & ~state.decided_correct, corrupted & ~state.decided_corrupted)
        if not any(fresh):
            return self._maybe_complete(state)
        decided = replace(state, decided_correct=correct, decided_corrupted=corrupted)
        return chain(_noted(decided, "decide", fresh), self._maybe_complete)

    def _maybe_complete(self, state: NodeState) -> Step:
        if state.gamma is None or state.decided != self.shared.universe:
            return Step(state)
        return _noted(replace(state, done=True), "complete")
