"""Byzantine validators at event level, one per strategy of strategies.py.

  truthful  follows the protocol on its own replicas (the runner gives it an HonestValidator);
  silent    sends nothing;
  promote   at its start, a Data Vote of 1s on S_i and a Commit Vote `correct` on every item;
  demote    the same with 0s and `corrupted`;
  split     promote's messages to the honest validators of group A, demote's to group B (the
            groups of strategies.py: A holds the first ceil(h/2) honest validators by index).
Under message-based start the node also sends INIT, first. It reads nothing it receives; its
messages leave `delay` seconds after its start, Data Votes before Commit Votes. A Byzantine
validator signs each distinct message once, at the cost the shared setup gives.
"""
from __future__ import annotations

from typing import Any

from vbsim.event.engine import Message, Send, Step
from vbsim.event.vbcommon import (CV, DV, INIT, CommitVote, DataVote, Shared, commit_vote_size, data_vote_size,
                                  init_size)

SCRIPTED = ("promote", "demote", "split")


class Silent:
    def start(self, state: Any, now: float) -> Step:
        return Step(state)

    def receive(self, state: Any, message: Message, now: float) -> Step:
        return Step(state)

    def timer(self, state: Any, name: str, now: float) -> Step:
        return Step(state)


class Scripted(Silent):
    """Sends a fixed list of messages when it starts, and nothing else."""

    def __init__(self, sends: tuple[Send, ...], cost: float) -> None:
        self.sends, self.cost = sends, cost

    def start(self, state: Any, now: float) -> Step:
        return Step(state, self.cost, self.sends)


def _vote_pair(shared: Shared, index: int, positive: bool) -> tuple[Message, Message]:
    held = shared.held[index]
    dv = DataVote(held, 0) if positive else DataVote(0, held)
    cv = CommitVote(shared.universe, 0) if positive else CommitVote(0, shared.universe)
    return (Message(DV, index, data_vote_size(shared, index, dv), dv),
            Message(CV, index, commit_vote_size(shared, cv), cv))


def scripted(shared: Shared, index: int, strategy: str, group_b: int, delay: float = 0.0) -> Scripted:
    """The promote, demote or split node `index`; group_b is the mask of the honest validators
    that receive demote's messages under split (every other validator receives promote's)."""
    if strategy not in SCRIPTED:
        raise ValueError(f"no scripted Byzantine node for {strategy!r}; choose one of {SCRIPTED}")
    if delay < 0:
        raise ValueError(f"a send delay must be non-negative, got {delay}")
    others = shared.others(index)
    if strategy == "split":
        group_a = tuple(k for k in others if not group_b >> k & 1)
        plan = ((True, group_a), (False, tuple(k for k in others if group_b >> k & 1)))
    else:
        plan = ((strategy == "promote", others),)
    plan = tuple((positive, to) for positive, to in plan if to)
    pairs = tuple((_vote_pair(shared, index, positive), to) for positive, to in plan)
    init = Send(Message(INIT, index, init_size(shared.config)), others, delay)
    sends = ((init,) if shared.config.start == "message" else ()) \
        + tuple(Send(dv, to, delay) for (dv, _), to in pairs) + tuple(Send(cv, to, delay) for (_, cv), to in pairs)
    return Scripted(sends, len(sends) * shared.costs.sign)
