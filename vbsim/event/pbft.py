"""PBFT (Castro and Liskov, 1999) for one decision, the agreement layer of designs (a) and (b).

Inputs: every participant signs its input and sends it to the leader of view 0 (to everyone
with broadcast_inputs); once tau_collect has passed, the leader proposes all the inputs it
holds, if they are at least `needed`. Normal case in view v: the leader sends PRE-PREPARE; a
backup that accepts it sends PREPARE(v, d) to all; a replica holding the pre-prepare and
quorum - 1 prepares from backups is prepared and sends COMMIT(v, d) to all; quorum commits, its
own included, decide.
View change: a replica that has not decided when its view timer expires (tau_view, doubled at
each view) moves to view v + 1 and sends VIEW-CHANGE with its highest prepared certificate, the
proposal it certifies and, unless inputs were broadcast, its own input; view changes for higher
views from f + 1 replicas make a replica join the smallest of those views. The new leader, on
quorum view changes, sends NEW-VIEW with them and a pre-prepare for the proposal prepared in
the highest view, or else for all the inputs it holds or finds in the view changes, once
2 tau_collect have passed since it entered the view: unless inputs were broadcast, they reach a
new leader only with the view changes, so it waits for them as the leader of view 0 does, twice
as long (Instance.collect_window; with broadcast inputs, it has held them since the start and
does not wait again). A view change carries the prepared proposal itself, so no proposal is
ever fetched (an upper bound on the bytes: PBFT sends a digest and fetches the request). A
replica that has decided answers a view change with DECIDED (its commit certificate and the
proposal), as PBFT's state transfer would.
A Byzantine leader is modelled by a policy: EQUIVOCATE sends two different valid proposals to
the two halves of the others and then stays silent; `select` replaces the choice of inputs.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from vbsim.event.consensus import (COLLECT, EQUIVOCATE, HONEST, IN, POLICIES, Certificate, Instance, Proposal, Vote,
                                   certificate_bytes, certificate_valid, collect_timer, framed, full_proposal,
                                   input_bytes, input_sends, leader_sends, opens_window, proposal_bytes, valid_proposal,
                                   vote_bytes, window_closed, with_input)
from vbsim.event.engine import Message, Note, Send, SetTimer, Step, chain

__all__ = ["EQUIVOCATE", "HONEST", "PbftReplica", "PbftState", "pbft_state"]
PP, P, C, VC, NV, DECIDED = "PP", "P", "C", "VC", "NV", "DECIDED"


@dataclass(frozen=True)
class PrePrepare:
    view: int
    proposal: Proposal


@dataclass(frozen=True)
class ViewChange:
    view: int
    prepared: Certificate | None
    proposal: Proposal | None
    value: Any


@dataclass(frozen=True)
class NewView:
    view: int
    changes: tuple[tuple[int, ViewChange], ...]
    proposal: Proposal


@dataclass(frozen=True)
class Decided:
    certificate: Certificate
    proposal: Proposal


@dataclass(frozen=True)
class PbftState:
    pos: int
    value: Any
    collected: tuple[Any, ...]
    setup_cost: float = 0.0
    view: int = 0
    window: int = -1                 # the last view whose collect window has closed (consensus.py)
    proposed: bool = False
    accepted: Proposal | None = None
    prepares: frozenset[tuple[int, int]] = frozenset()
    commits: frozenset[tuple[int, int]] = frozenset()
    commit_sent: bool = False
    prepared: Certificate | None = None
    prepared_proposal: Proposal | None = None
    changes: tuple[tuple[int, int, ViewChange], ...] = ()
    change_sent: int = 0
    new_view_sent: int = 0
    future: tuple[Message, ...] = ()
    decided: Proposal | None = None
    decided_cert: Certificate | None = None
    answered: frozenset[int] = frozenset()
    mute: bool = False


def pbft_state(inst: Instance, pos: int, value: Any, setup_cost: float = 0.0) -> PbftState:
    """Participant `pos` with input `value` (None: none) and `setup_cost` seconds of CPU work
    before it signs its input (the local check of Phase 1)."""
    if not 0 <= pos < inst.n or setup_cost < 0:
        raise ValueError(f"need a position in 0..{inst.n - 1} and a non-negative setup cost")
    empty = (None,) * inst.n
    return PbftState(pos, value, empty if value is None else with_input(empty, pos, value), setup_cost)


def _view_timer(view: int) -> str:
    return f"view:{view}"


def _noted(state: PbftState, key: str, value: object = None) -> Step:
    return Step(state, effects=(Note(key, value),))


def _signatures(body: object) -> int:
    """Signatures inside a message besides its own, which a receiver checks."""
    if isinstance(body, PrePrepare):
        return len(body.proposal.senders)
    if isinstance(body, ViewChange):
        prepared = len(body.prepared.signers) + len(body.proposal.senders) if body.prepared and body.proposal else 0
        return prepared + (body.value is not None)
    if isinstance(body, NewView):
        return sum(1 + _signatures(change) for _, change in body.changes) + len(body.proposal.senders)
    if isinstance(body, Decided):
        return len(body.certificate.signers) + len(body.proposal.senders)
    return 0


class PbftReplica:
    def __init__(self, inst: Instance, policy: str = HONEST,
                 select: Callable[[Instance, Proposal], Proposal] | None = None) -> None:
        if policy not in POLICIES:
            raise ValueError(f"unknown policy {policy!r}; choose one of {POLICIES}")
        self.inst, self.policy, self.select = inst, policy, select
        self._handlers: dict[str, Callable[[PbftState, int, Message], Step]] = {
            IN: self._on_input, PP: self._on_pre_prepare, P: self._on_vote, C: self._on_vote,
            VC: self._on_view_change, NV: self._on_new_view, DECIDED: self._on_decided}

    def start(self, state: PbftState, now: float) -> Step:
        inst = self.inst
        sign = inst.costs.sign if state.value is not None else 0.0
        effects = input_sends(inst, state.pos, state.value) + (
            SetTimer(collect_timer(0), inst.collect_window(0)), SetTimer(_view_timer(0), inst.view_timeout(0)))
        return Step(state, state.setup_cost + sign, effects)

    def receive(self, state: PbftState, message: Message, now: float) -> Step:
        if state.mute:
            return Step(state)
        sender, handler = self.inst.positions.get(message.sender), self._handlers.get(message.kind)
        read = Step(state, self.inst.costs.verify * (1 + _signatures(message.body)))
        if sender is None or sender == state.pos or handler is None:
            return chain(read, lambda s: _noted(s, "invalid", (message.kind, message.sender)))
        return chain(read, lambda s: handler(s, sender, message))

    def timer(self, state: PbftState, name: str, now: float) -> Step:
        if state.mute:
            return Step(state)
        kind, _, number = name.partition(":")
        view = int(number)
        if kind == COLLECT:
            return chain(self._maybe_propose(replace(state, window=max(state.window, view))), self._maybe_new_view)
        if state.decided is not None or view != state.view:
            return Step(state)
        return self._change_view(state, view + 1)

    # Sizes ---------------------------------------------------------------------------------------

    def _pp_bytes(self, proposal: Proposal) -> int:
        return framed(self.inst, self.inst.wire.view + proposal_bytes(self.inst, proposal))

    def _vc_bytes(self, pos: int, body: ViewChange) -> int:
        inst = self.inst
        prepared = (certificate_bytes(inst, body.prepared) + proposal_bytes(inst, body.proposal)
                    if body.prepared and body.proposal else 0)
        carried = input_bytes(inst, pos, body.value) if body.value is not None else 0
        return framed(inst, inst.wire.view + prepared + carried)

    def _nv_bytes(self, body: NewView) -> int:
        changes = sum(self._vc_bytes(pos, change) for pos, change in body.changes)
        return framed(self.inst, self.inst.wire.view + changes + self._pp_bytes(body.proposal))

    # Inputs and the leader's proposal ------------------------------------------------------------

    def _on_input(self, state: PbftState, sender: int, message: Message) -> Step:
        if state.collected[sender] is not None or not self.inst.input_valid(sender, message.body):
            return Step(state)
        collected = replace(state, collected=with_input(state.collected, sender, message.body))
        return chain(self._maybe_propose(collected), self._maybe_new_view)

    def _choose(self, full: Proposal) -> Proposal:
        if self.select is None:
            return full
        chosen = self.select(self.inst, full)
        if not valid_proposal(self.inst, chosen):
            raise ValueError("the selection of a Byzantine leader returned an invalid proposal")
        return chosen

    def _maybe_propose(self, state: PbftState) -> Step:
        inst = self.inst
        if state.proposed or state.view != 0 or inst.leader(0) != state.pos or not window_closed(inst, 0, state.window):
            return Step(state)
        full = full_proposal(inst, state.collected)
        if full is None:
            return Step(state)
        full = self._choose(full)
        sends = leader_sends(inst, state.pos, full, self.policy, PP, lambda p: PrePrepare(0, p), self._pp_bytes)
        if len(sends) > 1:
            return Step(replace(state, proposed=True, mute=True), inst.costs.sign * len(sends), sends)
        return chain(Step(replace(state, proposed=True, accepted=full), inst.costs.sign, sends), self._check_prepared)

    # Normal case ---------------------------------------------------------------------------------

    def _on_pre_prepare(self, state: PbftState, sender: int, message: Message) -> Step:
        body = message.body
        if (not isinstance(body, PrePrepare) or body.view != 0 or state.view != 0 or state.decided is not None
                or state.accepted is not None or sender != self.inst.leader(0)
                or not valid_proposal(self.inst, body.proposal)):
            return Step(state)
        return self._accept(state, body.proposal)

    def _accept(self, state: PbftState, proposal: Proposal) -> Step:
        inst = self.inst
        accepted = replace(state, accepted=proposal)
        if inst.leader(state.view) == state.pos:
            return self._replay(accepted)
        vote = Message(P, inst.nodes[state.pos], vote_bytes(inst), Vote(state.view, proposal.digest))
        own = replace(accepted, prepares=accepted.prepares | {(proposal.digest, state.pos)})
        return chain(Step(own, inst.costs.sign, (Send(vote, inst.others(state.pos)),)), self._replay)

    def _on_vote(self, state: PbftState, sender: int, message: Message) -> Step:
        body = message.body
        if not isinstance(body, Vote) or state.decided is not None or body.view < state.view:
            return Step(state)
        if body.view > state.view:
            return Step(replace(state, future=state.future + (message,)))
        if message.kind == C:
            return self._check_decided(replace(state, commits=state.commits | {(body.digest, sender)}))
        if sender == self.inst.leader(state.view):
            return Step(state)
        return self._check_prepared(replace(state, prepares=state.prepares | {(body.digest, sender)}))

    def _replay(self, state: PbftState) -> Step:
        """Messages buffered for the view just entered, then the prepared check."""
        due = tuple(m for m in state.future if m.body.view == state.view)
        step = Step(replace(state, future=tuple(m for m in state.future if m.body.view > state.view)))
        for message in due:
            step = chain(step, lambda s, m=message: self._on_vote(s, self.inst.positions[m.sender], m))
        return chain(step, self._check_prepared)

    def _check_prepared(self, state: PbftState) -> Step:
        inst, proposal = self.inst, state.accepted
        if proposal is None or state.commit_sent or state.decided is not None:
            return Step(state)
        signers = tuple(s for d, s in state.prepares if d == proposal.digest)
        if len(signers) < inst.quorum - 1:
            return Step(state)
        cert = Certificate(state.view, proposal.digest, tuple(sorted(signers + (inst.leader(state.view),))))
        vote = Message(C, inst.nodes[state.pos], vote_bytes(inst), Vote(state.view, proposal.digest))
        prepared = replace(state, prepared=cert, prepared_proposal=proposal, commit_sent=True,
                           commits=state.commits | {(proposal.digest, state.pos)})
        return chain(Step(prepared, inst.costs.sign, (Send(vote, inst.others(state.pos)),)), self._check_decided)

    def _check_decided(self, state: PbftState) -> Step:
        proposal = state.accepted
        if proposal is None or not state.commit_sent or state.decided is not None:
            return Step(state)
        signers = tuple(sorted(s for d, s in state.commits if d == proposal.digest))
        if len(signers) < self.inst.quorum:
            return Step(state)
        decided = replace(state, decided=proposal, decided_cert=Certificate(state.view, proposal.digest, signers))
        return _noted(decided, "decide", proposal.digest)

    # View change ---------------------------------------------------------------------------------

    def _change_view(self, state: PbftState, target: int) -> Step:
        inst = self.inst
        if target <= state.change_sent or state.decided is not None:
            return Step(state)
        body = ViewChange(target, state.prepared, state.prepared_proposal,
                          None if inst.broadcast_inputs else state.value)
        message = Message(VC, inst.nodes[state.pos], self._vc_bytes(state.pos, body), body)
        moved = replace(state, view=target, change_sent=target, accepted=None, prepares=frozenset(),
                        commits=frozenset(), commit_sent=False, changes=state.changes + ((target, state.pos, body),))
        effects = (Send(message, inst.others(state.pos)), SetTimer(_view_timer(target), inst.view_timeout(target)))
        if opens_window(inst, state.pos, target):
            effects += (SetTimer(collect_timer(target), inst.collect_window(target)),)
        return chain(Step(moved, inst.costs.sign, effects), self._maybe_new_view)

    def _on_view_change(self, state: PbftState, sender: int, message: Message) -> Step:
        inst, body = self.inst, message.body
        if not isinstance(body, ViewChange):
            return Step(state)
        if state.decided is not None:
            return self._answer(state, sender)
        if body.view < state.view or any(w == body.view and s == sender for w, s, _ in state.changes):
            return Step(state)
        recorded = replace(state, changes=state.changes + ((body.view, sender, body),))
        if body.value is not None and inst.input_valid(sender, body.value):
            recorded = replace(recorded, collected=with_input(recorded.collected, sender, body.value))
        higher = {s: w for w, s, _ in recorded.changes if w > recorded.view}
        if len(higher) >= inst.tolerance + 1:
            return self._change_view(recorded, min(higher.values()))
        return self._maybe_new_view(recorded)

    def _new_view_proposal(self, state: PbftState, bodies: list[ViewChange]) -> Proposal | None:
        prepared = [b for b in bodies if b.prepared is not None and b.proposal is not None]
        if prepared:
            return max(prepared, key=lambda b: b.prepared.view).proposal
        if not window_closed(self.inst, state.view, state.window):
            return None
        full = full_proposal(self.inst, state.collected)
        return None if full is None else self._choose(full)

    def _maybe_new_view(self, state: PbftState) -> Step:
        inst, w = self.inst, state.view
        if w == 0 or inst.leader(w) != state.pos or state.new_view_sent >= w or state.decided is not None:
            return Step(state)
        first: dict[int, ViewChange] = {}
        for view, sender, body in state.changes:
            if view == w and sender not in first and len(first) < inst.quorum:
                first[sender] = body
        if len(first) < inst.quorum:
            return Step(state)
        proposal = self._new_view_proposal(state, list(first.values()))
        if proposal is None:
            return Step(state)
        body = NewView(w, tuple(sorted(first.items())), proposal)
        message = Message(NV, inst.nodes[state.pos], self._nv_bytes(body), body)
        sent = replace(state, new_view_sent=w, accepted=proposal)
        return chain(Step(sent, inst.costs.sign, (Send(message, inst.others(state.pos)),)), self._replay)

    def _valid_new_view(self, body: NewView) -> bool:
        inst = self.inst
        if len({pos for pos, _ in body.changes}) < inst.quorum or any(c.view != body.view for _, c in body.changes):
            return False
        if not valid_proposal(inst, body.proposal):
            return False
        prepared = [c for _, c in body.changes if c.prepared is not None]
        return not prepared or max(prepared, key=lambda c: c.prepared.view).prepared.digest == body.proposal.digest

    def _on_new_view(self, state: PbftState, sender: int, message: Message) -> Step:
        inst, body = self.inst, message.body
        if (not isinstance(body, NewView) or state.decided is not None or body.view < state.view
                or (body.view == state.view and state.accepted is not None)
                or sender != inst.leader(body.view) or not self._valid_new_view(body)):
            return Step(state)
        timer: tuple[SetTimer, ...] = ()
        if body.view > state.view:
            state = replace(state, view=body.view, change_sent=max(state.change_sent, body.view), prepares=frozenset(),
                            commits=frozenset(), commit_sent=False)
            timer = (SetTimer(_view_timer(body.view), inst.view_timeout(body.view)),)
        return chain(Step(state, effects=timer), lambda s: self._accept(s, body.proposal))

    # Decided replicas --------------------------------------------------------------------------------

    def _answer(self, state: PbftState, sender: int) -> Step:
        inst = self.inst
        if sender in state.answered or state.decided_cert is None:
            return Step(state)
        size = framed(inst, certificate_bytes(inst, state.decided_cert) + proposal_bytes(inst, state.decided))
        message = Message(DECIDED, inst.nodes[state.pos], size, Decided(state.decided_cert, state.decided))
        return Step(replace(state, answered=state.answered | {sender}), inst.costs.sign,
                    (Send(message, (inst.nodes[sender],)),))

    def _on_decided(self, state: PbftState, sender: int, message: Message) -> Step:
        body, inst = message.body, self.inst
        if (state.decided is not None or not isinstance(body, Decided) or not certificate_valid(inst, body.certificate)
                or body.proposal.digest != body.certificate.digest or not valid_proposal(inst, body.proposal)):
            return Step(state)
        return _noted(replace(state, decided=body.proposal, decided_cert=body.certificate), "decide",
                      body.proposal.digest)
