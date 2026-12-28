"""Basic HotStuff (Yin et al., 2019) for one decision, the agreement layer of design (b).

Inputs are collected as in pbft.py. In view v the leader sends PROPOSE with its proposal and
the highest QC it knows (justify); a replica votes VOTE1 if the proposal is safe: it is the value
of its lock, or justify is newer than the lock. On quorum VOTE1 the leader forms the prepare QC
and sends PRECOMMIT; a replica keeps it as its highest QC and votes VOTE2; on quorum VOTE2 the
leader sends COMMIT with the precommit QC; a replica locks on it and votes VOTE3; on quorum VOTE3
the leader decides and sends DECIDE with the commit QC. Votes go to the leader only, so every
phase is linear in messages; without threshold signatures a QC carries quorum signatures.
With one decision, "the proposal extends justify" of safeNode becomes "the proposal is the
value justify certifies". A replica keeps every valid proposal it receives, voted for or not.
View change: a replica that has not decided when its view timer expires (tau_view, doubled at
each view) moves to the next view and sends NEWVIEW to its leader with its highest QC, the
proposal it certifies if known and, unless inputs were broadcast, its own input. That leader,
on quorum NEWVIEW messages, proposes the value of the highest QC that comes with its proposal,
or else all the inputs it holds or finds in the NEWVIEW messages (nothing is fetched), once its
collect window has closed as in pbft.py. A valid message from the leader of a later view moves
a replica to that view. A replica that has decided answers NEWVIEW with DECIDE and the proposal. EQUIVOCATE and
`select` model a Byzantine leader as in pbft.py.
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

__all__ = ["EQUIVOCATE", "HONEST", "HotStuffReplica", "HotStuffState", "NewView", "Propose", "hotstuff_state"]
PROPOSE, PRECOMMIT, COMMIT, DECIDE, NEWVIEW = "PROPOSE", "PRECOMMIT", "COMMIT", "DECIDE", "NEWVIEW"
VOTE1, VOTE2, VOTE3 = "VOTE1", "VOTE2", "VOTE3"
NEXT = {VOTE1: PRECOMMIT, VOTE2: COMMIT, VOTE3: DECIDE}   # the leader's message once a vote kind has a QC
ANSWER = {PRECOMMIT: VOTE2, COMMIT: VOTE3}               # a replica's vote on the leader's message
CARRIES = {PRECOMMIT: VOTE1, COMMIT: VOTE2, DECIDE: VOTE3}  # the QC each leader message carries


@dataclass(frozen=True)
class Propose:
    view: int
    proposal: Proposal
    justify: Certificate | None


@dataclass(frozen=True)
class Phase:
    """PRECOMMIT, COMMIT or DECIDE; a DECIDE that answers a NEWVIEW also carries the proposal."""
    view: int
    qc: Certificate
    proposal: Proposal | None = None


@dataclass(frozen=True)
class NewView:
    view: int
    qc: Certificate | None
    proposal: Proposal | None
    value: Any


@dataclass(frozen=True)
class HotStuffState:
    pos: int
    value: Any
    collected: tuple[Any, ...]
    setup_cost: float = 0.0
    view: int = 0
    window: int = -1                 # the last view whose collect window has closed (consensus.py)
    locked: Certificate | None = None
    high_qc: Certificate | None = None
    known: tuple[Proposal, ...] = ()
    voted: frozenset[tuple[int, str]] = frozenset()
    votes: frozenset[tuple[int, str, int, int]] = frozenset()
    formed: frozenset[tuple[int, str]] = frozenset()
    new_views: tuple[tuple[int, int, NewView], ...] = ()
    proposed_view: int = -1
    decided: Proposal | None = None
    decided_qc: Certificate | None = None
    answered: frozenset[int] = frozenset()
    mute: bool = False


def hotstuff_state(inst: Instance, pos: int, value: Any, setup_cost: float = 0.0) -> HotStuffState:
    if not 0 <= pos < inst.n or setup_cost < 0:
        raise ValueError(f"need a position in 0..{inst.n - 1} and a non-negative setup cost")
    empty = (None,) * inst.n
    return HotStuffState(pos, value, empty if value is None else with_input(empty, pos, value), setup_cost)


def _noted(state: HotStuffState, key: str, value: object = None) -> Step:
    return Step(state, effects=(Note(key, value),))


def _content(state: HotStuffState, digest: int) -> Proposal | None:
    return next((p for p in state.known if p.digest == digest), None)


def _learn(state: HotStuffState, proposal: Proposal | None) -> HotStuffState:
    if proposal is None or _content(state, proposal.digest) is not None:
        return state
    return replace(state, known=state.known + (proposal,))


def _newer(qc: Certificate | None, than: Certificate | None) -> bool:
    return qc is not None and (than is None or qc.view > than.view)


def _signatures(body: object) -> int:
    if isinstance(body, Propose):
        return len(body.proposal.senders) + (len(body.justify.signers) if body.justify else 0)
    if isinstance(body, Phase):
        return len(body.qc.signers) + (len(body.proposal.senders) if body.proposal else 0)
    if isinstance(body, NewView):
        qc = len(body.qc.signers) if body.qc else 0
        return qc + (len(body.proposal.senders) if body.proposal else 0) + (body.value is not None)
    return 0


class HotStuffReplica:
    def __init__(self, inst: Instance, policy: str = HONEST,
                 select: Callable[[Instance, Proposal], Proposal] | None = None) -> None:
        if policy not in POLICIES:
            raise ValueError(f"unknown policy {policy!r}; choose one of {POLICIES}")
        self.inst, self.policy, self.select = inst, policy, select
        self._handlers: dict[str, Callable[[HotStuffState, int, Message], Step]] = {
            IN: self._on_input, PROPOSE: self._on_propose, VOTE1: self._on_vote, VOTE2: self._on_vote,
            VOTE3: self._on_vote, PRECOMMIT: self._on_phase, COMMIT: self._on_phase, DECIDE: self._on_decide,
            NEWVIEW: self._on_new_view}

    def start(self, state: HotStuffState, now: float) -> Step:
        inst = self.inst
        sign = inst.costs.sign if state.value is not None else 0.0
        effects = input_sends(inst, state.pos, state.value) + (
            SetTimer(collect_timer(0), inst.collect_window(0)), SetTimer("view:0", inst.view_timeout(0)))
        return Step(state, state.setup_cost + sign, effects)

    def receive(self, state: HotStuffState, message: Message, now: float) -> Step:
        if state.mute:
            return Step(state)
        sender, handler = self.inst.positions.get(message.sender), self._handlers.get(message.kind)
        read = Step(state, self.inst.costs.verify * (1 + _signatures(message.body)))
        if sender is None or sender == state.pos or handler is None:
            return chain(read, lambda s: _noted(s, "invalid", (message.kind, message.sender)))
        return chain(read, lambda s: handler(s, sender, message))

    def timer(self, state: HotStuffState, name: str, now: float) -> Step:
        if state.mute:
            return Step(state)
        kind, _, number = name.partition(":")
        view = int(number)
        if kind == COLLECT:
            return self._maybe_lead(replace(state, window=max(state.window, view)))
        if state.decided is not None or view != state.view:
            return Step(state)
        return self._time_out(state, view + 1)

    # Helpers -------------------------------------------------------------------------------------

    def _send(self, state: HotStuffState, kind: str, size: int, body: object, to: tuple[int, ...]) -> Step:
        message = Message(kind, self.inst.nodes[state.pos], size, body)
        return Step(state, self.inst.costs.sign, (Send(message, to),))

    def _enter(self, state: HotStuffState, view: int) -> Step:
        inst = self.inst
        if view <= state.view:
            return Step(state)
        effects = (SetTimer(f"view:{view}", inst.view_timeout(view)),)
        if opens_window(inst, state.pos, view):
            effects += (SetTimer(collect_timer(view), inst.collect_window(view)),)
        return Step(replace(state, view=view), effects=effects)

    def _choose(self, full: Proposal) -> Proposal:
        chosen = full if self.select is None else self.select(self.inst, full)
        if not valid_proposal(self.inst, chosen):
            raise ValueError("the selection of a Byzantine leader returned an invalid proposal")
        return chosen

    def _vote(self, state: HotStuffState, kind: str, digest: int) -> Step:
        """Vote `kind` on `digest` in the current view: to the leader, or counted by the leader itself."""
        inst, view = self.inst, state.view
        if (view, kind) in state.voted:
            return Step(state)
        voted = replace(state, voted=state.voted | {(view, kind)})
        leader = inst.leader(view)
        if leader == state.pos:
            return self._count(voted, kind, view, digest, state.pos)
        return self._send(voted, kind, vote_bytes(inst), Vote(view, digest), (inst.nodes[leader],))

    # Inputs and proposals ------------------------------------------------------------------------

    def _on_input(self, state: HotStuffState, sender: int, message: Message) -> Step:
        if state.collected[sender] is not None or not self.inst.input_valid(sender, message.body):
            return Step(state)
        return self._maybe_lead(replace(state, collected=with_input(state.collected, sender, message.body)))

    def _proposal_size(self, proposal: Proposal, justify: Certificate | None) -> int:
        inst = self.inst
        qc = certificate_bytes(inst, justify) if justify else 0
        return framed(inst, inst.wire.view + proposal_bytes(inst, proposal) + qc)

    def _maybe_lead(self, state: HotStuffState) -> Step:
        inst, w = self.inst, state.view
        if state.decided is not None or inst.leader(w) != state.pos or state.proposed_view >= w:
            return Step(state)
        if w > 0:
            senders: dict[int, NewView] = {}
            for view, sender, body in state.new_views:
                if view == w and sender not in senders:
                    senders[sender] = body
            if len(senders) < inst.quorum:
                return Step(state)
            certified = [b for b in senders.values() if b.qc is not None and b.proposal is not None]
            if certified:
                best = max(certified, key=lambda b: b.qc.view)
                return self._propose(state, best.proposal, best.qc)
        full = full_proposal(inst, state.collected) if window_closed(inst, w, state.window) else None
        return Step(state) if full is None else self._propose(state, self._choose(full), None)

    def _propose(self, state: HotStuffState, proposal: Proposal, justify: Certificate | None) -> Step:
        inst, w = self.inst, state.view
        sends = leader_sends(inst, state.pos, proposal, self.policy if w == 0 else HONEST, PROPOSE,
                             lambda p: Propose(w, p, justify), lambda p: self._proposal_size(p, justify))
        if len(sends) > 1:
            return Step(replace(state, proposed_view=w, mute=True), inst.costs.sign * len(sends), sends)
        proposed = _learn(replace(state, proposed_view=w), proposal)
        step = Step(proposed, inst.costs.sign, sends)
        if not self._safe(proposed, proposal, justify):
            return step
        return chain(step, lambda s: self._vote(s, VOTE1, proposal.digest))

    @staticmethod
    def _safe(state: HotStuffState, proposal: Proposal, justify: Certificate | None) -> bool:
        """safeNode: the proposal is the value of justify, and the locked value or justify is newer than the lock."""
        if justify is not None and justify.digest != proposal.digest:
            return False
        lock = state.locked
        return lock is None or proposal.digest == lock.digest or (justify is not None and justify.view > lock.view)

    def _on_propose(self, state: HotStuffState, sender: int, message: Message) -> Step:
        inst, body = self.inst, message.body
        if (not isinstance(body, Propose) or state.decided is not None or body.view < state.view
                or sender != inst.leader(body.view) or not valid_proposal(inst, body.proposal)
                or (body.justify is not None and not certificate_valid(inst, body.justify))):
            return Step(state)

        def vote(s: HotStuffState) -> Step:
            if not self._safe(s, body.proposal, body.justify):
                return Step(s)
            return self._vote(s, VOTE1, body.proposal.digest)

        return chain(self._enter(_learn(state, body.proposal), body.view), vote)

    # Votes, QCs and the phases -------------------------------------------------------------------

    def _on_vote(self, state: HotStuffState, sender: int, message: Message) -> Step:
        body = message.body
        if not isinstance(body, Vote) or body.view != state.view or self.inst.leader(body.view) != state.pos:
            return Step(state)
        return self._count(state, message.kind, body.view, body.digest, sender)

    def _count(self, state: HotStuffState, kind: str, view: int, digest: int, sender: int) -> Step:
        inst = self.inst
        counted = replace(state, votes=state.votes | {(view, kind, digest, sender)})
        signers = tuple(sorted(s for v, k, d, s in counted.votes if (v, k, d) == (view, kind, digest)))
        if len(signers) < inst.quorum or (view, kind) in counted.formed:
            return Step(counted)
        qc = Certificate(view, digest, signers, kind)
        formed = replace(counted, formed=counted.formed | {(view, kind)})
        step = self._send(formed, NEXT[kind], framed(inst, certificate_bytes(inst, qc)), Phase(view, qc),
                          inst.others(state.pos))
        return chain(step, lambda s: self._after(s, NEXT[kind], qc))

    def _after(self, state: HotStuffState, kind: str, qc: Certificate) -> Step:
        """What a replica does on PRECOMMIT, COMMIT or DECIDE with `qc` (the leader too)."""
        if kind == DECIDE:
            return self._decide(state, qc, _content(state, qc.digest))
        if kind == PRECOMMIT:
            state = replace(state, high_qc=qc) if _newer(qc, state.high_qc) or state.high_qc is None else state
        else:
            state = replace(state, locked=qc) if _newer(qc, state.locked) or state.locked is None else state
        return self._vote(state, ANSWER[kind], qc.digest)

    def _on_phase(self, state: HotStuffState, sender: int, message: Message) -> Step:
        inst, body = self.inst, message.body
        if (not isinstance(body, Phase) or state.decided is not None or body.view < state.view
                or sender != inst.leader(body.view) or body.qc.view != body.view
                or body.qc.phase != CARRIES[message.kind] or not certificate_valid(inst, body.qc)):
            return Step(state)
        return chain(self._enter(state, body.view), lambda s: self._after(s, message.kind, body.qc))

    def _decide(self, state: HotStuffState, qc: Certificate, proposal: Proposal | None) -> Step:
        if state.decided is not None or proposal is None or proposal.digest != qc.digest:
            return Step(state)
        return _noted(replace(state, decided=proposal, decided_qc=qc), "decide", proposal.digest)

    def _on_decide(self, state: HotStuffState, sender: int, message: Message) -> Step:
        body = message.body
        if (not isinstance(body, Phase) or state.decided is not None or body.qc.phase != VOTE3
                or not certificate_valid(self.inst, body.qc)):
            return Step(state)
        if body.proposal is not None and not valid_proposal(self.inst, body.proposal):
            return Step(state)
        return self._decide(state, body.qc, body.proposal or _content(state, body.qc.digest))

    # View change ---------------------------------------------------------------------------------

    def _new_view_size(self, pos: int, body: NewView) -> int:
        inst = self.inst
        qc = certificate_bytes(inst, body.qc) if body.qc else 0
        proposal = proposal_bytes(inst, body.proposal) if body.proposal else 0
        carried = input_bytes(inst, pos, body.value) if body.value is not None else 0
        return framed(inst, inst.wire.view + qc + proposal + carried)

    def _time_out(self, state: HotStuffState, target: int) -> Step:
        inst = self.inst
        qc = state.high_qc
        body = NewView(target, qc, _content(state, qc.digest) if qc else None,
                       None if inst.broadcast_inputs else state.value)
        moved = self._enter(state, target)
        leader = inst.leader(target)
        if leader == state.pos:
            return chain(moved, lambda s: self._record(s, state.pos, body))
        return chain(moved, lambda s: self._send(s, NEWVIEW, self._new_view_size(state.pos, body), body,
                                                 (inst.nodes[leader],)))

    def _record(self, state: HotStuffState, sender: int, body: NewView) -> Step:
        inst = self.inst
        if any(v == body.view and s == sender for v, s, _ in state.new_views):
            return Step(state)
        if body.qc is not None and (body.proposal is None or body.proposal.digest != body.qc.digest
                                    or not certificate_valid(inst, body.qc)):
            body = replace(body, qc=None, proposal=None)
        recorded = replace(state, new_views=state.new_views + ((body.view, sender, body),))
        if body.value is not None and inst.input_valid(sender, body.value):
            recorded = replace(recorded, collected=with_input(recorded.collected, sender, body.value))
        if _newer(body.qc, recorded.high_qc):
            recorded = _learn(replace(recorded, high_qc=body.qc), body.proposal)
        quorum = len({s for v, s, _ in recorded.new_views if v == body.view}) >= inst.quorum
        if body.view > recorded.view and quorum:
            return chain(self._enter(recorded, body.view), self._maybe_lead)
        return self._maybe_lead(recorded)

    def _on_new_view(self, state: HotStuffState, sender: int, message: Message) -> Step:
        inst, body = self.inst, message.body
        if not isinstance(body, NewView) or inst.leader(body.view) != state.pos:
            return Step(state)
        if state.decided is not None:
            if sender in state.answered:
                return Step(state)
            answer = Phase(state.decided_qc.view, state.decided_qc, state.decided)
            size = framed(inst, certificate_bytes(inst, state.decided_qc) + proposal_bytes(inst, state.decided))
            return self._send(replace(state, answered=state.answered | {sender}), DECIDE, size, answer,
                              (inst.nodes[sender],))
        if body.view < state.view:
            return Step(state)
        return self._record(state, sender, body)
