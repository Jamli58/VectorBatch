"""A validator of design (b) on a DAG (DESIGN.md, Section 11): Narwhal's certified DAG, ordered by
the partially synchronous Bullshark (Algorithm 2 for the rounds, Appendix A for the commits).

Messages (dagwire.py): a validator sends each vertex it creates (HDR) to all; it acknowledges (ACK)
the first vertex it holds from a source for a round once it holds the certificates of the vertex's
edges; the source combines q acknowledgements, its own included, into a certificate (CERT) sent to
all. A vertex enters the DAG once the validator holds it, its certificate and every vertex it refers
to. A validator that holds a certificate but another version of the vertex pulls the certified one
(FETCH, SUPPLY) from the source, then from the other signers, one every round timer; one that holds
no version waits a round timer for the vertex before it pulls.
Rounds: Phase 1, then round 1; a validator leaves round r once it holds q vertices of r and, while
the round timer runs, the vertex of the leader of r (odd r) or q vertices of r with a strong edge to
the leader of r - 1 (even r); it jumps to a later round of which it holds q vertices. A leader with
f + 1 votes is committed and ordered (dagcore.py); once the leaders ordered bring n - f Data Votes,
the validator decides and creates no more vertices, but it still acknowledges, certifies, adds and
supplies vertices. CPU: the receiver checks each message's signature and those it embeds; each
message sent is signed once, except a SUPPLY, which forwards a vertex as its source signed it.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any

from vbsim.bits import bits_of
from vbsim.event.consensus import make_proposal
from vbsim.event.dagcore import add, agreed_votes, has_parents, leader, try_commit
from vbsim.event.dagplan import versions
from vbsim.event.dagstate import (DagConfig, DagState, candidates, edges_certified, flip, mask, put, valid_cert,
                                  valid_vertex)
from vbsim.event.dagwire import (ACK, CERT, FETCH, HDR, SUPPLY, Ack, Cert, Fetch, ack_bytes, cert_bytes, embedded,
                                 hdr_bytes)
from vbsim.event.engine import Message, Note, Send, SetTimer, Step, chain

ROUND, PULL = "round", "pull"


def _noted(state: DagState, key: str, value: object = None) -> Step:
    return Step(state, effects=(Note(key, value),))


def _hdr_size(config: DagConfig, v: Any) -> int:
    return hdr_bytes(config.wire, v, 0 if v.block is None else config.block_size(v.source, v.block))


def _pull_timer(round: int, source: int, attempt: int) -> str:
    return f"{PULL}:{round}:{source}:{attempt}"


# Rounds -----------------------------------------------------------------------------------------

def _enter(config: DagConfig, state: DagState, round: int) -> Step:
    """Enters `round`: creates and sends the validator's vertex (two versions if it equivocates or
    splits, after which an equivocator falls silent) and starts the round timer."""
    sent, equivocated = versions(state.dag, round, state.pos, state.block, state.plan, config.quorum,
                                 config.others(state.pos))
    first = sent[0][0]
    entered = replace(state, round=round, wait=True, mute=equivocated, own=state.own + tuple(v for v, _ in sent),
                      held=put(state.held, config.n, round, state.pos, first),
                      acks=state.acks + tuple((v.round, v.digest, 1 << state.pos) for v, _ in sent))
    sends = tuple(Send(Message(HDR, state.pos, _hdr_size(config, v), v), to) for v, to in sent if to)
    effects = (Note("round", round), SetTimer(f"{ROUND}:{round}", config.tau_round)) + sends
    return Step(entered, config.costs.sign * len(sent), effects)


def _ready(config: DagConfig, state: DagState) -> bool:
    r, dag = state.round, state.dag
    held = dag.mask(r)
    if held.bit_count() < config.quorum:
        return False
    if not state.wait:
        return True
    if r % 2:
        return dag.get(r, leader(r, config.n)) is not None
    lead = leader(r - 1, config.n)
    return sum(dag.get(r, s).strong >> lead & 1 for s in bits_of(held)) >= config.quorum


def _top_round(config: DagConfig, state: DagState) -> int:
    dag = state.dag
    return next((r for r in range(len(dag.masks), 0, -1) if dag.mask(r).bit_count() >= config.quorum), 0)


def _progress(config: DagConfig, state: DagState) -> Step:
    """Algorithm 2: jumps to the latest round of which the validator holds q vertices, or leaves
    the current round when it may, as often as it can."""
    if state.round == 0 or state.decided is not None or state.mute:
        return Step(state)
    top = _top_round(config, state)
    if top > state.round:
        return chain(_enter(config, state, top), lambda s: _progress(config, s))
    if _ready(config, state):
        return chain(_enter(config, state, state.round + 1), lambda s: _progress(config, s))
    return Step(state)


def _on_round_timer(config: DagConfig, state: DagState, round: int) -> Step:
    if round != state.round or state.decided is not None:
        return Step(state)
    return _progress(config, replace(state, wait=False))


# The DAG ----------------------------------------------------------------------------------------

def _decide(config: DagConfig, state: DagState) -> Step:
    votes = agreed_votes(state.order, config.needed)
    if votes is None:
        return Step(state)
    proposal = make_proposal([source for source, _ in votes], [block for _, block in votes])
    return _noted(replace(state, decided=proposal), "decide", proposal.digest)


def _after_insert(config: DagConfig, state: DagState, rounds: tuple[int, ...]) -> Step:
    """Commits the leaders that the new vertices vote for, decides, and moves on."""
    if state.decided is not None:
        return Step(state)
    order = state.order
    for r in rounds:
        if r >= 2:
            order = try_commit(state.dag, order, r - 1, config.faults)
    decided = _decide(config, replace(state, order=order))
    return chain(decided, lambda s: _progress(config, s))


def _cascade(config: DagConfig, state: DagState, low: int) -> Step:
    """Adds to the DAG every waiting vertex of round `low` or later whose parents it holds."""
    dag, waiting, rounds = state.dag, state.waiting, ()
    for r in range(low, len(waiting) + 1):
        for source in bits_of(mask(waiting, r)):
            v = state.holding(r, source)
            if has_parents(dag, v):
                dag, waiting = add(dag, v), flip(waiting, r, source, False)
                rounds = rounds if rounds and rounds[-1] == r else rounds + (r,)
    if not rounds:
        return Step(state)
    return _after_insert(config, replace(state, dag=dag, waiting=waiting), rounds)


def _insert_ready(config: DagConfig, state: DagState, round: int, source: int) -> Step:
    v, cert = state.holding(round, source), state.cert(round, source)
    if v is None or cert is None or v.digest != cert.digest or state.dag.get(round, source) is not None:
        return Step(state)
    return _cascade(config, replace(state, waiting=flip(state.waiting, round, source)), round)


# Certification ----------------------------------------------------------------------------------

def _ack_ready(config: DagConfig, state: DagState, round: int, source: int) -> Step:
    v = state.holding(round, source)
    if v is None or not mask(state.unacked, round) >> source & 1 or not edges_certified(state, v):
        return Step(state)
    ack = Message(ACK, state.pos, ack_bytes(config.wire), Ack(round, source, v.digest))
    return Step(replace(state, unacked=flip(state.unacked, round, source, False)), config.costs.sign,
                (Send(ack, (source,)),))


def _ack_unblocked(config: DagConfig, state: DagState, round: int) -> Step:
    """Acknowledges the held vertices of later rounds that waited for a certificate of `round`."""
    step = Step(state)
    for r in range(round + 1, len(state.unacked) + 1):
        for source in bits_of(mask(state.unacked, r)):
            step = chain(step, lambda s, r=r, source=source: _ack_ready(config, s, r, source))
    return step


def _pull(config: DagConfig, state: DagState, round: int, source: int, attempt: int) -> Step:
    """Asks the next candidate for a certified vertex that the validator does not hold."""
    cert, v = state.cert(round, source), state.holding(round, source)
    if cert is None or (v is not None and v.digest == cert.digest):
        return Step(state)
    asked = candidates(cert, state.pos)
    request = Message(FETCH, state.pos, ack_bytes(config.wire), Fetch(round, source, cert.digest))
    effects = (Send(request, (asked[attempt % len(asked)],)),
               SetTimer(_pull_timer(round, source, attempt + 1), config.tau_round))
    return Step(state, config.costs.sign, effects)


def _obtain(config: DagConfig, state: DagState, cert: Cert) -> Step:
    v = state.holding(cert.round, cert.source)
    if v is not None and v.digest == cert.digest:
        return _insert_ready(config, state, cert.round, cert.source)
    if v is None:
        return Step(state, effects=(SetTimer(_pull_timer(cert.round, cert.source, 0), config.tau_round),))
    return _pull(config, state, cert.round, cert.source, 0)


def _store_cert(config: DagConfig, state: DagState, cert: Cert) -> Step:
    stored = replace(state, certs=put(state.certs, config.n, cert.round, cert.source, cert),
                     certified=flip(state.certified, cert.round, cert.source))
    return chain(_ack_unblocked(config, stored, cert.round), lambda s: _obtain(config, s, cert))


def _certify(config: DagConfig, state: DagState, round: int, digest: int, signers: int) -> Step:
    """Certifies the validator's own vertex, the version that `signers` acknowledged."""
    cert = Cert(round, state.pos, digest, tuple(bits_of(signers)))
    version = next(v for v in state.own if (v.round, v.digest) == (round, digest))
    holding = replace(state, held=put(state.held, config.n, round, state.pos, version))
    message = Message(CERT, state.pos, cert_bytes(config.wire, len(cert.signers)), cert)
    sent = Step(holding, config.costs.sign, (Send(message, config.others(state.pos)),))
    return chain(sent, lambda s: _store_cert(config, s, cert))


# Messages ---------------------------------------------------------------------------------------

def _on_hdr(config: DagConfig, state: DagState, sender: int, v: Any) -> Step:
    if not valid_vertex(config, v) or v.source != sender:
        return _noted(state, "invalid", (HDR, sender))
    if state.holding(v.round, v.source) is not None:
        return Step(state)                                   # a second version is not acknowledged
    held = replace(state, held=put(state.held, config.n, v.round, v.source, v),
                   unacked=flip(state.unacked, v.round, v.source))
    return chain(_ack_ready(config, held, v.round, v.source), lambda s: _insert_ready(config, s, v.round, v.source))


def _on_ack(config: DagConfig, state: DagState, sender: int, ack: Any) -> Step:
    if not isinstance(ack, Ack) or ack.source != state.pos:
        return _noted(state, "invalid", (ACK, sender))
    if state.cert(ack.round, state.pos) is not None:
        return Step(state)                                   # certified already
    for k, (round, digest, signers) in enumerate(state.acks):
        if (round, digest) == (ack.round, ack.digest):
            more = signers | 1 << sender
            counted = replace(state, acks=state.acks[:k] + ((round, digest, more),) + state.acks[k + 1:])
            if more.bit_count() < config.quorum:
                return Step(counted)
            return _certify(config, counted, round, digest, more)
    return _noted(state, "invalid", (ACK, sender))


def _on_cert(config: DagConfig, state: DagState, sender: int, cert: Any) -> Step:
    if not valid_cert(config, cert) or cert.source != sender:
        return _noted(state, "invalid", (CERT, sender))
    if state.cert(cert.round, cert.source) is not None:
        return Step(state)
    return _store_cert(config, state, cert)


def _on_fetch(config: DagConfig, state: DagState, sender: int, fetch: Any) -> Step:
    if not isinstance(fetch, Fetch):
        return _noted(state, "invalid", (FETCH, sender))
    v = state.holding(fetch.round, fetch.source)
    if v is None or v.digest != fetch.digest:
        return Step(state)
    return Step(state, effects=(Send(Message(SUPPLY, state.pos, _hdr_size(config, v), v), (sender,)),))


def _on_supply(config: DagConfig, state: DagState, sender: int, v: Any) -> Step:
    if not valid_vertex(config, v):
        return _noted(state, "invalid", (SUPPLY, sender))
    cert, mine = state.cert(v.round, v.source), state.holding(v.round, v.source)
    if cert is None or cert.digest != v.digest or (mine is not None and mine.digest == v.digest):
        return Step(state)
    supplied = replace(state, held=put(state.held, config.n, v.round, v.source, v),
                       unacked=flip(state.unacked, v.round, v.source, False))
    return _insert_ready(config, supplied, v.round, v.source)


_HANDLERS = {HDR: _on_hdr, ACK: _on_ack, CERT: _on_cert, FETCH: _on_fetch, SUPPLY: _on_supply}


class DagNode:
    def __init__(self, config: DagConfig) -> None:
        self.config = config

    def start(self, state: DagState, now: float) -> Step:
        if state.mute:
            return Step(state)
        config = self.config
        entered = chain(Step(state, state.setup_cost), lambda s: _enter(config, s, 1))
        return chain(entered, lambda s: _progress(config, s))

    def receive(self, state: DagState, message: Message, now: float) -> Step:
        if state.mute:
            return Step(state)
        config, handler = self.config, _HANDLERS.get(message.kind)
        read = Step(state, config.costs.verify * (1 + embedded(message.kind, message.body)))
        if handler is None or not 0 <= message.sender < config.n or message.sender == state.pos:
            return chain(read, lambda s: _noted(s, "invalid", (message.kind, message.sender)))
        return chain(read, lambda s: handler(config, s, message.sender, message.body))

    def timer(self, state: DagState, name: str, now: float) -> Step:
        if state.mute:
            return Step(state)
        kind, _, rest = name.partition(":")
        if kind == ROUND:
            return _on_round_timer(self.config, state, int(rest))
        round, source, attempt = (int(part) for part in rest.split(":"))
        return _pull(self.config, state, round, source, attempt)
