"""Event model of EdgeWatch (li2022edgewatch: Li et al., KDD 2022) for one sweep in which every
server investigates each of its replicas; DESIGN.md, Section 10.3. The vote level (edgewatch.py)
gives the verdicts; this module adds when they come, what they cost, and the bytes (watchwire.py).

Integrity consensus (Section 3, Steps 1-4), batched per pair: each owner sends one INV; a server
answers each INV with an SREQ; the owner answers with an SRES carrying sig_o on each shared item,
which the validator checks with Eq. 2 (a verification per item). Once a validator has the SRES of
every server it shares an item with (or at a deadline `wait` after its start, vbsim's choice: a
silent owner never answers), it broadcasts one IRM to every other server. A receiver checks Eq. 4
for each (owner, validator, item) once it holds both servers' signatures (each server's own
signatures from the start, the others' from their IRMs): one verification per check, sum_j
(n_j - [it holds j]) (n_j - 1) in all (eq4_checks). An owner concludes on an item once ceil(2k/3)
same honest results are in (k = n_j); the verdict on a replica is its owner's conclusion.

Block consensus (Section 4), one block per sweep with every transaction (Remark 2): once a server
has every other server's IRM and has sent its own (or at the deadline), its integrity phase is over;
a candidate then broadcasts its VRF ticket, and every server waits Delta (footnote 4). The leader is
the candidate with the greatest VRF value: phi candidates drawn among the honest servers (the most
reputable ones in the paper; reputations are not modelled, and every candidate is honest, to
EdgeWatch's advantage), as is the leader; Byzantine leaders and view changes are not simulated. When
its Delta ends, the leader packs its conclusions on every investigation and broadcasts the BLOCK;
a server validates it once its own integrity phase is over (the block's signature and VRF, and an
entry per investigation) and confirms; the leader broadcasts PRECOMMIT on ceil(2n/3) confirmations,
servers answer READY, and the leader broadcasts COMMIT on ceil(2n/3) of those.

CPU: a BLS signature or VRF output costs a signature, and an Eq. 2 or Eq. 4 check, a ticket or a
block-consensus signature a verification, of the run's suite (an underestimate of pairings, to
EdgeWatch's advantage); each server hashes and signs each of its replicas once; `entry` per item
entry. Byzantine servers: `truthful` runs the honest code (never as a candidate); `silent` sends
nothing; `promote`, `demote` and `split` invite and answer as owners, broadcast their IRM at time 0
(result true with a signature on the correct root, false with a random root, or one by the
receiver's group), and take no part in the block consensus.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace

from vbsim.allocation import Allocation
from vbsim.bits import bits_of, full_mask, transpose
from vbsim.bitslice import at_least
from vbsim.edgewatch import ACTIVE
from vbsim.event.byzantine import Silent
from vbsim.event.cpu import CpuCosts
from vbsim.event.engine import Behavior, Message, Note, RunLog, Send, SetTimer, Step, chain, simulate
from vbsim.event.network import NetworkConfig
from vbsim.event.watchcommon import IrmBody, WatchSetup, WatchState, WatchTiming, concluded, tally, watch_setup
from vbsim.event.watchwire import (BLOCK, COMMIT, CONFIRM, INV, IRM, PRECOMMIT, READY, SREQ, SRES, TICKET,
                                   block_size, certificate_size, invitation_size, result_size, sampling_request_size,
                                   sampling_response_size, ticket_size, vote_size)
from vbsim.peerscore import ReplicaVerdicts
from vbsim.replicas import ReplicaStates
from vbsim.roles import Roles
from vbsim.strategies import STRATEGIES

WAIT, DELTA, DECIDED, COMMITTED = "wait", "delta", "decided", "committed"


def _put(values: tuple[int, ...], index: int, value: int) -> tuple[int, ...]:
    return values[:index] + (value,) + values[index + 1:]


class _Honest:
    """An honest server (or a truthful Byzantine one): owner, validator and block-consensus member."""

    def __init__(self, setup: WatchSetup, me: int) -> None:
        self.s, self.me = setup, me

    def _prepare(self, state: WatchState) -> tuple[WatchState, float]:
        return (state, 0.0) if state.prepared else (replace(state, prepared=True), self.s.prepare(self.me))

    def _keep(self, state: WatchState, sender: int, result: IrmBody) -> tuple[tuple[int, IrmBody], ...]:
        return state.bodies + ((sender, result),) if self.me == self.s.leader else state.bodies

    def start(self, state: WatchState, now: float) -> Step:
        s, me = self.s, self.me
        targets = tuple(k for k in s.others(me) if s.shared[me][k])
        sends = (Send(Message(INV, me, invitation_size(s.held[me].bit_count(), s.m)), targets),) if targets else ()
        timer = (SetTimer(WAIT, s.timing.wait),) if math.isfinite(s.timing.wait) else ()
        opened = Step(replace(state, open=s.held[me]), len(targets) * s.costs.entry, sends + timer)
        return chain(opened, self._maybe_irm)

    def receive(self, state: WatchState, message: Message, now: float) -> Step:
        handlers = {INV: self._on_inv, SREQ: self._on_sreq, SRES: self._on_sres, IRM: self._on_irm,
                    TICKET: self._on_ticket, BLOCK: self._on_block, CONFIRM: self._on_confirm,
                    PRECOMMIT: self._on_precommit, READY: self._on_ready, COMMIT: self._on_commit}
        if message.kind not in handlers:
            raise ValueError(f"server {self.me} got an unexpected {message.kind}")
        return handlers[message.kind](state, message)

    def timer(self, state: WatchState, name: str, now: float) -> Step:
        if name == WAIT:
            sent = Step(state) if state.sent_irm else self._send_irm(state)
            return chain(sent, lambda st: Step(st) if st.over else self._phase_over(st))
        if name == DELTA:
            return self._pack(state) if self.me == self.s.leader else Step(state)
        raise ValueError(f"server {self.me} set no timer {name!r}")

    def _on_inv(self, state: WatchState, message: Message) -> Step:
        request = Message(SREQ, self.me, sampling_request_size())
        return Step(state, self.s.costs.entry, (Send(request, (message.sender,)),))

    def _on_sreq(self, state: WatchState, message: Message) -> Step:
        state, cost = self._prepare(state)
        s, me, v = self.s, self.me, message.sender
        response = Message(SRES, me, sampling_response_size(s.shared[me][v]), s.bad[me] & s.held[v])
        return Step(state, cost + s.shared[me][v] * s.costs.entry, (Send(response, (v,)),))

    def _on_sres(self, state: WatchState, message: Message) -> Step:
        state, cost = self._prepare(state)
        s, me, o = self.s, self.me, message.sender
        items = s.held[me] & s.held[o]
        results = _put(state.results, o, items & ~message.body & ~s.bad[me])
        checked = replace(state, results=results, responded=state.responded | 1 << o)
        return chain(Step(checked, cost + items.bit_count() * s.costs.verify), self._maybe_irm)

    def _maybe_irm(self, state: WatchState) -> Step:
        if state.sent_irm or self.s.sharing(self.me) & ~state.responded:
            return Step(state)
        return self._send_irm(state)

    def _send_irm(self, state: WatchState) -> Step:
        state, cost = self._prepare(state)
        s, me = self.s, self.me
        result = IrmBody(s.held[me] & ~s.bad[me], state.results, state.responded)
        entries = sum(s.shared[me][o] for o in bits_of(state.responded))
        message = Message(IRM, me, result_size(s.n, s.held[me].bit_count(), entries), result)
        sent = replace(state, sent_irm=True, bodies=self._keep(state, me, result))
        return chain(Step(sent, cost + entries * s.costs.entry, (Send(message, s.others(me)),)), self._maybe_over)

    def _on_irm(self, state: WatchState, message: Message) -> Step:
        s, me, x, result = self.s, self.me, message.sender, message.body
        mine = sum(s.shared[x][u] for u in bits_of(state.received & result.covered) if u != x)
        theirs = sum(s.shared[x][u] for u in bits_of(state.received & ~(1 << me)) if state.covers[u] >> x & 1)
        true, false = tally(s, me, x, result, state.true, state.false)
        counted = replace(state, received=state.received | 1 << x, covers=_put(state.covers, x, result.covered),
                          true=true, false=false, bodies=self._keep(state, x, result))
        return chain(chain(Step(counted, (mine + theirs) * s.costs.verify), self._conclude), self._maybe_over)

    def _conclude(self, state: WatchState) -> Step:
        valid = at_least(state.true, self.s.q, state.open)
        corrupt = at_least(state.false, self.s.q, state.open) & ~valid
        if not valid | corrupt:
            return Step(state)
        decided = replace(state, valid=state.valid | valid, corrupt=state.corrupt | corrupt,
                          open=state.open & ~(valid | corrupt))
        return Step(decided, 0.0, (Note(DECIDED, (valid | corrupt).bit_count()),))

    def _maybe_over(self, state: WatchState) -> Step:
        if state.over or not state.sent_irm or state.received != full_mask(self.s.n):
            return Step(state)
        return self._phase_over(state)

    def _phase_over(self, state: WatchState) -> Step:
        s, me = self.s, self.me
        ticket = (Send(Message(TICKET, me, ticket_size()), s.others(me)),) if me in s.candidates else ()
        effects = ticket + (SetTimer(DELTA, s.timing.delta),)
        return chain(Step(replace(state, over=True), s.costs.sign if ticket else 0.0, effects), self._validate)

    def _on_ticket(self, state: WatchState, message: Message) -> Step:
        return Step(state, self.s.costs.verify)

    def _pack(self, state: WatchState) -> Step:
        s = self.s
        count, rewarded = concluded(s, state.bodies)
        block = Send(Message(BLOCK, self.me, block_size(s.n, rewarded), count), s.others(self.me))
        return Step(replace(state, votes=(1, 0)), s.costs.sign + count * s.costs.entry, (block,))

    def _on_block(self, state: WatchState, message: Message) -> Step:
        return self._validate(replace(state, block=message.body))

    def _validate(self, state: WatchState) -> Step:
        if not state.over or state.block is None or state.confirmed:
            return Step(state)
        s = self.s
        cost = 2 * s.costs.verify + state.block * s.costs.entry + s.costs.sign
        return Step(replace(state, confirmed=True), cost, (Send(Message(CONFIRM, self.me, vote_size()), (s.leader,)),))

    def _on_confirm(self, state: WatchState, message: Message) -> Step:
        s = self.s
        confirms, readies = state.votes
        counted = replace(state, votes=(confirms + 1, readies))
        if confirms + 1 != s.q2n:
            return Step(counted, s.costs.verify)
        precommit = Message(PRECOMMIT, self.me, certificate_size(s.q2n))
        return Step(replace(counted, votes=(confirms + 1, 1)), s.costs.verify + s.costs.sign,
                    (Send(precommit, s.others(self.me)),))

    def _on_precommit(self, state: WatchState, message: Message) -> Step:
        s = self.s
        ready = Message(READY, self.me, vote_size())
        return Step(state, (1 + s.q2n) * s.costs.verify + s.costs.sign, (Send(ready, (s.leader,)),))

    def _on_ready(self, state: WatchState, message: Message) -> Step:
        s = self.s
        confirms, readies = state.votes
        counted = replace(state, votes=(confirms, readies + 1))
        if readies + 1 != s.q2n:
            return Step(counted, s.costs.verify)
        commit = Message(COMMIT, self.me, certificate_size(s.q2n))
        return Step(counted, s.costs.verify + s.costs.sign, (Send(commit, s.others(self.me)), Note(COMMITTED)))

    def _on_commit(self, state: WatchState, message: Message) -> Step:
        return Step(state, (1 + self.s.q2n) * self.s.costs.verify, (Note(COMMITTED),))


class _Scripted(Silent):
    """promote, demote or split: an owner like an honest one, an IRM at time 0 by rule, nothing else."""

    def __init__(self, setup: WatchSetup, me: int, strategy: str) -> None:
        self.s, self.me, self.strategy = setup, me, strategy

    def _promotes(self, k: int) -> bool:
        return self.strategy == "promote" or (self.strategy == "split" and not self.s.group_b >> k & 1)

    def start(self, state: object, now: float) -> Step:
        s, me = self.s, self.me
        targets = tuple(k for k in s.others(me) if s.shared[me][k])
        sends = [Send(Message(INV, me, invitation_size(s.held[me].bit_count(), s.m)), targets)] if targets else []
        covered = s.sharing(me)
        size = result_size(s.n, s.held[me].bit_count(), sum(s.shared[me][o] for o in bits_of(covered)))
        promoting = IrmBody(s.held[me], tuple(s.held[me] & s.held[o] if covered >> o & 1 else 0 for o in range(s.n)),
                            covered)
        for body, wanted in ((promoting, True), (IrmBody(0, (0,) * s.n, covered), False)):
            group = tuple(k for k in s.others(me) if self._promotes(k) == wanted)
            if group:
                sends.append(Send(Message(IRM, me, size, body), group))
        return Step(state, 0.0, tuple(sends))

    def receive(self, state: object, message: Message, now: float) -> Step:
        if message.kind != SREQ:
            return Step(state)
        s, me, v = self.s, self.me, message.sender
        response = Message(SRES, me, sampling_response_size(s.shared[me][v]), s.bad[me] & s.held[v])
        return Step(state, 0.0, (Send(response, (v,)),))


@dataclass(frozen=True)
class WatchReport:
    """Verdicts on the replicas of honest servers (their owners' conclusions), the log, the honest
    servers, the candidates and the leader."""
    verdicts: ReplicaVerdicts
    log: RunLog
    honest: tuple[int, ...]
    candidates: tuple[int, ...]
    leader: int

    def _times(self, key: str) -> list[float]:
        return [r.time for r in self.log.records if r.key == key and r.node in self.honest]

    @property
    def latency(self) -> float:
        """When the last honest owner reached its last conclusion (0 if none came)."""
        return max(self._times(DECIDED), default=0.0)

    @property
    def commit(self) -> float:
        """When the last honest server committed the block (inf if one never did)."""
        times = self._times(COMMITTED)
        return max(times) if len(times) == len(self.honest) else math.inf

    @property
    def finished(self) -> float:
        """Share of the honest servers with a conclusion on each of their replicas."""
        return sum(not self.log.states[i].open for i in self.honest) / len(self.honest)


def _behavior(setup: WatchSetup, roles: Roles, strategy: str, i: int) -> Behavior:
    if not roles.byzantine >> i & 1 or strategy == "truthful":
        return _Honest(setup, i)
    return _Scripted(setup, i, strategy) if strategy in ACTIVE else Silent()


def _start(roles: Roles, strategy: str, i: int, drawn: float) -> float | None:
    if not roles.byzantine >> i & 1 or strategy == "truthful":
        return drawn
    return 0.0 if strategy in ACTIVE else None


def run_watch(alloc: Allocation, roles: Roles, states: ReplicaStates, strategy: str, timing: WatchTiming,
              network: NetworkConfig, costs: CpuCosts, rng: random.Random) -> WatchReport:
    """One sweep; rng draws the start times, the candidates and their VRF values, then the links."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; choose one of {STRATEGIES}")
    if len(states.bad) != alloc.m or roles.n != alloc.n:
        raise ValueError("the roles and the replica states must fit the allocation")
    n, honest = alloc.n, tuple(bits_of(roles.honest))
    drawn = [timing.skew * rng.random() for _ in range(n)]
    candidates = tuple(sorted(rng.sample(honest, min(timing.candidates, len(honest)))))
    values = [rng.random() for _ in candidates]
    leader = candidates[values.index(max(values))]
    setup = watch_setup(alloc, roles, states, timing, costs, frozenset(candidates), leader)
    behaviors = tuple(_behavior(setup, roles, strategy, i) for i in range(n))
    initial = tuple(WatchState((0,) * n, (0,) * n, 1 << i) for i in range(n))
    log = simulate(behaviors, initial, tuple(_start(roles, strategy, i, drawn[i]) for i in range(n)), network, rng)
    per = [(log.states[i].corrupt, log.states[i].valid) if roles.honest >> i & 1 else (0, 0) for i in range(n)]
    verdicts = ReplicaVerdicts(transpose([f for f, _ in per], alloc.m), transpose([c for _, c in per], alloc.m))
    return WatchReport(verdicts, log, honest, candidates, leader)
