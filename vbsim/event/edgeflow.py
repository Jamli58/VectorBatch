"""Event model of one EdgeBatch task (Li et al., IEEE TMC 25(3), 2026: Section V and its Fig. 4),
for the comparison with VectorBatch (DESIGN.md, Section 2).

The outcome is the port's (task.py, run_task, which draws from the generator first); this module
adds when each step happens, what it costs, and the bytes it sends. Nodes 0..N-1 are the edge
servers, node N is VerSC (the smart contract and its ledger), node N+1 is the DON. The messages,
with the contents the paper gives them:
  REQ     initiator -> VerSC, a transaction: <ID_I, D_I, reward>;
  INV     VerSC -> every other server, once REQ is confirmed: <req_no, ID_I, D_I, reward>;
  ANS     server -> VerSC: <req_no, ID_i, V_i>; a server that covers nothing answers with an empty
          V_i (vbsim's choice: the paper sets no deadline for the answers, and VerSC must know
          when they are all in);
  CANDS   VerSC -> DON, once every server has answered: what the DON reads from the ledger, that
          is req_no, D_I and, per candidate, its ID, V_i, its reputations on V_i, its timeliness;
  RESULT  DON -> VerSC, a transaction: the ranked combinations, after the CSA (CPU time `csa`,
          measured with measure_csa) and `don` seconds for the agreement among the DON's nodes;
  ASK     VerSC -> each member of combination l with a non-empty A_i: <req_no, Cid_l, A_i, rho>;
  ASKI    VerSC -> initiator, with the first ASK only: <req_no, rho>; the initiator's proof does
          not depend on the combination, and the authors' code computes it once;
  RES     member -> VerSC, a transaction: <ID_i, req_no, Cid_l, PR_i>;
  RESI    initiator -> VerSC, a transaction: <ID_I, PR_I>.
VerSC confirms a transaction `tx` seconds after it arrives (T_tx; the authors' code sleeps 0.5 s),
which gives the (2 + k') T_tx of the paper's Section VI for k' combinations tried. Once the proofs
of combination l and the initiator's are confirmed, VerSC concludes intact on a match, corrupt
after the last combination, and otherwise asks combination l + 1; without any combination it
concludes unverified once RESULT is confirmed. Settlement (Phase 3) takes no further time.

Costs: a server that proves items hashes each of them in full (item_bytes x hash_byte, as the
authors' generate_proof does); a deviating Byzantine member submits its proof at once, without
hashing (under collude it would in fact wait for the initiator's proof on the ledger, so this
only shortens the task). Every message is signed by its sender and checked by its receiver, and
carries the signed header of VectorBatch's messages (encoding.py), so that byte counts compare;
the paper sizes none of its fields, and Fields holds vbsim's sizes. An item set goes as a list
of item indices or as a bitmap over the M items, whichever is shorter. Not modelled, all to
EdgeBatch's advantage: the replication of the ledger and the traffic of the DON's agreement.
"""
from __future__ import annotations

import math
import random
import statistics
import time
from collections.abc import Sequence
from dataclasses import astuple, dataclass, replace
from typing import Any

from vbsim.edgebatch.csa import Candidate, select
from vbsim.edgebatch.params import EdgeParams
from vbsim.edgebatch.task import Adversary, EdgeState, EdgeTask, Proofs, responses, run_task, view_of
from vbsim.encoding import INDEX_BYTES, RSA2048_PK, Suite, header_bytes, index_bytes
from vbsim.event.cpu import CpuCosts
from vbsim.event.engine import Message, Note, RunLog, Send, SetTimer, Step, simulate
from vbsim.event.network import NetworkConfig
from vbsim.event.vbcommon import DEFAULT_ITEM_BYTES

REQ, INV, ANS, CANDS, RESULT = "REQ", "INV", "ANS", "CANDS", "RESULT"
ASK, ASKI, RES, RESI = "ASK", "ASKI", "RES", "RESI"
TRANSACTIONS = frozenset((REQ, RESULT, RES, RESI))


@dataclass(frozen=True)
class Fields:
    """Bytes of the fields that the paper names but does not size (vbsim's choice). rep_entry is
    the low end of the 8-16 bytes per reputation entry of the paper's Section VI; timeliness is
    the score alone (the 32-64 bytes of metadata per server there also hold timestamps)."""
    req_no: int = 4
    reward: int = 8
    cid: int = 4
    rho: int = 32
    proof: int = 32
    rep_entry: int = 8
    timeliness: int = 8

    def __post_init__(self) -> None:
        if any(value < 0 for value in astuple(self)):
            raise ValueError(f"field sizes must be non-negative, got {self}")


@dataclass(frozen=True)
class EdgeTiming:
    """csa: CPU seconds of the DON's CSA (measure_csa); tx: T_tx, the confirmation time of a
    transaction (the authors' code: 0.5 s; the paper: 0.5-3 s with PBFT); don: seconds of the
    DON's own agreement on its result; item_bytes: the size of an item, as in VectorBatch."""
    csa: float
    tx: float = 0.5
    don: float = 0.0
    item_bytes: int = DEFAULT_ITEM_BYTES
    suite: Suite = RSA2048_PK
    fields: Fields = Fields()

    def __post_init__(self) -> None:
        for name, value in (("csa", self.csa), ("tx", self.tx), ("don", self.don)):
            if not 0 <= value < math.inf:
                raise ValueError(f"{name} must be a finite, non-negative number of seconds, got {value}")
        if self.item_bytes < 0:
            raise ValueError(f"the item size must be non-negative, got {self.item_bytes}")


@dataclass(frozen=True)
class EdgeFlowReport:
    """The port's task, the time at which VerSC concluded it, and the run's log (hosts 0..N-1 the
    servers, N VerSC, N + 1 the DON)."""
    task: EdgeTask
    end: float
    log: RunLog


def set_bytes(count: int, m: int) -> int:
    """Bytes of a set of `count` of the M items: a list of indices or a bitmap, whichever is shorter."""
    if m < 1 or not 0 <= count <= m:
        raise ValueError(f"need 0 <= count <= M and M >= 1, got {count} items of {m}")
    return min(count * index_bytes(m), -(-m // 8))


@dataclass(frozen=True)
class _Wire:
    """Message sizes: the signed header plus the paper's fields."""
    header: int
    fields: Fields
    m: int

    def items(self, mask: int) -> int:
        return set_bytes(mask.bit_count(), self.m)

    def req(self, target: int) -> int:
        return self.header + INDEX_BYTES + self.items(target) + self.fields.reward

    def inv(self, target: int) -> int:
        return self.header + self.fields.req_no + INDEX_BYTES + self.items(target) + self.fields.reward

    def ans(self, claim: int) -> int:
        return self.header + self.fields.req_no + INDEX_BYTES + self.items(claim)

    def cands(self, target: int, pool: Sequence[Candidate]) -> int:
        f = self.fields
        per_candidate = sum(INDEX_BYTES + self.items(c.coverage) + c.coverage.bit_count() * f.rep_entry
                            + f.timeliness for c in pool)
        return self.header + f.req_no + self.items(target) + per_candidate

    def result(self, combinations: Sequence[Sequence[int]]) -> int:
        f = self.fields
        return self.header + f.req_no + sum(f.cid + len(combo) * INDEX_BYTES for combo in combinations)

    def ask(self, assigned: int) -> int:
        f = self.fields
        return self.header + f.req_no + f.cid + self.items(assigned) + f.rho

    def aski(self) -> int:
        return self.header + self.fields.req_no + self.fields.rho

    def res(self) -> int:
        f = self.fields
        return self.header + INDEX_BYTES + f.req_no + f.cid + f.proof

    def resi(self) -> int:
        return self.header + INDEX_BYTES + self.fields.proof


@dataclass(frozen=True)
class _Plan:
    """The port's task, and what the nodes need to replay it: per server the items it answers
    with (0 for the initiator and for a server that covers nothing), and the candidates."""
    servers: int
    initiator: int
    target: int
    claims: tuple[int, ...]
    pool: tuple[Candidate, ...]
    adversary: Adversary
    task: EdgeTask

    @property
    def contract(self) -> int:
        return self.servers

    @property
    def don(self) -> int:
        return self.servers + 1

    def asked(self, index: int) -> tuple[tuple[int, int], ...]:
        """The members of combination `index` that prove some items, with those items."""
        pairs = zip(self.task.combinations[index], self.task.assignments[index])
        return tuple((member, items) for member, items in pairs if items)


def _plan(holdings: Sequence[int], initiator: int, adversary: Adversary, task: EdgeTask) -> _Plan:
    target = holdings[initiator]
    pool = responses(holdings, target, initiator, adversary) if target else ()
    coverage = {candidate.server: candidate.coverage for candidate in pool}
    claims = tuple(coverage.get(server, 0) for server in range(len(holdings)))
    return _Plan(len(holdings), initiator, target, claims, pool, adversary, task)


class _Server:
    """Edge server `me`: the initiator sends the request and proves D_I when asked; the others
    answer the invitation and prove their assigned items when asked."""

    def __init__(self, me: int, plan: _Plan, wire: _Wire, costs: CpuCosts, per_item: float) -> None:
        self.me, self.plan, self.wire, self.costs, self.per_item = me, plan, wire, costs, per_item

    def start(self, state: Any, now: float) -> Step:
        if self.me != self.plan.initiator:
            raise ValueError(f"server {self.me} is not the initiator and does not start")
        request = Message(REQ, self.me, self.wire.req(self.plan.target))
        return Step(state, self.costs.sign, (Send(request, (self.plan.contract,)),))

    def receive(self, state: Any, message: Message, now: float) -> Step:
        if message.kind == INV:
            return self._reply(state, Message(ANS, self.me, self.wire.ans(self.plan.claims[self.me])), 0.0)
        if message.kind == ASKI:
            proof = Message(RESI, self.me, self.wire.resi())
            return self._reply(state, proof, self.plan.target.bit_count() * self.per_item)
        if message.kind == ASK:
            index, assigned = message.body
            hashing = 0.0 if self.plan.adversary.deviates(self.me) else assigned.bit_count() * self.per_item
            return self._reply(state, Message(RES, self.me, self.wire.res(), index), hashing)
        raise ValueError(f"server {self.me} got an unexpected {message.kind}")

    def timer(self, state: Any, name: str, now: float) -> Step:
        raise ValueError(f"server {self.me} set no timer, got {name!r}")

    def _reply(self, state: Any, message: Message, work: float) -> Step:
        cost = self.costs.verify + work + self.costs.sign
        return Step(state, cost, (Send(message, (self.plan.contract,)),))


@dataclass(frozen=True)
class _Ledger:
    """VerSC's state: the transactions received (confirmation timer `tx<i>` for the i-th), the
    answers in, the combination under verification, the members whose proof for it is
    confirmed, whether the initiator's proof is, and the verdict."""
    pending: tuple[Message, ...] = ()
    answers: int = 0
    index: int = 0
    confirmed: frozenset[int] = frozenset()
    initiator_proof: bool = False
    verdict: str | None = None


class _Contract:
    """VerSC, replaying the port's task: invitation, candidates to the DON, then the combinations
    in order until the one that matched, or all of them."""

    def __init__(self, plan: _Plan, wire: _Wire, costs: CpuCosts, tx: float) -> None:
        self.plan, self.wire, self.costs, self.tx = plan, wire, costs, tx

    def start(self, state: _Ledger, now: float) -> Step:
        raise ValueError("VerSC does not start on its own")

    def receive(self, state: _Ledger, message: Message, now: float) -> Step:
        if message.kind in TRANSACTIONS:
            confirm = SetTimer(f"tx{len(state.pending)}", self.tx)
            return Step(replace(state, pending=state.pending + (message,)), self.costs.verify, (confirm,))
        if message.kind != ANS:
            raise ValueError(f"VerSC got an unexpected {message.kind}")
        counted = replace(state, answers=state.answers + 1)
        if counted.answers < self.plan.servers - 1:
            return Step(counted, self.costs.verify)
        candidates = Message(CANDS, self.plan.contract, self.wire.cands(self.plan.target, self.plan.pool))
        return Step(counted, self.costs.verify + self.costs.sign, (Send(candidates, (self.plan.don,)),))

    def timer(self, state: _Ledger, name: str, now: float) -> Step:
        message = state.pending[int(name[2:])]
        if message.kind == REQ:
            others = tuple(i for i in range(self.plan.servers) if i != self.plan.initiator)
            invitation = Message(INV, self.plan.contract, self.wire.inv(self.plan.target))
            return Step(state, self.costs.sign, (Send(invitation, others),))
        if message.kind == RESULT:
            return self._ask(state, 0) if self.plan.task.combinations else self._conclude(state, "unverified")
        if message.kind == RESI:
            return self._compare(replace(state, initiator_proof=True))
        if message.body != state.index:
            raise RuntimeError(f"a proof for combination {message.body} came while verifying {state.index}")
        return self._compare(replace(state, confirmed=state.confirmed | {message.sender}))

    def _ask(self, state: _Ledger, index: int) -> Step:
        contract = self.plan.contract
        sends = tuple(Send(Message(ASK, contract, self.wire.ask(items), (index, items)), (member,))
                      for member, items in self.plan.asked(index))
        if index == 0:
            sends += (Send(Message(ASKI, contract, self.wire.aski()), (self.plan.initiator,)),)
        return Step(replace(state, index=index, confirmed=frozenset()), len(sends) * self.costs.sign, sends)

    def _compare(self, state: _Ledger) -> Step:
        members = {member for member, _ in self.plan.asked(state.index)}
        if not (state.initiator_proof and members <= state.confirmed):
            return Step(state)
        if state.index == self.plan.task.matched:
            return self._conclude(state, "intact")
        if state.index + 1 == len(self.plan.task.combinations):
            return self._conclude(state, "corrupt")
        return self._ask(state, state.index + 1)

    @staticmethod
    def _conclude(state: _Ledger, verdict: str) -> Step:
        return Step(replace(state, verdict=verdict), 0.0, (Note("conclude", verdict),))


class _Don:
    """The DON: reads the candidates, runs the CSA, agrees on the ranked list, and submits it."""

    def __init__(self, plan: _Plan, wire: _Wire, costs: CpuCosts, timing: EdgeTiming) -> None:
        self.plan, self.wire, self.costs, self.timing = plan, wire, costs, timing

    def start(self, state: Any, now: float) -> Step:
        raise ValueError("the DON does not start on its own")

    def receive(self, state: Any, message: Message, now: float) -> Step:
        if message.kind != CANDS:
            raise ValueError(f"the DON got an unexpected {message.kind}")
        result = Message(RESULT, self.plan.don, self.wire.result(self.plan.task.combinations))
        cost = self.costs.verify + self.timing.csa + self.costs.sign
        return Step(state, cost, (Send(result, (self.plan.contract,), self.timing.don),))

    def timer(self, state: Any, name: str, now: float) -> Step:
        raise ValueError(f"the DON set no timer, got {name!r}")


def _conclusion(log: RunLog, contract: int, task: EdgeTask) -> float:
    notes = [record for record in log.records if record.node == contract and record.key == "conclude"]
    if len(notes) != 1 or notes[0].value != task.verdict:
        raise RuntimeError(f"VerSC concluded {[r.value for r in notes]}, the port {task.verdict!r}")
    return notes[0].time


def run_edge_task(rng: random.Random, holdings: Sequence[int], proofs: Proofs, state: EdgeState, initiator: int,
                  adversary: Adversary, params: EdgeParams, timing: EdgeTiming, network: NetworkConfig,
                  costs: CpuCosts) -> tuple[EdgeFlowReport, EdgeState]:
    """One task: the port's outcome and next state (drawn from rng first), then its events (rng
    then draws the link delays). The items are those of the proofs."""
    m = len(proofs.true)
    if len(holdings) < 2 or any(held < 0 or held >> m for held in holdings):
        raise ValueError(f"need at least two servers, each holding some of the M = {m} items of the proofs")
    task, next_state = run_task(rng, holdings, proofs, state, initiator, adversary, params)
    plan = _plan(holdings, initiator, adversary, task)
    wire = _Wire(header_bytes(timing.suite), timing.fields, m)
    per_item = timing.item_bytes * costs.hash_byte
    n = len(holdings)
    behaviors: list[Any] = [_Server(server, plan, wire, costs, per_item) for server in range(n)]
    behaviors += [_Contract(plan, wire, costs, timing.tx), _Don(plan, wire, costs, timing)]
    states = [None] * n + [_Ledger(), None]
    starts = [0.0 if server == initiator else None for server in range(n)] + [None, None]
    log = simulate(behaviors, states, starts, network, rng)
    return EdgeFlowReport(task, _conclusion(log, plan.contract, task), log), next_state


def _seconds(run: Any) -> float:
    begin = time.perf_counter()
    run()
    return time.perf_counter() - begin


def measure_csa(holdings: Sequence[int], state: EdgeState, initiator: int, adversary: Adversary,
                params: EdgeParams, repeats: int = 5) -> float:
    """Median wall-clock seconds of the DON's CSA (csa.select) for this task, on this machine."""
    if repeats < 1 or not 0 <= initiator < len(holdings) or len(holdings) != len(state.reputation):
        raise ValueError(f"need repeats >= 1 and an initiator among the {len(holdings)} servers of the state")
    target = holdings[initiator]
    pool = responses(holdings, target, initiator, adversary)
    view = view_of(state)
    return statistics.median(_seconds(lambda: select(pool, target, view, params)) for _ in range(repeats))
