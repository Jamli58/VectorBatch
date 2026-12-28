"""What the leader-based baselines share (designs (a) and (b) of Section III-C of the paper).

One consensus instance runs among `nodes` (engine nodes), whose participants are named by
their position 0..n-1. Each participant signs one input: its vote on an item in design (a), its
Data Vote in design (b). A proposal is a set of signed inputs, at least `needed` of them, and is
decided on `quorum` matching messages. Messages carry a proposal's digest, computed once from
its content, so a proposal is always compared by digest. Sizes: a signed header (encoding.py),
`instance` bytes naming the instance (design (a) only), and the fields; a certificate lists
`signer` bytes and one signature per signer (no threshold signatures).
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import Any

from vbsim.encoding import INDEX_BYTES, Suite, header_bytes
from vbsim.event.cpu import CpuCosts
from vbsim.event.engine import Message, Send

IN = "IN"
COLLECT = "collect"
HONEST, EQUIVOCATE = "honest", "equivocate"
POLICIES = (HONEST, EQUIVOCATE)
LATER_WINDOWS = 2   # a later view's collect window, in tau_collect (Instance.collect_window)


@dataclass(frozen=True)
class WireSizes:
    header: int
    signature: int
    signer: int = INDEX_BYTES
    digest: int = 32
    view: int = 8
    instance: int = 0

    def __post_init__(self) -> None:
        if any(getattr(self, f.name) < 0 for f in fields(self)):
            raise ValueError(f"wire sizes must be non-negative, got {self}")


def wire_for(suite: Suite, instance: int = 0) -> WireSizes:
    return WireSizes(header_bytes(suite), suite.signature_bytes, INDEX_BYTES, instance=instance)


@dataclass(frozen=True)
class Proposal:
    senders: tuple[int, ...]
    values: tuple[Any, ...]
    digest: int


def make_proposal(senders: Sequence[int], values: Sequence[Any]) -> Proposal:
    senders, values = tuple(senders), tuple(values)
    if len(senders) != len(values) or any(a >= b for a, b in zip(senders, senders[1:])) or min(senders, default=0) < 0:
        raise ValueError("a proposal needs one value per sender, with senders in increasing order")
    return Proposal(senders, values, hash((senders, values)))


@dataclass(frozen=True)
class Certificate:
    """`signers` (positions) signed the same (view, digest): a prepared certificate in PBFT, a
    quorum certificate in HotStuff, where `phase` names the vote it collects."""
    view: int
    digest: int
    signers: tuple[int, ...]
    phase: str = ""


@dataclass(frozen=True)
class Vote:
    view: int
    digest: int


@dataclass(frozen=True)
class Instance:
    nodes: tuple[int, ...]
    positions: Mapping[int, int]
    quorum: int
    needed: int
    tolerance: int
    tau_collect: float
    tau_view: float
    wire: WireSizes
    costs: CpuCosts
    input_size: Callable[[int, Any], int]
    input_valid: Callable[[int, Any], bool]
    leader_offset: int = 0
    broadcast_inputs: bool = False

    @property
    def n(self) -> int:
        return len(self.nodes)

    def leader(self, view: int) -> int:
        return (self.leader_offset + view) % self.n

    def others(self, pos: int) -> tuple[int, ...]:
        """Engine nodes of the other participants, starting after `pos`."""
        return tuple(self.nodes[(pos + k) % self.n] for k in range(1, self.n))

    def view_timeout(self, view: int) -> float:
        """PBFT and HotStuff double the timeout at every view change."""
        return self.tau_view * 2 ** view

    def collect_window(self, view: int) -> float:
        """How long the leader of `view` collects inputs once its window opens: tau_collect in view
        0, where each input leaves when its sender's local check ends, and LATER_WINDOWS times
        tau_collect in a later view, whose inputs come with the view changes. There the new leader
        may enter the view on f + 1 view changes (PBFT), a message delay before the last honest
        replica, which joins on those, sends its own; and in design (a) the view changes of all the
        instances that a host runs queue on its CPU. Both protocols use the same window."""
        return self.tau_collect if view == 0 else LATER_WINDOWS * self.tau_collect


def collect_timer(view: int) -> str:
    return f"{COLLECT}:{view}"


def opens_window(inst: Instance, pos: int, view: int) -> bool:
    """Whether participant `pos`, on entering `view`, waits collect_window(view) for inputs: as
    the leader of a later view, when inputs reach it only with the view changes."""
    return view > 0 and not inst.broadcast_inputs and inst.leader(view) == pos


def window_closed(inst: Instance, view: int, window: int) -> bool:
    """Whether the leader of `view` may propose the inputs it holds, `window` being the last view
    whose collect window has closed (-1: none). A window opens when inputs begin to reach the
    leader: at the start in view 0 and whenever inputs are broadcast, else on entering `view`."""
    return window >= (0 if view == 0 or inst.broadcast_inputs else view)


def make_instance(nodes: Sequence[int], quorum: int, needed: int, tolerance: int, tau_collect: float,
                  tau_view: float, wire: WireSizes, costs: CpuCosts, input_size: Callable[[int, Any], int],
                  input_valid: Callable[[int, Any], bool], leader_offset: int = 0,
                  broadcast_inputs: bool = False) -> Instance:
    nodes = tuple(nodes)
    n = len(nodes)
    if n < 1 or len(set(nodes)) != n:
        raise ValueError(f"an instance needs distinct participants, got {nodes}")
    if not (1 <= quorum <= n and 1 <= needed <= n and 0 <= tolerance < n):
        raise ValueError(f"need 1 <= quorum, needed <= n and 0 <= tolerance < n = {n}, got {quorum}, {needed}, "
                         f"{tolerance}")
    if not (0 <= tau_collect < math.inf and 0 < tau_view < math.inf):
        raise ValueError(f"need finite timers, tau_collect >= 0 and tau_view > 0, got {tau_collect}, {tau_view}")
    positions = MappingProxyType({node: p for p, node in enumerate(nodes)})
    return Instance(nodes, positions, quorum, needed, tolerance, tau_collect, tau_view, wire, costs, input_size,
                    input_valid, leader_offset % n, broadcast_inputs)


# Sizes ------------------------------------------------------------------------------------------

def input_bytes(inst: Instance, pos: int, value: Any) -> int:
    """A signed input message, also when a proposal forwards it."""
    return inst.wire.header + inst.wire.instance + inst.input_size(pos, value)


def proposal_bytes(inst: Instance, proposal: Proposal) -> int:
    return sum(input_bytes(inst, p, v) for p, v in zip(proposal.senders, proposal.values))


def certificate_bytes(inst: Instance, cert: Certificate) -> int:
    return inst.wire.view + inst.wire.digest + len(cert.signers) * (inst.wire.signature + inst.wire.signer)


def framed(inst: Instance, payload: int) -> int:
    return inst.wire.header + inst.wire.instance + payload


def vote_bytes(inst: Instance) -> int:
    return framed(inst, inst.wire.view + inst.wire.digest)


# Inputs and proposals ---------------------------------------------------------------------------

def input_sends(inst: Instance, pos: int, value: Any) -> tuple[Send, ...]:
    """A participant's signed input goes to the leader of view 0, or to everyone."""
    if value is None:
        return ()
    message = Message(IN, inst.nodes[pos], input_bytes(inst, pos, value), value)
    if inst.broadcast_inputs:
        return (Send(message, inst.others(pos)),)
    leader = inst.leader(0)
    return () if leader == pos else (Send(message, (inst.nodes[leader],)),)


def with_input(collected: tuple[Any, ...], pos: int, value: Any) -> tuple[Any, ...]:
    return collected if collected[pos] is not None else collected[:pos] + (value,) + collected[pos + 1:]


def full_proposal(inst: Instance, collected: Sequence[Any]) -> Proposal | None:
    """All the inputs held, if they are enough for a proposal."""
    held = [p for p, v in enumerate(collected) if v is not None]
    return make_proposal(held, [collected[p] for p in held]) if len(held) >= inst.needed else None


def valid_proposal(inst: Instance, proposal: object) -> bool:
    return (isinstance(proposal, Proposal) and len(proposal.senders) >= inst.needed
            and all(0 <= p < inst.n and inst.input_valid(p, v) for p, v in zip(proposal.senders, proposal.values)))


def without(proposal: Proposal, pos: int) -> Proposal:
    keep = [k for k, p in enumerate(proposal.senders) if p != pos]
    return make_proposal([proposal.senders[k] for k in keep], [proposal.values[k] for k in keep])


def leader_sends(inst: Instance, pos: int, full: Proposal, policy: str, kind: str,
                 body: Callable[[Proposal], object], size: Callable[[Proposal], int]) -> tuple[Send, ...]:
    """The leader's proposal messages: one proposal to all, or under EQUIVOCATE the proposal
    without its last input to the first half of the others and the proposal without its first
    input from another participant to the second half (both valid if the inputs allow it)."""
    others = inst.others(pos)
    if policy != EQUIVOCATE or len(full.senders) <= inst.needed:
        return (Send(Message(kind, inst.nodes[pos], size(full), body(full)), others),)
    first = next(p for p in full.senders if p != pos)
    a, b = without(full, full.senders[-1]), without(full, first)
    half = len(others) // 2
    return (Send(Message(kind, inst.nodes[pos], size(a), body(a)), others[:half]),
            Send(Message(kind, inst.nodes[pos], size(b), body(b)), others[half:]))


def certificate_valid(inst: Instance, cert: object) -> bool:
    return (isinstance(cert, Certificate) and len(set(cert.signers)) >= inst.quorum
            and all(0 <= p < inst.n for p in cert.signers))
