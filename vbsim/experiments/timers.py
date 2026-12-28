"""Timers derived from the setting, not tuned (DESIGN.md, Section 9).

VectorBatch: the liveness theorem of the paper needs tau2 >= Delta + epsilon and tau3 >= Delta + epsilon, with
Delta the bound on delivery after GST, computation included, and epsilon the start skew.
Here Delta is the delivery bound of the largest Data Vote (Commit Vote): every validator sends one
to the n - 1 others at once, so the last copy leaves the sender's uplink after n - 1 copies, travels
at most latency + jitter, waits behind the n - 2 others on the receiver's downlink, and the
receiver checks n - 1 signatures (and counts M entries per Commit Vote). epsilon is the clock skew
plus the spread of Phase 1 over the |S_i| (a validator with more replicas sends its Data Vote
later), plus 2 Delta_INIT with the message-based start (the lemma on the start skew); tau3 also
covers the tally.
The period P of periodic tasks (periodic.py): the paper needs P >= tau2 + tau3 + epsilon, so that after GST no
honest validator ends a task before its Phase 3 timer expires. Here a validator starts tau2 once its Phase 1 is
done and tau3 once its tally is, so after GST its Phase 3 timer expires by skew (+ 2 Delta_INIT) + Phase 1 of the
largest S_i + tau2 + tally + tau3 = tau2 + tau3 + epsilon + Phase 1 of the smallest S_i + tally after the scheduled
start; P is that bound.
Baselines (designs (a) and (b)): tau_collect = tau2 (the leader of a later view of (a), whose inputs
come with the view changes, waits 2 tau_collect: consensus.py); tau_view twice the fault-free completion
time of the design at the same setting (calibrate.py); the timeout doubles at every view change, and the
deadline lets views 0 to VIEWS - 1 run in full. Design (b) on a DAG (DESIGN.md, Section 11.7): no tau_collect;
its round timer, reported as tau_view, is twice the longest round of its fault-free run at the same setting, and its
deadline comes from its fault-free completion time as above.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from vbsim.allocation import Allocation, server_items
from vbsim.encoding import Suite, commit_vote_bytes, data_vote_bytes, header_bytes
from vbsim.event.cpu import CpuCosts, local_check_cost
from vbsim.event.network import NetworkConfig
from vbsim.event.vbcommon import STARTS

VIEWS = 5


@dataclass(frozen=True)
class Timers:
    tau2: float
    tau3: float
    period: float


def delivery_bound(n: int, size: int, network: NetworkConfig, check: float) -> float:
    """After GST, from the moment every validator sends a message of `size` bytes to all others
    until one validator has read the n - 1 it receives, at `check` seconds of CPU each."""
    serialization = (n - 1) * size * (1.0 / network.uplink + 1.0 / network.downlink)
    return serialization + network.delta + (n - 1) * check


def _phase_one(costs: CpuCosts, held: int, m: int, item_bytes: int) -> float:
    return local_check_cost(costs, held, m, item_bytes) + costs.sign


def vb_timers(alloc: Allocation, suite: Suite, encoding: str, item_bytes: int, skew: float, start: str,
              network: NetworkConfig, costs: CpuCosts) -> Timers:
    if start not in STARTS:
        raise ValueError(f"unknown start {start!r}; choose one of {STARTS}")
    n, m = alloc.n, alloc.m
    held = [h.bit_count() for h in server_items(alloc)]
    largest = max(held)
    header = header_bytes(suite)
    shortest = _phase_one(costs, min(held), m, item_bytes)
    epsilon = skew + _phase_one(costs, largest, m, item_bytes) - shortest
    if start == "message":
        epsilon += 2 * delivery_bound(n, header, network, costs.verify)
    data_vote = header + max(data_vote_bytes(encoding, m, largest, zeros) for zeros in (0, largest))
    commit_vote = header + commit_vote_bytes(encoding, m, m)
    tally = (n * largest + m) * costs.entry + costs.sign
    tau2 = epsilon + delivery_bound(n, data_vote, network, costs.verify)
    tau3 = epsilon + tally + delivery_bound(n, commit_vote, network, costs.verify + m * costs.entry)
    return Timers(tau2, tau3, tau2 + tau3 + epsilon + shortest + tally)


def round_timer(longest_round: float) -> float:
    """The round timer of design (b) on a DAG from the longest round of its fault-free run."""
    if not 0.0 < longest_round < math.inf:
        raise ValueError(f"the longest fault-free round must be positive and finite, got {longest_round}")
    return 2.0 * longest_round


def baseline_timers(fault_free: float) -> tuple[float, float]:
    """(tau_view, deadline) from the fault-free completion time of a design."""
    if not 0.0 < fault_free < math.inf:
        raise ValueError(f"the fault-free completion time must be positive and finite, got {fault_free}")
    tau_view = 2.0 * fault_free
    return tau_view, tau_view * (2**VIEWS - 1)
