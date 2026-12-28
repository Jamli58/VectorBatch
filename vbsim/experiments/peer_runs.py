"""CooperEDI and EdgeWatch at event level for E4 (DESIGN.md, Section 10.4): one sweep in which every
server checks each of its replicas, on the worlds, links and CPU costs of the other event-level
series, every Byzantine server truthful (E2 scores their attacks, at vote level).

CooperEDI (coopflow.py): t1 = 200 ms (Section IV-A of its paper) on top of the clock offsets
U(0, skew), and no deadline, since every server answers; it has no phase after its determinations,
so its end is its latency. EdgeWatch (watchflow.py): phi = 20 candidates (Section 5.1.4 of its
paper), Delta long enough for a ticket from every other server (timers.delivery_bound), start
offsets U(0, skew); its latency is its last conclusion, its end the commit of the block.
"""
from __future__ import annotations

import random

from vbsim.event.coopflow import CoopTiming, run_coop
from vbsim.event.cpu import CpuCosts
from vbsim.event.network import NetworkConfig
from vbsim.event.watchcommon import WatchTiming
from vbsim.event.watchflow import run_watch
from vbsim.event.watchwire import ticket_size
from vbsim.experiments.measure import Metrics, traffic_metrics
from vbsim.experiments.spec import Context, Point
from vbsim.experiments.timers import delivery_bound
from vbsim.experiments.world import World, network_of, scheme_of, suite_of

COOP_T1 = 0.2
WATCH_CANDIDATES = 20
TRUTHFUL = "truthful"


def _costs_and_links(p: Point, context: Context) -> tuple[CpuCosts, NetworkConfig]:
    return context.cpu(scheme_of(suite_of(p))), network_of(p)


def ticket_wait(n: int, network: NetworkConfig, costs: CpuCosts) -> float:
    """Delta of EdgeWatch's footnote 4: after GST, until a server has read a ticket from each of the
    n - 1 others."""
    return delivery_bound(n, ticket_size(), network, costs.verify)


def coop_run(world: World, p: Point, context: Context, rng: random.Random) -> Metrics:
    costs, network = _costs_and_links(p, context)
    timing = CoopTiming(t1=COOP_T1, item_bytes=int(p["item_bytes"]), skew=float(p["skew"]))
    report = run_coop(world.alloc, world.roles, world.states, TRUTHFUL, timing, network, costs, rng)
    times = {"latency": report.latency, "end": report.latency, "finished": report.finished}
    return traffic_metrics(report.log, report.honest) | times


def watch_run(world: World, p: Point, context: Context, rng: random.Random) -> Metrics:
    costs, network = _costs_and_links(p, context)
    timing = WatchTiming(candidates=WATCH_CANDIDATES, delta=ticket_wait(world.alloc.n, network, costs),
                         item_bytes=int(p["item_bytes"]), skew=float(p["skew"]))
    report = run_watch(world.alloc, world.roles, world.states, TRUTHFUL, timing, network, costs, rng)
    times = {"latency": report.latency, "end": report.commit, "finished": report.finished}
    return traffic_metrics(report.log, report.honest) | times
