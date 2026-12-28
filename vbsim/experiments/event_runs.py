"""The event-level series that E4, E5 and E6 share: VectorBatch, designs (a) and (b), and a round of
EdgeBatch tasks, each on a world of world.py with the timers of timers.py (DESIGN.md, Section 9).

VectorBatch and the baselines run with the tolerance f = floor((n - 1)/3) whatever the number of
Byzantine validators of the world. EdgeBatch uses the same allocation and replica states, its own
k and beta, T_tx = `tx`, the CSA time calibrated for the setting, and runs one task per server
(in a random order, reputations carried from task to task).
E5 runs VectorBatch and the baselines as periodic tasks on the scenarios built here (periodic.py).
"""
from __future__ import annotations

import random
from collections.abc import Sequence
from statistics import fmean

from vbsim.allocation import server_items
from vbsim.edgebatch.params import EdgeParams
from vbsim.edgebatch.task import Adversary, initial_state, make_proofs
from vbsim.encoding import Suite
from vbsim.event.baseline import BaselineConfig, BaselineScenario
from vbsim.event.cpu import CpuCosts, local_check_cost
from vbsim.event.designs import run_design
from vbsim.event.edgeflow import EdgeTiming, run_edge_task
from vbsim.event.network import NetworkConfig
from vbsim.event.vbcommon import VBConfig
from vbsim.event.vbrun import Scenario, run_event_task
from vbsim.experiments.calibrate import csa_key, round_key, view_key
from vbsim.experiments.measure import Metrics, baseline_metrics, edge_round_metrics, vb_event_metrics
from vbsim.experiments.spec import Context, Point
from vbsim.experiments.timers import Timers, baseline_timers, round_timer, vb_timers
from vbsim.experiments.world import World, network_of, scheme_of, suite_of
from vbsim.params import max_byzantine

EVENT_DEFAULTS = (("n", 60), ("m", 400), ("r", 40), ("br", 0.15), ("er", 0.10), ("eta", 1.0), ("strategy", "promote"),
                  ("item_bytes", 65_536), ("suite", "rsa2048-pk"), ("start", "clock"), ("skew", 0.05),
                  ("delay", 0.06), ("jitter", 0.06), ("bandwidth", 100.0))
EVENT_WORLD = ("n", "m", "r", "br", "er", "eta")
BASELINES = (("a", "pbft"), ("a", "hotstuff"), ("b", "pbft"), ("b", "hotstuff"), ("b", "dag"))


def _setting(p: Point, context: Context) -> tuple[Suite, CpuCosts, NetworkConfig]:
    suite = suite_of(p)
    return suite, context.cpu(scheme_of(suite)), network_of(p)


def vb_scenario(world: World, p: Point, context: Context, encoding: str) -> tuple[Scenario, Timers]:
    """The VectorBatch task of a point on a world, with the timers derived for it."""
    suite, costs, network = _setting(p, context)
    item_bytes, skew, start = int(p["item_bytes"]), float(p["skew"]), str(p["start"])
    timers = vb_timers(world.alloc, suite, encoding, item_bytes, skew, start, network, costs)
    config = VBConfig(max_byzantine(world.alloc.n), timers.tau2, timers.tau3, start=start, skew=skew,
                      encoding=encoding, suite=suite, item_bytes=item_bytes)
    return Scenario(world.alloc, world.roles, world.states, str(p["strategy"]), config, network, costs), timers


def vb_extras(scenario: Scenario, timers: Timers, honest: Sequence[int]) -> Metrics:
    """The timers, and the CPU of Phase 1 (hashing the replicas and their paths) per honest validator."""
    held = [h.bit_count() for h in server_items(scenario.alloc)]
    m, item_bytes = scenario.alloc.m, scenario.config.item_bytes
    check = fmean(local_check_cost(scenario.costs, held[i], m, item_bytes) for i in honest)
    return {"tau2": timers.tau2, "tau3": timers.tau3, "cpu_check": check}


def vectorbatch_run(world: World, p: Point, context: Context, rng: random.Random, encoding: str) -> Metrics:
    scenario, timers = vb_scenario(world, p, context, encoding)
    report = run_event_task(scenario, rng)
    return vb_event_metrics(report, world.truths) | vb_extras(scenario, timers, report.honest)


def baseline_scenario(world: World, p: Point, context: Context, design: str, protocol: str) -> BaselineScenario:
    """Design (a) or (b) at a point on a world: tau_collect = tau2, tau_view and the deadline from the
    calibrated fault-free time; on a DAG, no tau_collect and the round timer as tau_view (timers.py)."""
    suite, costs, network = _setting(p, context)
    item_bytes, skew, encoding = int(p["item_bytes"]), float(p["skew"]), str(p["encoding"])
    tau_view, deadline = baseline_timers(context.calibrated(view_key(p, design, protocol)))
    if protocol == "dag":
        tau_collect, tau_view = 0.0, round_timer(context.calibrated(round_key(p)))
    else:
        tau_collect = vb_timers(world.alloc, suite, encoding, item_bytes, skew, "clock", network, costs).tau2
    config = BaselineConfig(design, protocol, max_byzantine(world.alloc.n), tau_collect, tau_view, deadline,
                            leader_fault=str(p.get("leader_fault", "follow")), skew=skew, encoding=encoding,
                            suite=suite, item_bytes=item_bytes)
    return BaselineScenario(world.alloc, world.roles, world.states, str(p["strategy"]), config, network, costs)


def baseline_extras(scenario: BaselineScenario) -> Metrics:
    return {"tau_collect": scenario.config.tau_collect, "tau_view": scenario.config.tau_view}


def baseline_run(world: World, p: Point, context: Context, rng: random.Random, design: str, protocol: str) -> Metrics:
    scenario = baseline_scenario(world, p, context, design, protocol)
    report = run_design(scenario, rng)
    return baseline_metrics(report, world.truths, scenario.config.deadline) | baseline_extras(scenario)


def edgebatch_round(world: World, p: Point, context: Context, rng: random.Random) -> Metrics:
    suite, costs, network = _setting(p, context)
    n = world.alloc.n
    params = EdgeParams(k=int(p["k"]), beta=float(p["beta"]))
    holdings = server_items(world.alloc)
    proofs = make_proofs(rng, world.alloc, world.states, params.rho)
    adversary = Adversary(world.roles.byzantine, str(p["edge_strategy"]))
    timing = EdgeTiming(csa=context.calibrated(csa_key(p)), tx=float(p["tx"]), item_bytes=int(p["item_bytes"]),
                        suite=suite)
    state, reports = initial_state(holdings, params), []
    for initiator in rng.sample(range(n), n):
        report, state = run_edge_task(rng, holdings, proofs, state, initiator, adversary, params, timing, network,
                                      costs)
        reports.append(report)
    return edge_round_metrics(reports, n)


def event_weight(p: Point) -> float:
    """Relative cost of an event-level run: messages grow as n^2, their contents as M."""
    return float(p["n"]) ** 2 * float(p["m"])
