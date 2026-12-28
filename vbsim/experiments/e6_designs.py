"""E6, design alternatives: VectorBatch against designs (a) and (b) of Section III-C.

Design (a) runs one PBFT or HotStuff instance per item among its holders, design (b) one instance on
a set of signed Data Votes, or Bullshark over a Narwhal DAG (vbsim/event; DESIGN.md, Section 11).
All runs of a point share the world; in every world with Byzantine validators, validator 0, the
first leader of design (b), is one of them (in design (a) the first leader of item j is its holder
at position j mod n_j; on the DAG it leads round 3, the first round whose leader can order n - f
Data Votes). Scenarios: fault-free (no
Byzantine validator), the strategies promote, split and silent, and Byzantine leaders that
equivocate or select the inputs (strategy promote otherwise).
"""
from __future__ import annotations

import random

from vbsim.experiments.calibrate import round_key, view_key
from vbsim.experiments.event_runs import (BASELINES, EVENT_DEFAULTS, EVENT_WORLD, baseline_run, event_weight,
                                          vectorbatch_run)
from vbsim.experiments.measure import OUTCOME_METRICS, TIME_METRICS, TRAFFIC_METRICS, timed
from vbsim.experiments.spec import CalKey, Context, Experiment, Point, Row, Sweep, joint, sweep
from vbsim.experiments.world import vb_world
from vbsim.stats import run_seed

DEFAULTS = EVENT_DEFAULTS + (("encoding", "positional"), ("scenario", "promote"), ("leader_fault", "follow"))
METRICS = TRAFFIC_METRICS + TIME_METRICS + OUTCOME_METRICS + ("tau2", "tau3", "cpu_check", "tau_collect", "tau_view")
SCENARIOS = (("fault-free", 0.0, "truthful", "follow"), ("promote", 0.15, "promote", "follow"),
             ("split", 0.15, "split", "follow"), ("silent", 0.15, "silent", "follow"),
             ("equivocate", 0.15, "promote", "equivocate"), ("select", 0.15, "promote", "select"))


def sweeps(profile: str) -> tuple[Sweep, ...]:
    quick = profile == "quick"
    ns = (20, 60) if quick else (20, 40, 60, 100)
    return (sweep("m", "m", (100, 400) if quick else (100, 400, 1_600)),
            joint("n", "n", [{"n": n, "r": round(2 * n / 3)} for n in ns]),
            joint("scenario", "scenario", [{"scenario": name, "br": br, "strategy": strategy, "leader_fault": fault}
                                           for name, br, strategy, fault in SCENARIOS]))


def run(point: Point, seed: int, context: Context) -> tuple[Row, ...]:
    world = vb_world(random.Random(seed), point, leader=True)
    encoding = str(point["encoding"])
    rng = random.Random(run_seed(seed, "vb"))
    rows = [timed("vb", lambda: vectorbatch_run(world, point, context, rng, encoding))]
    for design, protocol in BASELINES:
        series = f"{design}_{protocol}"
        g = random.Random(run_seed(seed, series))
        rows.append(timed(series, lambda d=design, proto=protocol, g=g:
                          baseline_run(world, point, context, g, d, proto)))
    return tuple(rows)


def calibrations(point: Point) -> tuple[CalKey, ...]:
    return tuple(view_key(point, design, protocol) for design, protocol in BASELINES) + (round_key(point),)


def weight(point: Point) -> float:
    return float(point["r"]) * event_weight(point)


TITLE = "Design alternatives: VectorBatch, (a) and (b) with PBFT and HotStuff, (b) on a DAG"
EXPERIMENT = Experiment("e6", TITLE, DEFAULTS, EVENT_WORLD, METRICS, sweeps, (("quick", 2), ("full", 50)), run,
                        calibrations, weight)
