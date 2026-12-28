"""E1, payload: message sizes and the traffic of one task, per signature suite and encoding.

Sizes follow encoding.py on a vote-level task: each validator's Data Vote over S_i, from the states
of its own replicas, and the Commit Vote of the honest tally; Byzantine validators are costed as if
they followed the protocol, and INIT is counted (the message-based start). E4 measures the same
traffic at event level up to M = 10^5 (tests/test_experiments_runs.py checks that they agree);
this experiment goes to M = 10^6.
"""
from __future__ import annotations

import random
from statistics import fmean

from vbsim.encoding import ENCODINGS, SUITES, Suite, VoterLoad, commit_vote_bytes, data_vote_bytes, header_bytes, \
    task_traffic, vote_loads
from vbsim.experiments.measure import Metrics, timed
from vbsim.experiments.spec import Context, Experiment, Point, Row, Sweep, sweep
from vbsim.experiments.world import vb_world
from vbsim.strategies import make_plan
from vbsim.votelevel import run_task

DEFAULTS = (("n", 60), ("m", 400), ("r", 40), ("br", 0.15), ("er", 0.10), ("eta", 1.0), ("strategy", "promote"))
WORLD = ("n", "m", "r", "br", "er", "eta")
METRICS = ("init_bytes", "dv_mean", "dv_max", "cv_bytes", "bytes_validator", "bytes_task", "messages_task",
           "content_share")


def series_name(suite: str, encoding: str) -> str:
    return f"{suite.replace('-', '_')}_{encoding}"


def sweeps(profile: str) -> tuple[Sweep, ...]:
    if profile == "quick":
        return (sweep("m", "m", (100, 400, 10_000)), sweep("er", "er", (0.03, 0.20)), sweep("eta", "eta", (0.5, 1.0)))
    return (sweep("m", "m", (100, 400, 1_600, 10_000, 100_000, 1_000_000)), sweep("er", "er", (0.03, 0.10, 0.20)),
            sweep("eta", "eta", (0.05, 0.5, 1.0)))


def sizes(n: int, m: int, loads: tuple[VoterLoad, ...], suite: Suite, encoding: str) -> Metrics:
    header = header_bytes(suite)
    data_votes = [header + data_vote_bytes(encoding, m, load.held, load.zeros) for load in loads]
    traffic = task_traffic(n, m, loads, suite, encoding)
    return {"init_bytes": header, "dv_mean": fmean(data_votes), "dv_max": max(data_votes),
            "cv_bytes": header + commit_vote_bytes(encoding, m, loads[0].exceptions),
            "bytes_validator": traffic.total / n, "bytes_task": traffic.total, "messages_task": traffic.messages,
            "content_share": traffic.content / traffic.total}


def run(point: Point, seed: int, context: Context) -> tuple[Row, ...]:
    world = vb_world(random.Random(seed), point)
    n, m = world.alloc.n, world.alloc.m
    plan = make_plan(str(point["strategy"]), world.alloc, world.roles, world.states, world.truths)
    loads = vote_loads(world.alloc, world.states, run_task(n, world.truths, plan).gammas[0])
    return tuple(timed(series_name(s, e), lambda s=s, e=e: sizes(n, m, loads, SUITES[s], e))
                 for s in SUITES for e in ENCODINGS)


def weight(point: Point) -> float:
    return float(point["n"]) * float(point["m"])


EXPERIMENT = Experiment("e1", "Payload: message sizes and traffic per task", DEFAULTS, WORLD, METRICS, sweeps,
                        (("quick", 2), ("full", 50)), run, weight=weight)
