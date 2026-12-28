"""E5, partial synchrony: VectorBatch and design (b), with PBFT, HotStuff or on a DAG, before and after GST,
with periodic tasks.

Each system runs tasks on one world, every task re-checking all items, until every decisive item has a verdict at
every honest validator (periodic.py): VectorBatch one task per period P, cut when the next one starts, as the paper
schedules them; design (b) a task as soon as the last one ends (it decided, or reached its deadline). `latency` is
the time from the start of the first task until the last verdict was first reached, `end` the time at which the last
task ended, `tasks` the number of tasks; traffic and CPU add up over the tasks.

Before GST, copies are delayed as the policy says (network.py): `hold` (every copy waits for GST),
`random` (extra delays of up to GST) or `partition` (copies between the two halves wait for GST);
the timers stay those derived for the network after GST. Also the link delay (jitter equal to
it), the bandwidth, and the task start (clock-based or message-based, which adds INIT).
"""
from __future__ import annotations

import random

from vbsim.event.baseline import PROTOCOLS
from vbsim.experiments.calibrate import round_key, view_key
from vbsim.experiments.event_runs import EVENT_DEFAULTS, EVENT_WORLD, event_weight
from vbsim.experiments.measure import OUTCOME_METRICS, TIME_METRICS, TRAFFIC_METRICS, timed
from vbsim.experiments.periodic import periodic_baseline, periodic_vectorbatch
from vbsim.experiments.spec import CalKey, Context, Experiment, Point, Row, Sweep, joint, sweep
from vbsim.experiments.world import vb_world
from vbsim.stats import run_seed

DEFAULTS = EVENT_DEFAULTS + (("encoding", "positional"), ("gst", 0.0), ("pre_gst", "none"))
METRICS = (TRAFFIC_METRICS + TIME_METRICS + OUTCOME_METRICS
           + ("tasks", "period", "tau2", "tau3", "cpu_check", "tau_collect", "tau_view"))
POLICIES = ("hold", "random", "partition")


def sweeps(profile: str) -> tuple[Sweep, ...]:
    quick = profile == "quick"
    gsts = (0.0, 2.0) if quick else (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)
    delays = (0.01, 0.12) if quick else (0.01, 0.03, 0.06, 0.12, 0.24)
    return tuple(sweep(f"gst_{policy}", "gst", gsts, pre_gst=policy) for policy in POLICIES) + (
        joint("delay", "delay", [{"delay": v, "jitter": v} for v in delays]),
        sweep("bandwidth", "bandwidth", (10.0, 1000.0) if quick else (10.0, 100.0, 1000.0)),
        sweep("start", "start", ("clock", "message")))


def run(point: Point, seed: int, context: Context) -> tuple[Row, ...]:
    world = vb_world(random.Random(seed), point)
    encoding = str(point["encoding"])
    rng = random.Random(run_seed(seed, "vb"))
    rows = [timed("vb", lambda: periodic_vectorbatch(world, point, context, rng, encoding))]
    for protocol in PROTOCOLS:
        series = f"b_{protocol}"
        g = random.Random(run_seed(seed, series))
        rows.append(timed(series,
                          lambda proto=protocol, g=g: periodic_baseline(world, point, context, g, "b", proto)))
    return tuple(rows)


def calibrations(point: Point) -> tuple[CalKey, ...]:
    return tuple(view_key(point, "b", protocol) for protocol in PROTOCOLS) + (round_key(point),)


EXPERIMENT = Experiment("e5", "Partial synchrony: GST, latency, bandwidth, start", DEFAULTS, EVENT_WORLD, METRICS,
                        sweeps, (("quick", 2), ("full", 50)), run, calibrations, event_weight)
