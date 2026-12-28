"""E4, scale, with E7, computation: traffic, latency and CPU of one task at event level.

VectorBatch with the positional and the adaptive encoding, one round of EdgeBatch tasks (one per
server, which together verify every server once, as one VectorBatch task does), and one sweep of
CooperEDI and of EdgeWatch with truthful Byzantine servers (peer_runs.py), on the same worlds; CPU
per validator comes from the costs measured on the experiment machine (cpu.py), with `cpu_check`
the share of VectorBatch's Phase 1 (hashing the replicas and their Merkle paths).
"""
from __future__ import annotations

import random

from vbsim.experiments.calibrate import csa_key
from vbsim.experiments.event_runs import EVENT_DEFAULTS, EVENT_WORLD, edgebatch_round, event_weight, vectorbatch_run
from vbsim.experiments.measure import EDGE_ROUND_METRICS, OUTCOME_METRICS, TIME_METRICS, TRAFFIC_METRICS, timed
from vbsim.experiments.peer_runs import coop_run, watch_run
from vbsim.experiments.spec import CalKey, Context, Experiment, Point, Row, Sweep, joint, sweep
from vbsim.experiments.world import vb_world
from vbsim.stats import run_seed

DEFAULTS = EVENT_DEFAULTS + (("k", 15), ("beta", 0.5), ("edge_strategy", "disrupt"), ("tx", 0.5))
ENCODINGS = ("positional", "adaptive")
PEERS = (("coop", coop_run), ("watch", watch_run))
METRICS = (TRAFFIC_METRICS + TIME_METRICS + OUTCOME_METRICS + ("tau2", "tau3", "cpu_check")
           + EDGE_ROUND_METRICS)


def n_points(values: tuple[int, ...]) -> list[dict[str, int]]:
    """n with r = round(2n/3), the replication of the default setting (40 of 60)."""
    return [{"n": n, "r": round(2 * n / 3)} for n in values]


def sweeps(profile: str) -> tuple[Sweep, ...]:
    quick = profile == "quick"
    ms = (100, 400, 1_600) if quick else (100, 200, 400, 800, 1_600, 10_000, 100_000)
    return (sweep("m", "m", ms), joint("n", "n", n_points((20, 60) if quick else (20, 40, 60, 100, 150, 200))),
            sweep("br", "br", (0.0, 0.30) if quick else (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)),
            sweep("item_bytes", "item_bytes",
                  (16_384, 67_108_864) if quick else (16_384, 65_536, 262_144, 67_108_864)))


def run(point: Point, seed: int, context: Context) -> tuple[Row, ...]:
    world = vb_world(random.Random(seed), point)
    rows = []
    for encoding in ENCODINGS:
        series = f"vb_{encoding}"
        rng = random.Random(run_seed(seed, series))
        rows.append(timed(series, lambda e=encoding, g=rng: vectorbatch_run(world, point, context, g, e)))
    rng = random.Random(run_seed(seed, "eb"))
    rows.append(timed("eb", lambda: edgebatch_round(world, point, context, rng)))
    for series, series_run in PEERS:
        rng = random.Random(run_seed(seed, series))
        rows.append(timed(series, lambda f=series_run, g=rng: f(world, point, context, g)))
    return tuple(rows)


def calibrations(point: Point) -> tuple[CalKey, ...]:
    return (csa_key(point),)


EXPERIMENT = Experiment("e4", "Scale: traffic, latency and CPU per task", DEFAULTS, EVENT_WORLD, METRICS, sweeps,
                        (("quick", 2), ("full", 50)), run, calibrations, event_weight)
