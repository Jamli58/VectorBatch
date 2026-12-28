"""E3, placement: items that are not regular, not decisive or unverified, by placement.

Vote level. Placement `uniform` (r holders per item) or `zipf` (demand-driven replication within a
budget, raised to a floor r_min). The Byzantine set is drawn without regard to the allocation
(oblivious) or by the local search of Section VI-A (aware, only up to AWARE_MAX_N validators: its
cost grows fast with n); both see the same allocation. Series: adversary x strategy (promote,
which decides as much as the bounds allow, and split, which leaves undecided every item that is
not decisive).
"""
from __future__ import annotations

import random
import time
from statistics import fmean

from vbsim.experiments.measure import ITEM_METRICS, Metrics, item_metrics, timed
from vbsim.experiments.spec import Context, Experiment, Point, Row, Sweep, sweep
from vbsim.experiments.world import ADVERSARIES, World, draw_roles, make_world, place
from vbsim.metrics import item_counts
from vbsim.stats import run_seed
from vbsim.strategies import make_plan
from vbsim.votelevel import run_task

DEFAULTS = (("n", 60), ("m", 400), ("placement", "uniform"), ("r", 40), ("zipf_s", 1.0), ("budget", 20), ("floor", 0),
            ("br", 0.15), ("er", 0.10), ("eta", 1.0))
WORLD = tuple(name for name, _ in DEFAULTS)
STRATEGIES = ("promote", "split")
AWARE_MAX_N = 60
METRICS = ITEM_METRICS + ("replicas_mean", "replicas_min")


def sweeps(profile: str) -> tuple[Sweep, ...]:
    quick = profile == "quick"
    return (sweep("r", "r", (13, 40) if quick else (10, 13, 16, 20, 25, 30, 40)),
            sweep("n", "n", (60, 120) if quick else (60, 120, 240), r=20),
            sweep("floor", "floor", (0, 20) if quick else (0, 10, 20, 28), placement="zipf"),
            sweep("br", "br", (0.15, 0.25) if quick else (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)))


def adversaries(point: Point) -> tuple[str, ...]:
    return ADVERSARIES if int(point["n"]) <= AWARE_MAX_N else ("oblivious",)


def outcome(world: World, strategy: str) -> Metrics:
    plan = make_plan(strategy, world.alloc, world.roles, world.states, world.truths)
    counts = item_counts(world.truths, run_task(world.alloc.n, world.truths, plan))
    sizes = [h.bit_count() for h in world.alloc.holders]
    return item_metrics(counts) | {"replicas_mean": fmean(sizes), "replicas_min": min(sizes)}


def run(point: Point, seed: int, context: Context) -> tuple[Row, ...]:
    alloc = place(random.Random(seed), point)
    rows: list[Row] = []
    for adversary in adversaries(point):
        rng = random.Random(run_seed(seed, adversary))
        began = time.perf_counter()
        roles = draw_roles(rng, alloc, float(point["br"]), float(point["er"]), adversary)
        world = make_world(rng, alloc, roles, float(point["eta"]))
        search = time.perf_counter() - began
        found = [timed(f"{adversary}_{s}", lambda s=s: outcome(world, s)) for s in STRATEGIES]
        rows += [Row(found[0].series, found[0].metrics, found[0].wall + search)] + found[1:]
    return tuple(rows)


def weight(point: Point) -> float:
    aware = 50.0 if int(point["n"]) <= AWARE_MAX_N else 1.0
    return aware * float(point["n"]) * float(point["m"])


EXPERIMENT = Experiment("e3", "Placement: uniform, demand-driven with a floor, oblivious or aware adversary",
                        DEFAULTS, WORLD, METRICS, sweeps, (("quick", 2), ("full", 50)), run, weight=weight)
