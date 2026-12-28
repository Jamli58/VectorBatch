"""Values that runs need and the runner computes once per key, kept in calibration.csv (DESIGN.md, Section 9).

view  the fault-free completion time of design (a) or (b) at a setting: the time at which the last
      honest validator has decided every item it learns, without Byzantine validators and with a
      view timer that never expires; it sets the view timer (timers.baseline_timers). Simulated,
      so it depends only on the key and the master seed.
round the longest time an honest validator spends in one round (from entering it to entering the
      next, or to its decision) of the same fault-free run of design (b) on a DAG as its `view`
      key; it sets the round timer (timers.round_timer).
csa   the wall-clock time of EdgeBatch's combination selection on this machine (EdgeTiming.csa): the
      median over the first tasks of a fault-free round. The runner measures it in its main process
      before any run starts, so that runs depend only on their seeds.
"""
from __future__ import annotations

import random
import statistics
from collections.abc import Callable

from vbsim.allocation import server_items
from vbsim.edgebatch.params import EdgeParams
from vbsim.edgebatch.task import Adversary, initial_state
from vbsim.event.baseline import BaselineConfig, BaselineReport, BaselineScenario
from vbsim.event.designs import run_design
from vbsim.event.edgeflow import measure_csa
from vbsim.experiments.spec import CalKey, Context, Point
from vbsim.experiments.timers import vb_timers
from vbsim.experiments.world import draw_roles, make_world, network_of, place, scheme_of, suite_of
from vbsim.params import max_byzantine
from vbsim.stats import run_seed

VIEW_PARAMS = ("n", "m", "r", "er", "eta", "item_bytes", "suite", "encoding", "skew", "delay", "jitter", "bandwidth")
CSA_PARAMS = ("n", "m", "r", "k", "beta")
NEVER = 1e6               # a view timer that does not expire in a calibration run
CSA_INITIATORS = 5
CSA_REPEATS = 3
WALL_CLOCK = frozenset({"csa"})


def view_key(p: Point, design: str, protocol: str) -> CalKey:
    return CalKey("view", (("design", design), ("protocol", protocol)) + tuple((k, p[k]) for k in VIEW_PARAMS))


def round_key(p: Point) -> CalKey:
    return CalKey("round", view_key(p, "b", "dag").params)


def csa_key(p: Point) -> CalKey:
    return CalKey("csa", tuple((k, p[k]) for k in CSA_PARAMS))


def _setup(key: CalKey, context: Context) -> tuple[Point, random.Random]:
    rng = random.Random(run_seed(context.master, "calibration", key.text))
    return Point("calibration", key.kind, 0, key.params), rng


def _fault_free_run(view: CalKey, context: Context) -> BaselineReport:
    """The fault-free run of a `view` key; every honest validator must decide every item it learns."""
    p, rng = _setup(view, context)
    alloc = place(rng, p)
    world = make_world(rng, alloc, draw_roles(rng, alloc, 0.0, float(p["er"])), float(p["eta"]))
    suite, network = suite_of(p), network_of(p)
    costs = context.cpu(scheme_of(suite))
    skew, item_bytes, encoding = float(p["skew"]), int(p["item_bytes"]), str(p["encoding"])
    protocol = str(p["protocol"])
    tau_collect = 0.0 if protocol == "dag" else vb_timers(alloc, suite, encoding, item_bytes, skew, "clock",
                                                          network, costs).tau2
    config = BaselineConfig(str(p["design"]), protocol, max_byzantine(alloc.n), tau_collect, NEVER, 2 * NEVER,
                            skew=skew, encoding=encoding, suite=suite, item_bytes=item_bytes)
    report = run_design(BaselineScenario(alloc, world.roles, world.states, "truthful", config, network, costs), rng)
    if any(report.finish(i) is None for i in report.honest):
        raise RuntimeError(f"{view.text}: an honest validator did not finish a fault-free run")
    return report


def fault_free_time(key: CalKey, context: Context) -> float:
    report = _fault_free_run(key, context)
    return max(t for t in (report.finish(i) for i in report.honest) if t is not None)


def longest_round(report: BaselineReport) -> float:
    """The longest time an honest validator of a DAG run spends in one round: from its entry to the
    next round's, or to the validator's decision for the last round it entered."""
    entries: dict[int, list[float]] = {i: [] for i in report.honest}
    for record in report.log.records:
        if record.key == "round" and record.node in entries:
            entries[record.node].append(record.time)
    spans = [later - earlier for i, times in entries.items()
             for earlier, later in zip(times, times[1:] + [report.finish(i)]) if later is not None]
    if not spans:
        raise RuntimeError("the run entered no round: it is not a run of design (b) on a DAG")
    return max(spans)


def round_time(key: CalKey, context: Context) -> float:
    return longest_round(_fault_free_run(CalKey("view", key.params), context))


def csa_time(key: CalKey, context: Context) -> float:
    p, rng = _setup(key, context)
    alloc = place(rng, p)
    holdings = server_items(alloc)
    params = EdgeParams(k=int(p["k"]), beta=float(p["beta"]))
    state = initial_state(holdings, params)
    return statistics.median(measure_csa(holdings, state, i, Adversary(), params, CSA_REPEATS)
                             for i in range(min(CSA_INITIATORS, alloc.n)))


CALIBRATORS: dict[str, Callable[[CalKey, Context], float]] = {"view": fault_free_time, "round": round_time,
                                                              "csa": csa_time}


def calibrate(key: CalKey, context: Context) -> float:
    if key.kind not in CALIBRATORS:
        raise ValueError(f"unknown calibration {key.kind!r}; choose one of {tuple(CALIBRATORS)}")
    return CALIBRATORS[key.kind](key, context)
