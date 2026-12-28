"""Periodic tasks (E5): a run of tasks on one world until every decisive item has a verdict (DESIGN.md, Section 9).

The paper runs verification as a sequence of tasks on a public schedule, one per period P, each re-checking all M
items; starting task t + 1 ends task t, and an item still undecided then is unverified for task t and checked again
in task t + 1. A run here is such a sequence on one world: task k starts s_k seconds after the first and is
simulated on its own, on the network as seen from its start (seen_from), so that a copy sent before GST is delayed
as the policy says whichever task sent it. Tasks share no CPU and no link: a task's messages are few next to a
period.

VectorBatch: s_k = kP with P = Timers.period (at least tau2 + tau3 + epsilon, as the paper requires), each task cut
at P, when the next one starts (a validator ends a task when it starts the next, P after the schedule or later, so
the cut can only end a task early). Design (b), or (a): back to back, s_{k+1} = s_k + the end of task k (its last
honest decision, or its deadline).

A run stops after the first task by which every decisive item has a verdict at every honest validator that learns
it, or after the first task that starts at or after GST: such a task decides every decisive item (the liveness
theorem for VectorBatch; for (b), a leader that collects after tau_collect holds every honest input; on a DAG, the
first leader with n - f Data Votes holds every honest one when the honest validators end Phase 1 within about a
certified round of one another, which held in every E5 setting rerun: DESIGN.md, Section 11.10), so a later task
would change nothing. Per item and learner the first verdict counts, at the time it was reached from the start of
the first task; traffic and CPU add up over the tasks.
"""
from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from statistics import fmean

from vbsim.bits import bits_of
from vbsim.event.baseline import BaselineReport, BaselineScenario
from vbsim.event.designs import run_design
from vbsim.event.engine import RunLog
from vbsim.event.network import NetworkConfig
from vbsim.event.vbrun import EventReport, Scenario, run_event_task
from vbsim.experiments.event_runs import baseline_extras, baseline_scenario, vb_extras, vb_scenario
from vbsim.experiments.measure import Metrics, outcome_metrics, traffic_over
from vbsim.experiments.spec import Context, Point
from vbsim.experiments.timers import Timers
from vbsim.experiments.world import World
from vbsim.metrics import item_counts_by_item
from vbsim.tally import Verdict
from vbsim.truth import ItemTruth

MAX_TASKS = 10_000
Columns = tuple[tuple[Verdict, ...], ...]
Times = tuple[tuple[float, ...], ...]


def seen_from(network: NetworkConfig, start: float) -> NetworkConfig:
    """The network of a task that starts `start` seconds after the first: GST comes that much earlier."""
    if not 0 <= start < math.inf:
        raise ValueError(f"a task starts at a finite time from the first, got {start}")
    return replace(network, gst=max(0.0, network.gst - start))


@dataclass(frozen=True)
class TaskResult:
    """One task, timed from its own start: the honest validators; per item, those that learn it, the verdict of each
    (INCONCLUSIVE: not decided in this task) and when it was reached (nan: not reached); when the task ended at its
    last honest validator; its run log."""
    honest: tuple[int, ...]
    learners: tuple[tuple[int, ...], ...]
    verdicts: Columns
    times: Times
    end: float
    log: RunLog


@dataclass(frozen=True)
class PeriodicRun:
    """When each task started, from the first; the tasks; per item and learner, the first verdict and its time."""
    starts: tuple[float, ...]
    tasks: tuple[TaskResult, ...]
    verdicts: Columns
    times: Times


def _first(old: Verdict, when: float, new: Verdict, after: float) -> tuple[Verdict, float]:
    return (old, when) if old is not Verdict.INCONCLUSIVE else (new, after)


def _settle(verdicts: Columns, times: Times, start: float, task: TaskResult) -> tuple[Columns, Times]:
    if [len(column) for column in task.verdicts] != [len(column) for column in verdicts]:
        raise ValueError("every task of a run must cover the same items and learners")
    columns = tuple(tuple(_first(old, when, new, start + after) for old, when, new, after in zip(*item))
                    for item in zip(verdicts, times, task.verdicts, task.times))
    return (tuple(tuple(verdict for verdict, _ in column) for column in columns),
            tuple(tuple(when for _, when in column) for column in columns))


def first_verdicts(starts: Sequence[float], tasks: Sequence[TaskResult]) -> tuple[Columns, Times]:
    """Per item and learner, the first verdict over the tasks and when it was reached from the first start."""
    if not tasks or len(starts) != len(tasks):
        raise ValueError(f"need one start per task and at least one task, got {len(starts)} and {len(tasks)}")
    verdicts = tuple((Verdict.INCONCLUSIVE,) * len(column) for column in tasks[0].verdicts)
    times = tuple((math.nan,) * len(column) for column in tasks[0].verdicts)
    for start, task in zip(starts, tasks):
        verdicts, times = _settle(verdicts, times, start, task)
    return verdicts, times


def settled(verdicts: Columns, truths: Sequence[ItemTruth]) -> bool:
    """Whether every decisive item has a verdict at every honest validator that learns it."""
    if len(verdicts) != len(truths):
        raise ValueError(f"need one column per item ({len(truths)}), got {len(verdicts)}")
    return all(Verdict.INCONCLUSIVE not in column
               for column, truth in zip(verdicts, truths) if truth.b is not Verdict.INCONCLUSIVE)


def run_periodic(task: Callable[[float], TaskResult], next_start: Callable[[float, TaskResult], float],
                 truths: Sequence[ItemTruth], gst: float) -> PeriodicRun:
    """task(s_k) for s_0 = 0 and s_{k+1} = next_start(s_k, task k), until the stop rule of the module holds."""
    first = task(0.0)
    starts, tasks = (0.0,), (first,)
    verdicts, times = first_verdicts(starts, tasks)
    while not (settled(verdicts, truths) or starts[-1] >= gst):
        start = next_start(starts[-1], tasks[-1])
        if not starts[-1] < start < math.inf:
            raise ValueError(f"task starts must increase, got {start} after {starts[-1]}")
        if len(tasks) >= MAX_TASKS:
            raise RuntimeError(f"more than {MAX_TASKS} tasks before GST = {gst}")
        done = task(start)
        verdicts, times = _settle(verdicts, times, start, done)
        starts, tasks = starts + (start,), tasks + (done,)
    return PeriodicRun(starts, tasks, verdicts, times)


def _finished(run: PeriodicRun) -> float:
    first = run.tasks[0]
    missing = {i for column, learners in zip(run.verdicts, first.learners)
               for verdict, i in zip(column, learners) if verdict is Verdict.INCONCLUSIVE}
    return fmean(i not in missing for i in first.honest)


def periodic_metrics(run: PeriodicRun, truths: Sequence[ItemTruth]) -> Metrics:
    """Traffic and CPU over the tasks; the outcome of the first verdicts; latency, when the last of them was reached;
    end, when the last task ended; finished, the share of honest validators with a verdict on every item they learn;
    all times from the start of the first task."""
    reached = [when for column in run.times for when in column if not math.isnan(when)]
    timing = {"latency": max(reached, default=math.nan), "end": run.starts[-1] + run.tasks[-1].end,
              "finished": _finished(run), "tasks": len(run.tasks)}
    counts = item_counts_by_item(tuple(truths), run.verdicts)
    return traffic_over(tuple(t.log for t in run.tasks), run.tasks[0].honest) | outcome_metrics(counts) | timing


# VectorBatch ------------------------------------------------------------------------------------

def vb_task_result(report: EventReport, until: float) -> TaskResult:
    """A VectorBatch task cut at `until`: every honest validator learns every item, and is done with the task at
    its `complete` or `expire` note, or at the cut."""
    honest, m = report.honest, report.m
    when = {(r.node, j): r.time for r in report.log.records if r.key == "decide"
            for j in bits_of(r.value[0] | r.value[1])}
    rows = tuple(report.verdicts(i) for i in honest)
    verdicts = tuple(tuple(row[j] for row in rows) for j in range(m))
    times = tuple(tuple(when.get((i, j), math.nan) for i in honest) for j in range(m))
    end = max(min(report.times(i, "complete") + report.times(i, "expire"), default=until) for i in honest)
    return TaskResult(honest, (honest,) * m, verdicts, times, end, report.log)


def vectorbatch_tasks(truths: Sequence[ItemTruth], scenario: Scenario, timers: Timers,
                      rng: random.Random) -> PeriodicRun:
    period = timers.period

    def task(start: float) -> TaskResult:
        shifted = replace(scenario, network=seen_from(scenario.network, start))
        return vb_task_result(run_event_task(shifted, rng, until=period), period)

    return run_periodic(task, lambda start, done: start + period, truths, scenario.network.gst)


def periodic_vectorbatch(world: World, p: Point, context: Context, rng: random.Random, encoding: str) -> Metrics:
    scenario, timers = vb_scenario(world, p, context, encoding)
    run = vectorbatch_tasks(world.truths, scenario, timers, rng)
    extras = vb_extras(scenario, timers, run.tasks[0].honest) | {"period": timers.period}
    return periodic_metrics(run, world.truths) | extras


# Designs (a) and (b) ----------------------------------------------------------------------------

def baseline_task_result(report: BaselineReport, deadline: float) -> TaskResult:
    """A task of design (a) or (b): it ends at its last honest decision, or at the deadline."""
    verdicts = report.columns()
    times = tuple(tuple(decided[i] if verdict is not Verdict.INCONCLUSIVE else math.nan
                        for i, verdict in zip(learners, column))
                  for learners, column, decided in zip(report.learners, verdicts, report.decided))
    end = max(deadline if t is None else t for t in (report.finish(i) for i in report.honest))
    return TaskResult(report.honest, report.learners, verdicts, times, end, report.log)


def baseline_tasks(truths: Sequence[ItemTruth], scenario: BaselineScenario, rng: random.Random) -> PeriodicRun:
    deadline = scenario.config.deadline

    def task(start: float) -> TaskResult:
        shifted = replace(scenario, network=seen_from(scenario.network, start))
        return baseline_task_result(run_design(shifted, rng), deadline)

    return run_periodic(task, lambda start, done: start + done.end, truths, scenario.network.gst)


def periodic_baseline(world: World, p: Point, context: Context, rng: random.Random, design: str,
                      protocol: str) -> Metrics:
    scenario = baseline_scenario(world, p, context, design, protocol)
    run = baseline_tasks(world.truths, scenario, rng)
    return periodic_metrics(run, world.truths) | baseline_extras(scenario)
