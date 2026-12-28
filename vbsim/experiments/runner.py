"""Runs experiments and writes one CSV row per point, run and series (DESIGN.md, Section 9).

OUT/<experiment>.csv holds an experiment's rows. Rows already there are not run again, so an
interrupted invocation resumes; they must have been written with the same header, by the same
code (SHA-256 of the vbsim sources), with the same CPU costs (SHA-256 of crypto.csv) and from the
same master seed, or nothing runs. Calibrations (calibrate.py) are computed once per key before the runs and kept in
OUT/calibration.csv; every invocation appends a line to OUT/manifest.csv. Runs go to a pool of
worker processes, heaviest first; a run that fails is logged with its traceback and the others go
on (exit status 1).
"""
from __future__ import annotations

import csv
import hashlib
import logging
import multiprocessing
import platform
import re
import time
import traceback
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any, TextIO

import vbsim
from vbsim.event.cpu import load_costs
from vbsim.experiments.calibrate import WALL_CLOCK, calibrate
from vbsim.experiments.spec import (ID_COLUMNS, STAMP_COLUMNS, CalKey, Context, Experiment, Point, Row,
                                    format_value)

LOG = logging.getLogger("vbsim.experiments")
SCHEMES = ("rsa2048", "ed25519")
CALIBRATION_COLUMNS = ("key", "master", "value", "code", "costs")
MANIFEST_COLUMNS = ("started", "finished", "experiments", "profile", "reps", "sweeps", "master", "workers", "runs",
                    "failures", "python", "platform", "code", "costs")
SERIES_NAME = re.compile(r"[a-z0-9_]+")
PROGRESS_SECONDS = 60.0


@dataclass(frozen=True)
class Options:
    profile: str
    out: Path
    costs: Path
    master: int
    workers: int = 1
    reps: int | None = None
    sweeps: tuple[str, ...] = ()


@dataclass(frozen=True)
class Stamp:
    """What every row records about its origin: the code, the costs and the master seed."""
    code: str
    costs: str
    master: str

    def of(self, row: dict[str, str]) -> bool:
        return (row["code"], row["costs"], row["master"]) == (self.code, self.costs, self.master)


@dataclass(frozen=True)
class Task:
    point: Point
    rep: int
    seed: int


@dataclass(frozen=True)
class Outcome:
    task: Task
    rows: tuple[Row, ...]
    error: str = ""


Job = tuple[Experiment, Task]


def _digest(chunks: Iterable[bytes]) -> str:
    sha = hashlib.sha256()
    for chunk in chunks:
        sha.update(chunk)
    return sha.hexdigest()[:12]


def code_stamp() -> str:
    root = Path(vbsim.__file__).resolve().parent
    files = sorted(root.rglob("*.py"))
    return _digest(part for f in files for part in (f.relative_to(root).as_posix().encode(), b"\0", f.read_bytes()))


def load_context(options: Options) -> tuple[Context, Stamp]:
    if not options.costs.is_file():
        raise FileNotFoundError(f"{options.costs} is missing: run `python3 -m vbsim.bench --out "
                                f"{options.costs.parent}` on the experiment machine first")
    costs = tuple((scheme, load_costs(options.costs, scheme)) for scheme in SCHEMES)
    stamp = Stamp(code_stamp(), _digest((options.costs.read_bytes(),)), str(options.master))
    return Context(costs, (), options.master), stamp


def header(experiment: Experiment) -> tuple[str, ...]:
    return ID_COLUMNS + tuple(name for name, _ in experiment.defaults) + experiment.metrics + STAMP_COLUMNS


def plan(experiment: Experiment, options: Options) -> tuple[Task, ...]:
    reps = options.reps if options.reps is not None else experiment.repetitions(options.profile)
    points = [p for p in experiment.points(options.profile) if not options.sweeps or p.sweep in options.sweeps]
    return tuple(Task(p, rep, experiment.seed(options.master, p, rep)) for p in points for rep in range(reps))


def _task_key(sweep: str, x: str, rep: str) -> tuple[str, str, str]:
    return sweep, x, rep


def completed(path: Path, experiment: Experiment, stamp: Stamp) -> frozenset[tuple[str, str, str]]:
    """The (sweep, x, rep) of the rows in `path`, which must come from this code, costs and seed."""
    if not path.exists():
        return frozenset()
    columns = header(experiment)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        if tuple(next(reader, ())) != columns:
            raise ValueError(f"{path}: its header is not that of experiment {experiment.name}; move it away to rerun")
        rows = [dict(zip(columns, line)) for line in reader]
    others = sorted({(r["code"], r["costs"], r["master"]) for r in rows if not stamp.of(r)})
    if others:
        raise ValueError(f"{path}: rows from other code, costs or master seed {others}, not ({stamp.code}, "
                         f"{stamp.costs}, {stamp.master}); move the file away to rerun")
    return frozenset(_task_key(r["sweep"], r["x"], r["rep"]) for r in rows)


def pending(experiments: Sequence[Experiment], options: Options, stamp: Stamp) -> tuple[Job, ...]:
    jobs: list[Job] = []
    for experiment in experiments:
        done = completed(options.out / f"{experiment.name}.csv", experiment, stamp)
        jobs += [(experiment, t) for t in plan(experiment, options)
                 if _task_key(t.point.sweep, format_value(t.point.x), str(t.rep)) not in done]
    return tuple(jobs)


def _check_sweeps(experiments: Sequence[Experiment], options: Options) -> None:
    known = {p.sweep for e in experiments for p in e.points(options.profile)}
    unknown = sorted(set(options.sweeps) - known)
    if unknown:
        raise ValueError(f"no sweep {unknown} in the experiments chosen; they have {sorted(known)}")


# Pool -------------------------------------------------------------------------------------------

def _map(function: Callable[[Any], Any], items: Sequence[Any], workers: int) -> Iterator[Any]:
    """function over items, in this process or in `workers` fresh ones, results as they come."""
    if workers <= 1 or len(items) <= 1:
        yield from map(function, items)
        return
    with multiprocessing.get_context("spawn").Pool(min(workers, len(items))) as pool:
        yield from pool.imap_unordered(function, items, chunksize=1)


def _check_rows(experiment: Experiment, rows: Sequence[Row]) -> None:
    series = [row.series for row in rows]
    if len(set(series)) != len(series) or not all(SERIES_NAME.fullmatch(s) for s in series):
        raise ValueError(f"series names must be distinct and match {SERIES_NAME.pattern}, got {series}")
    for row in rows:
        undeclared = sorted({name for name, _ in row.metrics} - set(experiment.metrics))
        if undeclared:
            raise ValueError(f"series {row.series}: undeclared metrics {undeclared}")
        for name, value in row.metrics:
            format_value(value)
            if isinstance(value, str):
                raise TypeError(f"series {row.series}: metric {name} is not a number: {value!r}")


def execute(context: Context, job: Job) -> Outcome:
    experiment, task = job
    try:
        rows = tuple(experiment.run(task.point, task.seed, context))
        _check_rows(experiment, rows)
        return Outcome(task, rows)
    except Exception:  # noqa: BLE001 - reported with its run; the other runs go on
        return Outcome(task, (), traceback.format_exc())


def _calibrate_one(context: Context, key: CalKey) -> tuple[str, float]:
    return key.text, calibrate(key, context)


# Files ------------------------------------------------------------------------------------------

def _rows_of(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _append(path: Path, columns: Sequence[str], lines: Iterable[Sequence[str]]) -> None:
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if new:
            writer.writerow(columns)
        writer.writerows(lines)


def csv_line(experiment: Experiment, task: Task, row: Row, stamp: Stamp) -> list[str]:
    metrics = dict(row.metrics)
    ids = [experiment.name, task.point.sweep, format_value(task.point.x), str(task.rep), str(task.seed), row.series]
    params = [format_value(value) for _, value in task.point.params]
    values = [format_value(metrics.get(name)) for name in experiment.metrics]
    return ids + params + values + [f"{row.wall:.3f}", stamp.code, stamp.costs, stamp.master]


class Sinks:
    """Open result files, one per experiment: each run's rows are written together and flushed."""

    def __init__(self, out: Path, stamp: Stamp) -> None:
        self.out, self.stamp = out, stamp
        self.handles: dict[str, TextIO] = {}

    def __enter__(self) -> Sinks:
        return self

    def __exit__(self, *exc: object) -> None:
        for handle in self.handles.values():
            handle.close()

    def write(self, experiment: Experiment, outcome: Outcome) -> None:
        handle = self.handles.get(experiment.name)
        if handle is None:
            path = self.out / f"{experiment.name}.csv"
            new = not path.exists()
            handle = self.handles[experiment.name] = path.open("a", newline="", encoding="utf-8")
            if new:
                csv.writer(handle).writerow(header(experiment))
        csv.writer(handle).writerows(csv_line(experiment, outcome.task, row, self.stamp) for row in outcome.rows)
        handle.flush()


# Calibrations and runs --------------------------------------------------------------------------

def calibrate_all(jobs: Sequence[Job], context: Context, options: Options, stamp: Stamp) -> Context:
    keys = {key.text: key for experiment, task in jobs for key in experiment.calibrations(task.point)}
    path = options.out / "calibration.csv"
    stored = {r["key"]: float(r["value"]) for r in _rows_of(path) if stamp.of(r)}
    missing = [key for text, key in keys.items() if text not in stored]
    computed: dict[str, float] = {}
    for key in (k for k in missing if k.kind in WALL_CLOCK):
        computed[key.text] = calibrate(key, context)
        LOG.info("calibrated %s: %.6g", key.text, computed[key.text])
    simulated = [k for k in missing if k.kind not in WALL_CLOCK]
    for text, value in _map(partial(_calibrate_one, context), simulated, options.workers):
        computed[text] = value
        LOG.info("calibrated %s: %.6g", text, value)
    lines = ([text, stamp.master, format_value(value), stamp.code, stamp.costs]
             for text, value in computed.items())
    _append(path, CALIBRATION_COLUMNS, lines)
    return context.with_calibration({text: value for text, value in (stored | computed).items() if text in keys})


def run_jobs(jobs: Sequence[Job], context: Context, options: Options, stamp: Stamp) -> int:
    """Runs the jobs, heaviest first, and returns the number that failed."""
    ordered = sorted(jobs, key=lambda job: -job[0].weight(job[1].point))
    registry = {experiment.name: experiment for experiment, _ in ordered}
    failures, done, began = 0, 0, time.monotonic()
    shown = began
    with Sinks(options.out, stamp) as sinks:
        for outcome in _map(partial(execute, context), ordered, options.workers):
            done += 1
            point = outcome.task.point
            if outcome.error:
                failures += 1
                LOG.error("%s, run %d (seed %d) failed:\n%s", point.label(), outcome.task.rep, outcome.task.seed,
                          outcome.error)
            else:
                sinks.write(registry[point.experiment], outcome)
            if time.monotonic() - shown >= PROGRESS_SECONDS or done == len(ordered):
                shown = time.monotonic()
                LOG.info("%d of %d runs done, %d failed, %.0f s", done, len(ordered), failures, shown - began)
    return failures


def run_experiments(experiments: Sequence[Experiment], options: Options) -> int:
    """Runs what is missing of the experiments; 0 if every run succeeded, 1 otherwise."""
    _check_sweeps(experiments, options)
    context, stamp = load_context(options)
    options.out.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    jobs = pending(experiments, options, stamp)
    LOG.info("%d runs to do (code %s, costs %s)", len(jobs), stamp.code, stamp.costs)
    context = calibrate_all(jobs, context, options, stamp)
    failures = run_jobs(jobs, context, options, stamp)
    manifest = (started, datetime.now(timezone.utc).isoformat(timespec="seconds"),
                " ".join(e.name for e in experiments), options.profile, format_value(options.reps),
                " ".join(options.sweeps), str(options.master), str(options.workers), str(len(jobs)), str(failures),
                platform.python_version(), platform.platform(), stamp.code, stamp.costs)
    _append(options.out / "manifest.csv", MANIFEST_COLUMNS, (manifest,))
    return 1 if failures else 0
