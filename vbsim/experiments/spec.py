"""Experiments as data (DESIGN.md, Section 9): parameters, sweeps, points, rows, and what a run needs.

An experiment fixes default parameters and, per profile, sweeps that change one parameter (or a
few together, such as n with r) at a time. Each point of a sweep is run `reps` times; run k of a
point gets a seed that depends only on the master seed, the experiment, the parameters that
define its world and k, so that every series of the point (a system, a strategy, an encoding),
and every point that shares the world, meets the same worlds. A run returns one Row per series.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Union

from vbsim.event.cpu import CpuCosts
from vbsim.stats import run_seed

Scalar = Union[int, float, str]
Params = tuple[tuple[str, Scalar], ...]
PROFILES = ("quick", "full")
DEFAULT_MASTER = 20261208
ID_COLUMNS = ("experiment", "sweep", "x", "rep", "seed", "series")
STAMP_COLUMNS = ("wall", "code", "costs", "master")


def format_value(value: Scalar | None) -> str:
    """The CSV text of a value: a float reads back exactly, None (does not apply) is empty."""
    if value is None:
        return ""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError(f"a parameter or metric must be an int, a float or a str, got {value!r}")
    return repr(value) if isinstance(value, float) else str(value)


@dataclass(frozen=True)
class Sweep:
    """Points that each override some defaults; `axis` names the parameter plotted on x."""
    name: str
    axis: str
    overrides: tuple[Params, ...]

    def __post_init__(self) -> None:
        if not self.overrides:
            raise ValueError(f"sweep {self.name!r} has no points")
        if any(self.axis not in dict(override) for override in self.overrides):
            raise ValueError(f"every point of sweep {self.name!r} must set its axis {self.axis!r}")


def sweep(name: str, axis: str, values: Sequence[Scalar], **fixed: Scalar) -> Sweep:
    """One point per value of `axis`, with the parameters `fixed` set at every point."""
    return Sweep(name, axis, tuple(((axis, value),) + tuple(fixed.items()) for value in values))


def joint(name: str, axis: str, points: Sequence[Mapping[str, Scalar]]) -> Sweep:
    """Points that set several parameters together, each of them `axis` among others."""
    return Sweep(name, axis, tuple(tuple(point.items()) for point in points))


@dataclass(frozen=True)
class Point:
    experiment: str
    sweep: str
    x: Scalar
    params: Params

    def __getitem__(self, name: str) -> Scalar:
        for key, value in self.params:
            if key == name:
                return value
        raise KeyError(f"experiment {self.experiment}: no parameter {name!r}")

    def get(self, name: str, default: Scalar) -> Scalar:
        return next((value for key, value in self.params if key == name), default)

    def label(self) -> str:
        return f"{self.experiment}/{self.sweep}={format_value(self.x)}"


@dataclass(frozen=True)
class Row:
    series: str
    metrics: tuple[tuple[str, float], ...]
    wall: float = 0.0


def make_row(series: str, metrics: Mapping[str, float], wall: float = 0.0) -> Row:
    return Row(series, tuple(metrics.items()), wall)


@dataclass(frozen=True)
class CalKey:
    """A value that runs need and the runner computes once (calibrate.py), named by its kind and
    by every parameter it depends on."""
    kind: str
    params: Params

    @property
    def text(self) -> str:
        return ";".join([self.kind] + [f"{key}={format_value(value)}" for key, value in self.params])


@dataclass(frozen=True)
class Context:
    """CPU costs per signature scheme, calibrated values by key text, and the master seed."""
    costs: tuple[tuple[str, CpuCosts], ...]
    calibration: tuple[tuple[str, float], ...] = ()
    master: int = DEFAULT_MASTER

    def cpu(self, scheme: str) -> CpuCosts:
        for name, costs in self.costs:
            if name == scheme:
                return costs
        raise KeyError(f"no CPU costs for the signature scheme {scheme!r}")

    def calibrated(self, key: CalKey) -> float:
        text = key.text
        for name, value in self.calibration:
            if name == text:
                return value
        raise KeyError(f"no calibrated value for {text}")

    def with_calibration(self, values: Mapping[str, float]) -> Context:
        merged = dict(self.calibration) | dict(values)
        return Context(self.costs, tuple(sorted(merged.items())), self.master)


def no_calibrations(point: Point) -> tuple[CalKey, ...]:
    return ()


def unit_weight(point: Point) -> float:
    return 1.0


@dataclass(frozen=True)
class Experiment:
    """`run(point, seed, context)` returns the rows of one run; `calibrations(point)` the keys it
    looks up in the context; `weight(point)` its relative cost (heavier runs start first)."""
    name: str
    title: str
    defaults: Params
    world: tuple[str, ...]
    metrics: tuple[str, ...]
    sweeps: Callable[[str], tuple[Sweep, ...]]
    reps: tuple[tuple[str, int], ...]
    run: Callable[[Point, int, Context], tuple[Row, ...]]
    calibrations: Callable[[Point], tuple[CalKey, ...]] = no_calibrations
    weight: Callable[[Point], float] = unit_weight

    def __post_init__(self) -> None:
        names = [key for key, _ in self.defaults]
        if len(set(names)) != len(names) or len(set(self.metrics)) != len(self.metrics):
            raise ValueError(f"{self.name}: parameter and metric names must not repeat")
        clashes = (set(names) | set(self.metrics)) & set(ID_COLUMNS + STAMP_COLUMNS) | set(names) & set(self.metrics)
        if clashes:
            raise ValueError(f"{self.name}: names used twice in the rows: {sorted(clashes)}")
        if any(name not in names for name in self.world):
            raise ValueError(f"{self.name}: world parameters {self.world} must be parameters")
        if sorted(profile for profile, _ in self.reps) != sorted(PROFILES) or any(r < 1 for _, r in self.reps):
            raise ValueError(f"{self.name}: need a positive number of runs for each profile of {PROFILES}")

    def repetitions(self, profile: str) -> int:
        for name, reps in self.reps:
            if name == profile:
                return reps
        raise ValueError(f"unknown profile {profile!r}; choose one of {PROFILES}")

    def points(self, profile: str) -> tuple[Point, ...]:
        self.repetitions(profile)
        sweeps = self.sweeps(profile)
        names = [s.name for s in sweeps]
        if len(set(names)) != len(names):
            raise ValueError(f"{self.name}: sweep names repeat: {names}")
        return tuple(point for s in sweeps for point in self._sweep_points(s))

    def _sweep_points(self, s: Sweep) -> tuple[Point, ...]:
        defaults = dict(self.defaults)
        points = []
        for override in s.overrides:
            wrong = sorted(key for key, value in override
                           if key not in defaults or type(value) is not type(defaults[key]))
            if wrong:
                raise ValueError(f"{self.name}, sweep {s.name}: unknown parameters or values of another type: {wrong}")
            values = defaults | dict(override)
            points.append(Point(self.name, s.name, values[s.axis], tuple((key, values[key]) for key in defaults)))
        xs = [format_value(point.x) for point in points]
        if len(set(xs)) != len(xs):
            raise ValueError(f"{self.name}, sweep {s.name}: repeated values {xs}")
        return tuple(points)

    def seed(self, master: int, point: Point, rep: int) -> int:
        return run_seed(master, self.name, tuple((name, point[name]) for name in self.world), rep)
