"""python3 -m vbsim.experiments.summary: means and 95% confidence half-widths of the rows of
RESULTS/<experiment>.csv, written to RESULTS/summary/ (DESIGN.md, Section 9).

<experiment>.csv          long: sweep, x, series, metric, mean, ci, runs
<experiment>_<sweep>.csv  wide, for pgfplots: x, index (0, 1, ... in sweep order), then per series
                          and metric the columns <series>_<metric> and <series>_<metric>_ci
Sweeps and their values come in the order of the experiment's definition (the full profile's,
then the quick one's), not in that of the rows, which the runner writes as runs finish. An empty
cell (a metric that does not apply to a series) yields no line; NaN values (a ratio without a
denominator) are left out of the mean, and `runs` counts the values used. All rows of a file must
come from one code, one set of costs and one master seed.
"""
from __future__ import annotations

import argparse
import csv
import logging
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from vbsim.experiments import EXPERIMENTS
from vbsim.experiments.runner import header
from vbsim.experiments.spec import Experiment, Point, format_value
from vbsim.stats import summarize

LOG = logging.getLogger("vbsim.experiments.summary")
LONG_COLUMNS = ("sweep", "x", "series", "metric", "mean", "ci", "runs")
ORDER_PROFILES = ("full", "quick")


@dataclass(frozen=True)
class Line:
    sweep: str
    x: str
    series: str
    metric: str
    mean: float
    ci: float
    runs: int


def _line(key: tuple[str, str, str, str], values: Sequence[float]) -> Line:
    used = [v for v in values if not math.isnan(v)]
    if not used:
        return Line(*key, math.nan, math.nan, 0)
    s = summarize(used)
    return Line(*key, s.mean, s.half_width, s.runs)


def summarize_rows(experiment: Experiment, rows: Sequence[Mapping[str, str]]) -> tuple[Line, ...]:
    stamps = {(row["code"], row["costs"], row["master"]) for row in rows}
    if len(stamps) > 1:
        raise ValueError(f"{experiment.name}: rows from different code, costs or master seeds {sorted(stamps)}")
    groups: dict[tuple[str, str, str, str], list[float]] = {}
    for row in rows:
        for metric in experiment.metrics:
            if row[metric] != "":
                groups.setdefault((row["sweep"], row["x"], row["series"], metric), []).append(float(row[metric]))
    return tuple(_line(key, values) for key, values in groups.items())


def _points(experiment: Experiment) -> list[Point]:
    return [point for profile in ORDER_PROFILES for point in experiment.points(profile)]


def sweep_order(experiment: Experiment, sweep: str) -> tuple[str, ...]:
    """The values of a sweep as the runner writes them (x), in the order of the definition."""
    return tuple(dict.fromkeys(format_value(p.x) for p in _points(experiment) if p.sweep == sweep))


def _rank(values: Sequence[str]) -> Callable[[str], int]:
    position = {value: k for k, value in enumerate(values)}
    return lambda value: position.get(value, len(position))


def in_order(lines: Sequence[Line], experiment: Experiment) -> tuple[Line, ...]:
    """The lines by sweep and sweep value in the order of the definition, any others after them;
    series and metrics stay in the order found."""
    sweep_rank = _rank(tuple(dict.fromkeys(p.sweep for p in _points(experiment))))
    x_ranks = {sweep: _rank(sweep_order(experiment, sweep)) for sweep in {line.sweep for line in lines}}
    return tuple(sorted(lines, key=lambda line: (sweep_rank(line.sweep), x_ranks[line.sweep](line.x))))


def wide_table(lines: Sequence[Line], sweep: str,
               order: Sequence[str] = ()) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]]:
    mine = [line for line in lines if line.sweep == sweep]
    found = list(dict.fromkeys(line.x for line in mine))
    xs = [x for x in order if x in found] + [x for x in found if x not in order]
    pairs = list(dict.fromkeys((line.series, line.metric) for line in mine))
    found = {(line.x, line.series, line.metric): line for line in mine}
    columns = ("x", "index") + tuple(f"{s}_{m}{tail}" for s, m in pairs for tail in ("", "_ci"))
    table = []
    for index, x in enumerate(xs):
        cells = [x, str(index)]
        for series, metric in pairs:
            line = found.get((x, series, metric))
            cells += [format_value(line.mean), format_value(line.ci)] if line else ["nan", "nan"]
        table.append(tuple(cells))
    return columns, tuple(table)


def _read(path: Path, experiment: Experiment) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        columns = tuple(next(reader, ()))
        if columns != header(experiment):
            raise ValueError(f"{path}: its header is not that of experiment {experiment.name}")
        return [dict(zip(columns, line)) for line in reader]


def _write(path: Path, columns: Sequence[str], lines: Sequence[Sequence[str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(lines)


def summarize_file(path: Path, experiment: Experiment, out: Path) -> tuple[Path, ...]:
    lines = in_order(summarize_rows(experiment, _read(path, experiment)), experiment)
    out.mkdir(parents=True, exist_ok=True)
    long_path = out / f"{experiment.name}.csv"
    _write(long_path, LONG_COLUMNS, [(l.sweep, l.x, l.series, l.metric, format_value(l.mean), format_value(l.ci),
                                      str(l.runs)) for l in lines])
    written = [long_path]
    for sweep in dict.fromkeys(line.sweep for line in lines):
        columns, table = wide_table(lines, sweep, sweep_order(experiment, sweep))
        written.append(out / f"{experiment.name}_{sweep}.csv")
        _write(written[-1], columns, table)
    return tuple(written)


def main(argv: Sequence[str] | None = None, experiments: Mapping[str, Experiment] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m vbsim.experiments.summary", description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results"), help="results directory (default results)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    registry = EXPERIMENTS if experiments is None else experiments
    found = [(args.results / f"{name}.csv", e) for name, e in registry.items()
             if (args.results / f"{name}.csv").is_file()]
    if not found:
        LOG.error("no results of %s in %s", ", ".join(registry), args.results)
        return 2
    try:
        for path, experiment in found:
            written = summarize_file(path, experiment, args.results / "summary")
            LOG.info("%s: wrote %s", path, ", ".join(p.name for p in written))
    except (OSError, ValueError) as error:
        LOG.error("%s", error)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
