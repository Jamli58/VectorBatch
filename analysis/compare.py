"""python3 -m analysis.compare --results DIR [--published DIR]: a new run against the published rows.

Rows with the same sweep, x, run and series must agree in every column except the wall time and the
fingerprint of the code. EdgeBatch's latency in E4 is also left out, since it contains the time of its
combination selection, measured on the machine that runs the experiment. Both runs must use the same
CPU costs (the same crypto.csv). Exit status: 0 if all rows agree, 1 if some differ, 2 on bad input.
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

LOG = logging.getLogger("analysis.compare")
KEY = ("sweep", "x", "rep", "series")
IGNORED = frozenset({"wall", "code"})
MEASURED = {"eb": frozenset({"latency", "latency_max"})}
EXPERIMENTS = ("e1", "e2", "e3", "e4", "e5", "e6")
SHOWN = 20
Table = dict[tuple[str, ...], dict[str, str]]


@dataclass(frozen=True)
class Comparison:
    compared: int
    missing: int
    differences: tuple[str, ...]


def _read(path: Path) -> tuple[tuple[str, ...], Table]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = tuple(reader.fieldnames or ())
        if not set(KEY) < set(columns):
            raise ValueError(f"{path} is not a result file of vbsim.experiments")
        return columns, {tuple(row[k] for k in KEY): row for row in reader}


def compare_file(published: Path, new: Path) -> Comparison:
    columns, reference = _read(published)
    new_columns, rows = _read(new)
    if columns != new_columns:
        raise ValueError(f"{new} has other columns than {published}")
    if {r["costs"] for r in rows.values()} - {r["costs"] for r in reference.values()}:
        raise ValueError(f"{new} was run with other CPU costs; copy the published crypto.csv into its folder first")
    shared = tuple(key for key in rows if key in reference)
    differences = tuple(
        f"{published.stem} {' '.join(key)}: {column}: {reference[key][column]} -> {rows[key][column]}"
        for key in shared for column in columns
        if column not in IGNORED and column not in MEASURED.get(key[-1], ()) and
        reference[key][column] != rows[key][column])
    return Comparison(len(shared), len(rows) - len(shared), differences)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m analysis.compare", description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, required=True, help="folder of the new e1.csv to e6.csv")
    parser.add_argument("--published", type=Path, default=Path("paper_results"), help="default: paper_results")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    names = [f"{e}.csv" for e in EXPERIMENTS if (args.results / f"{e}.csv").is_file()]
    if not names:
        LOG.error("%s holds none of e1.csv to e6.csv", args.results)
        return 2
    try:
        found = {name: compare_file(args.published / name, args.results / name) for name in names}
    except (OSError, ValueError) as error:
        LOG.error("%s", error)
        return 2
    for name, c in found.items():
        LOG.info("%s: %d rows compared, %d differences, %d rows not in the published run", name, c.compared,
                 len(c.differences), c.missing)
        for difference in c.differences[:SHOWN]:
            LOG.info("  %s", difference)
    return 1 if any(c.differences for c in found.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
