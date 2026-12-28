"""python3 -m analysis.eval_tables [--summary DIR]: Tables VII and VIII from the summaries of E1 and E6."""
from __future__ import annotations

import argparse
import csv
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

LOG = logging.getLogger("analysis.eval_tables")
SUMMARY = Path("paper_results") / "summary"
ENCODINGS = (("Ternary", "rsa2048_pk_ternary"), ("Positional", "rsa2048_pk_positional"),
             ("Adaptive", "rsa2048_pk_adaptive"), ("Adaptive, Ed25519", "ed25519_index_adaptive"))
SIZES = (400, 100_000, 1_000_000)
SYSTEMS = ("vb", "a_pbft", "a_hotstuff", "b_pbft", "b_hotstuff", "b_dag")
KB, MB = 1 << 10, 1 << 20
SizeRow = tuple[int, str, int, int, str]
Cells = dict[str, tuple[str, ...]]


def _rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["x"]: row for row in csv.DictReader(handle)}


def _volume(size: float) -> str:
    return f"{size / MB:.2f} MB" if size >= MB else f"{size / KB:.1f} KB"


def size_table(summary: Path) -> tuple[SizeRow, ...]:
    """Table VII: M, encoding, bytes of a Data Vote (mean) and a Commit Vote, sent per validator."""
    rows = _rows(summary / "e1_m.csv")
    return tuple((m, name, round(float(rows[str(m)][f"{series}_dv_mean"])),
                  round(float(rows[str(m)][f"{series}_cv_bytes"])),
                  _volume(float(rows[str(m)][f"{series}_bytes_validator"])))
                 for m in SIZES for name, series in ENCODINGS)


def _seconds(value: float) -> str:
    """Three significant digits."""
    return f"{value:.3f}" if value < 1 else f"{value:.2f}" if value < 10 else f"{value:.1f}"


def _items(value: float) -> str:
    return "0" if value < 0.05 else f"{value:.1f}"


def scenario_table(summary: Path) -> tuple[Cells, Cells]:
    """Table VIII: per scenario, the latency (s) and the unverified items of every system."""
    rows = _rows(summary / "e6_scenario.csv")
    latency = {x: tuple(_seconds(float(row[f"{s}_latency"])) for s in SYSTEMS) for x, row in rows.items()}
    unverified = {x: tuple(_items(float(row[f"{s}_unverified"])) for s in SYSTEMS) for x, row in rows.items()}
    return latency, unverified


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m analysis.eval_tables", description=__doc__.splitlines()[0])
    parser.add_argument("--summary", type=Path, default=SUMMARY, help=f"folder of the summaries (default {SUMMARY})")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    try:
        sizes, (latency, unverified) = size_table(args.summary), scenario_table(args.summary)
    except (OSError, KeyError) as error:
        LOG.error("cannot read the summaries of a full run in %s: %r", args.summary, error)
        return 2
    LOG.info("Table VII: bytes of a Data Vote and a Commit Vote, sent per validator")
    for m, name, data_vote, commit_vote, sent in sizes:
        LOG.info("%8d %-18s %8d %8d %10s", m, name, data_vote, commit_vote, sent)
    for title, cells in (("latency (s)", latency), ("unverified items per task", unverified)):
        LOG.info("Table VIII, %s\n%-11s%s", title, "", "".join(f"{s:>11}" for s in SYSTEMS))
        for scenario, values in cells.items():
            LOG.info("%-11s%s", scenario, "".join(f"{v:>11}" for v in values))
    return 0


if __name__ == "__main__":
    sys.exit(main())
