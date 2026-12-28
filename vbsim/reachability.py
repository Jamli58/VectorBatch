"""python3 -m vbsim.reachability --out DIR: the data of Fig. 3 (Section VI-B), computed exactly.

For N = 60 validators, M = 400 items, every uniform replication factor r = 1..N, and f = 6, 9, 12,
15, 18 Byzantine validators chosen without knowledge of the allocation, it writes DIR/reachability.csv:
the column r, then per f
  psafe_f<f>  the probability (1 - P_viol(r))^M that every item of a task is regular (Eq. psafe-all),
  items_f<f>  the expected number M * P_viol(r) of items per task that are not regular.
Nothing is simulated: P_viol is the hypergeometric tail of vbsim.exact.
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from vbsim.exact import p_viol
from vbsim.experiments.spec import format_value

LOG = logging.getLogger("vbsim.reachability")
N, M, FS = 60, 400, (6, 9, 12, 15, 18)
FILENAME = "reachability.csv"


@dataclass(frozen=True)
class Row:
    """One replication factor r and, per f in order, P_safe and the expected items that are not regular."""

    r: int
    psafe: tuple[float, ...]
    items: tuple[float, ...]


def _check(n: int, m: int, fs: Sequence[int]) -> None:
    if m < 1:
        raise ValueError(f"the dataset needs at least one item, got M = {m}")
    bad = [f for f in fs if f < 0 or 3 * f + 1 > n]
    if bad:
        raise ValueError(f"every f must satisfy 0 <= f and 3f + 1 <= n = {n}, got {bad}")


def _row(n: int, m: int, fs: Sequence[int], r: int) -> Row:
    ps = tuple(p_viol(n, f, r) for f in fs)
    return Row(r, tuple((1.0 - p) ** m for p in ps), tuple(m * p for p in ps))


def curves(n: int, m: int, fs: Sequence[int], rs: Iterable[int]) -> tuple[Row, ...]:
    """The rows for the replication factors rs; p_viol rejects an r outside 1..n."""
    _check(n, m, fs)
    return tuple(_row(n, m, fs, r) for r in rs)


def columns(fs: Sequence[int]) -> tuple[str, ...]:
    return ("r",) + tuple(c for f in fs for c in (f"psafe_f{f}", f"items_f{f}"))


def _cells(row: Row) -> tuple[str, ...]:
    pairs = zip(row.psafe, row.items)
    return (str(row.r),) + tuple(format_value(v) for pair in pairs for v in pair)


def write(out: Path, fs: Sequence[int], rows: Sequence[Row]) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / FILENAME
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns(fs))
        writer.writerows(_cells(row) for row in rows)
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m vbsim.reachability", description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="directory of reachability.csv")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        path = write(args.out, FS, curves(N, M, FS, range(1, N + 1)))
    except (OSError, ValueError) as error:
        LOG.error("%s", error)
        return 2
    LOG.info("wrote %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
