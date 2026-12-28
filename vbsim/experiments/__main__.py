"""python3 -m vbsim.experiments: run the experiments of DESIGN.md, Section 9.

Example, on the experiment machine after `python3 -m vbsim.bench`:
  python3 -m vbsim.experiments --all --profile full --workers 16
Options narrow a run (--sweeps, --reps) or only list what would run (--list). Exit status: 0 if every
run succeeded, 1 if some failed (the others are kept), 2 if nothing could run.
"""
from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from vbsim.experiments import EXPERIMENTS
from vbsim.experiments.runner import Options, load_context, pending, run_experiments
from vbsim.experiments.spec import DEFAULT_MASTER, PROFILES, Experiment

LOG = logging.getLogger("vbsim.experiments")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python3 -m vbsim.experiments", description=__doc__.splitlines()[0])
    parser.add_argument("experiments", nargs="*", help=f"some of {', '.join(EXPERIMENTS)}")
    parser.add_argument("--all", action="store_true", help="every experiment")
    parser.add_argument("--profile", choices=PROFILES, required=True, help="quick: a smoke test; full: the paper")
    parser.add_argument("--workers", type=int, default=1, help="worker processes (default 1)")
    parser.add_argument("--out", type=Path, default=Path("results"), help="results directory (default results)")
    parser.add_argument("--costs", type=Path, help="crypto.csv of vbsim.bench (default OUT/crypto.csv)")
    parser.add_argument("--seed", type=int, default=DEFAULT_MASTER, help=f"master seed (default {DEFAULT_MASTER})")
    parser.add_argument("--reps", type=int, help="runs per point instead of the profile's")
    parser.add_argument("--sweeps", nargs="+", default=[], help="only these sweeps")
    parser.add_argument("--list", action="store_true", help="list the runs to do and stop")
    return parser


def _selection(parser: argparse.ArgumentParser, args: argparse.Namespace) -> tuple[Experiment, ...]:
    if args.all == bool(args.experiments):
        parser.error("name some experiments or give --all, not both")
    unknown = sorted(set(args.experiments) - set(EXPERIMENTS))
    if unknown:
        parser.error(f"unknown experiments {unknown}; choose among {list(EXPERIMENTS)}")
    if args.workers < 1 or (args.reps is not None and args.reps < 1):
        parser.error("--workers and --reps must be at least 1")
    names = list(EXPERIMENTS) if args.all else args.experiments
    return tuple(EXPERIMENTS[name] for name in dict.fromkeys(names))


def list_runs(experiments: Sequence[Experiment], options: Options) -> int:
    _, stamp = load_context(options)
    jobs = pending(experiments, options, stamp)
    for experiment in experiments:
        points = experiment.points(options.profile)
        mine = [task for e, task in jobs if e is experiment]
        sweeps = sorted({p.sweep for p in points})
        LOG.info("%s (%s): %d points in sweeps %s, %d runs to do", experiment.name, experiment.title, len(points),
                 ", ".join(sweeps), len(mine))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    experiments = _selection(parser, args)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    options = Options(args.profile, args.out, args.costs or args.out / "crypto.csv", args.seed, args.workers,
                      args.reps, tuple(args.sweeps))
    try:
        return (list_runs if args.list else run_experiments)(experiments, options)
    except (OSError, ValueError) as error:
        LOG.error("nothing ran: %s", error)
        return 2


if __name__ == "__main__":
    sys.exit(main())
