"""Cross-checks of the vote-level simulator against the analysis quoted in the paper (DESIGN.md, Section 4).

  A. Monte Carlo means of the items that are not decisive (Section VII) and not regular
     (Sections VI-B and VI-C) against the exact expectations, as z-scores.
  B. Protocol invariants over many random tasks and every Byzantine strategy: every decisive
     item is decided b_j by every honest group (Theorem 3), no conflicting decisions
     (Lemma 1), no violation of the bounds of Theorem 2, and, under `split` and `silent`,
     exactly the items that are not decisive stay unverified.
  C. Allocation-aware local search at the default setting, against a reference count
     (informational: a different heuristic may find more or fewer such items).

Run: python3 -m vbsim.validate [--tasks N] [--seed S]; exits 1 if a check in A or B fails.
"""
from __future__ import annotations

import argparse
import logging
import math
import random
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import fmean, stdev

from vbsim.allocation import Allocation, uniform, with_floor, with_replication, zipf_replication
from vbsim.exact import expected_not_decisive, expected_not_regular
from vbsim.metrics import item_counts
from vbsim.replicas import independent
from vbsim.roles import aware, not_regular_count, oblivious
from vbsim.strategies import STRATEGIES, make_plan
from vbsim.tally import Verdict
from vbsim.truth import item_truths
from vbsim.votelevel import run_task

LOG = logging.getLogger("vbsim.validate")
Z_MAX = 4.0
N, M, R, F = 60, 400, 40, 9
PAPER_AWARE = {15: 23}


@dataclass(frozen=True)
class Check:
    name: str
    simulated: float
    expected: float
    z: float

    @property
    def passed(self) -> bool:
        return self.z <= Z_MAX


def z_score(samples: Sequence[float], expected: float) -> float:
    spread = stdev(samples) / math.sqrt(len(samples))
    gap = abs(fmean(samples) - expected)
    return gap / spread if spread > 0 else (0.0 if gap < 1e-12 else math.inf)


def _check(name: str, samples: Sequence[float], expected: float) -> Check:
    return Check(name, fmean(samples), expected, z_score(samples, expected))


def not_decisive_check(rng: random.Random, tasks: int, c: int, eta: float) -> Check:
    def one_task() -> int:
        alloc = uniform(rng, N, M, R)
        roles = oblivious(rng, N, F, c)
        truths = item_truths(alloc, roles, independent(rng, alloc, roles, eta, 1.0))
        return sum(t.b is Verdict.INCONCLUSIVE for t in truths)

    samples = [one_task() for _ in range(tasks)]
    return _check(f"not decisive per task, c={c}, eta={eta}", samples, expected_not_decisive(N, M, R, F, c, eta))


def not_regular_check(rng: random.Random, tasks: int, name: str, reps: tuple[int, ...]) -> Check:
    def one_task() -> int:
        alloc = with_replication(rng, N, reps)
        return not_regular_count(alloc, oblivious(rng, N, F, 0).byzantine)

    samples = [one_task() for _ in range(tasks)]
    return _check(f"not regular per task, {name}", samples, expected_not_regular(N, F, reps))


def _task_issues(alloc: Allocation, rng: random.Random, c: int, eta: float) -> list[str]:
    roles = oblivious(rng, N, F, c)
    states = independent(rng, alloc, roles, eta, 1.0)
    truths = item_truths(alloc, roles, states)
    not_decisive = sum(t.b is Verdict.INCONCLUSIVE for t in truths)
    issues = []
    for strategy in STRATEGIES:
        counts = item_counts(truths, run_task(N, truths, make_plan(strategy, alloc, roles, states, truths)))
        for b in (Verdict.CORRECT, Verdict.CORRUPTED):
            if counts.cell(b, b) != sum(t.b is b for t in truths):
                issues.append(f"{strategy}: a decisive item with b_j = {b.value} was not decided so")
        if counts.conflicts or counts.bound_violations:
            issues.append(f"{strategy}: {counts.conflicts} conflicts, {counts.bound_violations} bound violations")
        unverified = sum(row[2] for row in counts.matrix)
        if strategy in ("split", "silent") and unverified != not_decisive:
            issues.append(f"{strategy}: {unverified} unverified items, {not_decisive} not decisive")
    return issues


def protocol_issues(rng: random.Random, tasks: int, c: int, eta: float) -> list[str]:
    issues = []
    for task in range(tasks):
        issues += [f"c={c}, eta={eta}, task {task}: {i}" for i in _task_issues(uniform(rng, N, M, R), rng, c, eta)]
    return issues


def aware_search(rng: random.Random, f: int, allocations: int) -> list[int]:
    found = []
    for _ in range(allocations):
        alloc = uniform(rng, N, M, R)
        found.append(not_regular_count(alloc, aware(rng, alloc, f, 0, restarts=12).byzantine))
    return found


def _timed(label: str, action: Callable[[], object]) -> object:
    LOG.info("running %s", label)
    return action()


def run(seed: int, tasks: int) -> int:
    rng = random.Random(seed)
    zipf = zipf_replication(N, M, 8000, 1.0)
    checks = [not_decisive_check(rng, tasks, c, eta) for eta in (1.0, 0.5) for c in (6, 9, 12)]
    checks += [not_regular_check(rng, tasks, name, reps) for name, reps in
               (("uniform r=20", (20,) * M), ("Zipf s=1", zipf), ("Zipf, r_min=20", with_floor(zipf, 20, N)))]
    for check in checks:
        LOG.info("A %-40s simulated %8.3f  exact %8.3f  z = %.2f  %s", check.name, check.simulated,
                 check.expected, check.z, "ok" if check.passed else "FAIL")
    issues = [i for c, eta in ((6, 1.0), (12, 1.0), (12, 0.5)) for i in protocol_issues(rng, tasks // 10, c, eta)]
    LOG.info("B protocol invariants over %d tasks x %d strategies: %d issues", 3 * (tasks // 10), len(STRATEGIES),
             len(issues))
    for issue in issues[:20]:
        LOG.info("  %s", issue)
    for f, quoted in PAPER_AWARE.items():
        found = _timed(f"local search f={f}", lambda f=f: aware_search(rng, f, 3))
        LOG.info("C local search, f=%d: items not regular per allocation %s (reference: >= %d)%s",
                 f, found, quoted, "" if min(found) >= quoted else "  NOTE: below the reference")
    passed = all(c.passed for c in checks) and not issues
    LOG.info("ALL CHECKS PASSED" if passed else "SOME CHECKS FAILED")
    return 0 if passed else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tasks", type=int, default=1000, help="Monte Carlo tasks per setting")
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args(argv)
    if args.tasks < 20:
        parser.error("--tasks must be at least 20")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return run(args.seed, args.tasks)


if __name__ == "__main__":
    sys.exit(main())
