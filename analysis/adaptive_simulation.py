"""python3 -m analysis.adaptive_simulation: the adaptive allocation at vote level (Section VII-C).

n = 60, M = 400, 40 critical items, f = 9 Byzantine validators under the split strategy, c = 6 corrupted ones.
1. Equal budget of 8000 replicas: uniform r = 20 against Adaptive* (Table V), paired runs.
2. Re-placement: an item unverified in K = 2 consecutive tasks gets fresh holders, as many as the next
   3k + 1 above its replication factor, for the next epoch; three epochs with the same faulty validators.
A run raises an error if a decisive item is not decided correctly.
"""
from __future__ import annotations

import logging
import random
import sys
from collections.abc import Sequence
from dataclasses import dataclass

from analysis.greedy import greedy
from analysis.table_adaptive import CRITICAL, M, N, instance
from vbsim.allocation import Allocation, with_replication
from vbsim.bits import mask_of
from vbsim.replicas import independent
from vbsim.roles import Roles, aware, oblivious
from vbsim.stats import Summary, run_seed, summarize
from vbsim.strategies import make_plan
from vbsim.tally import Verdict, regular
from vbsim.truth import item_truths
from vbsim.votelevel import owner_outcome, run_task

LOG = logging.getLogger("analysis.adaptive_simulation")
F, C, MEAN_REPLICAS, RUNS, SEED = 9, 6, 20, 50, 20261216
EPOCHS, TASKS_PER_EPOCH = 3, 2
ADVERSARIES = ("oblivious", "aware")


@dataclass(frozen=True)
class BudgetRow:
    eta: float
    adversary: str
    allocation: str
    critical_not_regular: Summary
    not_regular: Summary
    critical_unverified: Summary
    unverified: Summary


@dataclass(frozen=True)
class ReplacementRow:
    allocation: str
    adversary: str
    unverified: tuple[Summary, ...]     # per epoch, the items unverified in all of its tasks
    extra: tuple[Summary, ...]          # replicas added since the first epoch, from the second on


def adaptive_star() -> tuple[int, ...]:
    return greedy(instance(F, MEAN_REPLICAS, critical_floor=True)).reps


def next_vertex(r: int, n: int) -> int:
    """The smallest 3k + 1 above r, at most n."""
    return min(n, 3 * ((r - 1) // 3 + 1) + 1)


def _roles(rng: random.Random, alloc: Allocation, adversary: str) -> Roles:
    return aware(rng, alloc, F, C) if adversary == "aware" else oblivious(rng, N, F, C)


def _unverified(rng: random.Random, alloc: Allocation, roles: Roles, eta: float) -> tuple[bool, ...]:
    """One task: per item, whether it stays unverified."""
    states = independent(rng, alloc, roles, eta, eta)
    truths = item_truths(alloc, roles, states)
    decided = owner_outcome(run_task(N, truths, make_plan("split", alloc, roles, states, truths)))
    if any(t.b is not Verdict.INCONCLUSIVE and d is not t.b for t, d in zip(truths, decided)):
        raise RuntimeError("a decisive item was not decided correctly")
    return tuple(d is Verdict.INCONCLUSIVE for d in decided)


def _budget_run(reps: Sequence[int], adversary: str, eta: float, run: int) -> tuple[int, int, int, int]:
    seed = run_seed(SEED, "adaptive", run)
    alloc = with_replication(random.Random(seed), N, reps)
    rng = random.Random(run_seed(seed, adversary))
    roles = _roles(rng, alloc, adversary)
    unverified = _unverified(rng, alloc, roles, eta)
    broken = tuple(not regular(h.bit_count(), (h & roles.byzantine).bit_count()) for h in alloc.holders)
    return sum(broken[:CRITICAL]), sum(broken), sum(unverified[:CRITICAL]), sum(unverified)


def equal_budget(runs: int = RUNS, etas: Sequence[float] = (1.0, 0.5)) -> tuple[BudgetRow, ...]:
    allocations = (("uniform", (MEAN_REPLICAS,) * M), ("adaptive*", adaptive_star()))
    return tuple(
        BudgetRow(eta, adversary, name,
                  *(summarize(column) for column in zip(*(_budget_run(reps, adversary, eta, k) for k in range(runs)))))
        for eta in etas for adversary in ADVERSARIES for name, reps in allocations)


def _replace(rng: random.Random, alloc: Allocation, stuck: Sequence[bool]) -> Allocation:
    return Allocation(N, tuple(mask_of(rng.sample(range(N), next_vertex(h.bit_count(), N))) if s else h
                               for h, s in zip(alloc.holders, stuck)))


def _replicas(alloc: Allocation) -> int:
    return sum(h.bit_count() for h in alloc.holders)


def _replacement_run(reps: Sequence[int], adversary: str, run: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    seed = run_seed(SEED, "epoch", run)
    placing = random.Random(seed)
    alloc = with_replication(placing, N, reps)
    roles = _roles(random.Random(run_seed(seed, adversary)), alloc, adversary)
    unverified, extra = [], []
    for epoch in range(EPOCHS):
        if epoch:
            alloc = _replace(placing, alloc, stuck)
            extra.append(_replicas(alloc) - sum(reps))
        tasks = tuple(_unverified(random.Random(run_seed(seed, adversary, "task", epoch, t)), alloc, roles, 1.0)
                      for t in range(TASKS_PER_EPOCH))
        stuck = tuple(all(task[j] for task in tasks) for j in range(M))
        unverified.append(sum(stuck))
    return tuple(unverified), tuple(extra)


def replacement(runs: int = RUNS) -> tuple[ReplacementRow, ...]:
    rows = []
    for name, reps in (("r=40", (40,) * M), ("adaptive*", adaptive_star())):
        for adversary in ADVERSARIES:
            unverified, extra = zip(*(_replacement_run(reps, adversary, k) for k in range(runs)))
            rows.append(ReplacementRow(name, adversary, tuple(summarize(c) for c in zip(*unverified)),
                                       tuple(summarize(c) for c in zip(*extra))))
    return tuple(rows)


def _text(s: Summary) -> str:
    return f"{s.mean:.2f} +- {s.half_width:.2f}"


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    LOG.info("Equal budget (%d runs): items per task, mean +- 95%% half-width", RUNS)
    for r in equal_budget():
        LOG.info("eta %.1f %-9s %-9s | critical not regular %s, all %s | critical unverified %s, all %s", r.eta,
                 r.adversary, r.allocation, _text(r.critical_not_regular), _text(r.not_regular),
                 _text(r.critical_unverified), _text(r.unverified))
    LOG.info("Re-placement after K = %d tasks (%d runs): items unverified throughout each epoch", TASKS_PER_EPOCH, RUNS)
    for r in replacement():
        LOG.info("%-9s %-9s | %s | replicas added %s", r.allocation, r.adversary,
                 " -> ".join(_text(s) for s in r.unverified), ", ".join(f"{s.mean:.1f}" for s in r.extra))
    return 0


if __name__ == "__main__":
    sys.exit(main())
