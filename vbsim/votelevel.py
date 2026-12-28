"""One task at vote level, after GST (DESIGN.md, Section 2): tallies and per-item commit."""
from __future__ import annotations

from dataclasses import dataclass

from vbsim.strategies import GroupInput, Plan
from vbsim.tally import Verdict, q_commit, tally
from vbsim.truth import ItemTruth


@dataclass(frozen=True)
class TaskOutcome:
    sizes: tuple[int, ...]
    gammas: tuple[tuple[Verdict, ...], ...]
    decisions: tuple[tuple[Verdict, ...], ...]


def _check_plan(n: int, truths: tuple[ItemTruth, ...], plan: Plan) -> None:
    if sum(g.size for g in plan.groups) != n - plan.byzantine:
        raise ValueError(f"the groups hold {sum(g.size for g in plan.groups)} honest validators, expected "
                         f"{n - plan.byzantine}")
    for g in plan.groups:
        lengths = {len(g.dv_ones), len(g.dv_zeros), len(g.cv_correct), len(g.cv_corrupted)}
        if lengths != {len(truths)}:
            raise ValueError("every group must give one entry per item")
        if any(c + d > plan.byzantine for c, d in zip(g.cv_correct, g.cv_corrupted)):
            raise ValueError("a group receives more Byzantine Commit Votes than there are Byzantine validators")


def _tally_group(truths: tuple[ItemTruth, ...], g: GroupInput) -> tuple[Verdict, ...]:
    return tuple(tally(t.h_plus + o, t.h_minus + z, t.n_j) for t, o, z in zip(truths, g.dv_ones, g.dv_zeros))


def _honest_support(sizes: tuple[int, ...], gammas: tuple[tuple[Verdict, ...], ...],
                    value: Verdict) -> tuple[int, ...]:
    return tuple(sum(size for size, gamma in zip(sizes, column) if gamma is value)
                 for column in (tuple(g[j] for g in gammas) for j in range(len(gammas[0]))))


def _decision(correct: int, corrupted: int, qc: int) -> Verdict:
    if correct >= qc and corrupted >= qc:
        raise RuntimeError("two certificates for one item at one validator: quorum intersection failed")
    if correct >= qc:
        return Verdict.CORRECT
    if corrupted >= qc:
        return Verdict.CORRUPTED
    return Verdict.INCONCLUSIVE


def run_task(n: int, truths: tuple[ItemTruth, ...], plan: Plan) -> TaskOutcome:
    _check_plan(n, truths, plan)
    sizes = tuple(g.size for g in plan.groups)
    gammas = tuple(_tally_group(truths, g) for g in plan.groups)
    correct = _honest_support(sizes, gammas, Verdict.CORRECT)
    corrupted = _honest_support(sizes, gammas, Verdict.CORRUPTED)
    qc = q_commit(n)
    decisions = tuple(
        tuple(_decision(c + gc, d + gd, qc) for c, d, gc, gd in zip(correct, corrupted, g.cv_correct, g.cv_corrupted))
        for g in plan.groups
    )
    return TaskOutcome(sizes, gammas, decisions)


def owner_outcome(outcome: TaskOutcome) -> tuple[Verdict, ...]:
    """Per item, the value decided by some honest validator (certificates can be forwarded)."""
    result = []
    for j in range(len(outcome.decisions[0])):
        values = {d[j] for d in outcome.decisions} - {Verdict.INCONCLUSIVE}
        if len(values) > 1:
            raise RuntimeError(f"honest validators decided item {j} both ways")
        result.append(next(iter(values), Verdict.INCONCLUSIVE))
    return tuple(result)
