"""Thresholds, the per-item tally rule and the item truth of the paper.

Definition 2 (tally): correct if T1 >= q_j, corrupted if T0 >= qbar_j, else inconclusive,
with q_j = ceil(2 n_j / 3) and qbar_j = n_j - q_j + 1 computed from the number of holders.
Definition 3 (commit): q_c = floor(2n/3) + 1 matching Commit Votes.
Definition 4 (item truth): regular iff n_j >= 3 f_j + 1; decisive iff h+_j >= q_j or h-_j >= qbar_j.
Theorem 2 (safety): a verdict correct implies h+_j >= q_j - f_j, corrupted implies h-_j >= qbar_j - f_j.
"""
from __future__ import annotations

from enum import Enum


class Verdict(Enum):
    CORRECT = "correct"
    CORRUPTED = "corrupted"
    INCONCLUSIVE = "inconclusive"


def _check_positive(name: str, value: int) -> None:
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value}")


def q_item(n_j: int) -> int:
    _check_positive("n_j", n_j)
    return -(-2 * n_j // 3)


def q_bar(n_j: int) -> int:
    return n_j - q_item(n_j) + 1


def q_commit(n: int) -> int:
    _check_positive("n", n)
    return 2 * n // 3 + 1


def tally(t1: int, t0: int, n_j: int) -> Verdict:
    if t1 < 0 or t0 < 0 or t1 + t0 > n_j:
        raise ValueError(f"impossible tally T1 = {t1}, T0 = {t0} for {n_j} holders")
    if t1 >= q_item(n_j):
        return Verdict.CORRECT
    if t0 >= q_bar(n_j):
        return Verdict.CORRUPTED
    return Verdict.INCONCLUSIVE


def regular(n_j: int, f_j: int) -> bool:
    if not 0 <= f_j <= n_j:
        raise ValueError(f"an item with {n_j} holders cannot have {f_j} Byzantine holders")
    return n_j >= 3 * f_j + 1


def decisive(n_j: int, h_plus: int, h_minus: int) -> Verdict:
    """b_j of Definition 4; INCONCLUSIVE means that the item is not decisive."""
    return tally(h_plus, h_minus, n_j)


def safety_bound_holds(verdict: Verdict, n_j: int, f_j: int, h_plus: int, h_minus: int) -> bool:
    if verdict is Verdict.CORRECT:
        return h_plus >= q_item(n_j) - f_j
    if verdict is Verdict.CORRUPTED:
        return h_minus >= q_bar(n_j) - f_j
    return True
