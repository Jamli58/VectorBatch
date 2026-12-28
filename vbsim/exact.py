"""Exact expectations against an allocation-oblivious adversary (Section VI-B).

The simulator's Monte Carlo is validated against these values (python3 -m vbsim.validate).
"""
from __future__ import annotations

from collections.abc import Sequence
from math import comb, fsum

from vbsim.tally import q_bar, q_item


def _check_setting(n: int, r: int, b: int, c: int) -> None:
    if not 1 <= r <= n:
        raise ValueError(f"a replication factor must lie in 1..{n}, got {r}")
    if b < 0 or c < 0 or b + c > n:
        raise ValueError(f"cannot have {b} Byzantine and {c} corrupted validators out of {n}")


def hypergeom(n: int, bad: int, r: int, i: int) -> float:
    return comb(bad, i) * comb(n - bad, r - i) / comb(n, r)


def p_viol(n: int, f: int, r: int) -> float:
    """P(item not regular) = P(f_j >= ceil(r/3)) for f_j ~ Hypergeometric(n, f, r)."""
    _check_setting(n, r, f, 0)
    return fsum(hypergeom(n, f, r, i) for i in range(-(-r // 3), min(f, r) + 1))


def expected_not_regular(n: int, f: int, reps: Sequence[int]) -> float:
    return fsum(p_viol(n, f, r) for r in reps)


def not_decisive_probability(n: int, r: int, b: int, c: int, eta: float) -> float:
    """P(f_j + h-_j > r - q_j and h-_j < qbar_j) for one item with r holders."""
    _check_setting(n, r, b, c)
    if not 0.0 <= eta <= 1.0:
        raise ValueError(f"eta must lie in [0, 1], got {eta}")
    total, clean = comb(n, r), n - b - c
    limit, qb = r - q_item(r), q_bar(r)
    terms = []
    for k in range(min(c, r) + 1):
        for f_j in range(min(b, r - k) + 1):
            if r - k - f_j > clean:
                continue
            p = comb(c, k) * comb(b, f_j) * comb(clean, r - k - f_j) / total
            terms.extend(p * comb(k, a) * eta**a * (1 - eta) ** (k - a)
                         for a in range(k + 1) if f_j + a > limit and a < qb)
    return fsum(terms)


def expected_not_decisive(n: int, m: int, r: int, b: int, c: int, eta: float) -> float:
    if m < 1:
        raise ValueError(f"the dataset needs at least one item, got M = {m}")
    return m * not_decisive_probability(n, r, b, c, eta)
