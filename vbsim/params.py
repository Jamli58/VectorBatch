"""Conversions from the ratios of the parameter table (br, er) to counts of validators."""
from __future__ import annotations

from fractions import Fraction


def count_of(ratio: float, n: int) -> int:
    """round(ratio * n), computed exactly and rounding halves up (0.15 * 60 is 9, not 8.99...)."""
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    exact = Fraction(str(ratio))
    if not 0 <= exact <= 1:
        raise ValueError(f"a ratio must lie in [0, 1], got {ratio}")
    return int(exact * n + Fraction(1, 2))


def max_byzantine(n: int) -> int:
    """Largest f with n >= 3f + 1."""
    if n < 1:
        raise ValueError(f"n must be positive, got {n}")
    return (n - 1) // 3
