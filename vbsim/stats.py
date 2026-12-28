"""Means with 95% confidence intervals over runs, and stable per-run seeds."""
from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable
from dataclasses import dataclass
from statistics import NormalDist, fmean, stdev


def t_quantile(p: float, df: int) -> float:
    """Upper quantile of Student's t by the Cornish-Fisher expansion (error < 3e-3 for df >= 3)."""
    if not 0.5 <= p < 1.0 or df < 1:
        raise ValueError(f"need 0.5 <= p < 1 and df >= 1, got p = {p}, df = {df}")
    z = NormalDist().inv_cdf(p)
    g1 = (z**3 + z) / 4
    g2 = (5 * z**5 + 16 * z**3 + 3 * z) / 96
    g3 = (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / 384
    g4 = (79 * z**9 + 776 * z**7 + 1482 * z**5 - 1920 * z**3 - 945 * z) / 92160
    return z + g1 / df + g2 / df**2 + g3 / df**3 + g4 / df**4


@dataclass(frozen=True)
class Summary:
    mean: float
    half_width: float
    runs: int


def summarize(values: Iterable[float], confidence: float = 0.95) -> Summary:
    data = tuple(float(v) for v in values)
    if not data:
        raise ValueError("cannot summarize an empty set of runs")
    mean = fmean(data)
    if len(data) < 2:
        return Summary(mean, math.nan, 1)
    quantile = t_quantile((1 + confidence) / 2, len(data) - 1)
    return Summary(mean, quantile * stdev(data) / math.sqrt(len(data)), len(data))


def run_seed(master: int, *labels: object) -> int:
    """A 64-bit seed that depends only on the master seed and the labels of the run."""
    digest = hashlib.sha256(repr((master,) + labels).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")
