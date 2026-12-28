"""Messages, parameters and the shared setup of VectorBatch at event level (Algorithm 1).

Every validator knows from the signed allocation each S_k, hence n_j and the per-item
thresholds q_j and qbar_j (tally.py), which are kept bit-sliced (bitslice.py) so that a tally over
M items costs O(n log n) big-integer operations. Message sizes follow encoding.py exactly: a
header (type, TaskID, length, sender, signature) and the payload of the chosen encoding; INIT
has an empty payload.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from vbsim.allocation import Allocation, server_items
from vbsim.bits import full_mask
from vbsim.bitslice import at_least, counts_of, threshold_slices
from vbsim.encoding import ENCODINGS, RSA2048_PK, Suite, commit_vote_bytes, data_vote_bytes, header_bytes
from vbsim.event.cpu import CpuCosts
from vbsim.tally import Verdict, q_bar, q_commit, q_item

INIT, DV, CV = "INIT", "DV", "CV"
TAU2, TAU3 = "tau2", "tau3"
STARTS = ("clock", "message")
DEFAULT_ITEM_BYTES = 64 * 1024


@dataclass(frozen=True)
class DataVote:
    """v_i over S_i: the items whose replica passed (ones) or failed (zeros) the local check."""
    ones: int
    zeros: int


@dataclass(frozen=True)
class CommitVote:
    """gamma_i: the items tallied correct and corrupted; the other items are inconclusive."""
    correct: int
    corrupted: int


@dataclass(frozen=True)
class VBConfig:
    """f: the tolerance the protocol runs with (n - f Data Votes, f + 1 and 2f + 1 INITs);
    tau2, tau3 and the clock skew in seconds; item_bytes: the size of one replica."""
    f: int
    tau2: float
    tau3: float
    start: str = "clock"
    skew: float = 0.0
    encoding: str = "positional"
    suite: Suite = RSA2048_PK
    item_bytes: int = DEFAULT_ITEM_BYTES

    def __post_init__(self) -> None:
        if self.f < 0:
            raise ValueError(f"f must be non-negative, got {self.f}")
        for name in ("tau2", "tau3", "skew"):
            value = getattr(self, name)
            if not 0 <= value < math.inf:
                raise ValueError(f"{name} must be finite and non-negative, got {value}")
        if self.start not in STARTS:
            raise ValueError(f"unknown start {self.start!r}; choose one of {STARTS}")
        if self.encoding not in ENCODINGS:
            raise ValueError(f"unknown encoding {self.encoding!r}; choose one of {ENCODINGS}")
        if self.item_bytes < 0:
            raise ValueError(f"the item size must be non-negative, got {self.item_bytes}")


@dataclass(frozen=True)
class Shared:
    """What every validator knows before the task: S_k, |S_k|, thresholds, q_c, CPU costs."""
    n: int
    m: int
    config: VBConfig
    costs: CpuCosts
    held: tuple[int, ...]
    held_sizes: tuple[int, ...]
    universe: int
    q_slices: tuple[int, ...]
    qbar_slices: tuple[int, ...]
    qc: int

    def others(self, index: int) -> tuple[int, ...]:
        """Receivers of a broadcast, starting after the sender, so that no validator is always
        served first by every uplink."""
        return tuple((index + k) % self.n for k in range(1, self.n))


def make_shared(alloc: Allocation, config: VBConfig, costs: CpuCosts) -> Shared:
    n = alloc.n
    if 3 * config.f + 1 > n:
        raise ValueError(f"n = {n} validators cannot run with f = {config.f}: need n >= 3f + 1")
    if not 2 <= n <= config.suite.max_validators:
        raise ValueError(f"need 2 <= n <= {config.suite.max_validators} validators for {config.suite.name}, got {n}")
    holders = [h.bit_count() for h in alloc.holders]
    held = server_items(alloc)
    return Shared(n, alloc.m, config, costs, held, tuple(h.bit_count() for h in held), full_mask(alloc.m),
                  threshold_slices([q_item(c) for c in holders]), threshold_slices([q_bar(c) for c in holders]),
                  q_commit(n))


def init_size(config: VBConfig) -> int:
    return header_bytes(config.suite)


def data_vote_size(shared: Shared, sender: int, vote: DataVote) -> int:
    c = shared.config
    payload = data_vote_bytes(c.encoding, shared.m, shared.held_sizes[sender], vote.zeros.bit_count())
    return header_bytes(c.suite) + payload


def commit_vote_size(shared: Shared, vote: CommitVote) -> int:
    c = shared.config
    return header_bytes(c.suite) + commit_vote_bytes(c.encoding, shared.m, shared.m - vote.correct.bit_count())


def valid_data_vote(shared: Shared, sender: int, body: object) -> bool:
    """A Data Vote is valid if it gives exactly one bit to each item of S_sender."""
    return (isinstance(body, DataVote) and (body.ones & body.zeros) == 0
            and (body.ones | body.zeros) == shared.held[sender])


def valid_commit_vote(shared: Shared, body: object) -> bool:
    return (isinstance(body, CommitVote) and (body.correct & body.corrupted) == 0
            and ((body.correct | body.corrupted) & ~shared.universe) == 0)


def tally_votes(shared: Shared, votes: Sequence[DataVote]) -> CommitVote:
    """Definition 2 on every item at once: correct if T1 >= q_j, else corrupted if T0 >= qbar_j."""
    correct = at_least(counts_of(v.ones for v in votes), shared.q_slices, shared.universe)
    corrupted = at_least(counts_of(v.zeros for v in votes), shared.qbar_slices, shared.universe) & ~correct
    return CommitVote(correct, corrupted)


def verdict_list(m: int, correct: int, corrupted: int) -> tuple[Verdict, ...]:
    """Per item: CORRECT, CORRUPTED, or INCONCLUSIVE (in neither mask); linear in M."""
    if correct & corrupted or min(correct, corrupted) < 0:
        raise ValueError("the correct and corrupted masks must be disjoint and non-negative")
    ones, zeros = format(correct, f"0{m}b")[::-1], format(corrupted, f"0{m}b")[::-1]
    if len(ones) > m or len(zeros) > m:
        raise ValueError(f"a verdict mask names items beyond M = {m}")
    return tuple(Verdict.CORRECT if a == "1" else Verdict.CORRUPTED if b == "1" else Verdict.INCONCLUSIVE
                 for a, b in zip(ones, zeros))
