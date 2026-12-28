"""State of a validator in design (b) on a DAG (DESIGN.md, Section 11), and its immutable helpers.

A grid holds one row per round (index r - 1 for round r) and one cell per source; a mask tuple one
bit mask of sources per round. `held`: the vertex the validator holds for a round and source (the
first one it received, its own first version, or the certified one a signer supplied); `certs`:
the certificates it holds; masks: `certified`, the vertices with a certificate; `unacked`, held
vertices of others that wait for the certificates of their edges before the validator acknowledges
them; `waiting`, certified vertices held that wait for a parent before they enter the DAG. `acks`:
per version of its own vertices, (round, digest, mask of the validators that acknowledged it).
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from vbsim.event.consensus import Proposal, WireSizes
from vbsim.event.cpu import CpuCosts
from vbsim.event.dagcore import Dag, Order, Vertex
from vbsim.event.dagplan import Plan
from vbsim.event.dagwire import Cert

Grid = tuple[tuple[Any, ...], ...]


def cell(grid: Grid, round: int, source: int) -> Any:
    return grid[round - 1][source] if 1 <= round <= len(grid) else None


def put(grid: Grid, n: int, round: int, source: int, value: Any) -> Grid:
    grid = grid + ((None,) * n,) * max(round - len(grid), 0)
    row = grid[round - 1]
    return grid[:round - 1] + (row[:source] + (value,) + row[source + 1:],) + grid[round:]


def mask(masks: tuple[int, ...], round: int) -> int:
    return masks[round - 1] if 1 <= round <= len(masks) else 0


def flip(masks: tuple[int, ...], round: int, source: int, on: bool = True) -> tuple[int, ...]:
    masks = masks + (0,) * max(round - len(masks), 0)
    value = masks[round - 1] | 1 << source if on else masks[round - 1] & ~(1 << source)
    return masks[:round - 1] + (value,) + masks[round:]


@dataclass(frozen=True)
class DagConfig:
    """n validators; `quorum` (q = n - f) of them certify a vertex and let a validator leave a round,
    n - q + 1 votes commit a leader, `needed` Data Votes make the agreed set; `tau_round` is the round
    timer and the interval between two pulls of a certified vertex; `block_size` and `block_valid`
    give the payload bytes and the validity of a source's Data Vote."""
    n: int
    quorum: int
    needed: int
    tau_round: float
    wire: WireSizes
    costs: CpuCosts
    block_size: Callable[[int, Any], int]
    block_valid: Callable[[int, Any], bool]

    def __post_init__(self) -> None:
        if not 2 * self.n // 3 < self.quorum <= self.n or not 1 <= self.needed <= self.n:
            raise ValueError(f"need 2n/3 < quorum <= n and 1 <= needed <= n, got n = {self.n}, "
                             f"quorum = {self.quorum}, needed = {self.needed}")
        if not 0 < self.tau_round < math.inf:
            raise ValueError(f"the round timer must be positive and finite, got {self.tau_round}")

    @property
    def faults(self) -> int:
        """f: the faults the quorum tolerates; a leader is committed on f + 1 votes."""
        return self.n - self.quorum

    def others(self, pos: int) -> tuple[int, ...]:
        """The other validators, starting after `pos`, so that no uplink always serves one first."""
        return tuple((pos + k) % self.n for k in range(1, self.n))


@dataclass(frozen=True)
class DagState:
    pos: int
    block: Any
    plan: Plan
    dag: Dag
    setup_cost: float = 0.0
    round: int = 0                    # 0 until Phase 1 ends
    wait: bool = True                 # the timer of the current round has not expired
    held: Grid = ()
    certs: Grid = ()
    certified: tuple[int, ...] = ()
    unacked: tuple[int, ...] = ()
    waiting: tuple[int, ...] = ()
    acks: tuple[tuple[int, int, int], ...] = ()
    order: Order = Order()
    decided: Proposal | None = None
    own: tuple[Vertex, ...] = ()
    mute: bool = False

    def holding(self, round: int, source: int) -> Vertex | None:
        return cell(self.held, round, source)

    def cert(self, round: int, source: int) -> Cert | None:
        return cell(self.certs, round, source)


def dag_state(n: int, pos: int, block: Any, plan: Plan = Plan(), setup_cost: float = 0.0) -> DagState:
    """Validator `pos` with Data Vote `block`, a plan (honest by default), and `setup_cost` seconds
    of CPU work before it enters round 1 (the local check of Phase 1)."""
    if not 0 <= pos < n or setup_cost < 0:
        raise ValueError(f"need a position in 0..{n - 1} and a non-negative setup cost")
    return DagState(pos, block, plan, Dag(n), setup_cost)


def valid_vertex(config: DagConfig, v: object) -> bool:
    """Narwhal's conditions on a vertex but the round (DESIGN.md, Section 11.5): a source, edges
    to known sources, in round 1 a valid Data Vote and no edge, later no block and q strong edges."""
    if not isinstance(v, Vertex) or not 0 <= v.source < config.n or v.round < 1:
        return False
    full = (1 << config.n) - 1
    if v.strong & ~full or len(v.weak) != max(v.round - 2, 0) or any(m & ~full for m in v.weak):
        return False
    if v.round == 1:
        return v.strong == 0 and config.block_valid(v.source, v.block)
    return v.block is None and v.strong.bit_count() >= config.quorum


def valid_cert(config: DagConfig, cert: object) -> bool:
    return (isinstance(cert, Cert) and cert.round >= 1 and 0 <= cert.source < config.n
            and len(set(cert.signers)) == len(cert.signers) >= config.quorum
            and all(0 <= s < config.n for s in cert.signers))


def edges_certified(state: DagState, v: Vertex) -> bool:
    """Whether the validator holds the certificates of all the vertices that v refers to."""
    if v.round > 1 and v.strong & ~mask(state.certified, v.round - 1):
        return False
    return all(not m & ~mask(state.certified, k + 1) for k, m in enumerate(v.weak))


def candidates(cert: Cert, pos: int) -> tuple[int, ...]:
    """The validators to pull a certified vertex from, one at a time: its source, then the other
    signers of its certificate (Narwhal, Section 4.1), never `pos` itself."""
    order = (cert.source,) + tuple(s for s in cert.signers if s != cert.source)
    return tuple(s for s in order if s != pos)
