"""How a validator builds its vertices in design (b) on a DAG (DESIGN.md, Sections 11.2 and 11.6).

An honest vertex of round r >= 2 has strong edges to every vertex of round r - 1 in its source's
DAG and weak edges to every older vertex it cannot otherwise reach (Bullshark, Algorithm 1). A
Byzantine validator may, under split, send two round-1 vertices with different Data Votes; as the
leader of a round under `equivocate`, two versions of its vertex that differ only in a salt (then
it falls silent); under `select`, every vertex of round 2 or later refers to exactly q vertices,
the coalition's first, then those whose causal histories hold the honest Data Votes that suit the
strategy best, and to nothing else.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from vbsim.bits import bits_of
from vbsim.event.dagcore import Dag, Vertex, history, leader, make_vertex, weak_edges

FOLLOW, EQUIVOCATE, SELECT = "follow", "equivocate", "select"


@dataclass(frozen=True)
class Plan:
    """An honest validator's plan by default. `versions`: a split validator's round-1 blocks, each
    with the validators it goes to; `fault`: the leader fault; `coalition` and `favour` (the harm an
    honest Data Vote does to the strategy) rank vertices under select."""
    versions: tuple[tuple[Any, tuple[int, ...]], ...] = ()
    fault: str = FOLLOW
    coalition: frozenset[int] = frozenset()
    favour: Callable[[Any], int] | None = None

    def __post_init__(self) -> None:
        if self.fault not in (FOLLOW, EQUIVOCATE, SELECT):
            raise ValueError(f"unknown leader fault {self.fault!r}")
        if self.fault == SELECT and self.favour is None:
            raise ValueError("select needs the favour of a Data Vote")


def _harm(dag: Dag, v: Vertex, plan: Plan) -> int:
    return sum(plan.favour(u.block) for u in history(dag, v)
               if u.block is not None and u.source not in plan.coalition)


def selected(dag: Dag, round: int, plan: Plan, quorum: int) -> int:
    """The q vertices of round - 1 that a select coalition refers to, as a mask of sources."""
    def rank(source: int) -> tuple[int, int, int]:
        if source in plan.coalition:
            return 0, 0, source
        return 1, _harm(dag, dag.get(round - 1, source), plan), source
    chosen = sorted(bits_of(dag.mask(round - 1)), key=rank)[:quorum]
    return sum(1 << source for source in chosen)


def edges(dag: Dag, round: int, plan: Plan, quorum: int) -> tuple[int, tuple[int, ...]]:
    """(strong, weak) edges of a new vertex of `round` >= 2."""
    if plan.fault == SELECT:
        return selected(dag, round, plan, quorum), (0,) * (round - 2)
    held = dag.mask(round - 1)
    return held, weak_edges(dag, round, held)


def versions(dag: Dag, round: int, pos: int, block: Any, plan: Plan, quorum: int,
             others: tuple[int, ...]) -> tuple[tuple[tuple[Vertex, tuple[int, ...]], ...], bool]:
    """The vertices that validator `pos` sends on entering `round`, each with its receivers, and
    whether it equivocated (and so falls silent)."""
    if round == 1 and plan.versions:
        return tuple((make_vertex(1, pos, block=b), to) for b, to in plan.versions), False
    if round == 1:
        base = make_vertex(1, pos, block=block)
    else:
        strong, weak = edges(dag, round, plan, quorum)
        base = make_vertex(round, pos, strong, weak)
    if plan.fault == EQUIVOCATE and leader(round, dag.n) == pos:
        half = len(others) // 2
        twin = make_vertex(base.round, pos, base.strong, base.weak, base.block, salt=1)
        return ((base, others[:half]), (twin, others[half:])), True
    return ((base, others),), False
