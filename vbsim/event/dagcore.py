"""The DAG of design (b) on a DAG (DESIGN.md, Section 11): vertices, paths, and the commit and order
rules of the partially synchronous Bullshark (Bullshark, CCS 2022: Algorithms 1 and 5, Appendix A).

A vertex of round r >= 1 refers by strong edges to vertices of round r - 1 and by weak edges to
vertices of rounds 1..r - 2 (round 0 is the genesis, known to all and never stored). A certified
DAG holds at most one vertex per source and round, so an edge names a source and a round: edges
are bit masks over sources, `strong` for round r - 1, `weak[k]` for round k + 1.
Leaders: odd rounds, the leader of round 2k + 1 being validator (k - 1) mod n, so that validator 0
leads round 3, the first round whose leader can order n - f Data Votes. A leader of round r is
committed once f + 1 vertices of round r + 1 have a strong edge to it; on a commit, the earlier
leaders reachable by strong paths are ordered first (Algorithm 5, commit_leader), then each one's
causal history is delivered, by round and then source.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from vbsim.bits import bits_of


@dataclass(frozen=True)
class Vertex:
    round: int
    source: int
    strong: int
    weak: tuple[int, ...]
    block: Any = None
    salt: int = 0
    digest: int = field(default=0, compare=False)

    @property
    def edges(self) -> int:
        return self.strong.bit_count() + sum(mask.bit_count() for mask in self.weak)


def make_vertex(round: int, source: int, strong: int = 0, weak: tuple[int, ...] | None = None,
                block: Any = None, salt: int = 0) -> Vertex:
    """A vertex; `weak` defaults to no weak edge, and must give one mask per round 1..round - 2;
    `salt` tells apart the versions of an equivocating source."""
    if round < 1 or source < 0 or strong < 0:
        raise ValueError(f"need round >= 1, a source and edges, got round {round}, source {source}")
    weak = (0,) * max(round - 2, 0) if weak is None else tuple(weak)
    if len(weak) != max(round - 2, 0) or min(weak, default=0) < 0:
        raise ValueError(f"a vertex of round {round} needs one weak-edge mask per round 1..{round - 2}")
    if round == 1 and strong:
        raise ValueError("a vertex of round 1 refers to the genesis only")
    return Vertex(round, source, strong, weak, block, salt, hash((round, source, strong, weak, block, salt)))


@dataclass(frozen=True)
class Dag:
    """The vertices a validator has added, per round (index r - 1 for round r)."""
    n: int
    vertices: tuple[tuple[Vertex | None, ...], ...] = ()
    masks: tuple[int, ...] = ()

    def get(self, round: int, source: int) -> Vertex | None:
        return self.vertices[round - 1][source] if 1 <= round <= len(self.vertices) else None

    def mask(self, round: int) -> int:
        """The sources whose vertex of `round` is in the DAG; every source for the genesis."""
        if round == 0:
            return (1 << self.n) - 1
        return self.masks[round - 1] if 1 <= round <= len(self.masks) else 0


def has_parents(dag: Dag, v: Vertex) -> bool:
    if v.round > 1 and v.strong & ~dag.mask(v.round - 1):
        return False
    return all(not mask & ~dag.mask(k + 1) for k, mask in enumerate(v.weak))


def add(dag: Dag, v: Vertex) -> Dag:
    if not 0 <= v.source < dag.n or dag.get(v.round, v.source) is not None:
        raise ValueError(f"vertex ({v.round}, {v.source}) is not new to this DAG of {dag.n} sources")
    if not has_parents(dag, v):
        raise ValueError(f"vertex ({v.round}, {v.source}) refers to vertices that are not in the DAG")
    grow = max(v.round - len(dag.vertices), 0)
    vertices = dag.vertices + ((None,) * dag.n,) * grow
    masks = dag.masks + (0,) * grow
    row = vertices[v.round - 1]
    row = row[:v.source] + (v,) + row[v.source + 1:]
    return Dag(dag.n, vertices[:v.round - 1] + (row,) + vertices[v.round:],
               masks[:v.round - 1] + (masks[v.round - 1] | 1 << v.source,) + masks[v.round:])


def _spread(dag: Dag, masks: list[int], r: int, weak: bool) -> None:
    """Adds to the lower rounds of `masks` the edges of the vertices that masks names in round r."""
    for source in bits_of(masks[r - 1]):
        u = dag.get(r, source)
        if u is None:
            raise ValueError(f"vertex ({r}, {source}) is reached but not in the DAG")
        if r >= 2:
            masks[r - 2] |= u.strong
        if weak:
            for k, mask in enumerate(u.weak):
                masks[k] |= mask


def _reach(dag: Dag, start: list[int], top: int, weak: bool) -> list[int]:
    """Extends `start` (masks per round 1..top) to everything reachable from it; each round is
    complete when its turn comes, since edges only point to lower rounds."""
    masks = list(start)
    for r in range(top, 0, -1):
        _spread(dag, masks, r, weak)
    return masks


def reach(dag: Dag, v: Vertex, weak: bool = True) -> tuple[int, ...]:
    """Per round 1..v.round - 1, the sources that v reaches (by strong edges only, unless weak)."""
    start = [0] * (v.round - 1)
    if v.round >= 2:
        start[v.round - 2] = v.strong
    if weak:
        for k, mask in enumerate(v.weak):
            start[k] |= mask
    return tuple(_reach(dag, start, v.round - 1, weak))


def strong_path(dag: Dag, v: Vertex, u: Vertex) -> bool:
    return u.round < v.round and bool(reach(dag, v, weak=False)[u.round - 1] >> u.source & 1)


def weak_edges(dag: Dag, round: int, strong: int) -> tuple[int, ...]:
    """Algorithm 1, set_weak_edges: for a new vertex of `round` with these strong edges, every vertex
    of rounds round - 2 down to 1 in the DAG that it cannot otherwise reach."""
    masks, weak = [0] * (round - 1), [0] * max(round - 2, 0)
    if round >= 2:
        masks[round - 2] = strong
    for r in range(round - 1, 0, -1):
        if r <= round - 2:
            weak[r - 1] = dag.mask(r) & ~masks[r - 1]
            masks[r - 1] |= weak[r - 1]
        _spread(dag, masks, r, True)
    return tuple(weak)


def history(dag: Dag, v: Vertex) -> tuple[Vertex, ...]:
    """v's causal history (strong and weak edges) and v, by round and then source."""
    found = reach(dag, v)
    return tuple(dag.get(r + 1, s) for r, mask in enumerate(found) for s in bits_of(mask)) + (v,)


def leader(round: int, n: int) -> int | None:
    if round < 1 or round % 2 == 0:
        return None
    return ((round - 1) // 2 - 1) % n


def votes(dag: Dag, round: int) -> int:
    """The vertices of round + 1 with a strong edge to the vertex of the leader of `round`."""
    lead = leader(round, dag.n)
    if lead is None or dag.get(round, lead) is None:
        return 0
    return sum(dag.get(round + 1, s).strong >> lead & 1 for s in bits_of(dag.mask(round + 1)))


@dataclass(frozen=True)
class Order:
    """The round of the last committed leader, the vertices delivered, in order, and the length of
    the sequence after each ordered leader's causal history (its cut)."""
    committed: int = 0
    sequence: tuple[Vertex, ...] = ()
    cuts: tuple[int, ...] = ()


def _leaders_to_order(dag: Dag, v: Vertex, committed: int) -> list[Vertex]:
    stack, r = [v], v.round - 2
    while r > committed:
        earlier = dag.get(r, leader(r, dag.n))
        if earlier is not None and strong_path(dag, stack[-1], earlier):
            stack.append(earlier)
        r -= 2
    return stack[::-1]


def try_commit(dag: Dag, order: Order, round: int, f: int) -> Order:
    """Commits the leader of `round` if it has f + 1 votes and comes after the last committed one."""
    lead = leader(round, dag.n)
    if lead is None or round <= order.committed or votes(dag, round) < f + 1:
        return order
    done = {(u.round, u.source) for u in order.sequence}
    sequence, cuts = list(order.sequence), list(order.cuts)
    for v in _leaders_to_order(dag, dag.get(round, lead), order.committed):
        for u in history(dag, v):
            if (u.round, u.source) not in done:
                done.add((u.round, u.source))
                sequence.append(u)
        cuts.append(len(sequence))
    return Order(round, tuple(sequence), tuple(cuts))


def data_votes(order: Order) -> tuple[tuple[int, Any], ...]:
    """The blocks delivered so far, (source, block), in delivery order: the Data Votes."""
    return tuple((v.source, v.block) for v in order.sequence if v.block is not None)


def agreed_votes(order: Order, needed: int) -> tuple[tuple[int, Any], ...] | None:
    """The Data Votes delivered up to the first ordered leader whose causal history brings them to
    `needed` or more, by source; None while no leader has. Every honest validator orders the same
    leaders, so all of them agree on this set, even one that orders several leaders at once."""
    count = 0
    for start, end in zip((0,) + order.cuts, order.cuts):
        count += sum(v.block is not None for v in order.sequence[start:end])
        if count >= needed:
            chosen = ((v.source, v.block) for v in order.sequence[:end] if v.block is not None)
            return tuple(sorted(chosen, key=lambda pair: pair[0]))
    return None
