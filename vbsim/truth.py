"""Per-item ground truth of Definition 4: n_j, f_j, h+_j, h-_j, regular, b_j."""
from __future__ import annotations

from dataclasses import dataclass

from vbsim.allocation import Allocation
from vbsim.replicas import ReplicaStates
from vbsim.roles import Roles
from vbsim.tally import Verdict, decisive, regular


@dataclass(frozen=True)
class ItemTruth:
    n_j: int
    f_j: int
    h_plus: int
    h_minus: int

    def __post_init__(self) -> None:
        parts = (self.f_j, self.h_plus, self.h_minus)
        if min(parts) < 0 or sum(parts) != self.n_j:
            raise ValueError(f"inconsistent item: n_j = {self.n_j}, (f_j, h+, h-) = {parts}")

    @property
    def regular(self) -> bool:
        return regular(self.n_j, self.f_j)

    @property
    def b(self) -> Verdict:
        """CORRECT or CORRUPTED if the item is decisive, INCONCLUSIVE if it is not."""
        return decisive(self.n_j, self.h_plus, self.h_minus)


def _truth(holders: int, bad: int, honest: int, byzantine: int) -> ItemTruth:
    honest_holders = holders & honest
    h_minus = (bad & honest_holders).bit_count()
    return ItemTruth(holders.bit_count(), (holders & byzantine).bit_count(),
                     honest_holders.bit_count() - h_minus, h_minus)


def item_truths(alloc: Allocation, roles: Roles, states: ReplicaStates) -> tuple[ItemTruth, ...]:
    if len(states.bad) != alloc.m:
        raise ValueError(f"states cover {len(states.bad)} items, the allocation {alloc.m}")
    return tuple(_truth(h, bad, roles.honest, roles.byzantine) for h, bad in zip(alloc.holders, states.bad))
