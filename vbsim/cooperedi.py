"""CooperEDI (li2021cooperative: Li et al., IEEE TIFS 16, 2021) at vote level; DESIGN.md, Section 10.2.

Per item, among its holders. A holder whose replica equals at least ceil((n_j + 1)/2) of the
replicas, its own included (Pseudocode 1, lines 17-25), becomes a manager and sends Data Inspection
Messages (Pseudocode 2). A holder takes its verdict from the first such message on the item, which
also cancels its own ground-truth determination (Section III-B); nothing in the paper lets it reject
one. Corrupted replicas differ from each other and from the correct one.

Byzantine holders are `truthful` (the honest code on their own replicas), `silent` (nothing), or
send, at time 0, a Data Inspection Message to every other holder: `promote` declares every replica
valid, `demote` every replica corrupted (with random digests, so that localization finds differing
blocks), `split` sends promote's message to group A and demote's to group B (split_group_a). An
honest manager needs U(0, t1) and a round trip, so on every item with a Byzantine holder the
Byzantine message comes first. On the other items, every honest holder learns the exact state of
its replica if some holder of a correct replica reaches the threshold (silent Byzantine holders do
not answer; truthful ones answer as their replicas say); a lone holder (n_j = 1) takes its own
replica as the ground truth. Otherwise every requester counts fewer than the threshold and takes
its own replica as corrupted (Pseudocode 1, line 26): the paper assumes that a majority of the
replicas is correct (Section III-B, the quorum), which a world with many corrupted or Byzantine
holders of an item violates.
"""
from __future__ import annotations

from vbsim.allocation import Allocation
from vbsim.peerscore import ReplicaVerdicts, item_by_item
from vbsim.replicas import ReplicaStates
from vbsim.roles import Roles

ACTIVE = ("promote", "demote", "split")


def manager_threshold(n_j: int) -> int:
    """ceil((n_j + 1)/2): the matching replicas, the requester's own included, that make it a manager."""
    if n_j < 1:
        raise ValueError(f"an item needs at least one holder, got n_j = {n_j}")
    return (n_j + 2) // 2


def _item(holders: int, bad: int, roles: Roles, strategy: str, group_a: int) -> tuple[int, int]:
    """(flagged, cleared) among the honest holders of one item."""
    mine, byzantine = holders & roles.honest, holders & roles.byzantine
    if byzantine and strategy in ACTIVE:
        cleared = {"promote": mine, "demote": 0, "split": mine & group_a}[strategy]
        return mine & ~cleared, cleared
    answering = (mine | (byzantine if strategy == "truthful" else 0)) & ~bad
    threshold = manager_threshold(holders.bit_count())
    if answering.bit_count() >= threshold:
        return mine & bad, mine & ~bad
    return (0, mine) if threshold == 1 else (mine, 0)


def coop_verdicts(alloc: Allocation, roles: Roles, states: ReplicaStates, strategy: str) -> ReplicaVerdicts:
    return item_by_item(alloc, roles, states, strategy, _item)
