"""EdgeWatch (li2022edgewatch: Li et al., KDD 2022) at vote level; DESIGN.md, Section 10.3.

Every server investigates each of its replicas. For owner o's replica of item j, the other holders
validate it (Section 3, Steps 1-4) and broadcast their results; a result is honest iff Eq. 4 holds and
the result is true, or Eq. 4 fails and the result is false. A server concludes on ceil(2k/3) same
honest results, k = n_j counting the owner, which sends none. Corrupted replicas differ from each
other and from the correct one, so Eq. 4 holds exactly when both replicas are correct.

Byzantine validators are `truthful` (the honest code on their own replicas), `silent` (nothing), or
`promote`: result true with a genuine signature on the correct root, honest only where the owner's
replica is correct (the sampling response carries sig_o, not pr_o, so no validator can sign a root it
never sees); `demote`: result false with a signature on a random root, which the rule counts as
honest (Appendix B, case 2); `split`: promote's results to group A, demote's to group B
(split_group_a). The verdict on a replica is its owner's own conclusion (Section 3: every server
concludes on the results it receives; the block records the rewards and reputations), none if
neither side reaches the threshold.
"""
from __future__ import annotations

from vbsim.allocation import Allocation
from vbsim.peerscore import ReplicaVerdicts, item_by_item
from vbsim.replicas import ReplicaStates
from vbsim.roles import Roles

ACTIVE = ("promote", "demote", "split")


def conclusion_threshold(n_j: int) -> int:
    """ceil(2k/3) with k = n_j: the committee S_d is the item's holders, the owner included."""
    if n_j < 1:
        raise ValueError(f"an item needs at least one holder, got n_j = {n_j}")
    return -(-2 * n_j // 3)


def _item(holders: int, bad: int, roles: Roles, strategy: str, group_a: int) -> tuple[int, int]:
    """(flagged, cleared) among the honest owners of one item."""
    mine, byzantine = holders & roles.honest, holders & roles.byzantine
    answering = mine | (byzantine if strategy == "truthful" else 0)
    scripted = byzantine.bit_count() if strategy in ACTIVE else 0
    q = conclusion_threshold(holders.bit_count())
    promoted = {"promote": mine, "split": mine & group_a}.get(strategy, 0)
    demoted = {"demote": mine, "split": mine & ~group_a}.get(strategy, 0)
    equal = (answering & ~bad).bit_count() - 1     # other replicas equal to a correct owner's
    differ = (answering & bad).bit_count()         # replicas that differ from a correct owner's
    others = answering.bit_count() - 1             # every other replica differs from a corrupted one
    flagged = cleared = 0
    for owners, true, false in ((promoted, scripted, 0), (demoted, 0, scripted),
                                (mine & ~(promoted | demoted), 0, 0)):
        correct, corrupted = owners & ~bad, owners & bad
        cleared |= correct if equal + true >= q else 0
        flagged |= (correct if differ + false >= q else 0) | (corrupted if others + false >= q else 0)
    return flagged, cleared


def watch_verdicts(alloc: Allocation, roles: Roles, states: ReplicaStates, strategy: str) -> ReplicaVerdicts:
    return item_by_item(alloc, roles, states, strategy, _item)
