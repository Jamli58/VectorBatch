"""Scoring of per-replica verdicts (CooperEDI, EdgeWatch): validation, confusion, replicas without a verdict."""
from __future__ import annotations

import unittest

from vbsim.allocation import Allocation
from vbsim.bits import mask_of
from vbsim.metrics import Confusion, byzantine_confusion
from vbsim.peerscore import ReplicaVerdicts, check_verdicts, conflicting_items, judged_confusion, unjudged
from vbsim.replicas import ReplicaStates
from vbsim.roles import Roles
from vbsim.strategies import make_plan
from vbsim.truth import item_truths


def small() -> tuple[Allocation, Roles, ReplicaStates]:
    """Seven validators, 6 Byzantine, 0 and 1 corrupted; item 0 on everyone, item 1 on 0, 2, 6."""
    alloc = Allocation(7, (mask_of(range(7)), mask_of((0, 2, 6))))
    roles = Roles(7, mask_of((6,)), mask_of((0, 1)))
    return alloc, roles, ReplicaStates((mask_of((0, 1, 6)), mask_of((0,))))


class ReplicaVerdictsTest(unittest.TestCase):
    def test_a_replica_cannot_be_flagged_and_cleared(self) -> None:
        with self.assertRaises(ValueError):
            ReplicaVerdicts((0b11,), (0b01,))

    def test_one_mask_per_item(self) -> None:
        with self.assertRaises(ValueError):
            ReplicaVerdicts((0, 0), (0,))

    def test_verdicts_cover_only_honest_holders(self) -> None:
        alloc, roles, _ = small()
        with self.assertRaises(ValueError):
            check_verdicts(alloc, roles, ReplicaVerdicts((mask_of((6,)), 0), (0, 0)))
        with self.assertRaises(ValueError):
            check_verdicts(alloc, roles, ReplicaVerdicts((0, 0), (0, mask_of((1,)))))
        with self.assertRaises(ValueError):
            check_verdicts(alloc, roles, ReplicaVerdicts((0,), (0,)))
        check_verdicts(alloc, roles, ReplicaVerdicts((mask_of((0, 1)), 0), (mask_of((2, 3, 4, 5)), mask_of((2,)))))


class ScoringTest(unittest.TestCase):
    def setUp(self) -> None:
        self.alloc, self.roles, self.states = small()
        # item 0: 0 flagged (bad, TP), 2 flagged (good, FP), 3 cleared (TN), 1 unjudged (bad, FN), 4, 5 unjudged (TN)
        # item 1: 0 cleared (bad, FN), 2 unjudged (good, TN)
        self.verdicts = ReplicaVerdicts((mask_of((0, 2)), 0), (mask_of((3,)), mask_of((0,))))

    def test_honest_scope(self) -> None:
        got = judged_confusion(self.alloc, self.roles, self.states, self.verdicts, None, "honest")
        self.assertEqual(got, Confusion(tp=1, fp=1, fn=2, tn=4))

    def test_all_scope_adds_the_byzantine_reports(self) -> None:
        truths = item_truths(self.alloc, self.roles, self.states)
        plan = make_plan("demote", self.alloc, self.roles, self.states, truths)
        got = judged_confusion(self.alloc, self.roles, self.states, self.verdicts, plan, "all")
        byz = byzantine_confusion(self.alloc, self.roles, self.states, plan)
        self.assertEqual(byz, Confusion(tp=1, fp=1))
        self.assertEqual(got, Confusion(tp=1, fp=1, fn=2, tn=4) + byz)

    def test_all_scope_needs_a_plan_and_scopes_are_checked(self) -> None:
        with self.assertRaises(ValueError):
            judged_confusion(self.alloc, self.roles, self.states, self.verdicts, None, "all")
        with self.assertRaises(ValueError):
            judged_confusion(self.alloc, self.roles, self.states, self.verdicts, None, "byzantine")

    def test_unjudged_counts_honest_replicas_without_a_verdict(self) -> None:
        self.assertEqual(unjudged(self.alloc, self.roles, self.verdicts), 4)


class ConflictTest(unittest.TestCase):
    """Item 0 of small(): honest holders 0 to 5, replicas of 0 and 1 corrupted (they differ from each other)."""

    def count(self, flagged: tuple[int, ...], cleared: tuple[int, ...]) -> int:
        alloc, roles, states = small()
        return conflicting_items(alloc, roles, states, ReplicaVerdicts((mask_of(flagged), 0), (mask_of(cleared), 0)))

    def test_verdicts_that_one_reference_copy_explains(self) -> None:
        self.assertEqual(self.count((0, 1), (2, 3, 4, 5)), 0)
        self.assertEqual(self.count((0, 1, 2, 3, 4, 5), ()), 0)
        self.assertEqual(self.count((), (2, 3)), 0)
        self.assertEqual(self.count((1, 2, 3), (0,)), 0)
        self.assertEqual(self.count((), ()), 0)

    def test_contradicting_verdicts(self) -> None:
        self.assertEqual(self.count((), (0, 2)), 1)
        self.assertEqual(self.count((), (0, 1)), 1)
        self.assertEqual(self.count((2,), (3,)), 1)

    def test_counts_items(self) -> None:
        alloc, roles, states = small()
        both = ReplicaVerdicts((0, 0), (mask_of((0, 2)), mask_of((0, 2))))
        self.assertEqual(conflicting_items(alloc, roles, states, both), 2)


if __name__ == "__main__":
    unittest.main()
