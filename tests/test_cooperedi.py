"""CooperEDI at vote level (DESIGN.md, Section 10.2): majority managers, the first Data Inspection
Message decides, Byzantine managers at time 0."""
from __future__ import annotations

import random
import unittest

from vbsim.allocation import Allocation, uniform
from vbsim.bits import bits_of, mask_of
from vbsim.cooperedi import ACTIVE, coop_verdicts, manager_threshold
from vbsim.event.vbrun import split_group_a
from vbsim.replicas import ReplicaStates, independent
from vbsim.roles import Roles, oblivious
from vbsim.strategies import STRATEGIES


def world(seed: int, f: int, c: int, n: int = 60, m: int = 200, r: int = 40,
          eta: float = 1.0) -> tuple[Allocation, Roles, ReplicaStates]:
    rng = random.Random(seed)
    alloc = uniform(rng, n, m, r)
    roles = oblivious(rng, n, f, c)
    return alloc, roles, independent(rng, alloc, roles, eta, eta)


def everyone(n: int) -> Allocation:
    return Allocation(n, (mask_of(range(n)),))


class ThresholdTest(unittest.TestCase):
    def test_majority_of_the_replicas_with_the_requester_counted(self) -> None:
        self.assertEqual([manager_threshold(k) for k in (1, 2, 3, 6, 7, 40)], [1, 2, 2, 4, 4, 21])

    def test_needs_a_holder(self) -> None:
        with self.assertRaises(ValueError):
            manager_threshold(0)


class HonestProcessTest(unittest.TestCase):
    def test_no_faults_clears_every_replica(self) -> None:
        alloc, roles, states = world(1, f=0, c=0)
        got = coop_verdicts(alloc, roles, states, "promote")
        self.assertEqual(got.cleared, alloc.holders)
        self.assertEqual(got.flagged, (0,) * alloc.m)

    def test_a_correct_majority_gives_exact_verdicts(self) -> None:
        alloc, roles, states = world(2, f=0, c=6)
        got = coop_verdicts(alloc, roles, states, "truthful")
        self.assertEqual(got.flagged, states.bad)
        self.assertEqual(got.cleared, tuple(h & ~b for h, b in zip(alloc.holders, states.bad)))
        self.assertGreater(sum(b.bit_count() for b in states.bad), 0)

    def test_without_a_correct_majority_every_holder_takes_its_replica_as_corrupted(self) -> None:
        roles = Roles(7, 0, mask_of(range(4)))
        got = coop_verdicts(everyone(7), roles, ReplicaStates((mask_of(range(4)),)), "truthful")
        self.assertEqual((got.flagged, got.cleared), ((mask_of(range(7)),), (0,)))

    def test_a_majority_exactly_at_the_threshold_suffices(self) -> None:
        roles = Roles(7, 0, mask_of(range(3)))
        got = coop_verdicts(everyone(7), roles, ReplicaStates((mask_of(range(3)),)), "truthful")
        self.assertEqual((got.flagged, got.cleared), ((mask_of(range(3)),), (mask_of(range(3, 7)),)))

    def test_a_lone_holder_takes_its_own_replica_as_ground_truth(self) -> None:
        alloc = Allocation(4, (mask_of((0,)), mask_of((1, 2))))
        states = ReplicaStates((mask_of((0,)), mask_of((1,))))
        got = coop_verdicts(alloc, Roles(4, 0, mask_of((0, 1))), states, "truthful")
        self.assertEqual(got.cleared, (mask_of((0,)), 0))
        self.assertEqual(got.flagged, (0, mask_of((1, 2))))


class ByzantineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.roles = Roles(7, mask_of((5, 6)), mask_of((0, 1)))
        self.states = ReplicaStates((mask_of((0, 1)),))

    def test_silent_byzantine_holders_do_not_answer(self) -> None:
        got = coop_verdicts(everyone(7), self.roles, self.states, "silent")
        self.assertEqual((got.flagged, got.cleared), ((mask_of(range(5)),), (0,)))

    def test_truthful_byzantine_holders_count_as_their_replicas_say(self) -> None:
        got = coop_verdicts(everyone(7), self.roles, self.states, "truthful")
        self.assertEqual((got.flagged, got.cleared), ((mask_of((0, 1)),), (mask_of((2, 3, 4)),)))

    def test_promote_clears_every_honest_holder(self) -> None:
        got = coop_verdicts(everyone(7), self.roles, self.states, "promote")
        self.assertEqual((got.flagged, got.cleared), ((0,), (mask_of(range(5)),)))

    def test_demote_flags_every_honest_holder(self) -> None:
        got = coop_verdicts(everyone(7), self.roles, self.states, "demote")
        self.assertEqual((got.flagged, got.cleared), ((mask_of(range(5)),), (0,)))

    def test_split_clears_group_a_and_flags_group_b(self) -> None:
        got = coop_verdicts(everyone(7), self.roles, self.states, "split")
        self.assertEqual((got.flagged, got.cleared), ((mask_of((3, 4)),), (mask_of((0, 1, 2)),)))

    def test_items_without_a_byzantine_holder_follow_the_honest_process(self) -> None:
        alloc, roles, states = world(3, f=9, c=6, r=10)
        group_a = split_group_a(tuple(bits_of(roles.honest)))
        self.assertTrue(any(not h & roles.byzantine for h in alloc.holders))
        for strategy in ACTIVE:
            got = coop_verdicts(alloc, roles, states, strategy)
            for j, (holders, bad) in enumerate(zip(alloc.holders, states.bad)):
                mine = holders & roles.honest
                if holders & roles.byzantine:
                    cleared = {"promote": mine, "demote": 0, "split": mine & group_a}[strategy]
                    flagged = mine & ~cleared
                elif (mine & ~bad).bit_count() >= manager_threshold(holders.bit_count()):
                    cleared, flagged = mine & ~bad, mine & bad
                else:
                    cleared, flagged = 0, mine
                self.assertEqual((got.cleared[j], got.flagged[j]), (cleared, flagged), (strategy, j))


class InputTest(unittest.TestCase):
    def test_unknown_strategy(self) -> None:
        alloc, roles, states = world(4, f=0, c=0, m=5)
        with self.assertRaises(ValueError):
            coop_verdicts(alloc, roles, states, "collude")

    def test_states_must_cover_the_items(self) -> None:
        alloc, roles, _ = world(4, f=0, c=0, m=5)
        with self.assertRaises(ValueError):
            coop_verdicts(alloc, roles, ReplicaStates((0,)), "truthful")

    def test_every_strategy_is_known(self) -> None:
        alloc, roles, states = world(5, f=9, c=6, m=20)
        for strategy in STRATEGIES:
            coop_verdicts(alloc, roles, states, strategy)


if __name__ == "__main__":
    unittest.main()
