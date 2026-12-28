"""EdgeWatch at vote level (DESIGN.md, Section 10.3): the honesty rule of Eq. 4, ceil(2k/3) same honest
results with k including the owner, fake 'false' results counted, promotion dropped on corrupted replicas."""
from __future__ import annotations

import random
import unittest

from vbsim.allocation import Allocation, uniform
from vbsim.bits import bits_of, mask_of
from vbsim.edgewatch import conclusion_threshold, watch_verdicts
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


def irm(v: int, o: int, bad: int, roles: Roles, strategy: str, group_a: int) -> tuple[bool, bool] | None:
    """(result, whether Eq. 4 holds) of validator v on owner o's replica, straight from Section 3."""
    o_correct = not bad >> o & 1
    if not roles.byzantine >> v & 1 or strategy == "truthful":
        equal = o_correct and not bad >> v & 1
        return equal, equal
    if strategy == "silent":
        return None
    promotes = strategy == "promote" or (strategy == "split" and group_a >> o & 1)
    return (True, o_correct) if promotes else (False, False)


def reference(alloc: Allocation, roles: Roles, states: ReplicaStates, strategy: str) -> tuple[tuple[int, ...], ...]:
    group_a = split_group_a(tuple(bits_of(roles.honest)))
    flagged, cleared = [], []
    for holders, bad in zip(alloc.holders, states.bad):
        q = -(-2 * holders.bit_count() // 3)
        f_mask = c_mask = 0
        for o in bits_of(holders & roles.honest):
            honest = {True: 0, False: 0}
            for v in bits_of(holders & ~(1 << o)):
                message = irm(v, o, bad, roles, strategy, group_a)
                if message is not None and message[0] == message[1]:
                    honest[message[0]] += 1
            c_mask |= (honest[True] >= q) << o
            f_mask |= (honest[False] >= q) << o
        flagged.append(f_mask)
        cleared.append(c_mask)
    return tuple(flagged), tuple(cleared)


class ThresholdTest(unittest.TestCase):
    def test_two_thirds_of_the_committee_with_the_owner_counted(self) -> None:
        self.assertEqual([conclusion_threshold(k) for k in (1, 2, 3, 6, 7, 18, 40)], [1, 2, 2, 4, 5, 12, 27])

    def test_needs_a_holder(self) -> None:
        with self.assertRaises(ValueError):
            conclusion_threshold(0)


class HonestProcessTest(unittest.TestCase):
    def test_no_faults_clears_every_replica(self) -> None:
        alloc, roles, states = world(1, f=0, c=0)
        got = watch_verdicts(alloc, roles, states, "demote")
        self.assertEqual((got.flagged, got.cleared), ((0,) * alloc.m, alloc.holders))

    def test_honest_committees_give_exact_verdicts(self) -> None:
        alloc, roles, states = world(2, f=0, c=6)
        got = watch_verdicts(alloc, roles, states, "truthful")
        self.assertEqual(got.flagged, states.bad)
        self.assertEqual(got.cleared, tuple(h & ~b for h, b in zip(alloc.holders, states.bad)))

    def test_committees_of_one_or_two_never_conclude(self) -> None:
        alloc = Allocation(3, (mask_of((0,)), mask_of((1, 2))))
        got = watch_verdicts(alloc, Roles(3, 0, 0), ReplicaStates((0, 0)), "truthful")
        self.assertEqual((got.flagged, got.cleared), ((0, 0), (0, 0)))

    def test_three_holders_conclude_on_two_results(self) -> None:
        alloc = Allocation(3, (mask_of(range(3)),))
        got = watch_verdicts(alloc, Roles(3, 0, mask_of((0,))), ReplicaStates((mask_of((0,)),)), "truthful")
        self.assertEqual((got.flagged, got.cleared), ((mask_of((0,)),), (0,)))


class ByzantineTest(unittest.TestCase):
    """One item on validators 0 to 6, q = 5; by default validator 6 is Byzantine and validator 0's replica
    corrupted. An item can have more than k/3 Byzantine holders in a larger system (n = 16)."""

    def run_with(self, strategy: str, byzantine: tuple[int, ...] = (6,), corrupted: tuple[int, ...] = (0,),
                 n: int = 7) -> tuple[int, int]:
        roles = Roles(n, mask_of(byzantine), mask_of(corrupted))
        alloc = Allocation(n, (mask_of(range(7)),))
        got = watch_verdicts(alloc, roles, ReplicaStates((mask_of(corrupted),)), strategy)
        return got.flagged[0], got.cleared[0]

    def test_truthful_and_promote_give_exact_verdicts(self) -> None:
        for strategy in ("truthful", "promote"):
            self.assertEqual(self.run_with(strategy), (mask_of((0,)), mask_of(range(1, 6))), strategy)

    def test_silent_and_demote_withhold_the_correct_conclusions(self) -> None:
        for strategy in ("silent", "demote"):
            self.assertEqual(self.run_with(strategy), (mask_of((0,)), 0), strategy)

    def test_split_follows_the_group_of_the_owner(self) -> None:
        self.assertEqual(self.run_with("split"), (mask_of((0,)), mask_of((1, 2))))

    def test_fake_false_results_count_as_honest(self) -> None:
        got = self.run_with("demote", byzantine=(4, 5, 6), corrupted=(0, 1), n=16)
        self.assertEqual(got, (mask_of(range(4)), 0))

    def test_promotion_of_a_corrupted_replica_is_dropped(self) -> None:
        got = self.run_with("promote", byzantine=(2, 3, 4, 5, 6), corrupted=(0,), n=16)
        self.assertEqual(got, (0, mask_of((1,))))

    def test_agrees_with_the_rule_of_section_3_on_random_worlds(self) -> None:
        for seed, r in ((3, 10), (4, 40)):
            alloc, roles, states = world(seed, f=18, c=9, r=r)
            for strategy in STRATEGIES:
                got = watch_verdicts(alloc, roles, states, strategy)
                self.assertEqual((got.flagged, got.cleared), reference(alloc, roles, states, strategy),
                                 (seed, strategy))


class InputTest(unittest.TestCase):
    def test_unknown_strategy(self) -> None:
        alloc, roles, states = world(5, f=0, c=0, m=5)
        with self.assertRaises(ValueError):
            watch_verdicts(alloc, roles, states, "collude")

    def test_states_must_cover_the_items(self) -> None:
        alloc, roles, _ = world(5, f=0, c=0, m=5)
        with self.assertRaises(ValueError):
            watch_verdicts(alloc, roles, ReplicaStates((0,)), "truthful")


if __name__ == "__main__":
    unittest.main()
