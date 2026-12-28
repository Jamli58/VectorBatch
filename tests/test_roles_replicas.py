"""Byzantine and corrupted validators, the allocation-aware local search, replica states."""
from __future__ import annotations

import random
import unittest

from vbsim.allocation import Allocation, uniform
from vbsim.bits import mask_of
from vbsim.params import count_of
from vbsim.replicas import correlated, independent
from vbsim.roles import Roles, aware, not_regular_count, oblivious


class CountTest(unittest.TestCase):
    def test_ratios_of_the_parameter_table(self) -> None:
        self.assertEqual([count_of(br, 60) for br in (0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)],
                         [0, 3, 6, 9, 12, 15, 18])
        self.assertEqual([count_of(er, 60) for er in (0.03, 0.05, 0.10, 0.15, 0.20)], [2, 3, 6, 9, 12])

    def test_rejects_ratios_outside_the_unit_interval(self) -> None:
        with self.assertRaises(ValueError):
            count_of(1.2, 60)


class RolesTest(unittest.TestCase):
    def test_oblivious_sets_are_disjoint_and_sized(self) -> None:
        roles = oblivious(random.Random(5), 60, 9, 6)
        self.assertEqual(roles.f, 9)
        self.assertEqual(roles.c, 6)
        self.assertEqual(roles.byzantine & roles.corrupted, 0)
        self.assertEqual(roles.honest, ((1 << 60) - 1) ^ roles.byzantine)

    def test_rejects_overlap_and_too_many_byzantine(self) -> None:
        with self.assertRaises(ValueError):
            Roles(4, 0b0001, 0b0001)
        with self.assertRaises(ValueError):
            Roles(6, 0b0011, 0)
        with self.assertRaises(ValueError):
            oblivious(random.Random(1), 10, 3, 8)

    def test_aware_search_finds_the_server_with_most_items(self) -> None:
        # r = 3, so one Byzantine holder already makes an item not regular.
        holders = tuple(mask_of((0, 1 + j % 4, 5 + j % 3)) for j in range(10))
        holders += tuple(mask_of((1 + j % 4, 5 + j % 3, 8)) for j in range(4))
        alloc = Allocation(9, holders)
        roles = aware(random.Random(11), alloc, 1, 2, restarts=3)
        self.assertEqual(roles.byzantine, 1 << 0)
        self.assertEqual(roles.c, 2)
        self.assertEqual(roles.byzantine & roles.corrupted, 0)

    def test_aware_search_is_at_least_as_bad_as_random_sets(self) -> None:
        rng = random.Random(4)
        alloc = uniform(rng, 30, 200, 7)
        found = not_regular_count(alloc, aware(rng, alloc, 4, 0, restarts=4).byzantine)
        typical = [not_regular_count(alloc, oblivious(rng, 30, 4, 0).byzantine) for _ in range(30)]
        self.assertGreaterEqual(found, max(typical))


class ReplicaStatesTest(unittest.TestCase):
    def setUp(self) -> None:
        rng = random.Random(9)
        self.alloc = uniform(rng, 60, 300, 40)
        self.roles = oblivious(rng, 60, 9, 6)

    def test_eta_zero_corrupts_nothing(self) -> None:
        states = independent(random.Random(1), self.alloc, self.roles, 0.0, 0.0)
        self.assertTrue(all(bad == 0 for bad in states.bad))

    def test_eta_one_corrupts_every_replica_of_faulty_servers(self) -> None:
        states = independent(random.Random(1), self.alloc, self.roles, 1.0, 1.0)
        faulty = self.roles.corrupted | self.roles.byzantine
        self.assertEqual(states.bad, tuple(h & faulty for h in self.alloc.holders))

    def test_partial_density_stays_on_holders_of_corrupted_servers(self) -> None:
        states = independent(random.Random(1), self.alloc, self.roles, 0.5, 0.0)
        for holders, bad in zip(self.alloc.holders, states.bad):
            self.assertEqual(bad & ~(holders & self.roles.corrupted), 0)
        self.assertGreater(sum(b.bit_count() for b in states.bad), 0)

    def test_correlated_corruption_hits_honest_holders_of_targets(self) -> None:
        base = independent(random.Random(1), self.alloc, self.roles, 0.0, 0.0)
        states = correlated(random.Random(2), self.alloc, self.roles, base, (3, 7), 1.0)
        for j, (holders, bad) in enumerate(zip(self.alloc.holders, states.bad)):
            expected = holders & self.roles.honest if j in (3, 7) else 0
            self.assertEqual(bad, expected)

    def test_rejects_probabilities_outside_the_unit_interval(self) -> None:
        with self.assertRaises(ValueError):
            independent(random.Random(1), self.alloc, self.roles, 1.5, 0.0)
        with self.assertRaises(ValueError):
            correlated(random.Random(1), self.alloc, self.roles,
                       independent(random.Random(1), self.alloc, self.roles, 0.0, 0.0), (400,), 1.0)


if __name__ == "__main__":
    unittest.main()
