"""Allocations: uniform placement, demand-driven (Zipf) replication, floors, per-server views."""
from __future__ import annotations

import random
import unittest

from vbsim.allocation import (
    Allocation,
    server_items,
    uniform,
    with_floor,
    with_replication,
    zipf_replication,
)


class UniformTest(unittest.TestCase):
    def test_each_item_has_r_distinct_holders(self) -> None:
        alloc = uniform(random.Random(1), 60, 400, 40)
        self.assertEqual(alloc.m, 400)
        self.assertTrue(all(h.bit_count() == 40 for h in alloc.holders))
        self.assertTrue(all(0 < h < 1 << 60 for h in alloc.holders))

    def test_same_seed_same_allocation(self) -> None:
        self.assertEqual(uniform(random.Random(7), 20, 50, 5), uniform(random.Random(7), 20, 50, 5))
        self.assertNotEqual(uniform(random.Random(7), 20, 50, 5), uniform(random.Random(8), 20, 50, 5))

    def test_server_items_is_the_inverse_view(self) -> None:
        alloc = uniform(random.Random(3), 12, 70, 4)
        items = server_items(alloc)
        self.assertEqual(len(items), 12)
        for v in range(12):
            for j, holders in enumerate(alloc.holders):
                self.assertEqual(bool(items[v] >> j & 1), bool(holders >> v & 1))

    def test_rejects_bad_parameters(self) -> None:
        with self.assertRaises(ValueError):
            uniform(random.Random(1), 10, 5, 11)
        with self.assertRaises(ValueError):
            uniform(random.Random(1), 10, 5, 0)
        with self.assertRaises(ValueError):
            uniform(random.Random(1), 10, 0, 3)


class ZipfTest(unittest.TestCase):
    def test_numbers_quoted_in_section_vi_c(self) -> None:
        reps = zipf_replication(60, 400, 8000, 1.0)
        self.assertEqual(len(reps), 400)
        self.assertLessEqual(sum(reps), 8000)
        self.assertTrue(all(1 <= r <= 60 for r in reps))
        self.assertEqual(sum(r < 10 for r in reps), 143)
        self.assertEqual(sum(with_floor(reps, 20, 60)) - sum(reps), 2665)
        self.assertEqual(sum(with_floor(reps, 28, 60)) - sum(reps), 5047)

    def test_with_replication_uses_the_given_factors(self) -> None:
        reps = (1, 5, 60, 17)
        alloc = with_replication(random.Random(2), 60, reps)
        self.assertEqual(tuple(h.bit_count() for h in alloc.holders), reps)

    def test_rejects_bad_parameters(self) -> None:
        with self.assertRaises(ValueError):
            zipf_replication(60, 400, 399, 1.0)
        with self.assertRaises(ValueError):
            with_floor((3, 4), 61, 60)
        with self.assertRaises(ValueError):
            with_replication(random.Random(1), 10, (3, 11))


class AllocationValidationTest(unittest.TestCase):
    def test_rejects_empty_or_out_of_range_holder_sets(self) -> None:
        with self.assertRaises(ValueError):
            Allocation(4, (0b0011, 0))
        with self.assertRaises(ValueError):
            Allocation(4, (1 << 4,))
        with self.assertRaises(ValueError):
            Allocation(4, ())


if __name__ == "__main__":
    unittest.main()
