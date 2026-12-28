"""Table IV and the replication numbers of Sections VI-A to VI-C, and the placement check of Section S-III."""
import random
import unittest

from analysis.placement import balanced, independent, not_regular_items, placement_check
from analysis.replication import (aware_threshold, below_level_i, floor_costs, max_level_i_replication, percent,
                                  required_r, required_table)
from vbsim.exact import p_viol


class ReplicationTest(unittest.TestCase):
    def test_table_iv(self):
        expected = {60: (19, 28, 37, 46), 100: (25, 40, 55, 76), 200: (31, 52, 85, 133), 500: (37, 64, 121, 235),
                    1000: (37, 70, 139, 313)}
        self.assertEqual({n: tuple(r for _, r in row) for n, row in required_table().items()}, expected)

    def test_percentages_are_rounded_half_up_as_in_table_iv(self):
        self.assertEqual([percent(r, n) for r, n in ((85, 200), (133, 200), (28, 60), (70, 1000))], [43, 67, 47, 7])

    def test_level_i_needs_at_most_20_holders(self):
        self.assertEqual(max_level_i_replication(), 20)

    def test_the_small_cluster_of_section_vi_b(self):
        self.assertEqual((aware_threshold(1, 7), aware_threshold(3, 7)), (11, 22))
        self.assertEqual(round(p_viol(22, 7, 10), 3), 0.384)
        self.assertEqual(f"{below_level_i(22, 7, 10):.1e}", "7.0e-04")

    def test_aware_thresholds_are_tight(self):
        def holds(level, n_j, f_j):
            q, q_bar = -(-2 * n_j // 3), n_j // 3 + 1
            return {1: f_j < q, 2: f_j < q_bar, 3: q - f_j > f_j}[level]

        for f in range(1, 60):
            for level in (1, 2, 3):
                for n_j in range(1, 3 * f + 6):
                    self.assertEqual(holds(level, n_j, min(f, n_j)), n_j >= aware_threshold(level, f), (f, level, n_j))

    def test_floors_of_section_vi_c(self):
        costs = floor_costs()
        self.assertEqual(costs.below_ten, 143)
        self.assertEqual((round(costs.uniform, 1), round(costs.zipf, 1)), (1.8, 20.0))
        self.assertEqual([(c.floor, c.extra, round(c.expected, 1)) for c in costs.floors],
                         [(20, 2665, 1.3), (28, 5047, 0.0)])

    def test_required_r_rejects_an_impossible_target(self):
        with self.assertRaises(ValueError):
            required_r(60, 9, 400, 0.0, p_viol=lambda n, f, r: 1.0)


class PlacementTest(unittest.TestCase):
    def test_balanced_placement_spreads_the_load(self):
        holders = balanced(random.Random(1), 10, 4, 25)
        loads = [sum(h >> v & 1 for h in holders) for v in range(10)]
        self.assertEqual(loads, [10] * 10)
        self.assertEqual({h.bit_count() for h in holders}, {4})

    def test_independent_placement_gives_r_distinct_holders(self):
        self.assertEqual({h.bit_count() for h in independent(random.Random(1), 10, 4, 25)}, {4})

    def test_an_item_with_a_third_of_byzantine_holders_is_not_regular(self):
        self.assertEqual(not_regular_items((0b111, 0b111000, 0b110001), 0b1), 2)

    def test_the_check_reports_the_mean_and_the_share_of_regular_tasks(self):
        result = placement_check(random.Random(3), "independent", 13, tasks=5)
        self.assertEqual((result.mean, result.all_regular, result.expected, result.expected_all), (0.0, 1.0, 0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
