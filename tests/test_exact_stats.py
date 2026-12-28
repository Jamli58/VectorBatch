"""Exact expectations quoted in the paper, confidence intervals, and run seeds."""
from __future__ import annotations

import unittest

from vbsim.allocation import with_floor, zipf_replication
from vbsim.exact import expected_not_decisive, expected_not_regular
from vbsim.stats import run_seed, summarize, t_quantile


class ExactTest(unittest.TestCase):
    def test_not_decisive_items_quoted_in_section_vii(self) -> None:
        # n = 60, M = 400, r = 40, br = 15% (f = 9); er = 0.10, 0.15, 0.20 (c = 6, 9, 12).
        def per_task(c: int, eta: float) -> float:
            return round(expected_not_decisive(60, 400, 40, 9, c, eta), 1)

        self.assertEqual([per_task(c, 1.0) for c in (6, 9, 12)], [3.8, 74.4, 246.5])
        self.assertEqual([per_task(c, 0.5) for c in (6, 9, 12)], [0.1, 2.5, 14.8])
        self.assertEqual([per_task(c, 1.0) for c in (2, 3)], [0.0, 0.0])

    def test_not_regular_items_quoted_in_section_vi_c(self) -> None:
        reps = zipf_replication(60, 400, 8000, 1.0)
        self.assertEqual(round(expected_not_regular(60, 9, (20,) * 400), 1), 1.8)
        self.assertEqual(round(expected_not_regular(60, 9, reps), 1), 20.0)
        self.assertEqual(round(expected_not_regular(60, 9, with_floor(reps, 20, 60)), 1), 1.3)
        self.assertEqual(expected_not_regular(60, 9, with_floor(reps, 28, 60)), 0.0)

    def test_rejects_impossible_settings(self) -> None:
        with self.assertRaises(ValueError):
            expected_not_decisive(10, 5, 4, 6, 6, 1.0)


class StatsTest(unittest.TestCase):
    def test_t_quantiles(self) -> None:
        self.assertAlmostEqual(t_quantile(0.975, 49), 2.0096, places=3)
        self.assertAlmostEqual(t_quantile(0.975, 10), 2.2281, places=3)
        self.assertAlmostEqual(t_quantile(0.975, 3), 3.1824, places=2)

    def test_summary(self) -> None:
        values = [float(v % 7) for v in range(50)]
        summary = summarize(values)
        self.assertAlmostEqual(summary.mean, sum(values) / 50)
        self.assertEqual(summary.runs, 50)
        self.assertGreater(summary.half_width, 0)
        self.assertEqual(summarize([2.0, 2.0, 2.0]).half_width, 0.0)

    def test_summary_rejects_empty_input(self) -> None:
        with self.assertRaises(ValueError):
            summarize([])

    def test_run_seeds_are_stable_and_distinct(self) -> None:
        self.assertEqual(run_seed(7, "E2", 3), run_seed(7, "E2", 3))
        self.assertNotEqual(run_seed(7, "E2", 3), run_seed(7, "E2", 4))
        self.assertNotEqual(run_seed(7, "E2", 3), run_seed(8, "E2", 3))


if __name__ == "__main__":
    unittest.main()
