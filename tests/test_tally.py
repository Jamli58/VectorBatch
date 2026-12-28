"""Thresholds, tally rule, item truth and the safety bounds (Definitions 2-4, Theorem 2)."""
from __future__ import annotations

import unittest

from vbsim.tally import (
    Verdict,
    decisive,
    q_bar,
    q_commit,
    q_item,
    regular,
    safety_bound_holds,
    tally,
)


class ThresholdTest(unittest.TestCase):
    def test_paper_example(self) -> None:
        self.assertEqual(q_item(40), 27)
        self.assertEqual(q_bar(40), 14)

    def test_thresholds_partition_the_holders(self) -> None:
        for n_j in range(1, 301):
            self.assertEqual(q_item(n_j) + q_bar(n_j), n_j + 1)
            self.assertEqual(q_bar(n_j), n_j // 3 + 1)
            self.assertEqual(q_item(n_j), -(-2 * n_j // 3))

    def test_commit_quorum(self) -> None:
        self.assertEqual(q_commit(60), 41)
        self.assertEqual(q_commit(4), 3)
        self.assertEqual(q_commit(100), 67)

    def test_rejects_empty_sets(self) -> None:
        with self.assertRaises(ValueError):
            q_item(0)
        with self.assertRaises(ValueError):
            q_commit(0)


class TallyTest(unittest.TestCase):
    def test_cases(self) -> None:
        self.assertIs(tally(27, 0, 40), Verdict.CORRECT)
        self.assertIs(tally(26, 13, 40), Verdict.INCONCLUSIVE)
        self.assertIs(tally(0, 14, 40), Verdict.CORRUPTED)

    def test_exclusive_and_complete(self) -> None:
        for n_j in range(1, 40):
            for t1 in range(n_j + 1):
                for t0 in range(n_j + 1 - t1):
                    verdict = tally(t1, t0, n_j)
                    self.assertEqual(verdict is Verdict.CORRECT, t1 >= q_item(n_j))
                    self.assertEqual(verdict is Verdict.CORRUPTED, t0 >= q_bar(n_j))

    def test_rejects_impossible_counts(self) -> None:
        with self.assertRaises(ValueError):
            tally(30, 11, 40)
        with self.assertRaises(ValueError):
            tally(-1, 0, 40)


class ItemTruthRulesTest(unittest.TestCase):
    def test_regular(self) -> None:
        self.assertTrue(regular(40, 13))
        self.assertFalse(regular(40, 14))

    def test_decisive(self) -> None:
        self.assertIs(decisive(40, 27, 7), Verdict.CORRECT)
        self.assertIs(decisive(40, 20, 14), Verdict.CORRUPTED)
        self.assertIs(decisive(40, 26, 13), Verdict.INCONCLUSIVE)

    def test_safety_bounds_of_the_paper_example(self) -> None:
        # n_j = 40, f_j = 6: correct implies h+ >= 21, corrupted implies h- >= 8.
        self.assertTrue(safety_bound_holds(Verdict.CORRECT, 40, 6, 21, 13))
        self.assertFalse(safety_bound_holds(Verdict.CORRECT, 40, 6, 20, 14))
        self.assertTrue(safety_bound_holds(Verdict.CORRUPTED, 40, 6, 26, 8))
        self.assertFalse(safety_bound_holds(Verdict.CORRUPTED, 40, 6, 27, 7))
        self.assertTrue(safety_bound_holds(Verdict.INCONCLUSIVE, 40, 6, 0, 34))


if __name__ == "__main__":
    unittest.main()
