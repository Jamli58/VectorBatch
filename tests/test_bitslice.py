import random
import unittest

from vbsim.bits import bits_of, full_mask
from vbsim.bitslice import Counts, at_least, at_least_value, count_at, counts_of, threshold_slices
from vbsim.tally import Verdict, q_bar, q_item, tally


class CountsTest(unittest.TestCase):
    def test_small_case(self):
        counts = counts_of((0b0111, 0b0101, 0b0001))
        self.assertEqual([count_at(counts, j) for j in range(4)], [3, 1, 2, 0])
        self.assertEqual(at_least(counts, threshold_slices((2, 1, 3, 0)), 0b1111), 0b1011)
        self.assertEqual(at_least_value(counts, 2, 0b1111), 0b0101)
        self.assertEqual(at_least_value(counts, 0, 0b1111), 0b1111)
        self.assertEqual(at_least_value(counts, 9, 0b1111), 0)

    def test_adding_is_immutable(self):
        empty = Counts(())
        one = empty.add(0b101)
        self.assertEqual(empty, Counts(()))
        self.assertEqual([count_at(one, j) for j in range(3)], [1, 0, 1])

    def test_random_comparisons(self):
        rng = random.Random(8)
        for _ in range(100):
            width, voters = rng.randint(1, 90), rng.randint(0, 70)
            masks = [rng.getrandbits(width) for _ in range(voters)]
            counts = counts_of(masks)
            truth = [sum(m >> j & 1 for m in masks) for j in range(width)]
            self.assertEqual([count_at(counts, j) for j in range(width)], truth)
            limits = [rng.randint(0, 80) for _ in range(width)]
            expected = sum(1 << j for j in range(width) if truth[j] >= limits[j])
            self.assertEqual(at_least(counts, threshold_slices(limits), full_mask(width)), expected)
            value = rng.randint(0, 75)
            self.assertEqual(at_least_value(counts, value, full_mask(width)),
                             sum(1 << j for j in range(width) if truth[j] >= value))

    def test_rejects_negative_values(self):
        with self.assertRaises(ValueError):
            threshold_slices((1, -1))
        with self.assertRaises(ValueError):
            at_least_value(Counts(()), -1, 0b1)


class TallyBySlicesTest(unittest.TestCase):
    def test_matches_the_per_item_rule(self):
        """correct where T1 >= q_j, corrupted where T0 >= qbar_j, as tally.tally decides."""
        rng = random.Random(9)
        for _ in range(60):
            width = rng.randint(1, 60)
            sizes = [rng.randint(1, 40) for _ in range(width)]
            t1 = [rng.randint(0, s) for s in sizes]
            t0 = [rng.randint(0, s - a) for s, a in zip(sizes, t1)]
            ones = counts_of([sum(1 << j for j in range(width) if t1[j] > k) for k in range(max(t1))])
            zeros = counts_of([sum(1 << j for j in range(width) if t0[j] > k) for k in range(max(t0, default=0))])
            universe = full_mask(width)
            correct = at_least(ones, threshold_slices([q_item(s) for s in sizes]), universe)
            corrupted = at_least(zeros, threshold_slices([q_bar(s) for s in sizes]), universe) & ~correct
            for j in range(width):
                verdict = tally(t1[j], t0[j], sizes[j])
                self.assertEqual(bool(correct >> j & 1), verdict is Verdict.CORRECT)
                self.assertEqual(bool(corrupted >> j & 1), verdict is Verdict.CORRUPTED)
        self.assertEqual(list(bits_of(0)), [])


if __name__ == "__main__":
    unittest.main()
