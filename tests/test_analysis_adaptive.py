"""The hull-greedy allocator of Section VI-C: Table V, Proposition 3 against an exact optimum, and the simulations of
Section VII-C on equal budgets and re-placement."""
import random
import unittest
from math import inf

from analysis.adaptive_simulation import equal_budget, next_vertex, replacement
from analysis.greedy import Problem, greedy, hull, weighted_risk
from analysis.table_adaptive import ROWS, instance, table_row
from vbsim.exact import p_viol


def optimum(p: Problem) -> float:
    """Minimum weighted risk by dynamic programming over the budget (small instances)."""
    best = {0: 0.0}
    for weight, low in zip(p.weights, p.lower):
        following: dict[int, float] = {}
        for used, value in best.items():
            for r in range(low, min(p.n, p.budget - used) + 1):
                risk = value + weight * p_viol(p.n, p.f, r)
                if risk < following.get(used + r, inf):
                    following[used + r] = risk
        best = following
    return min(best.values())


def random_problem(rng: random.Random) -> Problem:
    n = rng.randint(9, 20)
    items = rng.randint(2, 4)
    lower = tuple(rng.randint(1, n) for _ in range(items))
    weights = tuple(float(rng.choice((1, 2, 5, 10))) for _ in range(items))
    return Problem(n, rng.randint(1, (n - 1) // 3), weights, lower, rng.randint(sum(lower), items * n))


class GreedyTest(unittest.TestCase):
    def test_hull_vertices_are_the_lower_bound_or_3k_plus_1_or_n(self):
        for n, f in ((20, 6), (60, 9), (60, 18)):
            for low in range(1, n + 1, 5):
                self.assertTrue(all(v in (low, n) or v % 3 == 1 for v in hull(n, f, low)), (n, f, low))

    def test_proposition_3_against_the_exact_optimum(self):
        rng = random.Random(20261206)
        skipped = 0
        for _ in range(300):
            p = random_problem(rng)
            found, best = greedy(p), optimum(p)
            self.assertLessEqual(sum(found.reps), p.budget)
            self.assertTrue(all(low <= r <= p.n for low, r in zip(p.lower, found.reps)))
            self.assertLessEqual(found.lower_bound, best + 1e-9)
            self.assertLessEqual(best, found.risk + 1e-9)
            if found.skip is None:
                self.assertLessEqual(found.risk, 1e-9)
            else:
                skipped += 1
                self.assertLessEqual(found.risk - best, found.skip.slack + 1e-9)
                self.assertLess(found.skip.slack, found.skip.gain)
        self.assertGreater(skipped, 50)

    def test_lower_bounds_above_the_budget_are_refused(self):
        with self.assertRaises(ValueError):
            Problem(10, 3, (1.0, 1.0), (6, 6), 11)

    def test_malformed_problems_are_refused(self):
        for weights, lower in (((1.0,), (1, 1)), ((0.0, 1.0), (1, 1)), ((1.0, 1.0), (0, 1)), ((), ())):
            with self.subTest(weights=weights, lower=lower), self.assertRaises(ValueError):
                Problem(10, 3, weights, lower, 20)


class TableAdaptiveTest(unittest.TestCase):
    def test_table_v(self):
        rows = [table_row(f, mean) for f, mean in ROWS]
        risks = [(r.f, r.mean_replicas, r.uniform, r.adaptive.risk, r.floored.risk) for r in rows]
        self.assertEqual([(f, mean, *(round(v, 2) for v in values)) for f, mean, *values in risks],
                         [(9, 40, 0.0, 0.0, 0.0), (9, 20, 3.38, 1.02, 1.06), (12, 30, 8.04, 1.38, 1.38),
                          (15, 40, 7.21, 4.24, 4.24)])
        self.assertLess(max(g.risk - g.lower_bound for r in rows for g in (r.adaptive, r.floored)), 0.003)

    def test_the_text_around_table_v(self):
        self.assertEqual(set(table_row(9, 40).adaptive.reps), {28})
        self.assertEqual(set(table_row(15, 40).adaptive.reps[:40]), {46})
        equal = instance(9, 20, critical_floor=False, weighted=False)
        found = greedy(equal)
        self.assertEqual(set(found.reps), {19, 22})
        self.assertEqual((round(weighted_risk(equal, (20,) * 400), 2), round(found.risk, 2)), (1.78, 0.92))


class SimulationTest(unittest.TestCase):
    def test_next_vertex_is_the_next_3k_plus_1(self):
        self.assertEqual([next_vertex(r, 60) for r in (1, 19, 20, 21, 22, 40, 58, 59, 60)],
                         [4, 22, 22, 22, 25, 43, 60, 60, 60])

    def test_two_runs_of_each_comparison_keep_the_protocol_bounds(self):
        rows = equal_budget(runs=2, etas=(1.0,))
        self.assertEqual([(r.adversary, r.allocation) for r in rows],
                         [(adversary, allocation) for adversary in ("oblivious", "aware")
                          for allocation in ("uniform", "adaptive*")])
        for row in rows:
            if row.allocation == "adaptive*":
                self.assertEqual(row.critical_not_regular.mean, 0.0)
            self.assertLessEqual(row.critical_unverified.mean, row.unverified.mean)

    def test_replacement_reports_one_count_per_epoch(self):
        rows = replacement(runs=2)
        self.assertEqual([(r.allocation, r.adversary) for r in rows],
                         [("r=40", "oblivious"), ("r=40", "aware"), ("adaptive*", "oblivious"), ("adaptive*", "aware")])
        for row in rows:
            self.assertEqual((len(row.unverified), len(row.extra)), (3, 2))
            self.assertLessEqual(row.unverified[2].mean, row.unverified[0].mean)


if __name__ == "__main__":
    unittest.main()
