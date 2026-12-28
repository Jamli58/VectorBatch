"""One task at vote level: liveness on decisive items, agreement, safety bounds, strategies, scoring."""
from __future__ import annotations

import random
import unittest
from dataclasses import dataclass

from vbsim.allocation import Allocation, uniform
from vbsim.metrics import item_counts, replica_confusion
from vbsim.replicas import ReplicaStates, independent
from vbsim.roles import Roles, oblivious
from vbsim.strategies import STRATEGIES, make_plan
from vbsim.tally import Verdict, tally
from vbsim.truth import ItemTruth, item_truths
from vbsim.votelevel import owner_outcome, run_task


@dataclass(frozen=True)
class Case:
    alloc: Allocation
    roles: Roles
    states: ReplicaStates
    truths: tuple[ItemTruth, ...]


def case(seed: int, n: int = 60, m: int = 400, r: int = 40, f: int = 9, c: int = 6,
         eta: float = 1.0, eta_byz: float = 1.0) -> Case:
    rng = random.Random(seed)
    alloc = uniform(rng, n, m, r)
    roles = oblivious(rng, n, f, c)
    states = independent(rng, alloc, roles, eta, eta_byz)
    return Case(alloc, roles, states, item_truths(alloc, roles, states))


def outcome_of(k: Case, strategy: str) -> tuple[Verdict, ...]:
    plan = make_plan(strategy, k.alloc, k.roles, k.states, k.truths)
    return owner_outcome(run_task(k.alloc.n, k.truths, plan))


class TruthTest(unittest.TestCase):
    def test_counts_add_up(self) -> None:
        k = case(1)
        for truth, holders in zip(k.truths, k.alloc.holders):
            self.assertEqual(truth.n_j, holders.bit_count())
            self.assertEqual(truth.f_j + truth.h_plus + truth.h_minus, truth.n_j)


class LivenessAndAgreementTest(unittest.TestCase):
    def test_no_faults_decides_every_item_correct(self) -> None:
        k = case(2, f=0, c=0)
        for strategy in STRATEGIES:
            self.assertTrue(all(v is Verdict.CORRECT for v in outcome_of(k, strategy)), strategy)

    def test_every_decisive_item_is_decided_by_every_group(self) -> None:
        for seed in range(1, 6):
            k = case(seed, c=12)
            for strategy in STRATEGIES:
                plan = make_plan(strategy, k.alloc, k.roles, k.states, k.truths)
                result = run_task(k.alloc.n, k.truths, plan)
                for j, truth in enumerate(k.truths):
                    if truth.b is not Verdict.INCONCLUSIVE:
                        for decisions in result.decisions:
                            self.assertIs(decisions[j], truth.b, (seed, strategy, j))

    def test_no_conflicts_and_no_bound_violations(self) -> None:
        for seed in range(1, 6):
            k = case(seed, c=12)
            for strategy in STRATEGIES:
                plan = make_plan(strategy, k.alloc, k.roles, k.states, k.truths)
                counts = item_counts(k.truths, run_task(k.alloc.n, k.truths, plan))
                self.assertEqual(counts.conflicts, 0, strategy)
                self.assertEqual(counts.bound_violations, 0, strategy)
                self.assertEqual(sum(map(sum, counts.matrix)), k.alloc.m)


class StrategyTest(unittest.TestCase):
    def test_silent_decides_on_honest_votes_only(self) -> None:
        k = case(3, c=12)
        expected = tuple(tally(t.h_plus, t.h_minus, t.n_j) for t in k.truths)
        self.assertEqual(outcome_of(k, "silent"), expected)

    def test_split_leaves_items_unverified_that_promote_decides(self) -> None:
        k = case(4, c=12)
        promoted, split = outcome_of(k, "promote"), outcome_of(k, "split")
        unverified = sum(v is Verdict.INCONCLUSIVE for v in split)
        self.assertGreater(unverified, sum(v is Verdict.INCONCLUSIVE for v in promoted))
        self.assertTrue(all(s is p for s, p in zip(split, promoted) if s is not Verdict.INCONCLUSIVE))

    def test_unknown_strategy_is_rejected(self) -> None:
        k = case(1, m=20)
        with self.assertRaises(ValueError):
            make_plan("bribe", k.alloc, k.roles, k.states, k.truths)


class ReplicaScoringTest(unittest.TestCase):
    def test_honest_replicas_are_scored_exactly(self) -> None:
        k = case(5, eta=0.5)
        for strategy in STRATEGIES:
            plan = make_plan(strategy, k.alloc, k.roles, k.states, k.truths)
            score = replica_confusion(k.alloc, k.roles, k.states, plan, "honest")
            self.assertEqual((score.fp, score.fn), (0, 0), strategy)
            self.assertEqual(score.tp, sum((b & k.roles.honest).bit_count() for b in k.states.bad))

    def test_promoting_byzantine_holders_hide_their_corrupted_replicas(self) -> None:
        k = case(6, eta_byz=1.0)
        plan = make_plan("promote", k.alloc, k.roles, k.states, k.truths)
        score = replica_confusion(k.alloc, k.roles, k.states, plan, "all")
        byzantine_replicas = sum((h & k.roles.byzantine).bit_count() for h in k.alloc.holders)
        self.assertEqual(score.fn, byzantine_replicas)
        self.assertLess(score.recall, 1.0)

    def test_rejects_unknown_scope(self) -> None:
        k = case(1, m=20)
        plan = make_plan("truthful", k.alloc, k.roles, k.states, k.truths)
        with self.assertRaises(ValueError):
            replica_confusion(k.alloc, k.roles, k.states, plan, "servers")


if __name__ == "__main__":
    unittest.main()
