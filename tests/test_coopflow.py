"""CooperEDI at event level (DESIGN.md, Section 10.2): message sizes and counts, cancellation, the
deadline for answers that never come, and equality with the vote level where Byzantine messages
arrive first."""
from __future__ import annotations

import math
import random
import unittest

from vbsim.allocation import Allocation, uniform
from vbsim.bits import mask_of
from vbsim.cooperedi import coop_verdicts
from vbsim.event.coopflow import (COOP_HEADER, DIM, GTREQ, GTRES, CoopTiming, inspection_size, request_size,
                                  response_size, run_coop, start_times)
from vbsim.event.cpu import CpuCosts
from vbsim.event.network import NetworkConfig
from vbsim.replicas import ReplicaStates, independent
from vbsim.roles import Roles, oblivious
from vbsim.strategies import STRATEGIES

COSTS = CpuCosts(sign=1e-3, verify=1e-4, hash_byte=1e-9, hash_node=1e-7, entry=0.0)
FAST = NetworkConfig(latency=0.01)


def flow(alloc: Allocation, roles: Roles, states: ReplicaStates, strategy: str = "truthful",
         starts: tuple[float | None, ...] | None = None, t1: float = 0.0, wait: float = math.inf,
         network: NetworkConfig = FAST, seed: int = 1):
    timing = CoopTiming(t1=t1, wait=wait, item_bytes=1000)
    return run_coop(alloc, roles, states, strategy, timing, network, COSTS, random.Random(seed), starts)


def one_item(n: int, byzantine: tuple[int, ...] = (), corrupted: tuple[int, ...] = ()):
    roles = Roles(n, mask_of(byzantine), mask_of(corrupted))
    return Allocation(n, (mask_of(range(n)),)), roles, ReplicaStates((mask_of(corrupted),))


def sent(report, kind: str) -> tuple[int, int]:
    """(messages, bytes) of one kind, over all hosts."""
    return (sum(m.get(kind, 0) for m in report.log.sent_messages), sum(b.get(kind, 0) for b in report.log.sent_bytes))


class SizeTest(unittest.TestCase):
    def test_unsigned_header_with_a_sender_index(self) -> None:
        self.assertEqual(COOP_HEADER, 47)

    def test_sizes(self) -> None:
        self.assertEqual(request_size(2, 2), 47 + 1 + 64)
        self.assertEqual(request_size(9, 1), 47 + 2 + 32)
        self.assertEqual(response_size(9), 47 + 2)
        self.assertEqual(inspection_size(2, 2, 1), 47 + 1 + 1 + 32)
        self.assertEqual(inspection_size(17, 9, 0), 47 + 3 + 2)

    def test_counts_must_nest(self) -> None:
        for bad in (lambda: request_size(1, 2), lambda: request_size(2, 0), lambda: response_size(0),
                    lambda: inspection_size(2, 3, 0), lambda: inspection_size(3, 2, 3)):
            with self.assertRaises(ValueError):
                bad()


class FlowTest(unittest.TestCase):
    def test_two_correct_holders(self) -> None:
        report = flow(*one_item(2))
        self.assertEqual(sent(report, GTREQ), (2, 160))
        self.assertEqual(sent(report, GTRES), (2, 96))
        self.assertEqual(sent(report, DIM), (2, 98))
        self.assertEqual((report.verdicts.flagged, report.verdicts.cleared), ((0,), (mask_of((0, 1)),)))

    def test_a_corrupted_holder_learns_from_the_answers(self) -> None:
        report = flow(*one_item(3, corrupted=(1,)))
        self.assertEqual(sent(report, GTREQ), (6, 480))
        self.assertEqual(sent(report, GTRES), (6, 288))
        self.assertEqual(sent(report, DIM), (4, 2 * 81 + 2 * 49))
        self.assertEqual((report.verdicts.flagged, report.verdicts.cleared), ((mask_of((1,)),), (mask_of((0, 2)),)))

    def test_a_server_that_starts_late_requests_nothing_already_decided(self) -> None:
        report = flow(*one_item(3), starts=(0.0, 0.0, 1.0))
        self.assertEqual(dict(report.log.sent_messages[2]), {GTRES: 2})
        # 0 and 1 manage on each other's answer, before that of 2 (which hashes first): it gets the digest
        self.assertEqual(sent(report, DIM), (4, 2 * 49 + 2 * 81))
        self.assertEqual(report.verdicts.cleared, (mask_of(range(3)),))

    def test_each_replica_is_hashed_once(self) -> None:
        alloc = Allocation(3, (mask_of(range(3)), mask_of((0, 1))))
        report = flow(alloc, Roles(3, 0, 0), ReplicaStates((0, 0)))
        for got, held in zip(report.log.cpu_busy, (2, 2, 1)):
            self.assertAlmostEqual(got, held * 1000 * COSTS.hash_byte, places=18)

    def test_without_a_majority_every_holder_flags_its_replica(self) -> None:
        report = flow(*one_item(4, corrupted=(0, 1)))
        self.assertEqual(sent(report, DIM), (0, 0))
        self.assertEqual((report.verdicts.flagged, report.verdicts.cleared), ((mask_of(range(4)),), (0,)))


class ByzantineTest(unittest.TestCase):
    def test_byzantine_messages_come_first(self) -> None:
        expected = {"promote": (0, mask_of((0, 1, 2))), "demote": (mask_of((0, 1, 2)), 0),
                    "split": (mask_of((2,)), mask_of((0, 1)))}
        for strategy, (flagged, cleared) in expected.items():
            report = flow(*one_item(4, byzantine=(3,), corrupted=(0,)), strategy=strategy)
            self.assertEqual((report.verdicts.flagged, report.verdicts.cleared), ((flagged,), (cleared,)), strategy)

    def test_silent_holders_leave_requesters_waiting_until_the_deadline(self) -> None:
        world = one_item(4, byzantine=(3,), corrupted=(0,))
        waiting = flow(*world, strategy="silent")
        self.assertEqual((waiting.verdicts.flagged, waiting.verdicts.cleared), ((mask_of((0,)),), (0,)))
        ended = flow(*world, strategy="silent", wait=1.0)
        self.assertEqual((ended.verdicts.flagged, ended.verdicts.cleared), ((mask_of((0, 1, 2)),), (0,)))
        self.assertEqual(sent(ended, DIM), (0, 0))


class CrossCheckTest(unittest.TestCase):
    """Byzantine messages leave at 0 and arrive at 0.02 s, before any honest requester can settle
    (a round trip, 0.04 s): the event level then gives the verdicts of the vote level."""

    def test_event_level_equals_vote_level(self) -> None:
        network = NetworkConfig(latency=0.02)
        for seed, (n, m, r, f, c, eta) in enumerate(((13, 40, 9, 4, 2, 1.0), (10, 30, 3, 3, 2, 0.5),
                                                     (16, 25, 12, 5, 3, 1.0))):
            rng = random.Random(seed)
            alloc = uniform(rng, n, m, r)
            roles = oblivious(rng, n, f, c)
            states = independent(rng, alloc, roles, eta, eta)
            for strategy in STRATEGIES:
                got = flow(alloc, roles, states, strategy, t1=0.2, wait=5.0, network=network, seed=seed).verdicts
                expected = coop_verdicts(alloc, roles, states, strategy)
                self.assertEqual((got.flagged, got.cleared), (expected.flagged, expected.cleared), (seed, strategy))

    def test_truthful_runs_equal_the_vote_level_on_slow_links(self) -> None:
        network = NetworkConfig(latency=0.06, jitter=0.06, uplink=12.5e6, downlink=12.5e6)
        rng = random.Random(9)
        alloc = uniform(rng, 20, 60, 13)
        roles = oblivious(rng, 20, 6, 3)
        states = independent(rng, alloc, roles, 1.0, 1.0)
        got = flow(alloc, roles, states, "truthful", t1=0.2, network=network).verdicts
        expected = coop_verdicts(alloc, roles, states, "truthful")
        self.assertEqual((got.flagged, got.cleared), (expected.flagged, expected.cleared))


class TimingTest(unittest.TestCase):
    def test_a_manager_informs_once_every_item_is_settled(self) -> None:
        holders = (mask_of((0, 1)), mask_of((0, 2, 3, 4)))  # server 0 manages item 0 before item 1
        report = flow(Allocation(5, holders), Roles(5, 0, 0), ReplicaStates((0, 0)))
        count, size = sent(report, DIM)
        self.assertEqual(count, 4 + 1 + 3 * 3)
        # a manager of item 1 informs on its second 'equal' answer and marks the holder whose answer
        # has not come yet, with its digest (49 B, or 81 B with one digest)
        self.assertIn(size - count * 49, range(0, 5 * 32, 32))

    def test_latency_is_the_last_decision(self) -> None:
        alloc = Allocation(4, (mask_of((0, 1)), mask_of((2, 3))))
        report = flow(alloc, Roles(4, 0, 0), ReplicaStates((0, 0)), starts=(0.0, 0.0, 1.0, 1.0))
        self.assertAlmostEqual(report.latency, 1.02, places=4)


class StartTest(unittest.TestCase):
    def test_starts_add_the_clock_skew_to_the_window(self) -> None:
        roles = Roles(7, mask_of((5, 6)), 0)
        for t1, skew in ((0.2, 0.0), (0.0, 0.05), (0.2, 0.05)):
            starts = start_times(roles, "truthful", CoopTiming(t1=t1, skew=skew), random.Random(3))
            self.assertEqual(len(starts), 7)
            self.assertTrue(all(0.0 <= t < t1 + skew for t in starts), (t1, skew, starts))
        self.assertEqual(start_times(roles, "truthful", CoopTiming(t1=0.0), random.Random(3)), (0.0,) * 7)
        skewed = start_times(roles, "truthful", CoopTiming(t1=0.0, skew=0.05), random.Random(3))
        self.assertTrue(all(0.0 < t < 0.05 for t in skewed), skewed)

    def test_scripted_and_silent_servers(self) -> None:
        roles = Roles(7, mask_of((5, 6)), 0)
        timing = CoopTiming(t1=0.2, skew=0.05)
        self.assertEqual(start_times(roles, "promote", timing, random.Random(3))[5:], (0.0, 0.0))
        self.assertEqual(start_times(roles, "silent", timing, random.Random(3))[5:], (None, None))


class FinishedTest(unittest.TestCase):
    def test_finished_counts_the_honest_servers_with_every_verdict(self) -> None:
        self.assertEqual(flow(*one_item(4, corrupted=(0,))).finished, 1.0)
        world = one_item(4, byzantine=(3,), corrupted=(0,))  # 1 and 2 wait for server 3's answer
        self.assertAlmostEqual(flow(*world, strategy="silent").finished, 1 / 3)
        self.assertEqual(flow(*world, strategy="silent", wait=1.0).finished, 1.0)


class InputTest(unittest.TestCase):
    def test_timing_is_checked(self) -> None:
        for bad in (dict(t1=-1.0), dict(wait=0.0), dict(item_bytes=-1), dict(skew=-0.1), dict(skew=math.inf)):
            with self.assertRaises(ValueError):
                CoopTiming(**bad)

    def test_unknown_strategy_and_wrong_starts(self) -> None:
        world = one_item(3)
        with self.assertRaises(ValueError):
            flow(*world, strategy="collude")
        with self.assertRaises(ValueError):
            flow(*world, starts=(0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
