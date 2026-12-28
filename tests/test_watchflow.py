"""EdgeWatch at event level (DESIGN.md, Section 10.3): message sizes and counts, the Eq. 4 checks of every
receiver, the block consensus, and equality with the vote level."""
from __future__ import annotations

import math
import random
import unittest

from vbsim.allocation import Allocation, uniform
from vbsim.bits import mask_of
from vbsim.bitslice import Counts, at_least, threshold_slices
from vbsim.edgewatch import watch_verdicts
from vbsim.event.cpu import CpuCosts
from vbsim.event.network import NetworkConfig
from vbsim.event.watchcommon import IrmBody, WatchTiming, eq4_checks, tally, watch_setup
from vbsim.event.watchflow import DECIDED, run_watch
from vbsim.event.watchwire import (BLOCK, COMMIT, CONFIRM, INV, IRM, PRECOMMIT, READY, SIGNED, SREQ, SRES, TICKET,
                                   UNSIGNED, block_size, certificate_size, invitation_size, result_size,
                                   sampling_request_size, sampling_response_size, ticket_size, vote_size)
from vbsim.replicas import ReplicaStates, independent
from vbsim.roles import Roles, oblivious
from vbsim.strategies import STRATEGIES

VERIFY_ONLY = CpuCosts(sign=0.0, verify=1.0, hash_byte=0.0, hash_node=0.0, entry=0.0)
SMALL = CpuCosts(sign=2e-5, verify=1e-5, hash_byte=1e-9, hash_node=1e-7, entry=1e-9)
FAST = NetworkConfig(latency=0.01)


def flow(alloc: Allocation, roles: Roles, states: ReplicaStates, strategy: str = "truthful", candidates: int = 1,
         wait: float = math.inf, costs: CpuCosts = VERIFY_ONLY, network: NetworkConfig = FAST, seed: int = 1):
    timing = WatchTiming(candidates=candidates, wait=wait, delta=0.05, item_bytes=1000)
    return run_watch(alloc, roles, states, strategy, timing, network, costs, random.Random(seed))


def one_item(n: int, byzantine: tuple[int, ...] = (), corrupted: tuple[int, ...] = ()):
    roles = Roles(n, mask_of(byzantine), mask_of(corrupted))
    return Allocation(n, (mask_of(range(n)),)), roles, ReplicaStates((mask_of(corrupted),))


def sent(report, kind: str) -> tuple[int, int]:
    return (sum(m.get(kind, 0) for m in report.log.sent_messages), sum(b.get(kind, 0) for b in report.log.sent_bytes))


class SizeTest(unittest.TestCase):
    def test_headers(self) -> None:
        self.assertEqual((UNSIGNED, SIGNED), (47, 143))

    def test_sizes(self) -> None:
        self.assertEqual(invitation_size(267, 400), 47 + 48 + 8 + 50)
        self.assertEqual(sampling_request_size(), 47 + 48 + 4 + 4)
        self.assertEqual(sampling_response_size(176), 47 + 48 + 96 * 176)
        self.assertEqual(result_size(60, 267, 10413), 47 + 48 + 96 * 267 + 8 + 1302)
        self.assertEqual(ticket_size(), 47 + 48 + 576 + 48)
        self.assertEqual(block_size(60, 5000), 143 + 576 + 48 + 8 * 60 + 5000)
        self.assertEqual(vote_size(), 143 + 32)
        self.assertEqual(certificate_size(40), 143 + 32 + 40 * 98)

    def test_eq4_checks_of_every_receiver(self) -> None:
        alloc = Allocation(4, (mask_of(range(4)), mask_of((0, 1, 2)), mask_of((2, 3))))
        # sum_j (n_j - [i holds j]) (n_j - 1): 4 holders -> 3 x 3 or 4 x 3; 3 holders -> 2 x 2 or 3 x 2; 2 -> 1 or 2
        self.assertEqual(eq4_checks(alloc), (9 + 4 + 2, 9 + 4 + 2, 9 + 4 + 1, 9 + 6 + 1))


class FlowTest(unittest.TestCase):
    def test_messages_of_one_sweep(self) -> None:
        report = flow(*one_item(4))
        expected = {INV: (12, 12 * 104), SREQ: (12, 12 * 103), SRES: (12, 12 * 191), IRM: (12, 12 * 193),
                    TICKET: (3, 3 * 719), BLOCK: (3, 3 * block_size(4, 4)), CONFIRM: (3, 3 * 175),
                    PRECOMMIT: (3, 3 * certificate_size(3)), READY: (3, 3 * 175), COMMIT: (3, 3 * certificate_size(3))}
        for kind, counts in expected.items():
            self.assertEqual(sent(report, kind), counts, kind)
        self.assertEqual((report.verdicts.flagged, report.verdicts.cleared), ((0,), (mask_of(range(4)),)))
        self.assertTrue(0 < report.latency < report.commit)

    def test_the_sweep_timeline(self) -> None:
        # links of 10 ms, verifications of 1 s: three Eq. 2 checks end at 3.03, the IRMs arrive at 3.04
        # and their 9 Eq. 4 checks end at 12.04, the last conclusion; the leader packs after Delta
        # (12.09), the others verify the ticket and the block (15.05), the leader pre-commits on its
        # second confirmation (17.06), the others verify the pre-commit (21.07), the leader commits
        # on its second ready (23.08), and the others verify the commit (27.09)
        report = flow(*one_item(4))
        self.assertAlmostEqual(report.latency, 12.04, places=6)
        self.assertAlmostEqual(report.commit, 27.09, places=6)

    def test_cpu_counts_every_signature(self) -> None:
        # each server signs its replica; the leader its ticket, the block, the pre-commit and the
        # commit; every other server its confirmation and its ready message
        report = flow(*one_item(4), costs=CpuCosts(sign=1.0, verify=0.0, hash_byte=0.0, hash_node=0.0, entry=0.0))
        self.assertEqual(sorted(report.log.cpu_busy), [3.0, 3.0, 3.0, 5.0])

    def test_cpu_counts_every_check(self) -> None:
        report = flow(*one_item(4))
        # Eq. 2 (3) and Eq. 4 (9) everywhere; the leader checks 3 confirmations and 3 readies, every
        # other server a ticket, the block and its VRF, the pre-commit and the commit (1 + 3 each)
        self.assertEqual(sorted(report.log.cpu_busy), [18.0, 23.0, 23.0, 23.0])

    def test_the_block_lists_the_concluded_investigations(self) -> None:
        report = flow(*one_item(4, corrupted=(0,)))
        self.assertEqual(sent(report, BLOCK), (3, 3 * block_size(4, 1)))
        self.assertEqual((report.verdicts.flagged, report.verdicts.cleared), ((mask_of((0,)),), (0,)))
        self.assertEqual(report.finished, 0.25)


class AccountingTest(unittest.TestCase):
    def test_every_eq4_check_is_charged_once(self) -> None:
        rng = random.Random(7)
        alloc = uniform(rng, 10, 30, 6)
        roles = Roles(10, 0, 0)
        report = flow(alloc, roles, ReplicaStates((0,) * 30), candidates=3)
        n, q2n, chosen = 10, 7, report.leader
        candidates = set(report.candidates)
        for i, (busy, eq4) in enumerate(zip(report.log.cpu_busy, eq4_checks(alloc))):
            eq2 = sum(holders.bit_count() - 1 for holders in alloc.holders if holders >> i & 1)
            tickets = len(candidates - {i})
            block = 2 * (n - 1) if i == chosen else 2 + 2 * (1 + q2n)
            self.assertEqual(busy, eq2 + eq4 + tickets + block, i)

    def test_the_leader_packs_every_conclusion_after_every_irm(self) -> None:
        rng = random.Random(11)
        alloc = uniform(rng, 20, 60, 13)
        states = independent(rng, alloc, Roles(20, 0, 0), 0.3, 0.3)
        slow = NetworkConfig(latency=0.06, jitter=0.06, uplink=12.5e6, downlink=12.5e6)
        report = flow(alloc, Roles(20, 0, 0), states, candidates=5, costs=SMALL, network=slow)
        rewarded = sum((flagged | cleared).bit_count() * -(-holders.bit_count() // 8) for holders, flagged, cleared
                       in zip(alloc.holders, report.verdicts.flagged, report.verdicts.cleared))
        self.assertEqual(sent(report, BLOCK), (19, 19 * block_size(20, rewarded)))

    def test_latency_is_the_last_conclusion(self) -> None:
        rng = random.Random(5)
        alloc = uniform(rng, 13, 40, 9)
        timing = WatchTiming(candidates=3, delta=0.05, item_bytes=1000, skew=0.5)
        report = run_watch(alloc, Roles(13, 0, 0), ReplicaStates((0,) * 40), "truthful", timing, FAST, SMALL,
                           random.Random(5))
        times = [r.time for r in report.log.records if r.key == DECIDED and r.node in report.honest]
        self.assertEqual(report.latency, max(times))
        self.assertLess(min(times), max(times))

    def test_slow_links_keep_the_verdicts(self) -> None:
        rng = random.Random(11)
        alloc = uniform(rng, 20, 60, 13)
        roles = oblivious(rng, 20, 6, 3)
        states = independent(rng, alloc, roles, 1.0, 1.0)
        slow = NetworkConfig(latency=0.06, jitter=0.06, uplink=12.5e6, downlink=12.5e6)
        got = flow(alloc, roles, states, candidates=5, costs=SMALL, network=slow).verdicts
        expected = watch_verdicts(alloc, roles, states, "truthful")
        self.assertEqual((got.flagged, got.cleared), (expected.flagged, expected.cleared))


class TallyTest(unittest.TestCase):
    """Section 3: a result is honest iff it is true and Eq. 4 holds, or false and Eq. 4 fails."""

    def counted(self, body: IrmBody, corrupted: tuple[int, ...] = (), sender: int = 1) -> tuple[int, int]:
        alloc, roles, states = one_item(4, corrupted=corrupted)
        setup = watch_setup(alloc, roles, states, WatchTiming(), VERIFY_ONLY, frozenset((0,)), 0)
        true, false = tally(setup, 0, sender, body, Counts(()), Counts(()))
        once = threshold_slices([1])
        return at_least(true, once, 1), at_least(false, once, 1)

    def test_honest_results_on_a_correct_replica(self) -> None:
        self.assertEqual(self.counted(IrmBody(1, (1, 0, 0, 0), 1)), (1, 0))
        self.assertEqual(self.counted(IrmBody(0, (0, 0, 0, 0), 1)), (0, 1))

    def test_dishonest_results_are_dropped(self) -> None:
        self.assertEqual(self.counted(IrmBody(1, (0, 0, 0, 0), 1)), (0, 0))  # false although Eq. 4 holds
        self.assertEqual(self.counted(IrmBody(0, (1, 0, 0, 0), 1)), (0, 0))  # true although Eq. 4 fails

    def test_on_a_corrupted_replica_eq4_fails(self) -> None:
        self.assertEqual(self.counted(IrmBody(1, (1, 0, 0, 0), 1), corrupted=(0,)), (0, 0))
        self.assertEqual(self.counted(IrmBody(1, (0, 0, 0, 0), 1), corrupted=(0,)), (0, 1))

    def test_only_validators_of_the_owner_count(self) -> None:
        self.assertEqual(self.counted(IrmBody(1, (1, 0, 0, 0), 0)), (0, 0))
        self.assertEqual(self.counted(IrmBody(1, (1, 0, 0, 0), 1), sender=0), (0, 0))


class ByzantineTest(unittest.TestCase):
    def test_silent_owners_hold_the_results_until_the_deadline(self) -> None:
        world = one_item(7, byzantine=(6,))
        waiting = flow(*world, strategy="silent")
        self.assertEqual(sent(waiting, IRM), (0, 0))
        ended = flow(*world, strategy="silent", wait=1.0)
        self.assertEqual(sent(ended, IRM), (36, 36 * 193))
        self.assertEqual(ended.verdicts.cleared, (mask_of(range(6)),))

    def test_event_level_equals_vote_level(self) -> None:
        for seed, (n, m, r, f, c, eta) in enumerate(((13, 40, 9, 4, 2, 1.0), (10, 30, 4, 3, 2, 0.5),
                                                     (16, 25, 12, 5, 3, 1.0))):
            rng = random.Random(seed)
            alloc = uniform(rng, n, m, r)
            roles = oblivious(rng, n, f, c)
            states = independent(rng, alloc, roles, eta, eta)
            for strategy in STRATEGIES:
                got = flow(alloc, roles, states, strategy, candidates=3, wait=5.0, costs=SMALL, seed=seed).verdicts
                expected = watch_verdicts(alloc, roles, states, strategy)
                self.assertEqual((got.flagged, got.cleared), (expected.flagged, expected.cleared), (seed, strategy))


class InputTest(unittest.TestCase):
    def test_timing_is_checked(self) -> None:
        for bad in (dict(candidates=0), dict(wait=0.0), dict(delta=-1.0), dict(item_bytes=-1), dict(skew=-0.1)):
            with self.assertRaises(ValueError):
                WatchTiming(**bad)

    def test_unknown_strategy(self) -> None:
        with self.assertRaises(ValueError):
            flow(*one_item(4), strategy="collude")


if __name__ == "__main__":
    unittest.main()
