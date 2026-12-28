import random
import unittest
from collections import Counter

from vbsim.allocation import server_items, uniform
from vbsim.encoding import INDEX_BYTES, RSA2048_PK, header_bytes
from vbsim.event.baseline import BaselineConfig, BaselineScenario
from vbsim.event.cpu import CpuCosts
from vbsim.event.design_dag import dag_config
from vbsim.event.designs import run_design
from vbsim.event.network import NetworkConfig
from vbsim.event.vbcommon import DataVote, data_vote_size, make_shared
from vbsim.replicas import independent
from vbsim.roles import Roles
from vbsim.strategies import STRATEGIES, make_plan
from vbsim.tally import Verdict
from vbsim.truth import item_truths
from vbsim.votelevel import run_task

FREE = CpuCosts(0.0, 0.0, 0.0, 0.0, 0.0)
SYNC = NetworkConfig(latency=0.01)
HEADER = header_bytes(RSA2048_PK)
N, Q = 7, 5


def make(seed, n=N, m=20, r=5, f=2, byzantine=0, corrupted=0b100000, strategy="truthful", leader_fault="follow",
         network=SYNC, costs=FREE, schedule=None, tau_round=1.0, deadline=10.0):
    """A scenario of design (b) on a DAG. Every run here decides by 4.3 s; the deadline makes a DAG
    that never commits fail fast, since each round costs more to simulate than the one before."""
    rng = random.Random(seed)
    alloc = uniform(rng, n, m, r)
    roles = Roles(n, byzantine, corrupted & ~byzantine)
    states = independent(rng, alloc, roles, 0.5, 1.0)
    config = BaselineConfig("b", "dag", f, 0.0, tau_round, deadline, leader_fault=leader_fault)
    return BaselineScenario(alloc, roles, states, strategy, config, network, costs, schedule)


def kinds(log):
    total = Counter()
    for sent in log.sent_messages:
        total.update(sent)
    return dict(total)


def sent_bytes(log, kind):
    return sum(sent.get(kind, 0) for sent in log.sent_bytes)


def agreed_sources(report, s):
    return sorted(report.log.states[next(iter(report.honest))].decided.senders)


def vote_level_gamma(s):
    truths = item_truths(s.alloc, s.roles, s.states)
    return run_task(s.alloc.n, truths, make_plan(s.strategy, s.alloc, s.roles, s.states, truths)).gammas[0]


class FaultFreeTest(unittest.TestCase):
    def test_four_certified_rounds_then_every_validator_decides(self):
        s = make(1)
        report = run_design(s, random.Random(1))
        self.assertEqual(kinds(report.log), {"HDR": 168, "ACK": 168, "CERT": 168})   # 4 rounds of 3 n (n - 1)
        for i in range(N):
            self.assertAlmostEqual(report.finish(i), 0.12)                          # the round-4 certificates
        self.assertEqual(report.columns(), tuple((g,) * N for g in vote_level_gamma(s)))
        self.assertEqual(agreed_sources(report, s), list(range(N)))

    def test_rounds_start_every_three_message_delays(self):
        report = run_design(make(1), random.Random(1))
        rounds = [(r.time, r.value) for r in report.log.records if r.node == 2 and r.key == "round"]
        self.assertEqual([value for _, value in rounds], [1, 2, 3, 4])
        for (time, _), expected in zip(rounds, (0.0, 0.03, 0.06, 0.09)):
            self.assertAlmostEqual(time, expected)

    def test_message_sizes(self):
        s = make(1)
        report = run_design(s, random.Random(1))
        shared = make_shared(s.alloc, s.config.vb_config(), s.costs)
        own = [(i, v) for i in range(N) for v in report.log.states[i].own]
        self.assertEqual(len(own), 4 * N)
        payload = sum(data_vote_size(shared, i, v.block) - HEADER for i, v in own if v.round == 1)
        edges = sum(v.edges for _, v in own)
        self.assertGreaterEqual(min(v.strong.bit_count() for _, v in own if v.round > 1), Q)
        self.assertEqual(sent_bytes(report.log, "HDR"), (N - 1) * (len(own) * (HEADER + 8) + 32 * edges + payload))
        ack = HEADER + 8 + 32 + INDEX_BYTES
        self.assertEqual(sent_bytes(report.log, "ACK"), 168 * ack)
        self.assertEqual(sent_bytes(report.log, "CERT"), 168 * (ack + Q * (RSA2048_PK.signature_bytes + INDEX_BYTES)))

    def test_the_tally_follows_the_decision(self):
        s = make(1, costs=CpuCosts(0.0, 0.0, 0.0, 0.0, entry=1e-3))
        report = run_design(s, random.Random(1))
        entries = sum(h.bit_count() for h in server_items(s.alloc)) + s.alloc.m
        for i in range(N):
            self.assertAlmostEqual(report.finish(i), 0.12 + entries * 1e-3)

    def test_a_late_phase_1_enters_by_a_weak_edge(self):
        s = make(1, schedule=(0.0, 0.0, 0.0, 0.025, 0.0, 0.0, 0.0))
        report = run_design(s, random.Random(1))
        dag = report.log.states[2].dag
        self.assertFalse(any(dag.get(2, j).strong >> 3 & 1 for j in range(N) if j != 3))
        self.assertEqual(dag.get(3, 0).weak, (0b1000,))
        self.assertEqual(agreed_sources(report, s), list(range(N)))


class FaultyTest(unittest.TestCase):
    def test_a_silent_round_3_leader_costs_two_round_timers(self):
        s = make(1, byzantine=0b1, strategy="silent")
        report = run_design(s, random.Random(1))
        for i in report.honest:
            self.assertAlmostEqual(report.finish(i), 2.12)    # timers at 1.06 and 2.06, then rounds 5 and 6
        self.assertEqual(agreed_sources(report, s), list(range(1, N)))

    def test_an_equivocating_round_3_leader_is_silent_afterwards(self):
        s = make(1, byzantine=0b1, strategy="promote", leader_fault="equivocate")
        report = run_design(s, random.Random(1))
        for i in report.honest:
            self.assertAlmostEqual(report.finish(i), 2.12)
        self.assertEqual(agreed_sources(report, s), list(range(N)))
        digests = {report.log.states[i].holding(3, 0).digest for i in report.honest}
        self.assertEqual(len(digests), 2)
        self.assertEqual([v.round for v in report.log.states[0].own], [1, 2, 3, 3])   # nothing after round 3

    def test_split_with_f_byzantine_and_n_3f_plus_1_certifies_one_version(self):
        s = make(1, byzantine=0b11, strategy="split")
        report = run_design(s, random.Random(1))
        self.assertEqual(kinds(report.log)["FETCH"], 4)           # group B: two validators, two sources
        self.assertEqual(kinds(report.log)["SUPPLY"], 4)
        state = report.log.states[2]
        held = make_shared(s.alloc, s.config.vb_config(), s.costs).held
        votes = dict(zip(state.decided.senders, state.decided.values))
        self.assertEqual(votes[0], DataVote(held[0], 0))          # promote's vote, group A's version
        self.assertEqual(votes[1], DataVote(held[1], 0))

    def test_select_refers_to_exactly_q_vertices_and_no_weak_edge(self):
        s = make(1, byzantine=0b1, strategy="promote", leader_fault="select")
        report = run_design(s, random.Random(1))
        dag = report.log.states[3].dag
        for r in (2, 3):
            self.assertEqual(dag.get(r, 0).strong.bit_count(), Q)
        self.assertEqual(dag.get(3, 0).weak, (0,))
        self.assertEqual(agreed_sources(report, s), list(range(N)))   # honest vertices refer to every Data Vote

    def test_a_deadline_before_the_decision_leaves_every_item_unverified(self):
        report = run_design(make(1, deadline=0.1), random.Random(1))
        for i in report.honest:
            self.assertIsNone(report.finish(i))
        self.assertTrue(all(v is Verdict.INCONCLUSIVE for column in report.columns() for v in column))


class AgreementTest(unittest.TestCase):
    def test_every_honest_validator_decides_the_same_set_under_random_delays(self):
        network = NetworkConfig(latency=0.01, jitter=0.05)
        for seed in range(6):
            for strategy in STRATEGIES:
                for fault in ("follow", "equivocate", "select"):
                    s = make(seed, byzantine=0b1000001, strategy=strategy, leader_fault=fault, network=network)
                    report = run_design(s, random.Random(seed))
                    self.assertTrue(all(report.finish(i) is not None for i in report.honest), (seed, strategy))
                    self.assertGreaterEqual(len(agreed_sources(report, s)), N - 2)

    def test_the_configuration_takes_q_n_minus_f_and_the_round_timer_from_the_scenario(self):
        s = make(1, tau_round=0.7)
        config = dag_config(s, make_shared(s.alloc, s.config.vb_config(), s.costs))
        self.assertEqual((config.n, config.quorum, config.faults, config.needed, config.tau_round),
                         (N, Q, 2, N - 2, 0.7))

    def test_design_a_has_no_dag(self):
        with self.assertRaises(ValueError):
            BaselineConfig("a", "dag", 2, 0.0, 1.0, 60.0)


if __name__ == "__main__":
    unittest.main()
