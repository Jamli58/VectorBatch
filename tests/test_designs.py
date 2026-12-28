import itertools
import random
import unittest
from collections import Counter
from dataclasses import replace

from vbsim.allocation import server_items, uniform, with_replication
from vbsim.bits import bits_of, transpose
from vbsim.event.baseline import LEADER_FAULTS, BaselineConfig, BaselineScenario
from vbsim.event.cpu import CpuCosts
from vbsim.event.design_a import layout
from vbsim.event.designs import run_design
from vbsim.event.network import NetworkConfig
from vbsim.encoding import header_bytes
from vbsim.event.vbcommon import DataVote, VBConfig, data_vote_size, make_shared
from vbsim.metrics import item_counts, item_counts_by_item
from vbsim.replicas import independent
from vbsim.roles import Roles
from vbsim.strategies import STRATEGIES, make_plan
from vbsim.tally import Verdict
from vbsim.truth import item_truths
from vbsim.votelevel import run_task

FREE = CpuCosts(0.0, 0.0, 0.0, 0.0, 0.0)
HASH = CpuCosts(0.0, 0.0, 0.0, 1e-3, 0.0)                         # 5 ms per item: ceil(log2 20) nodes of 1 ms
SYNC = NetworkConfig(latency=0.01)
VOTING = tuple(name for name in STRATEGIES if name != "silent")   # the strategies under which Byzantine validators vote


def make(seed, design="b", protocol="pbft", n=7, m=20, r=5, f=2, byzantine=0, corrupted=0b100000,
         strategy="truthful", leader_fault="follow", eta=0.5, network=SYNC, costs=FREE, schedule=None, **timers):
    rng = random.Random(seed)
    alloc = uniform(rng, n, m, r)
    roles = Roles(n, byzantine, corrupted & ~byzantine)
    states = independent(rng, alloc, roles, eta, 1.0)
    settings = {"tau_collect": 1.0, "tau_view": 5.0, "deadline": 60.0} | timers
    config = BaselineConfig(design, protocol, f, leader_fault=leader_fault, **settings)
    return BaselineScenario(alloc, roles, states, strategy, config, network, costs, schedule)


def kinds(log):
    total = Counter()
    for sent in log.sent_messages:
        total.update(sent)
    return dict(total)


def vote_level_gamma(s):
    truths = item_truths(s.alloc, s.roles, s.states)
    return run_task(s.alloc.n, truths, make_plan(s.strategy, s.alloc, s.roles, s.states, truths)).gammas[0]


def members(s):
    return [list(bits_of(h)) for h in s.alloc.holders]


class DesignBTest(unittest.TestCase):
    def test_fault_free_pbft(self):
        s = make(1)
        report = run_design(s, random.Random(1))
        self.assertEqual(kinds(report.log), {"IN": 42, "PP": 6, "P": 36, "C": 42})   # 3n(n - 1)
        self.assertEqual(report.columns(), tuple((g,) * 7 for g in vote_level_gamma(s)))
        for i in range(7):
            self.assertAlmostEqual(report.finish(i), 1.03)   # tau_collect + PRE-PREPARE, PREPARE, COMMIT

    def test_fault_free_hotstuff(self):
        report = run_design(make(1, protocol="hotstuff"), random.Random(1))
        self.assertEqual(sum(kinds(report.log).values()), 42 + 7 * 6)   # n(n - 1) + 7(n - 1)
        self.assertAlmostEqual(report.finish(0), 1.06)
        for i in range(1, 7):
            self.assertAlmostEqual(report.finish(i), 1.07)

    def test_the_tally_follows_the_decision(self):
        s = make(1, costs=CpuCosts(0.0, 0.0, 0.0, 0.0, entry=1e-3))
        report = run_design(s, random.Random(1))
        entries = sum(h.bit_count() for h in server_items(s.alloc)) + s.alloc.m
        for i in range(7):
            self.assertAlmostEqual(report.finish(i), 1.03 + entries * 1e-3)

    def test_a_silent_leader_is_replaced(self):
        s = make(2, byzantine=0b1, strategy="silent")
        report = run_design(s, random.Random(2))
        self.assertEqual(report.columns(), tuple((g,) * 6 for g in vote_level_gamma(s)))
        for i in range(1, 7):
            self.assertAlmostEqual(report.finish(i), 5.04)   # tau_view + VIEW-CHANGE ... COMMIT

    def test_an_equivocating_leader_is_replaced(self):
        s = make(3, byzantine=0b1, leader_fault="equivocate")
        report = run_design(s, random.Random(3))
        self.assertEqual(report.columns(), tuple((g,) * 6 for g in vote_level_gamma(s)))
        for i in range(1, 7):
            self.assertAlmostEqual(report.finish(i), 5.04)

    def test_a_biased_leader_keeps_n_minus_f_votes(self):
        s = make(4, byzantine=0b1001, strategy="promote", leader_fault="select")
        report = run_design(s, random.Random(4))
        proposal = report.log.states[1].decided
        self.assertEqual(len(proposal.senders), 5)
        self.assertTrue({0, 3} <= set(proposal.senders))
        zeros = [bad.bit_count() for bad in transpose(s.states.bad, 7)]
        kept = [zeros[i] for i in proposal.senders if i not in (0, 3)]
        dropped = [zeros[i] for i in (1, 2, 4, 5, 6) if i not in proposal.senders]
        self.assertLessEqual(max(kept), min(dropped))   # the honest votes that report fewest corrupted replicas
        held, votes = server_items(s.alloc), dict(zip(proposal.senders, proposal.values))
        self.assertEqual((votes[0], votes[3]), (DataVote(held[0], 0), DataVote(held[3], 0)))   # promote's votes

    def test_split_sends_one_data_vote_per_group(self):
        s = make(5, byzantine=0b1000000, strategy="split")
        report = run_design(s, random.Random(5))
        self.assertEqual(report.log.sent_messages[6]["IN"], 6)
        proposal = report.log.states[0].decided
        held = server_items(s.alloc)[6]
        self.assertEqual(dict(zip(proposal.senders, proposal.values))[6], DataVote(held, 0))   # leader 0 is in group A

    def test_phase_1_delays_the_leader_and_votes_are_sized_as_data_votes(self):
        s = make(1, costs=CpuCosts(0.0, 0.0, 0.0, 1e-3, 0.0))   # 5 Merkle nodes per item at M = 20: 5 ms
        report = run_design(s, random.Random(1))
        held = server_items(s.alloc)
        for i in range(7):
            self.assertAlmostEqual(report.finish(i), 1.03 + 0.005 * held[0].bit_count())
        shared = make_shared(s.alloc, VBConfig(2, 1.0, 1.0), FREE)
        bad = transpose(s.states.bad, 7)
        for i in range(7):
            vote = DataVote(held[i] & ~bad[i], bad[i])
            self.assertEqual(report.log.sent_bytes[i]["IN"], 6 * data_vote_size(shared, i, vote))

    def test_the_schedule_delays_a_late_leader(self):
        report = run_design(make(1, schedule=(0.5,) + (0.0,) * 6), random.Random(1))
        for i in range(7):
            self.assertAlmostEqual(report.finish(i), 1.53)

    def test_a_learner_that_has_not_decided_by_the_deadline_has_not_verified(self):
        s = make(1, protocol="hotstuff", deadline=1.065)   # the leader decides at 1.06, the others at 1.07
        report = run_design(s, random.Random(1))
        self.assertEqual(report.columns(), tuple((g,) + (Verdict.INCONCLUSIVE,) * 6 for g in vote_level_gamma(s)))
        self.assertEqual((report.finish(0), report.finish(1)), (1.06, None))

    def test_a_byzantine_leader_checks_its_replicas_before_it_collects(self):
        # validator 0 leads and votes under every strategy but silent; it hashes its replicas (Phase 1)
        # as an honest leader does, so its collect window opens as late as an honest leader's
        for strategy in VOTING:
            s = make(1, byzantine=0b1, strategy=strategy, costs=HASH)
            report = run_design(s, random.Random(1))
            check = 0.005 * server_items(s.alloc)[0].bit_count()
            for i in range(1, 7):
                self.assertAlmostEqual(report.finish(i), check + 1.03, msg=f"{strategy}, validator {i}")

    def test_a_deadline_before_the_view_change_leaves_every_item_unverified(self):
        report = run_design(make(2, byzantine=0b1, strategy="silent", deadline=3.0), random.Random(2))
        self.assertEqual({v for column in report.columns() for v in column}, {Verdict.INCONCLUSIVE})
        self.assertIsNone(report.finish(1))


class DesignATest(unittest.TestCase):
    def test_fault_free_pbft(self):
        s = make(1, design="a")
        report = run_design(s, random.Random(1))
        self.assertEqual(sum(kinds(report.log).values()), 20 * 4 * 11)   # (r - 1)(2r + 1) M
        self.assertEqual(len(report.log.sent_messages), 7)                # one account per validator
        self.assertEqual(report.columns(), tuple((g,) * 5 for g in vote_level_gamma(s)))
        for i in range(7):
            self.assertAlmostEqual(report.finish(i), 1.03)

    def test_fault_free_hotstuff(self):
        report = run_design(make(1, design="a", protocol="hotstuff"), random.Random(1))
        self.assertEqual(sum(kinds(report.log).values()), 20 * 8 * 4)     # 8(r - 1) M
        for i in range(7):
            self.assertAlmostEqual(report.finish(i), 1.07)

    def test_phase_1_runs_item_by_item_on_each_host(self):
        s = make(1, design="a", costs=CpuCosts(0.0, 0.0, 0.0, 1e-3, 0.0))   # 5 ms per item
        report = run_design(s, random.Random(1))
        held = [list(bits_of(h)) for h in server_items(s.alloc)]
        for j, holders in enumerate(members(s)):
            leader = holders[j % len(holders)]
            rank = held[leader].index(j)            # the leader checks its items in item order
            for i in holders:
                self.assertAlmostEqual(report.decided[j][i], 1.03 + 0.005 * (rank + 1))

    def test_a_byzantine_holder_checks_its_replicas_as_an_honest_one_does(self):
        # validator 0 votes under every strategy but silent; it hashes its replicas item by item, so
        # the items it leads are proposed when an honest leader would propose them
        for strategy in VOTING:
            s = make(1, design="a", byzantine=0b1, strategy=strategy, costs=HASH)
            report = run_design(s, random.Random(1))
            held = [list(bits_of(h)) for h in server_items(s.alloc)]
            for j, holders in enumerate(members(s)):
                rank = held[holders[j % len(holders)]].index(j)
                for i in (i for i in holders if i != 0):
                    self.assertAlmostEqual(report.decided[j][i], 1.03 + 0.005 * (rank + 1),
                                           msg=f"{strategy}, item {j}, validator {i}")

    def test_votes_are_one_byte_after_the_header_and_the_item_index(self):
        s = make(1, design="a")
        report = run_design(s, random.Random(1))
        for i in range(7):
            sent = sum(1 for j, holders in enumerate(members(s)) if i in holders and holders[j % len(holders)] != i)
            self.assertEqual(report.log.sent_bytes[i]["IN"], sent * (header_bytes(s.config.suite) + 1 + 1))

    def test_the_tally_follows_each_decision(self):
        s = make(1, design="a", costs=CpuCosts(0.0, 0.0, 0.0, 0.0, entry=1e-3))
        report = run_design(s, random.Random(1))
        held = server_items(s.alloc)
        for i in range(7):   # the tallies of the host's instances (5 votes and the item each) queue on its CPU
            self.assertAlmostEqual(report.finish(i), 1.03 + 6e-3 * held[i].bit_count())

    def test_the_schedule_delays_the_items_of_a_late_leader(self):
        s = make(1, design="a", schedule=(0.5,) + (0.0,) * 6)
        report = run_design(s, random.Random(1))
        for j, holders in enumerate(members(s)):
            for i in holders:
                self.assertAlmostEqual(report.decided[j][i], 1.53 if holders[j % len(holders)] == 0 else 1.03)

    def test_a_biased_leader_keeps_needed_votes_its_own_first(self):
        s = make(8, design="a", r=6, byzantine=0b1, strategy="promote", leader_fault="select", eta=0.8)
        report = run_design(s, random.Random(8))
        nodes, _ = layout(s.alloc)
        hidden = 0
        for j, holders in enumerate(members(s)):
            if holders[j % 6] != 0:
                continue
            proposal = report.log.states[nodes[j][1]].decided
            self.assertEqual(len(proposal.senders), 5)                    # needed = 6 - floor(5 / 3)
            self.assertIn(0, proposal.senders)                            # validator 0 is position 0
            dropped = [k for k in range(1, 6) if k not in proposal.senders]
            honest = [v for k, v in zip(proposal.senders, proposal.values) if k != 0]
            bad = s.states.bad[j]
            self.assertTrue(all(bad >> holders[k] & 1 or min(honest) == 1 for k in dropped))
            hidden += any(bad >> holders[k] & 1 for k in dropped)
        self.assertGreater(hidden, 0)

    def test_a_silent_validator_stalls_the_items_it_leads(self):
        s = make(2, design="a", byzantine=0b1, strategy="silent")
        report = run_design(s, random.Random(2))
        self.assertEqual(report.columns(),
                         tuple((g,) * (len(h) - (0 in h)) for g, h in zip(vote_level_gamma(s), members(s))))
        for j, holders in enumerate(members(s)):
            late = holders[j % len(holders)] == 0
            for i in holders:
                if i != 0:
                    self.assertAlmostEqual(report.decided[j][i], 7.03 if late else 1.03)   # tau_view + 2 tau_collect

    def test_after_an_equivocating_leader_the_next_leader_proposes_every_honest_vote(self):
        # every validator holds every item, and validator 0 leads items 0, 7 and 14 in view 0; the
        # leader of view 1 (validator 1) proposes the six honest votes, not only a quorum of five
        for protocol, finish in (("pbft", {1: 7.03}), ("hotstuff", {1: 7.06})):
            s = make(3, design="a", protocol=protocol, r=7, byzantine=0b1, leader_fault="equivocate")
            report = run_design(s, random.Random(3))
            nodes, _ = layout(s.alloc)
            for j in (0, 7, 14):
                proposal = report.log.states[nodes[j][1]].decided
                self.assertEqual(proposal.senders, (1, 2, 3, 4, 5, 6), f"{protocol} item {j}")
                for i in range(1, 7):
                    expected = finish.get(i, 7.03 if protocol == "pbft" else 7.07)
                    self.assertAlmostEqual(report.decided[j][i], expected, msg=f"{protocol} item {j} validator {i}")

    def test_a_validator_finishes_only_when_all_its_items_are_decided(self):
        s = make(2, design="a", byzantine=0b1, strategy="silent", deadline=3.0)
        report = run_design(s, random.Random(2))
        stalled = {i for j, holders in enumerate(members(s)) if holders[j % len(holders)] == 0 for i in holders}
        for i in range(1, 7):
            self.assertEqual(report.finish(i) is None, i in stalled, f"validator {i}")
        self.assertLess(len(stalled), 7)

    def test_split_votes_follow_the_leaders_group(self):
        s = make(5, design="a", byzantine=0b1000000, strategy="split")
        report = run_design(s, random.Random(5))
        nodes, _ = layout(s.alloc)
        checked = 0
        for j, holders in enumerate(members(s)):
            leader = holders[j % len(holders)]
            if 6 not in holders or leader == 6:
                continue
            proposal = report.log.states[nodes[j][0 if holders[0] != 6 else 1]].decided
            vote = dict(zip(proposal.senders, proposal.values))[holders.index(6)]
            self.assertEqual(vote, 1 if leader in (0, 1, 2) else 0)
            checked += 1
        self.assertGreater(checked, 0)

    def test_an_item_with_one_holder_is_decided_by_it(self):
        rng = random.Random(6)
        alloc = with_replication(rng, 4, (1, 4, 1, 1))
        roles = Roles(4, 0, 0b10)
        s = BaselineScenario(alloc, roles, independent(rng, alloc, roles, 1.0, 1.0), "truthful",
                             BaselineConfig("a", "pbft", 1, 1.0, 5.0, 60.0), SYNC, FREE)
        report = run_design(s, random.Random(6))
        for j in (0, 2, 3):
            [holder] = bits_of(alloc.holders[j])
            self.assertEqual(report.columns()[j], (Verdict.CORRUPTED if holder == 1 else Verdict.CORRECT,))
            self.assertAlmostEqual(report.decided[j][holder], 1.0)


class AgreementTest(unittest.TestCase):
    def test_agreement_bounds_and_liveness_of_regular_items(self):
        for design, protocol, strategy, fault, seed in itertools.product(("a", "b"), ("pbft", "hotstuff"), STRATEGIES,
                                                                         LEADER_FAULTS, range(2)):
            label = f"{design} {protocol} {strategy} {fault} seed {seed}"
            s = make(seed, design, protocol, m=12, r=4, byzantine=0b11, strategy=strategy, leader_fault=fault)
            report = run_design(s, random.Random(seed))
            truths = item_truths(s.alloc, s.roles, s.states)
            counts = item_counts_by_item(truths, report.columns())
            self.assertEqual((counts.conflicts, counts.bound_violations), (0, 0), label)
            for j, truth in enumerate(truths):
                if design == "b" or truth.regular:
                    self.assertEqual(len(report.decided[j]), len(report.learners[j]), f"{label} item {j}")

    def test_agreement_under_asynchrony(self):
        network = NetworkConfig(latency=0.01, jitter=0.02, gst=2.0, pre_gst="random", pre_gst_max=1.5)
        for design, protocol, seed in itertools.product(("a", "b"), ("pbft", "hotstuff"), range(4)):
            s = make(seed, design, protocol, byzantine=0b1, leader_fault="equivocate", network=network)
            report = run_design(s, random.Random(seed))
            counts = item_counts_by_item(item_truths(s.alloc, s.roles, s.states), report.columns())
            self.assertEqual((counts.conflicts, counts.bound_violations), (0, 0), f"{design} {protocol} {seed}")
            self.assertTrue(all(report.finish(i) is not None for i in report.honest), f"{design} {protocol} {seed}")


class ConfigTest(unittest.TestCase):
    def test_invalid_settings(self):
        for bad in ({"design": "c"}, {"protocol": "raft"}, {"tau_view": 1.0}, {"deadline": float("inf")},
                    {"leader_fault": "lie"}, {"f": -1}):
            fields = {"design": "b", "protocol": "pbft", "f": 1, "tau_collect": 1.0, "tau_view": 5.0,
                      "deadline": 60.0} | bad
            with self.assertRaises(ValueError, msg=str(bad)):
                BaselineConfig(**fields)

    def test_scoring_by_item_equals_scoring_by_validator(self):
        s = make(7, strategy="split", byzantine=0b11)
        truths = item_truths(s.alloc, s.roles, s.states)
        outcome = run_task(7, truths, make_plan("split", s.alloc, s.roles, s.states, truths))
        columns = tuple(tuple(d[j] for d in outcome.decisions) for j in range(len(truths)))
        self.assertEqual(item_counts_by_item(truths, columns), item_counts(truths, outcome))

    def test_scenario_validation(self):
        s = make(1)
        with self.assertRaises(ValueError):
            replace(s, strategy="lie")
        with self.assertRaises(ValueError):
            replace(s, config=replace(s.config, f=3))   # 3f + 1 > n = 7


if __name__ == "__main__":
    unittest.main()
