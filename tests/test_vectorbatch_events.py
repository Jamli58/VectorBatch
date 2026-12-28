import itertools
import random
import unittest
from dataclasses import replace

from vbsim.allocation import server_items, uniform
from vbsim.encoding import RSA2048_PK, VoterLoad, header_bytes, validator_traffic
from vbsim.event.cpu import CpuCosts, local_check_cost
from vbsim.event.engine import Message, Note
from vbsim.event.honest import HonestValidator, initial_node_state
from vbsim.event.network import NetworkConfig
from vbsim.event.vbcommon import CV, DV, TAU2, CommitVote, DataVote, VBConfig, make_shared, tally_votes
from vbsim.event.vbrun import Scenario, run_event_task
from vbsim.metrics import item_counts
from vbsim.replicas import independent
from vbsim.roles import oblivious
from vbsim.strategies import STRATEGIES, make_plan
from vbsim.tally import Verdict, q_commit
from vbsim.truth import item_truths
from vbsim.votelevel import run_task

FREE = CpuCosts(0.0, 0.0, 0.0, 0.0, 0.0)
SYNC = NetworkConfig(latency=0.01)


def make(seed: int, n: int = 13, m: int = 30, r: int = 7, f: int = 3, c: int = 3, eta: float = 1.0,
         strategy: str = "truthful", **overrides) -> Scenario:
    rng = random.Random(seed)
    alloc = uniform(rng, n, m, r)
    roles = oblivious(rng, n, f, c)
    states = independent(rng, alloc, roles, eta, 1.0)
    config = VBConfig(f=f, tau2=1.0, tau3=1.0)
    scenario = Scenario(alloc, roles, states, strategy, config, SYNC, FREE)
    return replace(scenario, **overrides)


# (n, M, r, f, c): the second size makes every honest Commit Vote, its own included, pivotal
SIZES = ((13, 30, 7, 3, 4), (4, 12, 3, 1, 1))


class CrossCheckTest(unittest.TestCase):
    def test_decisions_equal_the_vote_level(self):
        for (n, m, r, f, c), seed, strategy, start in itertools.product(SIZES, range(6), STRATEGIES,
                                                                        ("clock", "message")):
            label = f"n {n}, seed {seed}, {strategy}, {start}"
            s = make(seed, n=n, m=m, r=r, f=f, c=c, eta=1.0 if seed % 2 else 0.5, strategy=strategy)
            s = replace(s, config=replace(s.config, start=start))
            truths = item_truths(s.alloc, s.roles, s.states)
            outcome = run_task(n, truths, make_plan(strategy, s.alloc, s.roles, s.states, truths))
            report = run_event_task(s, random.Random(seed))
            for i in report.honest:
                group = 1 if strategy == "split" and not report.group_a >> i & 1 else 0
                self.assertEqual(report.gamma(i), outcome.gammas[group], label)
                self.assertEqual(report.verdicts(i), outcome.decisions[group], label)
            counts = item_counts(truths, report.outcome())
            self.assertEqual((counts.conflicts, counts.bound_violations), (0, 0), label)


class TimingTest(unittest.TestCase):
    def test_fault_free_timing_and_bytes(self):
        s = make(1, n=7, m=20, r=5, f=0, c=0)
        s = replace(s, config=replace(s.config, f=2))
        report = run_event_task(s, random.Random(1))
        held = server_items(s.alloc)
        for i in range(7):
            self.assertEqual(report.times(i, "start"), (0.0,))
            self.assertEqual(report.times(i, "tally"), (1.0,))
            self.assertAlmostEqual(max(report.times(i, "decide")), 1.01)
            self.assertEqual(report.verdicts(i), (Verdict.CORRECT,) * 20)
            traffic = validator_traffic(7, 20, VoterLoad(held[i].bit_count(), 0, 0), RSA2048_PK, "positional",
                                        with_init=False)
            self.assertEqual(report.log.sent_bytes[i]["DV"], traffic.data)
            self.assertEqual(report.log.sent_bytes[i]["CV"], traffic.commit)
            self.assertNotIn("INIT", report.log.sent_bytes[i])

    def test_message_based_start_follows_the_others(self):
        # f + 1 = 3 validators reach the task at 0; the others join on their INITs, long before 10
        s = make(2, n=7, m=20, r=5, f=0, c=0)
        s = replace(s, config=replace(s.config, f=2, start="message"), schedule=(0.0,) * 3 + (10.0,) * 4)
        report = run_event_task(s, random.Random(2))
        for i in range(7):
            self.assertEqual(len(report.times(i, "start")), 1)
            self.assertAlmostEqual(report.times(i, "start")[0], 0.02)   # 2f + 1 INITs by 0.02
            self.assertEqual(report.log.sent_bytes[i]["INIT"], 6 * header_bytes(RSA2048_PK))
            self.assertEqual(report.verdicts(i), (Verdict.CORRECT,) * 20)

    def test_a_late_validator_still_sends_its_commit_vote(self):
        # validator 3 decides every item at 1.01 on the others' Commit Votes, before its tau2 expires
        s = make(8, n=4, m=10, r=3, f=0, c=0)
        s = replace(s, config=replace(s.config, f=1), schedule=(0.0, 0.0, 0.0, 0.5))
        report = run_event_task(s, random.Random(8))
        self.assertAlmostEqual(report.times(3, "decide")[0], 1.01)
        self.assertEqual(report.times(3, "tally"), (1.5,))
        self.assertEqual(report.times(3, "complete"), (1.5,))
        self.assertGreater(report.log.sent_bytes[3]["CV"], 0)

    def test_messages_held_until_gst(self):
        s = make(3, network=NetworkConfig(latency=0.01, gst=5.0, pre_gst="hold"))
        report = run_event_task(s, random.Random(3))
        decided = [t for i in report.honest for t in report.times(i, "decide")]
        self.assertTrue(decided)
        self.assertGreaterEqual(min(decided), 5.0)
        for i in report.honest:   # tau2 expired at 1.0 with one Data Vote; the tally waits for n - f
            self.assertGreaterEqual(report.times(i, "tally")[0], 5.0)
        truths = item_truths(s.alloc, s.roles, s.states)
        counts = item_counts(truths, report.outcome())
        self.assertEqual((counts.conflicts, counts.bound_violations), (0, 0))

    def test_cpu_costs_delay_the_task(self):
        costs = CpuCosts(sign=1e-3, verify=1e-4, hash_byte=1e-9, hash_node=1e-7, entry=1e-9)
        s = make(4, f=0, c=0, costs=costs)
        report = run_event_task(s, random.Random(4))
        held = server_items(s.alloc)
        for i in report.honest:
            phase1 = local_check_cost(costs, held[i].bit_count(), 30, s.config.item_bytes)
            self.assertGreaterEqual(report.times(i, "tally")[0], phase1 + costs.sign + 1.0)
            # all 12 Data Votes are read; the task ends once q_c Commit Votes decide every item
            read = 12 + q_commit(13) - 1
            self.assertGreaterEqual(report.log.cpu_busy[i], phase1 + 2 * costs.sign + read * costs.verify)

    def test_commit_votes_after_tau3_are_ignored(self):
        s = make(6, network=NetworkConfig(latency=0.5))
        s = replace(s, config=replace(s.config, tau3=0.1))
        report = run_event_task(s, random.Random(6))
        for i in report.honest:
            self.assertIsNotNone(report.gamma(i))
            self.assertEqual(report.verdicts(i), (Verdict.INCONCLUSIVE,) * 30)
            self.assertEqual(len(report.times(i, "expire")), 1)
            self.assertAlmostEqual(report.times(i, "expire")[0], 1.1)

    def test_too_many_silent_validators_stall_the_tally(self):
        s = make(7, strategy="silent")          # 3 silent validators, but f = 1: n - f = 12 > 10 honest
        s = replace(s, config=replace(s.config, f=1))
        report = run_event_task(s, random.Random(7))
        for i in report.honest:
            self.assertIsNone(report.gamma(i))
            self.assertEqual(report.verdicts(i), (Verdict.INCONCLUSIVE,) * 30)


class EquivocationTest(unittest.TestCase):
    """The first valid Data Vote and Commit Vote of a sender count; a later conflicting one is rejected and logged."""

    def setUp(self):
        s = make(5, f=0, c=0)
        self.shared = make_shared(s.alloc, s.config, FREE)
        self.node = HonestValidator(self.shared)
        self.state = self.node.start(initial_node_state(self.shared, 0, 0), 0.0).state
        self.all_correct = CommitVote(self.shared.universe, 0)
        self.all_corrupted = CommitVote(0, self.shared.universe)

    def data_vote(self, sender: int, intact: bool = True) -> Message:
        held = self.shared.held[sender]
        return Message(DV, sender, 100, DataVote(held, 0) if intact else DataVote(0, held))

    def test_the_first_data_vote_is_kept_and_the_conflict_is_logged(self):
        first = self.data_vote(1)
        state = self.node.receive(self.state, first, 0.1).state
        self.assertEqual(self.node.receive(state, first, 0.15).effects, ())    # a copy is no conflict
        after = self.node.receive(state, self.data_vote(1, intact=False), 0.2)
        self.assertEqual(after.state, state)
        self.assertEqual(after.effects, (Note("equivocation", (DV, 1)),))

    def test_a_malformed_data_vote_is_not_the_first(self):
        malformed = Message(DV, 2, 100, DataVote(self.shared.held[1], 0))    # covers S_1, not S_2
        state = self.node.receive(self.state, malformed, 0.1).state
        self.assertIsNone(state.votes[2])
        valid = self.data_vote(2)
        self.assertEqual(self.node.receive(state, valid, 0.2).state.votes[2], valid.body)

    def test_the_tally_counts_the_first_data_vote_of_an_equivocator(self):
        """Exactly n - f Data Votes, the equivocator's included: without its first vote there is no tally."""
        n, f = self.shared.n, self.shared.config.f
        state = self.state
        for sender in range(1, n - f):
            state = self.node.receive(state, self.data_vote(sender), 0.1).state
        state = self.node.receive(state, self.data_vote(1, intact=False), 0.2).state
        votes = [DataVote(self.shared.held[k], 0) for k in range(n - f)]
        tallied = self.node.timer(state, TAU2, 1.0).state
        self.assertEqual(tallied.gamma, tally_votes(self.shared, votes))
        late = self.node.receive(tallied, self.data_vote(2, intact=False), 1.1)
        self.assertEqual(late.state, tallied)
        self.assertIn(Note("equivocation", (DV, 2)), late.effects)             # logged after the tally too

    def test_a_second_commit_vote_is_not_counted_and_the_data_vote_stays(self):
        state = self.node.receive(self.state, self.data_vote(1), 0.1).state
        state = self.node.receive(state, Message(CV, 1, 100, self.all_correct), 0.2).state
        self.assertEqual(self.node.receive(state, Message(CV, 1, 100, self.all_correct), 0.25).state, state)
        after = self.node.receive(state, Message(CV, 1, 100, self.all_corrupted), 0.3)
        self.assertEqual(after.state, state)
        self.assertEqual(after.effects, (Note("equivocation", (CV, 1)),))

    def test_the_first_data_vote_counts_after_two_commit_votes(self):
        state = self.node.receive(self.state, Message(CV, 1, 100, self.all_correct), 0.1).state
        state = self.node.receive(state, Message(CV, 1, 100, self.all_corrupted), 0.2).state
        vote = self.data_vote(1)
        self.assertEqual(self.node.receive(state, vote, 0.3).state.votes[1], vote.body)


if __name__ == "__main__":
    unittest.main()
