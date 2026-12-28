import random
import unittest
from collections import Counter
from dataclasses import replace

from tests.test_pbft import SYNC, X, Y, feed, instance, sent
from vbsim.event.byzantine import Silent
from vbsim.event.consensus import Certificate, make_proposal
from vbsim.event.engine import Message, SetTimer, simulate
from vbsim.event.hotstuff import (COMMIT, DECIDE, EQUIVOCATE, NEWVIEW, PRECOMMIT, PROPOSE, VOTE1, VOTE2, VOTE3,
                                  HotStuffReplica, NewView, Phase, Propose, hotstuff_state)
from vbsim.event.network import NetworkConfig


def run(inst, special=None, network=SYNC, seed=1):
    honest = HotStuffReplica(inst)
    nodes = [(special or {}).get(p, honest) for p in range(inst.n)]
    states = [hotstuff_state(inst, p, p % 2) for p in range(inst.n)]
    return simulate(nodes, states, [0.0] * inst.n, network, random.Random(seed))


def kinds(log):
    total = Counter()
    for sent in log.sent_messages:
        total.update(sent)
    return dict(total)


def decide_time(log, p):
    [time] = [r.time for r in log.records if r.node == p and r.key == "decide"]
    return time


class NormalCaseTest(unittest.TestCase):
    def test_seven_message_delays_after_the_proposal(self):
        log = run(instance(4))
        self.assertEqual(kinds(log), {"IN": 3, "PROPOSE": 3, "VOTE1": 3, "PRECOMMIT": 3, "VOTE2": 3,
                                      "COMMIT": 3, "VOTE3": 3, "DECIDE": 3})
        self.assertAlmostEqual(decide_time(log, 0), 0.16)   # the leader decides on the commit QC
        for p in (1, 2, 3):
            self.assertAlmostEqual(decide_time(log, p), 0.17)
            self.assertEqual(log.states[p].decided.senders, (0, 1, 2, 3))
        qc = 8 + 32 + 3 * (64 + 2)
        self.assertEqual(log.sent_bytes[0]["PRECOMMIT"], 3 * (100 + qc))
        self.assertEqual(log.sent_bytes[1]["VOTE1"], 100 + 8 + 32)

    def test_broadcast_inputs(self):
        log = run(instance(4, broadcast=True))
        self.assertEqual(sum(kinds(log).values()), 4 * 3 + 7 * 3)


class ViewChangeTest(unittest.TestCase):
    def test_a_silent_leader_is_replaced(self):
        log = run(instance(4), {0: Silent()})
        self.assertAlmostEqual(decide_time(log, 1), 1.26)   # timeout, 2 tau_collect, six message delays
        for p in (2, 3):
            self.assertAlmostEqual(decide_time(log, p), 1.27)
            self.assertEqual(log.states[p].decided.senders, (1, 2, 3))

    def test_with_broadcast_inputs_a_new_leader_does_not_wait_again(self):
        log = run(instance(4, broadcast=True), {0: Silent()})
        self.assertAlmostEqual(decide_time(log, 1), 1.07)   # timeout, NEWVIEW, six message delays
        for p in (2, 3):
            self.assertAlmostEqual(decide_time(log, p), 1.08)
            self.assertEqual(log.states[p].decided.senders, (1, 2, 3))

    def test_a_locked_replica_votes_only_for_safe_proposals(self):
        inst = instance(4)
        node = HotStuffReplica(inst)
        x, y = make_proposal((0, 1, 2), (0, 1, 0)), make_proposal((1, 2, 3), (1, 0, 1))
        state = replace(hotstuff_state(inst, 3, 1), view=2, locked=Certificate(0, x.digest, (0, 1, 2)))

        def votes(proposal, justify):
            step = node.receive(state, Message(PROPOSE, 2, 1000, Propose(2, proposal, justify)), 3.0)
            return [e for e in step.effects if getattr(e, "message", None) and e.message.kind == VOTE1]

        self.assertEqual(votes(y, Certificate(0, y.digest, (0, 1, 2))), [])     # conflicts with the lock
        self.assertEqual(len(votes(y, Certificate(1, y.digest, (0, 1, 2)))), 1)  # newer QC than the lock
        self.assertEqual(len(votes(x, None)), 1)                                 # the locked value itself

    def test_a_proposal_must_be_the_value_of_its_justify(self):
        inst = instance(4)
        node = HotStuffReplica(inst)
        x, y = make_proposal((0, 1, 2), (0, 1, 0)), make_proposal((1, 2, 3), (1, 0, 1))
        state = replace(hotstuff_state(inst, 3, 1), view=2, locked=Certificate(0, x.digest, (0, 1, 2)))
        newer_qc_for_x = Certificate(1, x.digest, (0, 1, 2), VOTE1)
        step = node.receive(state, Message(PROPOSE, 2, 1000, Propose(2, y, newer_qc_for_x)), 3.0)
        self.assertEqual([e for e in step.effects if getattr(e, "message", None)], [])

    def test_a_rejected_proposal_is_kept_for_the_next_view(self):
        inst = instance(4)
        node = HotStuffReplica(inst)
        x, y = make_proposal((0, 1, 2), (0, 1, 0)), make_proposal((1, 2, 3), (1, 0, 1))
        state = replace(hotstuff_state(inst, 3, 1), view=1, locked=Certificate(0, x.digest, (0, 1, 2)))
        state = node.receive(state, Message(PROPOSE, 1, 1000, Propose(1, y, None)), 2.0).state   # unsafe: no vote
        qc = Certificate(1, y.digest, (0, 1, 2), VOTE1)
        state = node.receive(state, Message(PRECOMMIT, 1, 500, Phase(1, qc)), 2.1).state
        step = node.timer(state, "view:1", 3.0)
        [body] = [e.message.body for e in step.effects if getattr(e, "message", None) and e.message.kind == NEWVIEW]
        self.assertEqual((body.qc, body.proposal), (qc, y))

    def test_the_highest_qc_is_proposed_again(self):
        inst = instance(4)
        node = HotStuffReplica(inst)
        x, y = make_proposal((0, 1, 2), (0, 1, 0)), make_proposal((1, 2, 3), (1, 0, 1))
        state = node.timer(hotstuff_state(inst, 1, 1), "view:0", 1.0).state   # replica 1 leads view 1
        qc = Certificate(0, x.digest, (0, 1, 2))
        for sender, body in ((2, NewView(1, qc, x, 0)), (3, NewView(1, None, None, 1))):
            step = node.receive(state, Message("NEWVIEW", sender, 500, body), 1.01)
            state = step.state
        proposals = [e.message.body for e in step.effects if getattr(e, "message", None)
                     and e.message.kind == PROPOSE]
        self.assertTrue(proposals, "the leader of view 1 should propose after n - f NEWVIEW messages")
        self.assertEqual(proposals[0].proposal.digest, x.digest)
        self.assertEqual(proposals[0].justify, qc)
        self.assertNotEqual(x.digest, y.digest)

    def test_agreement_under_asynchrony(self):
        for seed in range(12):
            network = NetworkConfig(latency=0.01, jitter=0.02, gst=2.0, pre_gst="random", pre_gst_max=1.5)
            inst = instance(7, broadcast=seed % 2 == 0)
            log = run(inst, {0: HotStuffReplica(inst, EQUIVOCATE), 1: Silent()}, network, seed)
            digests = {log.states[p].decided.digest for p in range(2, 7) if log.states[p].decided}
            self.assertEqual(len(digests), 1, f"seed {seed}")
            self.assertTrue(all(log.states[p].decided for p in range(2, 7)), f"seed {seed}")



class RuleTest(unittest.TestCase):
    def setUp(self):
        self.inst = instance(4)
        self.node = HotStuffReplica(self.inst)

    def test_a_commit_message_locks_the_replica(self):
        qc = Certificate(0, X.digest, (0, 1, 2), VOTE2)
        step = feed(self.node, hotstuff_state(self.inst, 3, 1), [(COMMIT, 0, Phase(0, qc))])
        self.assertEqual((step.state.locked, len(sent(step, VOTE3))), (qc, 1))
        self.assertEqual(sent(feed(self.node, step.state, [(PROPOSE, 1, Propose(1, Y, None))]), VOTE1), [])

    def test_a_phase_message_must_carry_the_qc_of_the_previous_phase(self):
        qc = Certificate(0, X.digest, (0, 1, 2), VOTE1)
        step = feed(self.node, hotstuff_state(self.inst, 3, 1), [(COMMIT, 0, Phase(0, qc))])
        self.assertEqual((step.state.locked, sent(step, VOTE3)), (None, []))

    def test_a_decision_needs_a_commit_qc_with_a_quorum(self):
        state = hotstuff_state(self.inst, 3, 1)
        for qc in (Certificate(0, X.digest, (0, 1, 2), VOTE2), Certificate(0, X.digest, (0, 1), VOTE3)):
            self.assertIsNone(feed(self.node, state, [(DECIDE, 0, Phase(0, qc, X))]).state.decided)
        qc = Certificate(0, X.digest, (0, 1, 2), VOTE3)
        self.assertEqual(feed(self.node, state, [(DECIDE, 0, Phase(0, qc, X))]).state.decided, X)

    def test_the_highest_of_several_qcs_is_proposed(self):
        state = self.node.timer(replace(hotstuff_state(self.inst, 2, 0), view=1), "view:1", 5.0).state
        x_qc, y_qc = Certificate(0, X.digest, (0, 1, 2), VOTE1), Certificate(1, Y.digest, (1, 2, 3), VOTE1)
        step = feed(self.node, state, [(NEWVIEW, 0, NewView(2, x_qc, X, 0)), (NEWVIEW, 3, NewView(2, y_qc, Y, 1))])
        [proposal] = sent(step, PROPOSE)
        self.assertEqual((proposal.message.body.proposal, proposal.message.body.justify), (Y, y_qc))

    def test_a_decided_leader_answers_each_new_view_once(self):
        qc = Certificate(0, X.digest, (0, 1, 2), VOTE3)
        state = replace(hotstuff_state(self.inst, 1, 1), decided=X, decided_qc=qc)
        step = feed(self.node, state, [(NEWVIEW, 2, NewView(1, None, None, 0))])
        [answer] = sent(step, DECIDE)
        self.assertEqual((answer.message.body, answer.to), (Phase(0, qc, X), (2,)))
        self.assertEqual(sent(feed(self.node, step.state, [(NEWVIEW, 2, NewView(1, None, None, 0))]), DECIDE), [])

    def test_without_a_qc_the_new_leader_waits_two_tau_collect_for_inputs(self):
        step = self.node.timer(hotstuff_state(self.inst, 1, 1), "view:0", 1.0)
        self.assertIn(SetTimer("collect:1", 0.2), step.effects)
        quorum = feed(self.node, step.state, [(NEWVIEW, 2, NewView(1, None, None, 0)),
                                              (NEWVIEW, 3, NewView(1, None, None, 1))])
        late = feed(self.node, quorum.state, [(NEWVIEW, 0, NewView(1, None, None, 0))])
        self.assertEqual(sent(quorum, PROPOSE) + sent(late, PROPOSE), [])
        [proposal] = sent(self.node.timer(late.state, "collect:1", 1.2), PROPOSE)
        body = proposal.message.body
        self.assertEqual((body.proposal.senders, body.proposal.values, body.justify),
                         ((0, 1, 2, 3), (0, 1, 0, 1), None))

    def test_a_leader_enters_a_later_view_only_on_quorum_new_views(self):
        step = feed(self.node, hotstuff_state(self.inst, 2, 0), [(NEWVIEW, 3, NewView(2, None, None, 1))])
        self.assertEqual(step.state.view, 0)

    def test_a_proposal_for_an_earlier_view_is_ignored(self):
        state = replace(hotstuff_state(self.inst, 3, 1), view=1)
        self.assertEqual(sent(feed(self.node, state, [(PROPOSE, 0, Propose(0, X, None))]), VOTE1), [])

    def test_one_vote_per_view(self):
        step = feed(self.node, hotstuff_state(self.inst, 3, 1), [(PROPOSE, 0, Propose(0, X, None))])
        self.assertEqual(len(sent(step, VOTE1)), 1)
        self.assertEqual(sent(feed(self.node, step.state, [(PROPOSE, 0, Propose(0, Y, None))]), VOTE1), [])

    def test_view_timeouts_double(self):
        log = run(instance(7), {0: Silent(), 1: Silent()})
        self.assertAlmostEqual(decide_time(log, 2), 3.26)   # views 0 and 1 end after 1 s and 2 s
        for p in range(3, 7):
            self.assertAlmostEqual(decide_time(log, p), 3.27)


if __name__ == "__main__":
    unittest.main()
