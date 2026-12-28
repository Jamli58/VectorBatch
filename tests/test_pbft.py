import random
import unittest
from collections import Counter
from dataclasses import replace

from vbsim.event.byzantine import Silent
from vbsim.event.consensus import Certificate, Vote, WireSizes, make_instance, make_proposal
from vbsim.event.cpu import CpuCosts
from vbsim.event.engine import Message, SetTimer, simulate
from vbsim.event.network import NetworkConfig
from vbsim.event.pbft import EQUIVOCATE, Decided, NewView, PbftReplica, PrePrepare, ViewChange, pbft_state
from vbsim.tally import q_commit

FREE = CpuCosts(0.0, 0.0, 0.0, 0.0, 0.0)
WIRE = WireSizes(header=100, signature=64, signer=2)
SYNC = NetworkConfig(latency=0.01)


def instance(n, broadcast=False, tau_collect=0.1, tau_view=1.0):
    f = (n - 1) // 3
    return make_instance(nodes=tuple(range(n)), quorum=q_commit(n), needed=n - f, tolerance=f,
                         tau_collect=tau_collect, tau_view=tau_view, wire=WIRE, costs=FREE,
                         input_size=lambda p, v: 1, input_valid=lambda p, v: v in (0, 1),
                         broadcast_inputs=broadcast)


def run(inst, special=None, network=SYNC, seed=1):
    honest = PbftReplica(inst)
    nodes = [(special or {}).get(p, honest) for p in range(inst.n)]
    states = [pbft_state(inst, p, p % 2) for p in range(inst.n)]
    return simulate(nodes, states, [0.0] * inst.n, network, random.Random(seed))


def kinds(log):
    total = Counter()
    for sent in log.sent_messages:
        total.update(sent)
    return dict(total)


def decide_times(log, p):
    return [r.time for r in log.records if r.node == p and r.key == "decide"]


X = make_proposal((0, 1, 2), (0, 1, 0))
Y = make_proposal((1, 2, 3), (1, 0, 1))


def sent(step, kind):
    return [e for e in step.effects if getattr(e, "message", None) and e.message.kind == kind]


def feed(node, state, messages, now=5.0):
    """Deliver (kind, sender, body) messages in order; return the step of the last one."""
    step = None
    for kind, sender, body in messages:
        step = node.receive(state, Message(kind, sender, 100, body), now)
        state = step.state
    return step


class NormalCaseTest(unittest.TestCase):
    def test_inputs_to_the_leader(self):
        log = run(instance(4))
        self.assertEqual(kinds(log), {"IN": 3, "PP": 3, "P": 9, "C": 12})   # (r - 1)(2r + 1) = 27
        for p in range(4):
            self.assertEqual(len(decide_times(log, p)), 1)
            self.assertAlmostEqual(decide_times(log, p)[0], 0.13)          # tau_collect + 3 delays
            self.assertEqual(log.states[p].decided.senders, (0, 1, 2, 3))
            self.assertEqual(log.states[p].decided.values, (0, 1, 0, 1))
        self.assertEqual(log.sent_bytes[0]["PP"], 3 * (100 + 8 + 4 * (100 + 1)))
        self.assertEqual(log.sent_bytes[1]["P"], 3 * (100 + 8 + 32))

    def test_broadcast_inputs(self):
        log = run(instance(4, broadcast=True))
        self.assertEqual(kinds(log), {"IN": 12, "PP": 3, "P": 9, "C": 12})  # 3n(n - 1) = 36

    def test_a_silent_backup(self):
        log = run(instance(4), {3: Silent()})
        for p in range(3):
            self.assertAlmostEqual(decide_times(log, p)[0], 0.13)
            self.assertEqual(log.states[p].decided.senders, (0, 1, 2))


class ViewChangeTest(unittest.TestCase):
    def test_a_silent_leader_is_replaced(self):
        log = run(instance(4), {0: Silent()})
        for p in (1, 2, 3):
            self.assertAlmostEqual(decide_times(log, p)[0], 1.23)   # timeout, 2 tau_collect, NV, P, C
            self.assertEqual(log.states[p].decided.senders, (1, 2, 3))
            self.assertEqual(log.states[p].view, 1)

    def test_with_broadcast_inputs_a_new_leader_does_not_wait_again(self):
        # every input has reached the leader of view 1 since the start
        log = run(instance(4, broadcast=True), {0: Silent()})
        for p in (1, 2, 3):
            self.assertAlmostEqual(decide_times(log, p)[0], 1.04)   # timeout, VC, NV, P, C
            self.assertEqual(log.states[p].decided.senders, (1, 2, 3))

    def test_a_value_prepared_before_the_view_change_is_kept(self):
        # the leader sends (0, 1, 2) to replica 1 and (0, 2, 3) to replicas 2 and 3, then stops:
        # (0, 2, 3) is prepared at 2 and 3 but not committed; the next leader must propose it again
        log = run(instance(4), {0: PbftReplica(instance(4), EQUIVOCATE)})
        for p in (1, 2, 3):
            self.assertEqual(log.states[p].decided.senders, (0, 2, 3))
            self.assertAlmostEqual(decide_times(log, p)[0], 1.04)

    def test_agreement_under_asynchrony(self):
        for seed in range(12):
            network = NetworkConfig(latency=0.01, jitter=0.02, gst=2.0, pre_gst="random", pre_gst_max=1.5)
            inst = instance(7, broadcast=seed % 2 == 0)
            special = {0: PbftReplica(inst, EQUIVOCATE), 1: Silent()}
            log = run(inst, special, network, seed)
            digests = {log.states[p].decided.digest for p in range(2, 7) if log.states[p].decided}
            self.assertEqual(len(digests), 1, f"seed {seed}")
            self.assertTrue(all(log.states[p].decided for p in range(2, 7)), f"seed {seed}")


class RuleTest(unittest.TestCase):
    def setUp(self):
        self.inst = instance(4)
        self.node = PbftReplica(self.inst)

    def test_the_new_leader_proposes_the_value_prepared_in_the_highest_view(self):
        state = self.node.timer(replace(pbft_state(self.inst, 2, 0), view=1, change_sent=1), "view:1", 5.0).state
        step = feed(self.node, state, [("VC", 0, ViewChange(2, Certificate(0, X.digest, (0, 1, 2)), X, 0)),
                                       ("VC", 3, ViewChange(2, Certificate(1, Y.digest, (1, 2, 3)), Y, 1))])
        [new_view] = sent(step, "NV")
        self.assertEqual(new_view.message.body.proposal, Y)

    def test_a_new_view_must_keep_the_value_prepared_in_the_highest_view(self):
        changes = ((0, ViewChange(2, Certificate(0, X.digest, (0, 1, 2)), X, 0)), (2, ViewChange(2, None, None, 0)),
                   (3, ViewChange(2, Certificate(1, Y.digest, (1, 2, 3)), Y, 1)))
        state = replace(pbft_state(self.inst, 1, 1), view=2, change_sent=2)
        self.assertEqual(sent(feed(self.node, state, [("NV", 2, NewView(2, changes, X))]), "P"), [])
        self.assertEqual(len(sent(feed(self.node, state, [("NV", 2, NewView(2, changes, Y))]), "P")), 1)

    def test_without_a_prepared_value_the_new_leader_waits_two_tau_collect_for_inputs(self):
        # replica 1 leads view 1: the view changes of 2 and 3 complete a quorum with its own, but
        # it proposes only 2 tau_collect after entering the view, with the input 0's view change carries
        step = self.node.timer(pbft_state(self.inst, 1, 1), "view:0", 1.0)
        self.assertIn(SetTimer("collect:1", 0.2), step.effects)
        quorum = feed(self.node, step.state, [("VC", 2, ViewChange(1, None, None, 0)),
                                              ("VC", 3, ViewChange(1, None, None, 1))])
        late = feed(self.node, quorum.state, [("VC", 0, ViewChange(1, None, None, 0))])
        self.assertEqual(sent(quorum, "NV") + sent(late, "NV"), [])
        [new_view] = sent(self.node.timer(late.state, "collect:1", 1.2), "NV")
        proposal = new_view.message.body.proposal
        self.assertEqual((proposal.senders, proposal.values), ((0, 1, 2, 3), (0, 1, 0, 1)))
        self.assertEqual(tuple(pos for pos, _ in new_view.message.body.changes), (1, 2, 3))

    def test_f_plus_one_view_changes_make_a_replica_join(self):
        first = feed(self.node, pbft_state(self.inst, 3, 1), [("VC", 1, ViewChange(1, None, None, 1))])
        self.assertEqual(sent(first, "VC"), [])
        second = feed(self.node, first.state, [("VC", 2, ViewChange(1, None, None, 0))])
        self.assertEqual((len(sent(second, "VC")), second.state.view), (1, 1))

    def test_votes_for_a_later_view_wait_for_its_new_view(self):
        changes = tuple((p, ViewChange(1, None, None, p % 2)) for p in (1, 2, 3))
        step = feed(self.node, pbft_state(self.inst, 3, 1),
                    [("P", 2, Vote(1, Y.digest)), ("NV", 1, NewView(1, changes, Y))])
        self.assertEqual(len(sent(step, "C")), 1)
        self.assertEqual(step.state.prepared, Certificate(1, Y.digest, (1, 2, 3)))

    def test_votes_from_an_earlier_view_do_not_count(self):
        changes = tuple((p, ViewChange(1, None, None, p % 2)) for p in (1, 2, 3))
        state = feed(self.node, pbft_state(self.inst, 3, 1), [("NV", 1, NewView(1, changes, Y))]).state
        self.assertEqual(sent(feed(self.node, state, [("P", 2, Vote(0, Y.digest))]), "C"), [])

    def test_a_backup_accepts_one_pre_prepare_per_view(self):
        step = feed(self.node, pbft_state(self.inst, 3, 1), [("PP", 0, PrePrepare(0, X))])
        self.assertEqual(len(sent(step, "P")), 1)
        self.assertEqual(sent(feed(self.node, step.state, [("PP", 0, PrePrepare(0, Y))]), "P"), [])

    def test_a_decided_replica_answers_a_view_change_once(self):
        cert = Certificate(0, Y.digest, (1, 2, 3))
        state = replace(pbft_state(self.inst, 3, 1), decided=Y, decided_cert=cert)
        step = feed(self.node, state, [("VC", 1, ViewChange(1, None, None, 1))])
        [answer] = sent(step, "DECIDED")
        self.assertEqual((answer.message.body, answer.to), (Decided(cert, Y), (1,)))
        self.assertEqual(sent(feed(self.node, step.state, [("VC", 1, ViewChange(2, None, None, 1))]), "DECIDED"), [])

    def test_a_decision_proof_needs_a_quorum_certificate(self):
        state = pbft_state(self.inst, 3, 1)
        short = feed(self.node, state, [("DECIDED", 1, Decided(Certificate(0, Y.digest, (1, 2)), Y))])
        self.assertIsNone(short.state.decided)
        full = feed(self.node, state, [("DECIDED", 1, Decided(Certificate(0, Y.digest, (0, 1, 2)), Y))])
        self.assertEqual(full.state.decided, Y)

    def test_view_timeouts_double(self):
        log = run(instance(7), {0: Silent(), 1: Silent()})
        for p in range(2, 7):
            self.assertAlmostEqual(decide_times(log, p)[0], 3.23)   # views 0 and 1 end after 1 s and 2 s

    def test_a_later_view_collects_inputs_for_twice_tau_collect(self):
        self.assertEqual([instance(4).collect_window(view) for view in range(3)], [0.1, 0.2, 0.2])


class ProposalTest(unittest.TestCase):
    def test_digest_depends_on_content(self):
        self.assertEqual(make_proposal((0, 1), (1, 0)).digest, make_proposal((0, 1), (1, 0)).digest)
        self.assertNotEqual(make_proposal((0, 1), (1, 0)).digest, make_proposal((0, 2), (1, 0)).digest)
        with self.assertRaises(ValueError):
            make_proposal((1, 0), (1, 0))   # senders must increase

    def test_instance_validation(self):
        with self.assertRaises(ValueError):
            make_instance(nodes=(0, 1, 2, 3), quorum=5, needed=3, tolerance=1, tau_collect=0.1, tau_view=1.0,
                          wire=WIRE, costs=FREE, input_size=lambda p, v: 1, input_valid=lambda p, v: True)


if __name__ == "__main__":
    unittest.main()
