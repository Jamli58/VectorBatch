import unittest
from dataclasses import replace

from vbsim.encoding import RSA2048_PK
from vbsim.event.consensus import wire_for
from vbsim.event.cpu import CpuCosts
from vbsim.event.dagcore import Dag, add, make_vertex
from vbsim.event.dagnode import DagNode
from vbsim.event.dagplan import EQUIVOCATE, Plan
from vbsim.event.dagstate import DagConfig, candidates, dag_state
from vbsim.event.dagwire import ACK, CERT, FETCH, HDR, SUPPLY, Ack, Cert, Fetch, cert_bytes, hdr_bytes
from vbsim.event.engine import Message, Note, Send, SetTimer

COSTS = CpuCosts(sign=1.0, verify=0.1, hash_byte=0.0, hash_node=0.0)
CONFIG = DagConfig(4, 3, 3, 1.0, wire_for(RSA2048_PK), COSTS, block_size=lambda p, v: 10,
                   block_valid=lambda p, v: isinstance(v, str))
NODE = DagNode(CONFIG)


def msg(kind, sender, body):
    return Message(kind, sender, 0, body)


def sends(step, kind=None):
    return [(e.message.kind, e.message.body, e.to) for e in step.effects
            if isinstance(e, Send) and (kind is None or e.message.kind == kind)]


def timers(step):
    return [(e.name, e.delay) for e in step.effects if isinstance(e, SetTimer)]


def notes(step, key):
    return [e.value for e in step.effects if isinstance(e, Note) and e.key == key]


def feed(state, *messages):
    for message in messages:
        state = NODE.receive(state, message, 0.0).state
    return state


def dag_with(*vertices):
    dag = Dag(4)
    for v in vertices:
        dag = add(dag, v)
    return dag


def deliver(state, v, node=NODE):
    """Receives v from its source, then its certificate; returns the step of the certificate."""
    held = node.receive(state, msg(HDR, v.source, v), 0.0).state
    return node.receive(held, msg(CERT, v.source, Cert(v.round, v.source, v.digest, (0, 1, 2))), 0.0)


def hdr_rounds(step):
    return [v.round for _, v, _ in sends(step, HDR)]


ROUND_1 = tuple(make_vertex(1, s, block=f"v{s}") for s in range(4))


class AcknowledgeTest(unittest.TestCase):
    def test_a_round_1_vertex_is_acknowledged_at_once_and_a_second_version_never(self):
        v, twin = make_vertex(1, 0, block="a"), make_vertex(1, 0, block="b")
        step = NODE.receive(dag_state(4, 3, "d"), msg(HDR, 0, v), 0.0)
        self.assertEqual(sends(step), [(ACK, Ack(1, 0, v.digest), (0,))])
        self.assertAlmostEqual(step.cost, 1.1)                       # check the HDR, sign the ACK
        again = NODE.receive(step.state, msg(HDR, 0, twin), 0.0)
        self.assertEqual(sends(again), [])
        self.assertEqual(again.state.holding(1, 0), v)

    def test_an_acknowledgement_waits_for_the_certificates_of_the_edges(self):
        state = feed(dag_state(4, 3, "d"), *(msg(HDR, s, make_vertex(1, s, block=f"v{s}")) for s in range(3)))
        late = make_vertex(2, 1, 0b0111)
        step = NODE.receive(state, msg(HDR, 1, late), 0.0)
        self.assertEqual(sends(step), [])
        state = feed(step.state, msg(CERT, 0, Cert(1, 0, state.holding(1, 0).digest, (0, 1, 2))),
                     msg(CERT, 1, Cert(1, 1, state.holding(1, 1).digest, (0, 1, 2))))
        step = NODE.receive(state, msg(CERT, 2, Cert(1, 2, state.holding(1, 2).digest, (0, 1, 3))), 0.0)
        self.assertEqual(sends(step, ACK), [(ACK, Ack(2, 1, late.digest), (1,))])
        self.assertAlmostEqual(step.cost, 0.1 * 4 + 1.0)             # the CERT and its 3 signatures; the ACK

    def test_invalid_vertices_are_noted_and_dropped(self):
        state = dag_state(4, 3, "d")
        for sender, v in ((1, make_vertex(1, 0, block="a")),         # not from its source
                          (0, make_vertex(1, 0, block=None)),        # no valid Data Vote
                          (0, make_vertex(2, 0, 0b0011))):           # fewer than q strong edges
            step = NODE.receive(state, msg(HDR, sender, v), 0.0)
            self.assertEqual(notes(step, "invalid"), [(HDR, sender)])
            self.assertIsNone(step.state.holding(v.round, v.source))


class SizeTest(unittest.TestCase):
    def test_an_hdr_carries_a_digest_per_strong_and_weak_edge(self):
        wire = CONFIG.wire
        v = make_vertex(4, 0, 0b0111, (0b1000, 0))
        self.assertEqual(hdr_bytes(wire, v, 10), wire.header + wire.instance + wire.view + 4 * wire.digest + 10)


class CertifyTest(unittest.TestCase):
    def test_the_source_certifies_on_q_acknowledgements_its_own_included(self):
        entered = NODE.start(dag_state(4, 3, "d"), 0.0)
        own = entered.state.own[0]
        self.assertEqual(sends(entered), [(HDR, own, (0, 1, 2))])
        self.assertEqual(timers(entered), [("round:1", 1.0)])
        state = feed(entered.state, msg(ACK, 0, Ack(1, 3, own.digest)))
        step = NODE.receive(state, msg(ACK, 2, Ack(1, 3, own.digest)), 0.0)
        cert = Cert(1, 3, own.digest, (0, 2, 3))
        self.assertEqual(sends(step), [(CERT, cert, (0, 1, 2))])
        self.assertEqual(step.state.dag.get(1, 3), own)
        sizes = [e.message.size for e in step.effects if isinstance(e, Send)]
        self.assertEqual(sizes, [cert_bytes(CONFIG.wire, 3)])
        self.assertEqual(sends(NODE.receive(step.state, msg(ACK, 1, Ack(1, 3, own.digest)), 0.0)), [])


class PullTest(unittest.TestCase):
    def setUp(self):
        self.a, self.b = make_vertex(1, 0, block="a"), make_vertex(1, 0, block="b")
        self.cert = Cert(1, 0, self.a.digest, (0, 1, 2))

    def test_another_version_is_pulled_from_the_source_then_from_the_other_signers(self):
        state = feed(dag_state(4, 3, "d"), msg(HDR, 0, self.b))
        step = NODE.receive(state, msg(CERT, 0, self.cert), 0.0)
        self.assertEqual(sends(step), [(FETCH, Fetch(1, 0, self.a.digest), (0,))])
        self.assertEqual(timers(step), [("pull:1:0:1", 1.0)])
        retry = NODE.timer(step.state, "pull:1:0:1", 1.0)
        self.assertEqual(sends(retry), [(FETCH, Fetch(1, 0, self.a.digest), (1,))])
        self.assertEqual(timers(retry), [("pull:1:0:2", 1.0)])
        supplied = NODE.receive(retry.state, msg(SUPPLY, 1, self.a), 1.0)
        self.assertEqual(supplied.state.dag.get(1, 0), self.a)
        self.assertAlmostEqual(supplied.cost, 0.1)                   # the source's signature only
        self.assertEqual(sends(NODE.timer(supplied.state, "pull:1:0:2", 2.0)), [])

    def test_a_certificate_before_its_vertex_waits_a_round_timer_before_pulling(self):
        step = NODE.receive(dag_state(4, 3, "d"), msg(CERT, 0, self.cert), 0.0)
        self.assertEqual(sends(step), [])
        self.assertEqual(timers(step), [("pull:1:0:0", 1.0)])
        late = NODE.receive(step.state, msg(HDR, 0, self.a), 0.5)
        self.assertEqual(late.state.dag.get(1, 0), self.a)
        self.assertEqual(sends(NODE.timer(late.state, "pull:1:0:0", 1.0)), [])
        self.assertEqual(sends(NODE.timer(step.state, "pull:1:0:0", 1.0)), [(FETCH, Fetch(1, 0, self.a.digest), (0,))])

    def test_a_vertex_is_supplied_only_in_the_version_asked_for(self):
        state = feed(dag_state(4, 3, "d"), msg(HDR, 0, self.a))
        step = NODE.receive(state, msg(FETCH, 1, Fetch(1, 0, self.a.digest)), 0.0)
        self.assertEqual(sends(step), [(SUPPLY, self.a, (1,))])
        self.assertAlmostEqual(step.cost, 0.1)                       # a forward: nothing to sign
        self.assertEqual(sends(NODE.receive(state, msg(FETCH, 1, Fetch(1, 0, self.b.digest)), 0.0)), [])
        stray = NODE.receive(state, msg(SUPPLY, 1, self.b), 0.0)     # no certificate for it
        self.assertEqual(stray.state.holding(1, 0), self.a)
        certified = feed(state, msg(CERT, 0, self.cert))
        stray = NODE.receive(certified, msg(SUPPLY, 1, self.b), 0.0)  # a certificate for another version
        self.assertEqual(stray.state.holding(1, 0), self.a)

    def test_a_version_that_the_certificate_does_not_name_never_enters_the_dag(self):
        step = NODE.receive(dag_state(4, 3, "d"), msg(CERT, 0, self.cert), 0.0)
        other = NODE.receive(step.state, msg(HDR, 0, self.b), 0.5)
        self.assertIsNone(other.state.dag.get(1, 0))
        self.assertEqual(sends(NODE.timer(other.state, "pull:1:0:0", 1.0)), [(FETCH, Fetch(1, 0, self.a.digest), (0,))])

    def test_the_source_is_asked_first_whatever_the_order_of_the_signers(self):
        cert = Cert(1, 2, self.a.digest, (0, 1, 2))
        self.assertEqual(candidates(cert, 3), (2, 0, 1))
        self.assertEqual(candidates(cert, 0), (2, 1))                # never the asker itself


class RoundTest(unittest.TestCase):
    def test_phase_1_comes_before_the_round_1_vertex(self):
        step = NODE.start(dag_state(4, 3, "d", setup_cost=2.0), 0.0)
        self.assertAlmostEqual(step.cost, 2.0 + 1.0)                 # the local check, then the HDR's signature
        self.assertEqual(hdr_rounds(step), [1])

    def test_a_late_validator_sends_its_data_vote_in_round_1_then_jumps_to_the_latest_round(self):
        late = dag_with(*(make_vertex(r, s, 0 if r == 1 else 0b1101, block=f"v{s}" if r == 1 else None)
                          for r in (1, 2, 3) for s in (0, 2, 3)))
        step = NODE.start(replace(dag_state(4, 1, "d"), dag=late), 0.0)
        self.assertEqual(hdr_rounds(step), [1, 3, 4])                # nothing for round 2
        self.assertEqual(notes(step, "round"), [1, 3, 4])

    def test_in_an_even_round_a_validator_waits_for_q_votes_for_the_last_leader_or_its_timer(self):
        dag = dag_with(*ROUND_1, make_vertex(2, 1, 0b1111), make_vertex(2, 2, 0b0111))   # one vote for (1, 3)
        step = deliver(replace(dag_state(4, 0, "d"), round=2, dag=dag), make_vertex(2, 3, 0b0111))
        self.assertEqual(step.state.dag.mask(2), 0b1110)
        self.assertEqual(hdr_rounds(step), [])
        self.assertEqual(hdr_rounds(NODE.timer(step.state, "round:2", 1.0)), [3])

    def test_an_equivocating_leader_falls_silent_after_its_two_versions(self):
        step = NODE.start(dag_state(4, 3, "d", Plan(fault=EQUIVOCATE)), 0.0)    # validator 3 leads round 1
        self.assertEqual([to for _, _, to in sends(step, HDR)], [(0,), (1, 2)])
        self.assertTrue(step.state.mute)
        self.assertEqual(NODE.receive(step.state, msg(HDR, 0, ROUND_1[0]), 0.0).cost, 0.0)

    def test_a_decided_or_silent_validator_creates_no_vertex(self):
        state = NODE.start(dag_state(4, 3, "d"), 0.0).state
        self.assertEqual(timers(NODE.timer(replace(state, decided=object()), "round:1", 1.0)), [])
        self.assertEqual(NODE.receive(replace(state, mute=True), msg(HDR, 0, make_vertex(1, 0, block="a")), 0.0).cost,
                         0.0)


class DecideTest(unittest.TestCase):
    DAG = dag_with(*(v for v in ROUND_1 if v.source != 1),
                   *(make_vertex(r, s, 0b1101) for r in (2, 3) for s in (0, 2, 3)),
                   make_vertex(4, 2, 0b1101))                        # one vote for the round-3 leader, (3, 0)

    def test_f_plus_1_votes_commit_a_leader_and_needed_data_votes_decide(self):
        step = deliver(replace(dag_state(4, 1, "d"), dag=self.DAG), make_vertex(4, 3, 0b1101))
        self.assertEqual(step.state.order.committed, 3)
        self.assertEqual(step.state.order.cuts, (1, 7))              # (1, 3), then (3, 0): three Data Votes
        self.assertEqual(len(notes(step, "decide")), 1)
        self.assertEqual(step.state.decided.senders, (0, 2, 3))

    def test_fewer_data_votes_than_needed_decide_nothing(self):
        strict = DagNode(replace(CONFIG, needed=4))
        step = deliver(replace(dag_state(4, 1, "d"), dag=self.DAG), make_vertex(4, 3, 0b1101), strict)
        self.assertEqual(step.state.order.committed, 3)
        self.assertEqual(notes(step, "decide"), [])
        self.assertIsNone(step.state.decided)


if __name__ == "__main__":
    unittest.main()
