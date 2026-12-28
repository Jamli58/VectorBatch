import random
import unittest
from dataclasses import astuple, replace

from tests.test_edgebatch import SIX, bad
from vbsim.allocation import Allocation, server_items
from vbsim.bits import mask_of
from vbsim.edgebatch.params import EdgeParams
from vbsim.edgebatch.task import Adversary, initial_state, make_proofs, run_task
from vbsim.encoding import INDEX_BYTES, RSA2048_PK, header_bytes
from vbsim.event.cpu import CpuCosts
from vbsim.event.edgeflow import EdgeTiming, Fields, measure_csa, run_edge_task, set_bytes
from vbsim.event.network import NetworkConfig
from vbsim.replicas import ReplicaStates

PARAMS = EdgeParams()
COSTS = CpuCosts(sign=0.0, verify=0.0, hash_byte=1e-9, hash_node=0.0, entry=0.0)
TIMING = EdgeTiming(tx=0.5, csa=0.2, item_bytes=1_000_000)   # hashing an item takes 1 ms
SYNC = NetworkConfig(latency=0.01)
CLEAN = ReplicaStates((0,) * 6)
H = header_bytes(RSA2048_PK)
HELD = server_items(SIX)
# Initiator 0 holds items 0-3. The combinations are (3,), (1, 2), (4, 5); server 3 proves all four
# items, servers 1 and 2 two each, servers 4 and 5 two each.
HONEST_END = 0.01 + 0.5 + 0.03 + 0.2 + 0.01 + 0.5 + 0.01 + 0.004 + 0.01 + 0.5
NEXT_ROUND = 0.01 + 0.002 + 0.01 + 0.5     # ASK, two items hashed, RES, confirmation


def run(initiator=0, states=CLEAN, adversary=Adversary(), seed=1, timing=TIMING, costs=COSTS):
    rng = random.Random(seed)
    proofs = make_proofs(rng, SIX, states, PARAMS.rho)
    return run_edge_task(rng, HELD, proofs, initial_state(HELD, PARAMS), initiator, adversary, PARAMS,
                         timing, SYNC, costs)


def vote_level(initiator=0, states=CLEAN, adversary=Adversary(), seed=1):
    rng = random.Random(seed)
    proofs = make_proofs(rng, SIX, states, PARAMS.rho)
    return run_task(rng, HELD, proofs, initial_state(HELD, PARAMS), initiator, adversary, PARAMS)


def items(mask):
    return set_bytes(mask.bit_count(), 6)


class TimelineTest(unittest.TestCase):
    def test_an_honest_task(self):
        report, _ = run()
        self.assertEqual((report.task.verdict, report.task.matched), ("intact", 0))
        # REQ, confirmation, INV, ANS, CANDS, CSA, RESULT, confirmation, ASK, hashing of four
        # items (the initiator and server 3 in parallel), RES, confirmation
        self.assertAlmostEqual(report.end, HONEST_END)

    def test_the_outcome_is_the_ports(self):
        for adversary in (Adversary(), Adversary(mask_of((3,)), "disrupt"), Adversary(mask_of((4,)), "collude")):
            for states in (CLEAN, bad(6, {1: 0b000001}), bad(6, {2: 0b001000})):
                task, state = vote_level(states=states, adversary=adversary)
                report, next_state = run(states=states, adversary=adversary)
                self.assertEqual(report.task, task)
                self.assertEqual(next_state, state)

    def test_the_port_draws_from_the_callers_generator(self):
        adversary = Adversary(mask_of((3,)), "disrupt")    # the port draws the disrupting proof;
        reference = random.Random(1)                        # fixed link delays draw nothing more
        proofs = make_proofs(reference, SIX, CLEAN, PARAMS.rho)
        run_task(reference, HELD, proofs, initial_state(HELD, PARAMS), 0, adversary, PARAMS)
        rng = random.Random(1)
        proofs = make_proofs(rng, SIX, CLEAN, PARAMS.rho)
        run_edge_task(rng, HELD, proofs, initial_state(HELD, PARAMS), 0, adversary, PARAMS, TIMING, SYNC, COSTS)
        self.assertEqual(rng.getstate(), reference.getstate())

    def test_a_mismatch_tries_the_next_combination(self):
        report, _ = run(adversary=Adversary(mask_of((3,)), "disrupt"))
        self.assertEqual(report.task.matched, 1)
        self.assertAlmostEqual(report.end, HONEST_END + NEXT_ROUND)
        self.assertEqual((report.log.sent_messages[6]["ASK"], report.log.sent_messages[6]["ASKI"]), (3, 1))

    def test_a_corrupted_initiator_fails_every_combination(self):
        report, _ = run(states=bad(6, {1: 0b000001}))
        self.assertEqual((report.task.verdict, report.task.counts.tried), ("corrupt", 3))
        self.assertAlmostEqual(report.end, HONEST_END + 2 * NEXT_ROUND)
        self.assertEqual(report.log.sent_messages[0], {"REQ": 1, "RESI": 1})   # the initiator proves once

    def test_a_combination_waits_for_its_slowest_member(self):
        # server 1 disrupts at once in combination (1, 2); server 2 still hashes its two items
        report, _ = run(adversary=Adversary(mask_of((1, 3)), "disrupt"))
        self.assertEqual(report.task.matched, 2)
        self.assertAlmostEqual(report.end, HONEST_END + 2 * NEXT_ROUND)

    def test_no_combination_leaves_the_task_unverified(self):
        report, _ = run(initiator=1)                 # item 4 has no other holder
        self.assertEqual(report.task.verdict, "unverified")
        self.assertAlmostEqual(report.end, 0.01 + 0.5 + 0.03 + 0.2 + 0.01 + 0.5)
        self.assertNotIn("ASK", report.log.sent_messages[6])
        self.assertEqual(report.log.sent_bytes[2]["ANS"], H + Fields().req_no + INDEX_BYTES)   # covers nothing

    def test_colluders_skip_hashing(self):
        states = bad(6, {0: 0b000001})               # the initiator's replica of item 0 is corrupted
        report, _ = run(states=states, adversary=Adversary(mask_of((3,)), "collude"))
        self.assertEqual(report.task.verdict, "intact")
        self.assertEqual(report.log.cpu_busy[3], 0.0)
        self.assertAlmostEqual(report.log.cpu_busy[0], 0.004)

    def test_the_chain_adds_two_plus_k_confirmations(self):
        for adversary, tried in ((Adversary(), 1), (Adversary(mask_of((3,)), "disrupt"), 2)):
            slow, _ = run(adversary=adversary, timing=replace(TIMING, tx=1.5))
            fast, _ = run(adversary=adversary)
            self.assertAlmostEqual(slow.end - fast.end, (2 + tried) * 1.0)

    def test_the_dons_agreement_delays_the_result(self):
        report, _ = run(timing=replace(TIMING, don=0.3))
        self.assertAlmostEqual(report.end, HONEST_END + 0.3)


class BytesTest(unittest.TestCase):
    def test_item_sets_take_the_shorter_of_a_list_and_a_bitmap(self):
        self.assertEqual([set_bytes(c, 400) for c in (0, 1, 3, 25, 26, 240, 400)], [0, 2, 6, 50, 50, 50, 50])
        self.assertEqual((set_bytes(1, 6), set_bytes(4, 6)), (1, 1))
        for count, m in ((7, 6), (-1, 6), (0, 0)):
            with self.assertRaises(ValueError):
                set_bytes(count, m)

    def test_message_sizes(self):
        report, _ = run()
        f, sent, task, target = Fields(), report.log.sent_bytes, report.task, HELD[0]
        self.assertEqual(sent[0]["REQ"], H + INDEX_BYTES + items(target) + f.reward)
        self.assertEqual(sent[6]["INV"], 5 * (H + f.req_no + INDEX_BYTES + items(target) + f.reward))
        for i in range(1, 6):
            self.assertEqual(sent[i]["ANS"], H + f.req_no + INDEX_BYTES + items(HELD[i] & target))
        candidates = sum(INDEX_BYTES + items(HELD[i] & target) + (HELD[i] & target).bit_count() * f.rep_entry
                         + f.timeliness for i in range(1, 6))
        self.assertEqual(sent[6]["CANDS"], H + f.req_no + items(target) + candidates)
        self.assertEqual(sent[7]["RESULT"], H + f.req_no + sum(f.cid + len(c) * INDEX_BYTES for c in task.combinations))
        self.assertEqual(sent[6]["ASK"], H + f.req_no + f.cid + items(target) + f.rho)   # server 3 proves all four
        self.assertEqual(sent[6]["ASKI"], H + f.req_no + f.rho)
        self.assertEqual(sent[3]["RES"], H + INDEX_BYTES + f.req_no + f.cid + f.proof)
        self.assertEqual(sent[0]["RESI"], H + INDEX_BYTES + f.proof)
        self.assertEqual(report.log.sent_messages[6], {"INV": 5, "CANDS": 1, "ASK": 1, "ASKI": 1})

    def test_an_overclaiming_server_answers_with_the_whole_target(self):
        # 24 items, so that a set of one item (1 byte) is shorter than one of four (a 3-byte bitmap)
        alloc = Allocation(3, (0b111,) + (0b011,) * 3 + (0b010,) * 20)
        held, rng = server_items(alloc), random.Random(1)
        proofs = make_proofs(rng, alloc, ReplicaStates((0,) * 24), PARAMS.rho)
        adversary = Adversary(mask_of((2,)), "disrupt", overclaim=True)   # server 2 covers item 0 only
        report, _ = run_edge_task(rng, held, proofs, initial_state(held, PARAMS), 0, adversary, PARAMS, TIMING,
                                  SYNC, COSTS)
        self.assertEqual(set_bytes(4, 24), 3)
        self.assertEqual(report.log.sent_bytes[2]["ANS"], H + Fields().req_no + INDEX_BYTES + set_bytes(4, 24))

    def test_field_sizes(self):
        self.assertEqual(astuple(Fields()), (4, 8, 4, 32, 32, 8, 8))
        with self.assertRaises(ValueError):
            Fields(rho=-1)


class CostTest(unittest.TestCase):
    def test_each_message_is_signed_once_and_checked_once(self):
        costs = CpuCosts(sign=1e-3, verify=1e-4, hash_byte=0.0, hash_node=0.0, entry=0.0)
        busy = run(timing=replace(TIMING, csa=0.0), costs=costs)[0].log.cpu_busy
        for i in (1, 2, 4, 5):                          # INV in, ANS out
            self.assertAlmostEqual(busy[i], 1e-4 + 1e-3)
        self.assertAlmostEqual(busy[3], 2 * (1e-4 + 1e-3))   # also ASK in, RES out
        self.assertAlmostEqual(busy[0], 2e-3 + 1e-4)          # REQ and RESI out, ASKI in
        # VerSC: REQ, five ANS, RESULT, RES and RESI in; INV (one broadcast), CANDS, ASK and ASKI out
        self.assertAlmostEqual(busy[6], 9e-4 + 4e-3)
        self.assertAlmostEqual(busy[7], 1e-4 + 1e-3)          # CANDS in, RESULT out

    def test_the_csa_runs_on_the_don(self):
        report, _ = run()
        self.assertAlmostEqual(report.log.cpu_busy[7], 0.2)

    def test_csa_time_is_measured_on_the_port(self):
        seconds = measure_csa(HELD, initial_state(HELD, PARAMS), 0, Adversary(), PARAMS, repeats=3)
        self.assertGreater(seconds, 0.0)
        self.assertLess(seconds, 1.0)
        with self.assertRaises(ValueError):
            measure_csa(HELD, initial_state(HELD, PARAMS), 0, Adversary(), PARAMS, repeats=0)
        with self.assertRaises(ValueError):
            measure_csa(HELD, initial_state(HELD, PARAMS), 6, Adversary(), PARAMS)

    def test_timing_defaults_and_validation(self):
        default = EdgeTiming(csa=0.2)
        self.assertEqual((default.tx, default.don, default.item_bytes, default.suite),
                         (0.5, 0.0, 64 * 1024, RSA2048_PK))
        for change in ({"tx": -1.0}, {"csa": float("inf")}, {"csa": float("nan")}, {"don": -0.1},
                       {"item_bytes": -1}):
            with self.assertRaises(ValueError, msg=str(change)):
                EdgeTiming(**{"csa": 0.2, **change})

    def test_holdings_must_fit_the_items_of_the_proofs(self):
        rng = random.Random(1)
        proofs = make_proofs(rng, SIX, CLEAN, PARAMS.rho)
        wide = HELD[:5] + (HELD[5] | 1 << 6,)
        with self.assertRaises(ValueError):
            run_edge_task(rng, wide, proofs, initial_state(wide, PARAMS), 0, Adversary(), PARAMS, TIMING, SYNC, COSTS)


if __name__ == "__main__":
    unittest.main()
