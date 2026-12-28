import math
import random
import unittest

from vbsim.allocation import server_items, uniform
from vbsim.encoding import RSA2048_PK, commit_vote_bytes, data_vote_bytes, header_bytes
from vbsim.event.baseline import BaselineReport
from vbsim.event.cpu import CpuCosts, local_check_cost
from vbsim.event.engine import Record, RunLog
from vbsim.event.network import NetworkConfig
from vbsim.event.vbcommon import STARTS, VBConfig
from vbsim.event.vbrun import Scenario, run_event_task
from vbsim.experiments.calibrate import (csa_key, csa_time, fault_free_time, longest_round, round_key, round_time,
                                         view_key)
from vbsim.experiments.measure import (ITEM_METRICS, baseline_metrics, confusion_metrics, item_metrics,
                                       traffic_metrics, traffic_over)
from vbsim.experiments.spec import Context, Point
from vbsim.experiments.timers import VIEWS, baseline_timers, delivery_bound, round_timer, vb_timers
from vbsim.experiments.world import MBIT, network_of, place, scheme_of, suite_of, vb_world, with_leader
from vbsim.metrics import Confusion, ItemCounts
from vbsim.replicas import independent
from vbsim.roles import Roles, oblivious
from vbsim.strategies import make_plan
from vbsim.tally import Verdict
from vbsim.truth import ItemTruth, item_truths
from vbsim.votelevel import run_task

COSTS = CpuCosts(sign=1e-3, verify=3e-5, hash_byte=2e-9, hash_node=3e-7, entry=1e-9)
CONTEXT = Context((("rsa2048", COSTS), ("ed25519", COSTS)), master=11)
NET = NetworkConfig(latency=0.02, jitter=0.02, uplink=1e6, downlink=1e6)


def point(**params):
    return Point("t", "s", 0, tuple(params.items()))


SETTING = {"n": 10, "m": 20, "r": 7, "er": 0.1, "eta": 1.0, "item_bytes": 4096, "suite": "rsa2048-pk",
           "encoding": "positional", "skew": 0.01, "delay": 0.02, "jitter": 0.01, "bandwidth": 100.0}


class WorldTest(unittest.TestCase):
    def test_the_world_draws_f_byzantine_and_c_corrupted_validators_from_br_and_er(self):
        world = vb_world(random.Random(1), point(n=30, m=50, r=10, br=0.2, er=0.1, eta=1.0))
        self.assertEqual((world.alloc.n, world.alloc.m, world.roles.f, world.roles.c), (30, 50, 6, 3))
        self.assertTrue(all(h.bit_count() == 10 for h in world.alloc.holders))
        faulty = world.roles.corrupted | world.roles.byzantine
        self.assertEqual(world.states.bad, tuple(h & faulty for h in world.alloc.holders))
        self.assertEqual(len(world.truths), 50)

    def test_replicas_on_byzantine_validators_follow_the_same_density(self):
        world = vb_world(random.Random(1), point(n=30, m=50, r=10, br=0.2, er=0.1, eta=0.0))
        self.assertGreater(world.roles.f, 0)
        self.assertEqual(world.states.bad, (0,) * 50)

    def test_the_same_seed_gives_the_same_world(self):
        p = point(n=12, m=30, r=5, br=0.2, er=0.2, eta=0.5)
        self.assertEqual(vb_world(random.Random(4), p), vb_world(random.Random(4), p))

    def test_a_byzantine_leader_trades_roles_with_the_first_byzantine_validator(self):
        led = with_leader(Roles(10, byzantine=0b1100, corrupted=0b0001))
        self.assertEqual((led.byzantine, led.corrupted), (0b1001, 0b0100))
        led = with_leader(Roles(10, byzantine=0b1100, corrupted=0b0010))
        self.assertEqual((led.byzantine, led.corrupted), (0b1001, 0b0010))
        for unchanged in (Roles(10, 0b1101, 0b0010), Roles(10, 0, 0b0001)):
            self.assertEqual(with_leader(unchanged), unchanged)

    def test_the_world_of_a_leader_scenario_has_validator_zero_byzantine(self):
        world = vb_world(random.Random(2), point(n=20, m=30, r=7, br=0.15, er=0.1, eta=1.0), leader=True)
        self.assertTrue(world.roles.byzantine & 1)
        self.assertEqual(world.roles.f, 3)

    def test_zipf_placement_raises_every_item_to_the_floor(self):
        p = point(n=30, m=40, placement="zipf", budget=5, zipf_s=1.0, floor=7)
        alloc = place(random.Random(2), p)
        self.assertGreaterEqual(min(h.bit_count() for h in alloc.holders), 7)
        self.assertGreater(max(h.bit_count() for h in alloc.holders), 7)

    def test_the_network_converts_megabits_and_splits_the_validators_for_a_partition(self):
        base = {"n": 6, "delay": 0.06, "jitter": 0.06, "bandwidth": 100.0}
        net = network_of(point(**base, gst=2.0, pre_gst="partition"))
        self.assertEqual((net.uplink, net.downlink, net.side, net.gst), (12.5e6, 12.5e6, 0b000111, 2.0))
        self.assertAlmostEqual(net.delta, 0.12)
        self.assertEqual(network_of(point(**base, gst=2.0, pre_gst="random")).pre_gst_max, 2.0)
        plain = network_of(point(**base))
        self.assertEqual((plain.gst, plain.pre_gst, plain.side), (0.0, "none", 0))
        self.assertEqual(MBIT, 125_000.0)

    def test_suites_and_their_signature_schemes(self):
        self.assertEqual(scheme_of(suite_of(point(suite="ed25519-index"))), "ed25519")
        self.assertEqual(scheme_of(suite_of(point(suite="rsa2048-pk"))), "rsa2048")
        with self.assertRaises(ValueError):
            suite_of(point(suite="dsa"))


class TimersTest(unittest.TestCase):
    def test_a_delivery_bound_adds_both_serializations_the_delay_and_the_checks(self):
        net = NetworkConfig(latency=0.05, jitter=0.01, uplink=1e6, downlink=2e6)
        self.assertAlmostEqual(delivery_bound(11, 1000, net, 1e-4), 10 * 1000 * 1.5e-6 + 0.06 + 10 * 1e-4)
        self.assertAlmostEqual(delivery_bound(11, 1000, NetworkConfig(latency=0.05), 0.0), 0.05)

    def test_tau2_and_tau3_cover_the_skew_the_spread_of_phase_one_and_the_largest_votes(self):
        alloc = uniform(random.Random(3), 12, 40, 5)
        timers = vb_timers(alloc, RSA2048_PK, "positional", 4096, 0.01, "clock", NET, COSTS)
        held = [h.bit_count() for h in server_items(alloc)]
        lead = 0.01 + (max(held) - min(held)) * local_check_cost(COSTS, 1, 40, 4096)
        dv = header_bytes(RSA2048_PK) + data_vote_bytes("positional", 40, max(held), 0)
        self.assertAlmostEqual(timers.tau2, lead + delivery_bound(12, dv, NET, COSTS.verify))
        cv = header_bytes(RSA2048_PK) + commit_vote_bytes("positional", 40, 40)
        tally = (12 * max(held) + 40) * COSTS.entry + COSTS.sign
        self.assertAlmostEqual(timers.tau3, lead + tally + delivery_bound(12, cv, NET, COSTS.verify + 40 * COSTS.entry))

    def test_the_adaptive_bound_takes_the_larger_form_of_a_data_vote(self):
        alloc = uniform(random.Random(3), 12, 400, 5)
        largest = max(h.bit_count() for h in server_items(alloc))
        self.assertGreater(data_vote_bytes("adaptive", 400, largest, largest),
                           data_vote_bytes("adaptive", 400, largest, 0))
        positional = vb_timers(alloc, RSA2048_PK, "positional", 4096, 0.0, "clock", NET, COSTS)
        adaptive = vb_timers(alloc, RSA2048_PK, "adaptive", 4096, 0.0, "clock", NET, COSTS)
        self.assertAlmostEqual(adaptive.tau2 - positional.tau2, delivery_bound(12, 1, NET, 0.0) - NET.delta)

    def test_the_message_start_adds_twice_the_bound_of_the_inits(self):
        alloc = uniform(random.Random(3), 12, 40, 5)
        clock = vb_timers(alloc, RSA2048_PK, "positional", 4096, 0.01, "clock", NET, COSTS)
        message = vb_timers(alloc, RSA2048_PK, "positional", 4096, 0.01, "message", NET, COSTS)
        extra = 2 * delivery_bound(12, header_bytes(RSA2048_PK), NET, COSTS.verify)
        self.assertAlmostEqual(message.tau2 - clock.tau2, extra)
        self.assertAlmostEqual(message.tau3 - clock.tau3, extra)

    def test_with_derived_timers_every_honest_validator_tallies_every_honest_data_vote(self):
        rng = random.Random(5)
        alloc = uniform(rng, 13, 60, 9)
        roles = oblivious(rng, 13, 2, 2)
        states = independent(rng, alloc, roles, 0.6, 0.6)
        net = NetworkConfig(latency=0.03, jitter=0.03, uplink=2e5, downlink=2e5)
        timers = vb_timers(alloc, RSA2048_PK, "positional", 65536, 0.05, "clock", net, COSTS)
        config = VBConfig(4, timers.tau2, timers.tau3, skew=0.05, item_bytes=65536)
        report = run_event_task(Scenario(alloc, roles, states, "promote", config, net, COSTS), random.Random(6))
        truths = item_truths(alloc, roles, states)
        expected = run_task(13, truths, make_plan("promote", alloc, roles, states, truths))
        self.assertEqual(set(report.outcome().gammas), {expected.gammas[0]})
        self.assertEqual(set(report.outcome().decisions), {expected.decisions[0]})

    def test_the_period_adds_phase_one_of_the_smallest_set_and_the_tally_to_tau2_tau3_and_epsilon(self):
        alloc = uniform(random.Random(3), 12, 40, 5)
        timers = vb_timers(alloc, RSA2048_PK, "positional", 4096, 0.01, "clock", NET, COSTS)
        held = [h.bit_count() for h in server_items(alloc)]
        smallest, largest = (local_check_cost(COSTS, k, 40, 4096) + COSTS.sign for k in (min(held), max(held)))
        epsilon = 0.01 + largest - smallest
        tally = (12 * max(held) + 40) * COSTS.entry + COSTS.sign
        self.assertAlmostEqual(timers.period, timers.tau2 + timers.tau3 + epsilon + smallest + tally)

    def test_after_gst_every_honest_validator_ends_its_task_within_the_period(self):
        rng = random.Random(5)
        alloc = uniform(rng, 13, 60, 9)
        roles = oblivious(rng, 13, 2, 2)
        states = independent(rng, alloc, roles, 0.6, 0.6)
        net = NetworkConfig(latency=0.03, jitter=0.03, uplink=2e5, downlink=2e5)
        for start in STARTS:
            with self.subTest(start=start):
                timers = vb_timers(alloc, RSA2048_PK, "positional", 65536, 0.05, start, net, COSTS)
                config = VBConfig(4, timers.tau2, timers.tau3, start=start, skew=0.05, item_bytes=65536)
                scenario = Scenario(alloc, roles, states, "promote", config, net, COSTS)
                report = run_event_task(scenario, random.Random(6))
                ends = [t for i in report.honest for t in report.times(i, "complete") + report.times(i, "expire")]
                self.assertEqual(len(ends), len(report.honest))
                self.assertLessEqual(max(ends), timers.period)

    def test_baseline_timers_double_the_fault_free_time_and_allow_five_views(self):
        self.assertEqual(VIEWS, 5)
        self.assertEqual(baseline_timers(1.5), (3.0, 93.0))
        for bad in (0.0, math.inf, math.nan):
            with self.assertRaises(ValueError):
                baseline_timers(bad)

    def test_the_round_timer_doubles_the_longest_fault_free_round(self):
        self.assertEqual(round_timer(0.25), 0.5)
        for bad in (0.0, math.inf, math.nan):
            with self.assertRaises(ValueError):
                round_timer(bad)


class CalibrationTest(unittest.TestCase):
    def test_a_view_key_holds_what_sets_the_fault_free_time_and_no_fault(self):
        key = view_key(point(**SETTING, br=0.3, strategy="split", gst=4.0), "b", "pbft")
        self.assertEqual(key.kind, "view")
        self.assertTrue(key.text.startswith("view;design=b;protocol=pbft;n=10;m=20;r=7;"))
        self.assertNotIn("gst", key.text)
        self.assertNotIn("br=", key.text)

    def test_the_fault_free_time_is_deterministic_and_covers_the_collection_window(self):
        key = view_key(point(**SETTING), "b", "pbft")
        first = fault_free_time(key, CONTEXT)
        self.assertEqual(first, fault_free_time(key, CONTEXT))
        self.assertGreater(first, NetworkConfig(latency=0.02, jitter=0.01).delta)
        self.assertNotEqual(first, fault_free_time(view_key(point(**SETTING), "a", "hotstuff"), CONTEXT))

    def test_the_round_key_names_the_dag_and_what_sets_its_rounds(self):
        key = round_key(point(**SETTING, br=0.3, gst=4.0))
        self.assertEqual(key.kind, "round")
        self.assertEqual(key.text, "round;" + view_key(point(**SETTING), "b", "dag").text.removeprefix("view;"))

    def test_the_round_time_is_the_longest_round_of_the_fault_free_dag_run(self):
        p = point(**SETTING)
        longest, total = round_time(round_key(p), CONTEXT), fault_free_time(view_key(p, "b", "dag"), CONTEXT)
        self.assertEqual(longest, round_time(round_key(p), CONTEXT))
        self.assertGreaterEqual(longest, 3 * 0.02)                   # HDR, ACK and CERT
        self.assertLess(longest, total)
        self.assertGreaterEqual(total, 4 * 3 * 0.02)                 # four certified rounds at least

    def test_a_last_round_lasts_until_the_decision_and_counts_only_with_one(self):
        entries = {0: (0.0, 0.1, 0.2), 1: (0.0, 0.5), 2: (0.0, 5.0)}       # validator 2 is not honest
        records = tuple(Record(i, t, "round", r) for i, times in entries.items() for r, t in enumerate(times, start=1))
        log = RunLog((None,) * 3, records, (), (), (), 9.0, 0)
        report = BaselineReport(0, log, (0, 1), (), (), (), {0: 0.9, 1: None})
        self.assertAlmostEqual(longest_round(report), 0.7)          # validator 0's round 3, until it decided

    def test_the_csa_time_is_a_short_positive_wall_clock_time(self):
        key = csa_key(point(n=10, m=20, r=7, k=3, beta=0.5))
        self.assertEqual(key.text, "csa;n=10;m=20;r=7;k=3;beta=0.5")
        self.assertTrue(0.0 < csa_time(key, CONTEXT) < 1.0)


class MeasureTest(unittest.TestCase):
    def test_item_metrics_name_every_cell_and_the_totals(self):
        counts = ItemCounts(((5, 1, 2), (2, 3, 4), (6, 7, 8)), partial=1, conflicts=0, bound_violations=0,
                            not_regular=2)
        metrics = item_metrics(counts)
        self.assertEqual(tuple(metrics), ITEM_METRICS)
        self.assertEqual((metrics["correct_as_corrupted"], metrics["undecisive_unverified"]), (1, 8))
        self.assertEqual((metrics["unverified"], metrics["wrong"], metrics["not_decisive"]), (14, 3, 21))

    def test_confusion_metrics_carry_counts_and_ratios(self):
        metrics = confusion_metrics("replica_all", Confusion(tp=3, fp=1, fn=1, tn=5))
        self.assertEqual(metrics["replica_all_tp"], 3)
        self.assertAlmostEqual(metrics["replica_all_precision"], 0.75)
        self.assertTrue(math.isnan(confusion_metrics("x", Confusion())["x_precision"]))

    def test_traffic_counts_every_host_and_averages_the_honest_ones(self):
        log = RunLog((), (), ({"DV": 100, "CV": 50}, {"DV": 10}, {}), ({"DV": 2, "CV": 1}, {"DV": 1}, {}),
                     (1.0, 3.0, 9.0), 1.0, 0)
        metrics = traffic_metrics(log, (0, 1))
        self.assertEqual((metrics["bytes_task"], metrics["messages_task"]), (160, 4))
        self.assertEqual((metrics["bytes_validator"], metrics["cpu_mean"], metrics["cpu_max"]), (80.0, 2.0, 3.0))

    def test_traffic_over_several_logs_adds_up_host_by_host(self):
        one = RunLog((), (), ({"DV": 100}, {"DV": 10}), ({"DV": 2}, {"DV": 1}), (1.0, 3.0), 1.0, 0)
        two = RunLog((), (), ({"CV": 5}, {}, {"CV": 7}), ({"CV": 1}, {}, {"CV": 1}), (0.5, 0.0, 2.0), 1.0, 0)
        metrics = traffic_over((one, two), (0, 1))
        self.assertEqual((metrics["bytes_task"], metrics["messages_task"]), (122, 5))
        self.assertEqual((metrics["bytes_validator"], metrics["cpu_mean"], metrics["cpu_max"]), (57.5, 2.25, 3.0))
        self.assertEqual(traffic_over((one,), (0, 1)), traffic_metrics(one, (0, 1)))
        with self.assertRaises(ValueError):
            traffic_over((), (0, 1))

    def test_a_baseline_validator_finishes_only_with_a_verdict_on_every_item_it_learns(self):
        log = RunLog((), (), ({}, {}), ({}, {}), (0.0, 0.0), 1.0, 0)
        report = BaselineReport(2, log, (0, 1), ((0, 1), (1,)), (Verdict.CORRECT, Verdict.INCONCLUSIVE),
                                ({0: 0.5, 1: 0.6}, {1: 0.6}), {0: 0.5, 1: 0.6})
        truths = (ItemTruth(2, 0, 2, 0), ItemTruth(1, 0, 1, 0))
        metrics = baseline_metrics(report, truths, 10.0)
        self.assertEqual((metrics["finished"], metrics["end"], metrics["unverified"]), (0.5, 0.6, 1))


if __name__ == "__main__":
    unittest.main()
