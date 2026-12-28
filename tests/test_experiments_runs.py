import math
import random
import unittest

from vbsim.allocation import server_items
from vbsim.edgebatch.params import EdgeParams
from vbsim.edgebatch.task import Adversary, initial_state, make_proofs, run_round
from vbsim.encoding import ENCODINGS, SUITES, task_traffic, vote_loads
from vbsim.event.cpu import CpuCosts
from vbsim.cooperedi import coop_verdicts
from vbsim.edgewatch import watch_verdicts
from vbsim.experiments import EXPERIMENTS, e2_detection
from vbsim.experiments.measure import confusion_metrics
from vbsim.peerscore import conflicting_items, judged_confusion, unjudged
from vbsim.event.vbrun import run_event_task
from vbsim.experiments.calibrate import calibrate, round_key, view_key
from vbsim.experiments.event_runs import baseline_run, baseline_scenario, vb_scenario, vectorbatch_run
from vbsim.experiments.measure import TIME_METRICS, TRAFFIC_METRICS
from vbsim.event.network import NetworkConfig
from vbsim.experiments.peer_runs import coop_run, ticket_wait, watch_run
from vbsim.experiments.periodic import (baseline_tasks, periodic_baseline, periodic_vectorbatch, settled,
                                        vb_task_result, vectorbatch_tasks)
from vbsim.experiments.spec import Context, Point
from vbsim.experiments.world import vb_world
from vbsim.stats import run_seed
from vbsim.strategies import STRATEGIES, make_plan
from vbsim.tally import Verdict
from vbsim.votelevel import run_task

COSTS = CpuCosts(sign=1e-3, verify=3e-5, hash_byte=2e-9, hash_node=3e-7, entry=1e-9)
CONTEXT = Context((("rsa2048", COSTS), ("ed25519", COSTS)), master=11)
EVENT = {"n": 7, "m": 12, "r": 5, "er": 0.15, "eta": 1.0, "item_bytes": 4096, "delay": 0.02, "jitter": 0.01}


def tiny(name, **changes):
    experiment = EXPERIMENTS[name]
    values = dict(experiment.defaults) | changes
    return Point(name, "test", 0, tuple((k, values[k]) for k, _ in experiment.defaults))


def context_for(name, point):
    keys = EXPERIMENTS[name].calibrations(point)
    return CONTEXT.with_calibration({key.text: calibrate(key, CONTEXT) for key in keys})


def run(name, point, seed=5):
    rows = EXPERIMENTS[name].run(point, seed, context_for(name, point))
    return {row.series: dict(row.metrics) for row in rows}


def same(a, b):
    """Equal metrics, NaN equal to NaN."""
    return a.keys() == b.keys() and all(a[k] == b[k] or (math.isnan(a[k]) and math.isnan(b[k])) for k in a)


def edge_rounds(world, point, strategy, rng, count):
    """Reference for E2's EdgeBatch: `count` rounds of one task per server, each in a fresh random
    order, the proofs drawn once and the reputations carried; the tasks of every round."""
    n = world.alloc.n
    params = EdgeParams(k=int(point["k"]), beta=float(point["beta"]))
    holdings = server_items(world.alloc)
    proofs = make_proofs(rng, world.alloc, world.states, params.rho)
    adversary = Adversary(world.roles.byzantine, strategy)
    state, found = initial_state(holdings, params), []
    for _ in range(count):
        tasks, state = run_round(rng, holdings, proofs, state, rng.sample(range(n), n), adversary, params)
        found.append(tasks)
    return found


class DeclarationsTest(unittest.TestCase):
    def test_the_six_experiments_are_registered_with_both_profiles(self):
        self.assertEqual(tuple(EXPERIMENTS), ("e1", "e2", "e3", "e4", "e5", "e6"))
        for experiment in EXPERIMENTS.values():
            for profile in ("quick", "full"):
                with self.subTest(experiment=experiment.name, profile=profile):
                    self.assertTrue(experiment.points(profile))
            self.assertEqual(experiment.repetitions("full"), 50)


class PayloadTest(unittest.TestCase):
    def test_sizes_follow_the_encoding_formulas_for_every_suite_and_encoding(self):
        point = tiny("e1", n=10, m=30, r=7, br=0.0, er=0.2)
        rows = run("e1", point)
        self.assertEqual(set(rows), {f"{s.replace('-', '_')}_{e}" for s in SUITES for e in ENCODINGS})
        world = vb_world(random.Random(5), point)
        plan = make_plan("promote", world.alloc, world.roles, world.states, world.truths)
        loads = vote_loads(world.alloc, world.states, run_task(10, world.truths, plan).gammas[0])
        traffic = task_traffic(10, 30, loads, SUITES["ed25519-index"], "adaptive")
        metrics = rows["ed25519_index_adaptive"]
        self.assertEqual((metrics["bytes_task"], metrics["messages_task"]), (traffic.total, traffic.messages))
        self.assertAlmostEqual(metrics["bytes_validator"], traffic.total / 10)


class DetectionTest(unittest.TestCase):
    def test_vectorbatch_never_errs_and_edgebatch_is_scored_per_server(self):
        rows = run("e2", tiny("e2", n=13, m=40, r=9, br=0.15, er=0.15, k=3, rounds=2))
        peers = {f"{system}_{strategy}" for system in ("coop", "watch") for strategy in STRATEGIES}
        self.assertEqual(set(rows), set(STRATEGIES) | {"eb_honest", "eb_disrupt", "eb_collude"} | peers)
        for strategy in STRATEGIES:
            self.assertEqual((rows[strategy]["wrong"], rows[strategy]["conflicts"], rows[strategy]["violations"]),
                             (0, 0, 0))
            self.assertEqual(rows[strategy]["replica_honest_fp"], 0)
        self.assertEqual(rows["split"]["unverified"], rows["split"]["not_decisive"])
        for series in ("eb_honest", "eb_disrupt", "eb_collude"):
            self.assertNotIn("unverified", rows[series])
            self.assertEqual(rows[series]["server_all_tp"] + rows[series]["server_all_fp"]
                             + rows[series]["server_all_fn"] + rows[series]["server_all_tn"], 13)

    def test_cooperedi_and_edgewatch_are_scored_per_replica(self):
        point = tiny("e2", n=13, m=40, r=9, br=0.15, er=0.15, k=3, rounds=2)
        rows = run("e2", point)
        world = vb_world(random.Random(5), point)
        alloc, roles, states = world.alloc, world.roles, world.states
        replicas = sum((holders & roles.honest).bit_count() for holders in alloc.holders)
        for system, verdicts_of in (("coop", coop_verdicts), ("watch", watch_verdicts)):
            for strategy in STRATEGIES:
                verdicts = verdicts_of(alloc, roles, states, strategy)
                plan = make_plan(strategy, alloc, roles, states, world.truths)
                expected = {"replica_unjudged": unjudged(alloc, roles, verdicts),
                            "conflicts": conflicting_items(alloc, roles, states, verdicts)}
                for scope in ("honest", "all"):
                    expected |= confusion_metrics(f"replica_{scope}",
                                                  judged_confusion(alloc, roles, states, verdicts, plan, scope))
                row = rows[f"{system}_{strategy}"]
                self.assertTrue(same(row, expected), (system, strategy))
                self.assertEqual(sum(row[f"replica_honest_{x}"] for x in ("tp", "fp", "fn", "tn")), replicas)

    def test_edgebatch_is_scored_on_the_last_of_its_rounds(self):
        setting = {"n": 13, "m": 40, "r": 9, "br": 0.15, "er": 0.15, "k": 3}
        point = tiny("e2", **setting, rounds=2)
        world = vb_world(random.Random(5), point)
        first, last = edge_rounds(world, point, "disrupt", random.Random(8), 2)
        self.assertNotEqual(first, last)
        self.assertEqual(e2_detection.edge_tasks(world, point, "disrupt", random.Random(8)), last)
        with self.assertRaises(ValueError):
            e2_detection.edge_tasks(world, tiny("e2", **setting, rounds=0), "disrupt", random.Random(8))


class PlacementTest(unittest.TestCase):
    def test_the_aware_adversary_runs_only_on_small_systems(self):
        small = run("e3", tiny("e3", n=12, m=30, r=6, br=0.25))
        self.assertEqual(set(small), {"oblivious_promote", "oblivious_split", "aware_promote", "aware_split"})
        self.assertGreaterEqual(small["aware_split"]["not_regular"], small["oblivious_split"]["not_regular"])
        large = run("e3", tiny("e3", n=70, m=30, r=6, br=0.25))
        self.assertEqual(set(large), {"oblivious_promote", "oblivious_split"})

    def test_a_floor_raises_the_smallest_replication(self):
        rows = run("e3", tiny("e3", n=12, m=30, placement="zipf", budget=3, floor=5))
        self.assertGreaterEqual(rows["oblivious_split"]["replicas_min"], 5)
        self.assertEqual(rows["oblivious_split"]["wrong"], 0)


class ScaleTest(unittest.TestCase):
    def test_event_bytes_equal_the_formula_without_byzantine_validators(self):
        rows = run("e4", tiny("e4", **EVENT, br=0.0))
        formula = run("e1", tiny("e1", n=7, m=12, r=5, br=0.0, er=0.15))
        inits = 7 * 6 * formula["rsa2048_pk_positional"]["init_bytes"]
        for encoding in ("positional", "adaptive"):
            with self.subTest(encoding=encoding):
                self.assertEqual(rows[f"vb_{encoding}"]["bytes_task"],
                                 formula[f"rsa2048_pk_{encoding}"]["bytes_task"] - inits)
                self.assertEqual(rows[f"vb_{encoding}"]["unverified"], 0)
                self.assertGreater(rows[f"vb_{encoding}"]["latency"], rows[f"vb_{encoding}"]["tau2"])

    def test_a_round_of_edgebatch_tasks(self):
        rows = run("e4", tiny("e4", **EVENT, br=0.15, k=3))
        edge = rows["eb"]
        self.assertAlmostEqual(edge["bytes_round"], 7 * edge["bytes_task"])
        self.assertGreaterEqual(edge["latency"], 2 * 0.5)
        self.assertGreaterEqual(edge["latency_max"], edge["latency"])
        self.assertLessEqual(edge["tasks_corrupt"] + edge["tasks_unverified"], 7)
        self.assertGreater(edge["cpu_mean"], 0.0)


class SynchronyTest(unittest.TestCase):
    """E5 runs periodic tasks (periodic.py): every task re-checks all items until a task starts after GST."""

    def test_at_gst_zero_one_task_gives_the_metrics_of_a_single_task(self):
        point = tiny("e5", **EVENT)
        world, context = vb_world(random.Random(5), point), context_for("e5", point)
        key = view_key(point, "a", "pbft")
        context = context.with_calibration({key.text: calibrate(key, CONTEXT)})
        cases = (("vb", lambda g: periodic_vectorbatch(world, point, context, g, "positional"),
                  lambda g: vectorbatch_run(world, point, context, g, "positional")),
                 ("b_pbft", lambda g: periodic_baseline(world, point, context, g, "b", "pbft"),
                  lambda g: baseline_run(world, point, context, g, "b", "pbft")),
                 ("a_pbft", lambda g: periodic_baseline(world, point, context, g, "a", "pbft"),
                  lambda g: baseline_run(world, point, context, g, "a", "pbft")))
        for series, periodic, single in cases:
            with self.subTest(series=series):
                many, one = periodic(random.Random(1)), single(random.Random(1))
                self.assertEqual(many["tasks"], 1)
                self.assertTrue(same({key: many[key] for key in one}, one))

    def test_vectorbatch_starts_a_task_every_period_until_every_decisive_item_has_its_verdict(self):
        for policy in ("hold", "random"):
            with self.subTest(policy=policy):
                point = tiny("e5", **EVENT, gst=1.0, pre_gst=policy)
                world = vb_world(random.Random(5), point)
                scenario, timers = vb_scenario(world, point, CONTEXT, "positional")
                run = vectorbatch_tasks(world.truths, scenario, timers, random.Random(1))
                self.assertGreater(len(run.starts), 2)
                for k, start in enumerate(run.starts):
                    self.assertAlmostEqual(start, k * timers.period)
                self.assertLess(run.starts[-2], 1.0)
                self.assertTrue(settled(run.verdicts, world.truths))
                for task in run.tasks:
                    reached = [when for column in task.times for when in column if not math.isnan(when)]
                    self.assertLessEqual(max(reached, default=0.0), timers.period)

    def test_vectorbatch_keeps_to_the_period_after_a_task_that_ended_early(self):
        base = tiny("e5", **EVENT)
        world = vb_world(random.Random(5), base)
        period = vb_scenario(world, base, CONTEXT, "positional")[1].period
        point = tiny("e5", **EVENT, gst=period + 0.08, pre_gst="random")
        scenario, timers = vb_scenario(world, point, CONTEXT, "positional")
        run = vectorbatch_tasks(world.truths, scenario, timers, random.Random(1))
        self.assertEqual(len(run.starts), 3)
        self.assertLess(run.tasks[1].end, timers.period - 0.01)
        self.assertAlmostEqual(run.starts[2], 2 * timers.period)

    def test_a_vectorbatch_task_times_each_decision_and_ends_at_its_last_phase_three_timer(self):
        point = tiny("e5", **EVENT, strategy="silent")
        world = vb_world(random.Random(5), point)
        scenario, timers = vb_scenario(world, point, CONTEXT, "positional")
        report = run_event_task(scenario, random.Random(1), until=timers.period)
        result = vb_task_result(report, timers.period)
        expired = [t for i in report.honest for t in report.times(i, "expire")]
        completed = [t for i in report.honest for t in report.times(i, "complete")]
        self.assertTrue(expired)
        self.assertEqual(result.end, max(expired + completed))
        self.assertLess(result.end, timers.period)
        for column, times in zip(result.verdicts, result.times):
            for verdict, when in zip(column, times):
                self.assertEqual(verdict is Verdict.INCONCLUSIVE, math.isnan(when))
        decisions = [t for i in report.honest for t in report.times(i, "decide")]
        self.assertEqual(max(t for times in result.times for t in times if not math.isnan(t)), max(decisions))

    def test_design_b_starts_a_task_when_the_last_one_ends(self):
        point = tiny("e5", **EVENT, gst=100.0, pre_gst="hold")
        world = vb_world(random.Random(5), point)
        scenario = baseline_scenario(world, point, context_for("e5", point), "b", "pbft")
        run = baseline_tasks(world.truths, scenario, random.Random(1))
        self.assertGreater(len(run.starts), 1)
        self.assertEqual(run.tasks[0].end, scenario.config.deadline)
        for k in range(1, len(run.starts)):
            self.assertAlmostEqual(run.starts[k], run.starts[k - 1] + run.tasks[k - 1].end)
        self.assertTrue(settled(run.verdicts, world.truths))

    def test_before_gst_no_system_errs_and_a_later_task_decides(self):
        rows = run("e5", tiny("e5", **EVENT, gst=1.0, pre_gst="hold"))
        self.assertEqual(set(rows), {"vb", "b_pbft", "b_hotstuff", "b_dag"})
        for series, metrics in rows.items():
            with self.subTest(series=series):
                self.assertEqual((metrics["wrong"], metrics["conflicts"], metrics["violations"]), (0, 0, 0))
                self.assertGreater(metrics["latency"], 1.0)
                self.assertGreaterEqual(metrics["end"], metrics["latency"])
                self.assertLessEqual(metrics["unverified"], metrics["not_decisive"])
                if metrics["unverified"] > 0:
                    self.assertEqual(metrics["finished"], 0.0)
        self.assertGreater(rows["vb"]["tasks"], 1)
        self.assertGreater(rows["vb"]["period"], rows["vb"]["tau2"] + rows["vb"]["tau3"])


class DesignsTest(unittest.TestCase):
    def test_the_dag_runs_with_the_calibrated_round_timer_and_no_collection_window(self):
        point = tiny("e6", **EVENT, scenario="silent", br=0.15, strategy="silent")
        rows = run("e6", point)
        self.assertEqual(rows["b_dag"]["tau_collect"], 0.0)
        self.assertEqual(rows["b_dag"]["tau_view"], 2 * calibrate(round_key(point), CONTEXT))
        self.assertEqual((rows["b_dag"]["wrong"], rows["b_dag"]["conflicts"]), (0, 0))

    def test_without_faults_every_design_decides_every_item(self):
        rows = run("e6", tiny("e6", **EVENT, scenario="fault-free", br=0.0, strategy="truthful"))
        self.assertEqual(set(rows), {"vb", "a_pbft", "a_hotstuff", "b_pbft", "b_hotstuff", "b_dag"})
        for series, metrics in rows.items():
            with self.subTest(series=series):
                self.assertEqual((metrics["unverified"], metrics["wrong"], metrics["finished"]), (0, 0, 1.0))
                self.assertTrue(math.isfinite(metrics["latency"]))
        self.assertGreater(rows["a_pbft"]["messages_task"], rows["b_pbft"]["messages_task"])

    def test_an_equivocating_leader_of_design_b_costs_a_view_change(self):
        faulty = run("e6", tiny("e6", **EVENT, scenario="equivocate", br=0.15, strategy="promote",
                                leader_fault="equivocate"))
        self.assertGreater(faulty["b_pbft"]["latency"], faulty["b_pbft"]["tau_view"])
        self.assertEqual(faulty["b_pbft"]["conflicts"], 0)


class PeerScaleTest(unittest.TestCase):
    def test_cooperedi_and_edgewatch_sweep_once_at_event_level(self):
        rows = run("e4", tiny("e4", **EVENT, br=0.15))
        for series in ("coop", "watch"):
            with self.subTest(series=series):
                row = rows[series]
                self.assertEqual(set(row), set(TRAFFIC_METRICS + TIME_METRICS))
                self.assertGreater(row["bytes_task"], 0)
                self.assertGreater(row["cpu_mean"], 0.0)
                self.assertTrue(0.0 <= row["finished"] <= 1.0)
        self.assertEqual(rows["coop"]["end"], rows["coop"]["latency"])
        self.assertEqual(rows["coop"]["finished"], 1.0)
        self.assertGreater(rows["watch"]["end"], rows["watch"]["latency"])

    def test_edgewatch_awaits_a_ticket_from_every_other_server(self):
        links = NetworkConfig(latency=0.06, jitter=0.06, uplink=12.5e6, downlink=12.5e6)
        costs = CpuCosts(sign=0.0, verify=1e-5, hash_byte=0.0, hash_node=0.0, entry=0.0)
        # 59 tickets of 719 B up and down at 12.5 MB/s, delta = 0.12 s, 59 verifications
        self.assertAlmostEqual(ticket_wait(60, links, costs), 59 * 719 * 2 / 12.5e6 + 0.12 + 59 * 1e-5)

    def test_edgewatch_checks_eq4_for_every_pair_of_holders(self):
        point = tiny("e4", **(EVENT | {"er": 0.0}), br=0.0)
        world = vb_world(random.Random(5), point)
        sizes = [holders.bit_count() for holders in world.alloc.holders]
        checks = sum(s * (s - 1) for s in sizes) * 7 - sum(s * (s - 1) for s in sizes)
        self.assertGreater(run("e4", point)["watch"]["cpu_mean"] * 7, checks * COSTS.verify)


class StreamsTest(unittest.TestCase):
    """Every series draws from a stream of its own: its row is the same as when it runs alone."""

    def test_a_vectorbatch_series_equals_its_run_alone(self):
        cases = (("e4", "vb_adaptive", {}, vectorbatch_run),
                 ("e5", "vb", {"gst": 0.5, "pre_gst": "random"}, periodic_vectorbatch),
                 ("e6", "vb", {"scenario": "split", "strategy": "split"}, vectorbatch_run))
        for name, series, changes, series_run in cases:
            with self.subTest(experiment=name):
                point = tiny(name, **EVENT, **changes)
                world = vb_world(random.Random(5), point, leader=name == "e6")
                encoding = "adaptive" if series == "vb_adaptive" else str(point["encoding"])
                alone = series_run(world, point, CONTEXT, random.Random(run_seed(5, series)), encoding)
                self.assertTrue(same(run(name, point)[series], alone))

    def test_a_baseline_and_an_edgebatch_series_equal_their_runs_alone(self):
        point = tiny("e5", **EVENT)
        world = vb_world(random.Random(5), point)
        alone = periodic_baseline(world, point, context_for("e5", point), random.Random(run_seed(5, "b_hotstuff")),
                                  "b", "hotstuff")
        self.assertTrue(same(run("e5", point)["b_hotstuff"], alone))
        point = tiny("e2", n=13, m=40, r=9, k=3, rounds=2)
        world = vb_world(random.Random(5), point)
        alone = e2_detection.edgebatch(world, point, "collude", random.Random(run_seed(5, "eb_collude")))
        self.assertTrue(same(run("e2", point)["eb_collude"], alone))

    def test_the_cooperedi_and_edgewatch_series_equal_their_runs_alone(self):
        point = tiny("e4", **EVENT)
        world = vb_world(random.Random(5), point)
        rows = run("e4", point)
        for series, series_run in (("coop", coop_run), ("watch", watch_run)):
            with self.subTest(series=series):
                alone = series_run(world, point, CONTEXT, random.Random(run_seed(5, series)))
                self.assertTrue(same(rows[series], alone))


if __name__ == "__main__":
    unittest.main()
