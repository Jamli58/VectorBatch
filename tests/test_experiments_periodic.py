import math
import unittest
from dataclasses import replace

from vbsim.event.baseline import BaselineReport
from vbsim.event.engine import RunLog
from vbsim.event.network import NetworkConfig
from vbsim.experiments.periodic import (PeriodicRun, TaskResult, baseline_task_result, first_verdicts,
                                        periodic_metrics, run_periodic, seen_from, settled)
from vbsim.tally import Verdict
from vbsim.truth import ItemTruth

C, X, I = Verdict.CORRECT, Verdict.CORRUPTED, Verdict.INCONCLUSIVE
NAN = math.nan
EMPTY = RunLog((), (), (), (), (), 0.0, 0)
DECISIVE = ItemTruth(3, 0, 3, 0)    # decisive: b_j = correct
OPEN = ItemTruth(3, 2, 1, 0)        # not decisive


def result(verdicts, times, end=1.0, log=EMPTY, learners=None):
    """A task of two honest validators (0 and 1) that both learn every item, unless `learners` says otherwise."""
    learners = learners or ((0, 1),) * len(verdicts)
    return TaskResult((0, 1), tuple(learners), tuple(map(tuple, verdicts)), tuple(map(tuple, times)), end, log)


def never(start):
    return result([[I, I]], [[NAN, NAN]])


def every_second(start, done):
    return start + 1.0


class SeenFromTest(unittest.TestCase):
    def test_a_later_task_sees_gst_moved_back_by_its_start_under_the_same_policy(self):
        net = NetworkConfig(latency=0.02, jitter=0.01, gst=3.0, pre_gst="random", pre_gst_max=3.0)
        self.assertEqual(seen_from(net, 0.0), net)
        self.assertEqual(seen_from(net, 1.0), replace(net, gst=2.0))
        self.assertEqual(seen_from(net, 5.0), replace(net, gst=0.0))

    def test_no_task_starts_before_the_first(self):
        with self.assertRaises(ValueError):
            seen_from(NetworkConfig(gst=1.0), -0.5)


class FirstVerdictsTest(unittest.TestCase):
    def test_each_learner_keeps_its_first_verdict_timed_from_the_first_start(self):
        first = result([[C, I]], [[0.5, NAN]])
        later = result([[X, C]], [[0.25, 0.5]])
        self.assertEqual(first_verdicts((0.0, 2.0), (first, later)), (((C, C),), ((0.5, 2.5),)))

    def test_tasks_must_match_their_starts_and_one_another(self):
        with self.assertRaises(ValueError):
            first_verdicts((0.0,), ())
        with self.assertRaises(ValueError):
            first_verdicts((0.0, 1.0), (result([[C, C]], [[0.5, 0.5]]), result([[C]], [[0.5]], learners=((0,),))))


class SettledTest(unittest.TestCase):
    def test_every_decisive_item_needs_a_verdict_at_every_learner(self):
        truths = (DECISIVE, OPEN)
        self.assertTrue(settled(((C, C), (I, I)), truths))
        self.assertFalse(settled(((C, I), (I, I)), truths))
        self.assertTrue(settled(((C, C), (C, I)), truths))


class RunPeriodicTest(unittest.TestCase):
    def test_tasks_follow_one_another_until_every_decisive_item_has_its_verdict(self):
        def task(start):
            decided = start >= 2.5
            return result([[C if decided else I] * 2], [[0.25 if decided else NAN] * 2])

        run = run_periodic(task, every_second, (DECISIVE,), gst=10.0)
        self.assertEqual(run.starts, (0.0, 1.0, 2.0, 3.0))
        self.assertEqual((run.verdicts, run.times), (((C, C),), ((3.25, 3.25),)))
        self.assertEqual(len(run.tasks), 4)

    def test_a_run_ends_with_the_first_task_that_starts_at_or_after_gst(self):
        for gst, starts in ((0.0, (0.0,)), (2.5, (0.0, 1.0, 2.0, 3.0)), (3.0, (0.0, 1.0, 2.0, 3.0))):
            with self.subTest(gst=gst):
                self.assertEqual(run_periodic(never, every_second, (DECISIVE,), gst).starts, starts)

    def test_the_next_start_comes_from_the_last_start_and_its_result(self):
        def task(start):
            return result([[I, I]], [[NAN, NAN]], end=1.5)

        run = run_periodic(task, lambda start, done: start + done.end, (DECISIVE,), gst=2.0)
        self.assertEqual(run.starts, (0.0, 1.5, 3.0))

    def test_starts_must_increase(self):
        with self.assertRaises(ValueError):
            run_periodic(never, lambda start, done: start, (DECISIVE,), gst=1.0)


class PeriodicMetricsTest(unittest.TestCase):
    def test_a_run_is_timed_from_its_first_start_and_its_traffic_adds_up(self):
        log = RunLog((), (), ({"DV": 100}, {"DV": 10}), ({"DV": 2}, {"DV": 1}), (1.0, 3.0), 1.0, 0)
        learners = ((0, 1), (1,))
        first = result([[C, I], [I]], [[0.5, NAN], [NAN]], 0.75, log, learners)
        later = result([[I, C], [I]], [[NAN, 0.5], [NAN]], 0.75, log, learners)
        starts = (0.0, 2.0)
        run = PeriodicRun(starts, (first, later), *first_verdicts(starts, (first, later)))
        metrics = periodic_metrics(run, (DECISIVE, OPEN))
        self.assertEqual((metrics["tasks"], metrics["latency"], metrics["end"]), (2, 2.5, 2.75))
        self.assertEqual((metrics["bytes_task"], metrics["bytes_validator"], metrics["messages_task"]), (220, 110.0, 6))
        self.assertEqual((metrics["cpu_mean"], metrics["cpu_max"]), (4.0, 6.0))
        self.assertEqual((metrics["unverified"], metrics["not_decisive"], metrics["wrong"]), (1, 1, 0))
        self.assertEqual(metrics["finished"], 0.5)

    def test_a_run_without_a_decision_has_no_latency(self):
        run = run_periodic(never, every_second, (DECISIVE,), gst=0.0)
        self.assertTrue(math.isnan(periodic_metrics(run, (DECISIVE,))["latency"]))


class BaselineTaskTest(unittest.TestCase):
    def test_a_baseline_task_keeps_the_learners_and_ends_at_its_last_honest_decision_or_the_deadline(self):
        log = RunLog((), (), ({}, {}), ({}, {}), (0.0, 0.0), 1.0, 0)
        report = BaselineReport(2, log, (0, 1), ((0, 1), (1,)), (C, I), ({0: 0.5, 1: 0.75}, {1: 0.75}),
                                {0: 0.5, 1: 0.75})
        task = baseline_task_result(report, 10.0)
        self.assertEqual((task.honest, task.learners, task.verdicts), ((0, 1), ((0, 1), (1,)), ((C, C), (I,))))
        self.assertEqual(task.times[0], (0.5, 0.75))
        self.assertTrue(math.isnan(task.times[1][0]))
        self.assertEqual(task.end, 0.75)
        self.assertEqual(baseline_task_result(replace(report, finishes={0: 0.5, 1: None}), 10.0).end, 10.0)


if __name__ == "__main__":
    unittest.main()
