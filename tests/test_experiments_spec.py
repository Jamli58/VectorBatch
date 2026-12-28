import math
import unittest

from vbsim.event.cpu import CpuCosts
from vbsim.experiments.spec import (CalKey, Context, Experiment, Point, Row, format_value, joint, make_row,
                                    sweep)

COSTS = CpuCosts(sign=1e-3, verify=3e-5, hash_byte=2e-9, hash_node=3e-7)


def _run(point, seed, context):
    return (make_row("a", {"value": float(point["x1"])}),)


def _sweeps(profile):
    return (sweep("x1", "x1", (1, 2, 3)), sweep("x2", "x2", (0.1, 0.5)))


def toy(sweeps=_sweeps, **changes):
    fields = {"name": "toy", "title": "Toy", "defaults": (("x1", 1), ("x2", 0.5), ("label", "u")),
              "world": ("x1",), "metrics": ("value",), "sweeps": sweeps,
              "reps": (("quick", 2), ("full", 5)), "run": _run} | changes
    return Experiment(**fields)


def only(*sweeps_):
    return lambda profile: sweeps_


class PointsTest(unittest.TestCase):
    def test_a_sweep_varies_one_parameter_around_the_defaults(self):
        x2 = [p for p in toy().points("quick") if p.sweep == "x2"]
        self.assertEqual([p.x for p in x2], [0.1, 0.5])
        self.assertEqual([p["x1"] for p in x2], [1, 1])
        self.assertEqual(x2[0]["label"], "u")

    def test_a_point_lists_every_parameter_in_the_order_of_the_defaults(self):
        point = toy().points("quick")[0]
        self.assertEqual([k for k, _ in point.params], ["x1", "x2", "label"])
        self.assertEqual(point.label(), "toy/x1=1")

    def test_a_joint_sweep_sets_several_parameters_at_each_point(self):
        points = toy(only(joint("both", "x1", [{"x1": 2, "x2": 0.2}, {"x1": 3, "x2": 0.3}]))).points("full")
        self.assertEqual([(p.x, p["x2"]) for p in points], [(2, 0.2), (3, 0.3)])

    def test_a_point_of_a_joint_sweep_must_set_its_axis(self):
        with self.assertRaises(ValueError):
            joint("both", "x1", [{"x2": 0.2}])

    def test_unknown_parameters_and_values_of_another_type_are_refused(self):
        for bad in (sweep("s", "nope", (1,)), sweep("s", "x2", (1,)), sweep("s", "x1", (1.0,))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                toy(only(bad)).points("quick")

    def test_repeated_values_and_repeated_sweep_names_are_refused(self):
        for sweeps in (only(sweep("s", "x1", (1, 1))), only(sweep("s", "x1", (1,)), sweep("s", "x2", (0.1,)))):
            with self.subTest(), self.assertRaises(ValueError):
                toy(sweeps).points("quick")

    def test_repetitions_depend_on_the_profile(self):
        self.assertEqual((toy().repetitions("quick"), toy().repetitions("full")), (2, 5))
        with self.assertRaises(ValueError):
            toy().points("huge")

    def test_inconsistent_definitions_are_refused(self):
        bad = ({"world": ("nope",)}, {"metrics": ("value", "value")}, {"metrics": ("seed",)},
               {"defaults": (("x1", 1), ("x1", 2))}, {"reps": (("quick", 2),)}, {"reps": (("quick", 0), ("full", 1))})
        for changes in bad:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                toy(**changes)


class SeedTest(unittest.TestCase):
    def test_the_seed_depends_on_the_world_parameters_and_the_run_only(self):
        e = toy()
        points = {(p.sweep, p.x): p for p in e.points("quick")}
        a, same_world, other = points[("x1", 1)], points[("x2", 0.1)], points[("x1", 2)]
        self.assertEqual(e.seed(7, a, 0), e.seed(7, same_world, 0))
        self.assertNotEqual(e.seed(7, a, 0), e.seed(7, a, 1))
        self.assertNotEqual(e.seed(7, a, 0), e.seed(8, a, 0))
        self.assertNotEqual(e.seed(7, a, 0), e.seed(7, other, 0))
        self.assertNotEqual(e.seed(7, a, 0), toy(name="other").seed(7, a, 0))


class ValuesTest(unittest.TestCase):
    def test_floats_read_back_exactly_and_none_is_empty(self):
        for value in (0.1, 1 / 3, 1e-9, 2.0**60, 0.15):
            self.assertEqual(float(format_value(value)), value)
        self.assertEqual([format_value(v) for v in (math.nan, math.inf, None, 3, "x")], ["nan", "inf", "", "3", "x"])
        with self.assertRaises(TypeError):
            format_value(True)

    def test_a_calibration_key_names_its_kind_and_parameters(self):
        self.assertEqual(CalKey("view", (("n", 60), ("bandwidth", 100.0))).text, "view;n=60;bandwidth=100.0")

    def test_a_context_gives_costs_by_scheme_and_calibrated_values(self):
        key = CalKey("csa", (("n", 6),))
        context = Context((("rsa2048", COSTS),), master=7).with_calibration({key.text: 0.25})
        self.assertIs(context.cpu("rsa2048"), COSTS)
        self.assertEqual((context.calibrated(key), context.master), (0.25, 7))
        with self.assertRaises(KeyError):
            context.cpu("ed25519")
        with self.assertRaises(KeyError):
            context.calibrated(CalKey("csa", (("n", 7),)))

    def test_a_row_keeps_its_metrics_in_order(self):
        self.assertEqual(make_row("s", {"b": 1.0, "a": 2}, 0.5), Row("s", (("b", 1.0), ("a", 2)), 0.5))


if __name__ == "__main__":
    unittest.main()
