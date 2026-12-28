import csv
import logging
import math
import tempfile
import unittest
from pathlib import Path

from vbsim.experiments.runner import header
from vbsim.experiments.spec import Experiment, make_row, sweep
from vbsim.experiments.summary import Line, in_order, main, summarize_rows, sweep_order, wide_table
from vbsim.stats import t_quantile

def toy_sweeps(profile):
    return (sweep("a", "a", (2, 1) if profile == "quick" else (1, 2, 3)),)


TOY = Experiment("toy", "Toy", (("a", 1),), ("a",), ("v", "w"), toy_sweeps, (("quick", 1), ("full", 1)),
                 lambda point, seed, context: (make_row("s", {"v": 1.0}),))


def ordered_sweeps(profile):
    return (sweep("z", "a", (2, 10, 30)), sweep("b", "a", (5, 1)))


ORDERED = Experiment("ordered", "Ordered", (("a", 1),), ("a",), ("v",), ordered_sweeps, (("quick", 1), ("full", 1)),
                     lambda point, seed, context: ())


def row(sweep_, x, rep, series, v, w="", code="c0", costs="k0", master="1"):
    return {"experiment": "toy", "sweep": sweep_, "x": x, "rep": str(rep), "seed": "1", "series": series, "a": x,
            "v": v, "w": w, "wall": "0.1", "code": code, "costs": costs, "master": master}


class SummaryTest(unittest.TestCase):
    def test_means_and_half_widths_per_sweep_value_series_and_metric(self):
        rows = [row("a", "1", k, "s", str(v)) for k, v in enumerate((1.0, 2.0, 6.0))]
        (line,) = summarize_rows(TOY, rows)
        self.assertEqual((line.sweep, line.x, line.series, line.metric, line.runs), ("a", "1", "s", "v", 3))
        self.assertAlmostEqual(line.mean, 3.0)
        self.assertAlmostEqual(line.ci, t_quantile(0.975, 2) * math.sqrt(7.0) / math.sqrt(3))

    def test_empty_cells_do_not_apply_and_undefined_values_are_skipped(self):
        rows = [row("a", "1", 0, "s", "nan", "4"), row("a", "1", 1, "s", "2.0", "6"), row("a", "1", 0, "t", "")]
        lines = {(l.series, l.metric): l for l in summarize_rows(TOY, rows)}
        self.assertEqual(set(lines), {("s", "v"), ("s", "w")})
        self.assertEqual((lines[("s", "v")].mean, lines[("s", "v")].runs), (2.0, 1))
        self.assertTrue(math.isnan(lines[("s", "v")].ci))
        self.assertEqual(lines[("s", "w")].mean, 5.0)

    def test_a_value_undefined_in_every_run_stays_undefined(self):
        (line,) = summarize_rows(TOY, [row("a", "1", 0, "s", "nan")])
        self.assertTrue(math.isnan(line.mean))
        self.assertEqual(line.runs, 0)

    def test_rows_of_different_code_costs_or_master_seeds_are_refused(self):
        for other in ({"code": "c1"}, {"costs": "k1"}, {"master": "2"}):
            with self.subTest(other=other), self.assertRaises(ValueError):
                summarize_rows(TOY, [row("a", "1", 0, "s", "1"), row("a", "1", 1, "s", "2", **other)])

    def test_the_order_of_a_sweep_is_that_of_the_full_profile_then_the_quick_one(self):
        self.assertEqual(sweep_order(TOY, "a"), ("1", "2", "3"))
        self.assertEqual(sweep_order(TOY, "other"), ())

    def test_long_lines_follow_the_sweeps_and_their_values_as_defined_any_others_last(self):
        found = (("b", "1"), ("z", "30"), ("b", "5"), ("z", "7"), ("z", "2"), ("z", "10"))
        lines = tuple(Line(sweep_, x, "s", "v", 1.0, 0.0, 1) for sweep_, x in found)
        self.assertEqual([(line.sweep, line.x) for line in in_order(lines, ORDERED)],
                         [("z", "2"), ("z", "10"), ("z", "30"), ("z", "7"), ("b", "5"), ("b", "1")])

    def test_a_wide_table_has_one_line_per_sweep_value_in_the_order_of_the_sweep(self):
        lines = (Line("a", "4", "s", "v", 4.0, 0.0, 1), Line("a", "30", "s", "v", 3.0, 0.5, 3),
                 Line("a", "10", "s", "v", 1.5, 0.5, 3), Line("a", "2", "s", "v", 1.0, 0.25, 3),
                 Line("a", "2", "t", "v", 2.0, math.nan, 1))
        columns, table = wide_table(lines, "a", ("2", "10", "30"))
        self.assertEqual(columns, ("x", "index", "s_v", "s_v_ci", "t_v", "t_v_ci"))
        self.assertEqual(table, (("2", "0", "1.0", "0.25", "2.0", "nan"), ("10", "1", "1.5", "0.5", "nan", "nan"),
                                 ("30", "2", "3.0", "0.5", "nan", "nan"), ("4", "3", "4.0", "0.0", "nan", "nan")))

    def test_the_command_writes_long_and_wide_files_for_each_experiment(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp)
            with (results / "toy.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(header(TOY))
                for x in ("2", "1"):
                    writer.writerows([row("a", x, k, "s", str(k + int(x)))[c] for c in header(TOY)] for k in range(2))
            logging.disable(logging.CRITICAL)
            try:
                self.assertEqual(main(["--results", str(results)], {"toy": TOY}), 0)
            finally:
                logging.disable(logging.NOTSET)
            with (results / "summary" / "toy.csv").open(newline="", encoding="utf-8") as handle:
                self.assertEqual([line[1] for line in csv.reader(handle)][1:], ["1", "2"])
            with (results / "summary" / "toy_a.csv").open(newline="", encoding="utf-8") as handle:
                lines = list(csv.reader(handle))
            self.assertEqual(lines[0], ["x", "index", "s_v", "s_v_ci"])
            self.assertEqual([line[:3] for line in lines[1:]], [["1", "0", "1.5"], ["2", "1", "2.5"]])


if __name__ == "__main__":
    unittest.main()
