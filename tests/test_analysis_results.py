"""Tables VII and VIII from the published summaries, and the comparison of a new run with the published rows."""
import csv
import tempfile
import unittest
from pathlib import Path

from analysis.compare import compare_file
from analysis.eval_tables import scenario_table, size_table

SUMMARY = Path(__file__).resolve().parent.parent / "paper_results" / "summary"


class EvalTablesTest(unittest.TestCase):
    def test_table_vii(self):
        rows = {(m, name): (dv, cv, sent) for m, name, dv, cv, sent in size_table(SUMMARY)}
        self.assertEqual(rows[400, "Ternary"], (671, 671, "110.2 KB"))
        self.assertEqual(rows[400, "Positional"], (605, 671, "106.4 KB"))
        self.assertEqual(rows[400, "Adaptive, Ed25519"], (123, 116, "20.2 KB"))
        self.assertEqual(rows[100_000, "Positional"], (8_905, 25_571, "1.97 MB"))
        self.assertEqual(rows[100_000, "Adaptive"], (2_659, 576, "219.3 KB"))
        self.assertEqual(rows[1_000_000, "Adaptive"], (21_408, 576, "1.27 MB"))
        self.assertEqual(len(rows), 12)

    def test_table_viii(self):
        latency, unverified = scenario_table(SUMMARY)
        self.assertEqual(latency["fault-free"], ("0.330", "1.93", "2.18", "0.632", "1.14", "1.34"))
        self.assertEqual(latency["silent"], ("0.341", "18.1", "20.9", "1.96", "3.34", "2.87"))
        self.assertEqual(unverified["split"], ("3.9", "0", "0", "0", "0", "3.9"))
        self.assertEqual(unverified["select"], ("0", "0", "0", "126.1", "126.1", "0"))


class CompareTest(unittest.TestCase):
    COLUMNS = ("experiment", "sweep", "x", "rep", "seed", "series", "latency", "messages", "wall", "code", "costs")

    def write(self, rows):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "e4.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(self.COLUMNS)
            writer.writerows(rows)
        return path

    def row(self, series="vb", rep="0", latency="0.5", messages="7", wall="1.0", code="a"):
        return ("e4", "m", "400", rep, "9", series, latency, messages, wall, code, "c")

    def test_wall_time_and_code_do_not_count(self):
        result = compare_file(self.write([self.row(), self.row(rep="1")]), self.write([self.row(wall="2.0", code="b")]))
        self.assertEqual((result.compared, result.missing, result.differences), (1, 0, ()))

    def test_a_changed_metric_is_reported(self):
        result = compare_file(self.write([self.row()]), self.write([self.row(messages="8")]))
        self.assertEqual(len(result.differences), 1)
        self.assertIn("messages: 7 -> 8", result.differences[0])

    def test_the_latency_of_edgebatch_depends_on_the_machine(self):
        result = compare_file(self.write([self.row("eb")]), self.write([self.row("eb", latency="0.6")]))
        self.assertEqual(result.differences, ())
        changed = compare_file(self.write([self.row("eb")]), self.write([self.row("eb", messages="8")]))
        self.assertEqual(len(changed.differences), 1)

    def test_rows_that_were_not_published_are_counted(self):
        result = compare_file(self.write([self.row()]), self.write([self.row(rep="60")]))
        self.assertEqual((result.compared, result.missing), (0, 1))

    def test_other_columns_or_costs_are_refused(self):
        other = self.write([self.row()])
        other.write_text("experiment,sweep\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            compare_file(self.write([self.row()]), other)
        costs = self.write([self.row()[:-1] + ("d",)])
        with self.assertRaises(ValueError):
            compare_file(self.write([self.row()]), costs)


if __name__ == "__main__":
    unittest.main()
