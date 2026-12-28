import csv
import logging
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from vbsim.bench import Rate, write_rates
from vbsim.experiments.calibrate import csa_key
from vbsim.experiments.runner import Options, header, run_experiments
from vbsim.experiments.spec import Experiment, make_row, sweep

ROOT = Path(__file__).resolve().parent.parent
RATES = (Rate("rsa2048", "sign", 2048, 1000.0, "openssl"), Rate("rsa2048", "verify", 2048, 30000.0, "openssl"),
         Rate("ed25519", "sign", 253, 20000.0, "openssl"), Rate("ed25519", "verify", 253, 8000.0, "openssl"),
         Rate("sha256", "hash", 64, 3e6, "openssl"), Rate("sha256", "hash", 65536, 30000.0, "openssl"))


def write_costs(directory):
    path = Path(directory) / "crypto.csv"
    write_rates(path, RATES)
    return path


def _sweeps(profile):
    return (sweep("a", "a", (1, 2)),) if profile == "quick" else (sweep("a", "a", (1, 2, 3)),)


def _run(point, seed, context):
    a = point["a"]
    if a == 99:
        raise RuntimeError("boom")
    if a == 98:
        return (make_row("s1", {"undeclared": 1.0}),)
    return (make_row("s1", {"v": float(a), "w": seed % 3}), make_row("s2", {"v": 2.0 * a}))


def _calibrated_run(point, seed, context):
    return (make_row("s1", {"v": context.calibrated(csa_key(point)), "w": 0}),)


def _csa(point):
    return (csa_key(point),)


TOY = Experiment("toy", "Toy", (("a", 1), ("b", "x")), ("a",), ("v", "w"), _sweeps, (("quick", 2), ("full", 3)),
                 _run)
FAILING = Experiment("failing", "Failing", (("a", 1),), ("a",), ("v", "w"), lambda p: (sweep("a", "a", (1, 98, 99)),),
                     (("quick", 1), ("full", 1)), _run)
CALIBRATED = Experiment("calibrated", "Calibrated", (("n", 6), ("m", 10), ("r", 3), ("k", 2), ("beta", 0.5)), ("n",),
                        ("v", "w"), lambda p: (sweep("m", "m", (10, 12)),), (("quick", 2), ("full", 2)),
                        _calibrated_run, _csa)


def read(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    return tuple(rows[0]), [dict(zip(rows[0], row)) for row in rows[1:]]


class RunnerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.costs = write_costs(self.out)
        logging.disable(logging.CRITICAL)

    def tearDown(self):
        logging.disable(logging.NOTSET)
        self.tmp.cleanup()

    def options(self, profile="quick", **changes):
        fields = {"profile": profile, "out": self.out, "costs": self.costs, "master": 1} | changes
        return Options(**fields)

    def test_one_row_per_point_run_and_series_under_the_experiments_header(self):
        self.assertEqual(run_experiments((TOY,), self.options()), 0)
        columns, rows = read(self.out / "toy.csv")
        self.assertEqual(columns, header(TOY))
        self.assertEqual(columns[:6], ("experiment", "sweep", "x", "rep", "seed", "series"))
        self.assertEqual(len(rows), 2 * 2 * 2)
        s2 = [r for r in rows if r["series"] == "s2"]
        self.assertTrue(all(r["w"] == "" and r["b"] == "x" for r in s2))
        point = TOY.points("quick")[1]
        expected = str(TOY.seed(1, point, 1))
        self.assertTrue(any(r["x"] == "2" and r["rep"] == "1" and r["seed"] == expected for r in rows))

    def test_a_second_invocation_runs_only_the_missing_rows(self):
        run_experiments((TOY,), self.options())
        _, before = read(self.out / "toy.csv")
        self.assertEqual(run_experiments((TOY,), self.options("full")), 0)
        _, after = read(self.out / "toy.csv")
        self.assertEqual(len(after), 3 * 3 * 2)
        self.assertEqual(after[:len(before)], before)
        keys = [(r["x"], r["rep"], r["series"]) for r in after]
        self.assertEqual(len(set(keys)), len(keys))

    def test_reps_and_sweeps_can_be_narrowed(self):
        run_experiments((TOY,), self.options("full", reps=1))
        self.assertEqual(len(read(self.out / "toy.csv")[1]), 3 * 2)
        with self.assertRaises(ValueError):
            run_experiments((TOY,), self.options(sweeps=("nope",)))

    def test_a_file_with_another_header_is_refused(self):
        (self.out / "toy.csv").write_text("experiment,sweep\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            run_experiments((TOY,), self.options())

    def test_rows_of_another_master_seed_are_refused(self):
        run_experiments((TOY,), self.options())
        with self.assertRaises(ValueError):
            run_experiments((TOY,), self.options("full", master=2))

    def test_rows_of_other_code_or_costs_are_refused(self):
        run_experiments((TOY,), self.options())
        path = self.out / "toy.csv"
        columns, rows = read(path)
        rows[0]["code"] = "deadbeef0000"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(columns)
            writer.writerows([r[c] for c in columns] for r in rows)
        with self.assertRaises(ValueError):
            run_experiments((TOY,), self.options("full"))

    def test_failing_runs_are_reported_and_the_others_are_kept(self):
        logging.disable(logging.NOTSET)
        with self.assertLogs("vbsim.experiments", level="ERROR") as logs:
            self.assertEqual(run_experiments((FAILING,), self.options()), 1)
        text = "\n".join(logs.output)
        self.assertIn("boom", text)
        self.assertIn("undeclared", text)
        self.assertEqual([r["x"] for r in read(self.out / "failing.csv")[1]], ["1", "1"])

    def test_the_manifest_records_each_invocation(self):
        run_experiments((TOY,), self.options())
        run_experiments((TOY,), self.options("full"))
        _, lines = read(self.out / "manifest.csv")
        self.assertEqual([(m["profile"], m["runs"], m["failures"]) for m in lines],
                         [("quick", "4", "0"), ("full", "5", "0")])
        self.assertTrue(all(len(m["code"]) == 12 and m["master"] == "1" for m in lines))

    def test_without_the_costs_file_nothing_runs(self):
        with self.assertRaises(FileNotFoundError) as caught:
            run_experiments((TOY,), self.options(costs=self.out / "missing.csv"))
        self.assertIn("vbsim.bench", str(caught.exception))
        self.assertFalse((self.out / "toy.csv").exists())

    def test_calibrations_are_computed_once_and_stored(self):
        run_experiments((CALIBRATED,), self.options())
        run_experiments((CALIBRATED,), self.options(reps=3))
        _, stored = read(self.out / "calibration.csv")
        self.assertEqual(sorted(s["key"] for s in stored), ["csa;n=6;m=10;r=3;k=2;beta=0.5",
                                                             "csa;n=6;m=12;r=3;k=2;beta=0.5"])
        _, rows = read(self.out / "calibrated.csv")
        values = {s["key"].split(";")[2]: s["value"] for s in stored}
        self.assertTrue(all(r["v"] == values[f"m={r['m']}"] for r in rows))

    def test_parallel_workers_write_the_same_rows(self):
        run_experiments((TOY,), self.options("full"))
        serial = sorted(tuple(r[c] for c in header(TOY) if c != "wall") for r in read(self.out / "toy.csv")[1])
        with tempfile.TemporaryDirectory() as other:
            write_costs(other)
            run_experiments((TOY,), self.options("full", out=Path(other), costs=Path(other) / "crypto.csv",
                                                 workers=2))
            parallel = sorted(tuple(r[c] for c in header(TOY) if c != "wall") for r in read(Path(other) / "toy.csv")[1])
        self.assertEqual(parallel, serial)


class HashSeedTest(unittest.TestCase):
    def test_rows_do_not_depend_on_the_hash_seed(self):
        outputs = []
        with tempfile.TemporaryDirectory() as tmp:
            for hash_seed in ("1", "2"):
                out = Path(tmp) / hash_seed
                costs = write_costs(Path(tmp)) if hash_seed == "1" else Path(tmp) / "crypto.csv"
                env = dict(os.environ, PYTHONHASHSEED=hash_seed)
                command = [sys.executable, "-m", "vbsim.experiments", "e2", "--profile", "quick", "--sweeps", "br",
                           "--reps", "1", "--out", str(out), "--costs", str(costs)]
                subprocess.run(command, cwd=ROOT, env=env, check=True, capture_output=True)
                columns, rows = read(out / "e2.csv")
                outputs.append([[r[c] for c in columns if c != "wall"] for r in rows])
        # per point: VectorBatch and EdgeBatch (8 series), CooperEDI and EdgeWatch (5 strategies each)
        self.assertEqual(len(outputs[0]), 3 * (8 + 2 * 5))
        self.assertEqual(sorted(outputs[0]), sorted(outputs[1]))


if __name__ == "__main__":
    unittest.main()
