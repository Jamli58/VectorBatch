"""The data of Fig. 3 (Section VI-B): exact reachability curves against an allocation-oblivious adversary."""
from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from vbsim.reachability import FS, M, N, columns, curves, main


class CurvesTest(unittest.TestCase):
    def test_default_replication_matches_section_vi(self) -> None:
        # r = 40, f = 15: the numbers that Section VI-B quotes from Fig. 3.
        (row,) = curves(N, M, (15,), (40,))
        self.assertEqual(row.r, 40)
        self.assertAlmostEqual(row.psafe[0], 0.0221, places=4)
        self.assertAlmostEqual(row.items[0], 3.793, places=3)

    def test_every_item_is_regular_from_3f_plus_1(self) -> None:
        for f in FS:
            below, at = curves(N, M, (f,), (3 * f, 3 * f + 1))
            self.assertGreater(below.items[0], 0.0)
            self.assertLess(below.psafe[0], 1.0)
            self.assertEqual((at.items[0], at.psafe[0]), (0.0, 1.0))

    def test_rows_follow_the_replication_factors_and_series(self) -> None:
        rows = curves(N, M, FS, range(1, N + 1))
        self.assertEqual([row.r for row in rows], list(range(1, N + 1)))
        self.assertTrue(all(len(row.psafe) == len(row.items) == len(FS) for row in rows))

    def test_rejects_impossible_settings(self) -> None:
        for n, m, fs, rs in ((N, 0, FS, (40,)), (N, M, (20,), (40,)), (N, M, (-1,), (40,)),
                             (N, M, FS, (0,)), (N, M, FS, (N + 1,))):
            with self.subTest(n=n, m=m, fs=fs, rs=rs), self.assertRaises(ValueError):
                curves(n, m, fs, rs)


class CommandTest(unittest.TestCase):
    def test_writes_the_csv_that_fig_3_reads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(main(["--out", tmp]), 0)
            with (Path(tmp) / "reachability.csv").open(newline="", encoding="utf-8") as handle:
                lines = list(csv.reader(handle))
        expected = ("r",) + tuple(c for f in FS for c in (f"psafe_f{f}", f"items_f{f}"))
        self.assertEqual(columns(FS), expected)
        self.assertEqual(tuple(lines[0]), expected)
        self.assertEqual(len(lines), N + 1)
        row = dict(zip(lines[0], lines[40]))
        (exact,) = curves(N, M, (15,), (40,))
        self.assertEqual((row["r"], float(row["psafe_f15"]), float(row["items_f15"])),
                         ("40", exact.psafe[0], exact.items[0]))

    def test_reports_an_output_it_cannot_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blocker = Path(tmp) / "file"
            blocker.write_text("not a directory", encoding="utf-8")
            with self.assertLogs("vbsim.reachability", level="ERROR"):
                self.assertEqual(main(["--out", str(blocker)]), 2)


if __name__ == "__main__":
    unittest.main()
