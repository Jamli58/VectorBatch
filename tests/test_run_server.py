"""run_server.sh, the whole run on the experiment server (DESIGN.md, Section 7), driven by a stand-in for python3
that records how it is called and plays its part: the bench writes crypto.csv, and the exit status of the tests,
the validation and the experiments comes from the environment."""
import os
import re
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "run_server.sh"
STAND_IN = """#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$CALLS"
case "$1 $2" in
  "-m unittest") exit "${TESTS_STATUS:-0}" ;;
  "-m vbsim.validate") exit "${VALIDATE_STATUS:-0}" ;;
  "-m vbsim.bench") mkdir -p "$4" && echo costs > "$4/crypto.csv" ;;
  "-m vbsim.experiments") case "$*" in *--list*) ;; *) exit "${RUN_STATUS:-0}" ;; esac ;;
esac
"""
SETTINGS = ("VBSIM_PYTHON", "VBSIM_PROFILE", "VBSIM_OUT", "VBSIM_WORKERS")


class RunServerTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.out = self.root / "results"
        self.calls = self.root / "calls"

    def run_script(self, **env):
        stand_in = self.root / "python3"
        stand_in.write_text(STAND_IN, encoding="utf-8")
        stand_in.chmod(0o755)
        environ = {key: value for key, value in os.environ.items() if key not in SETTINGS}
        environ |= {"VBSIM_PYTHON": str(stand_in), "VBSIM_OUT": str(self.out), "VBSIM_WORKERS": "3",
                    "CALLS": str(self.calls)} | env
        done = subprocess.run(["bash", str(SCRIPT)], env=environ, capture_output=True, text=True, timeout=60)
        calls = self.calls.read_text(encoding="utf-8").splitlines() if self.calls.exists() else []
        return done.returncode, [call for call in calls if call.startswith("-m ")]

    def archives(self):
        return sorted(self.root.glob("results-*.tgz"))

    def steps(self, profile="full", workers="3", bench=True):
        out = str(self.out)
        return (["-m unittest discover -s tests -t .", "-m vbsim.validate"]
                + ([f"-m vbsim.bench --out {out}"] if bench else [])
                + [f"-m vbsim.experiments --all --profile {profile} --out {out} --list",
                   f"-m vbsim.experiments --all --profile {profile} --out {out} --workers {workers}",
                   f"-m vbsim.experiments.summary --results {out}"])

    def test_a_first_run_checks_measures_runs_summarises_and_archives_with_its_log(self):
        status, calls = self.run_script()
        self.assertEqual((status, calls), (0, self.steps()))
        [archive] = self.archives()
        with tarfile.open(archive) as tar:
            self.assertLessEqual({"results/server.log", "results/crypto.csv"}, set(tar.getnames()))
        last = (self.out / "server.log").read_text(encoding="utf-8").strip().splitlines()[-1]
        self.assertIn("status 0", last)

    def test_a_second_run_keeps_the_crypto_costs_that_the_rows_written_so_far_depend_on(self):
        self.out.mkdir()
        (self.out / "crypto.csv").write_text("measured before\n", encoding="utf-8")
        status, calls = self.run_script()
        self.assertEqual((status, calls), (0, self.steps(bench=False)))
        self.assertEqual((self.out / "crypto.csv").read_text(encoding="utf-8"), "measured before\n")

    def test_failed_runs_still_get_summaries_and_an_archive_and_set_the_exit_status(self):
        status, calls = self.run_script(RUN_STATUS="1")
        self.assertEqual((status, calls), (1, self.steps()))
        self.assertEqual(len(self.archives()), 1)

    def test_nothing_runs_after_a_failed_check(self):
        for failing, done in (("TESTS_STATUS", 1), ("VALIDATE_STATUS", 2)):
            with self.subTest(failing=failing):
                self.calls.unlink(missing_ok=True)
                status, calls = self.run_script(**{failing: "1"})
                self.assertNotEqual(status, 0)
                self.assertEqual(calls, self.steps()[:done])
                self.assertEqual(self.archives(), [])

    def test_the_profile_and_the_workers_come_from_the_environment(self):
        status, calls = self.run_script(VBSIM_PROFILE="quick", VBSIM_WORKERS="5")
        self.assertEqual((status, calls), (0, self.steps("quick", "5")))

    def test_by_default_at_least_one_worker_and_no_more_than_the_processors(self):
        status, calls = self.run_script(VBSIM_WORKERS="")
        workers = int(re.search(r"--workers (\d+)$", calls[4]).group(1))
        self.assertEqual(status, 0)
        self.assertTrue(1 <= workers <= os.cpu_count(), workers)


if __name__ == "__main__":
    unittest.main()
