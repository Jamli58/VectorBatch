"""Runs design (a) or (b) of Section III-C of the paper, as the scenario's configuration says: (b) with
PBFT or HotStuff, or on a DAG (Bullshark over a Narwhal DAG)."""
from __future__ import annotations

import random

from vbsim.event.baseline import BaselineReport, BaselineScenario
from vbsim.event.design_a import run_design_a
from vbsim.event.design_b import run_design_b
from vbsim.event.design_dag import run_design_dag


def run_design(scenario: BaselineScenario, rng: random.Random) -> BaselineReport:
    if scenario.config.design == "a":
        return run_design_a(scenario, rng)
    return (run_design_dag if scenario.config.protocol == "dag" else run_design_b)(scenario, rng)
