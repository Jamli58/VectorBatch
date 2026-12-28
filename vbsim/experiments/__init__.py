"""The experiments of DESIGN.md, Section 9: E1 to E6 (E7, computation, is part of E4's rows).

python3 -m vbsim.experiments runs them (runner.py), python3 -m vbsim.experiments.summary summarizes
their rows (summary.py).
"""
from vbsim.experiments import e1_payload, e2_detection, e3_placement, e4_scale, e5_sync, e6_designs

EXPERIMENTS = {e.EXPERIMENT.name: e.EXPERIMENT
               for e in (e1_payload, e2_detection, e3_placement, e4_scale, e5_sync, e6_designs)}
