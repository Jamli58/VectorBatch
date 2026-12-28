"""EdgeBatch, ported from its authors' public code, with Byzantine servers added.

params      the constants of Config.py
reputation  per-item reputations as bitmask levels
csa         combination selection, objective, assignment (SmartContract in EdgeBatch.py)
task        one verification task, settlement, rounds; Byzantine strategies (vbsim's addition)
setup       the placement and corruption model of GenRanData.py
score       replica- and server-level scores of the verdicts
"""
