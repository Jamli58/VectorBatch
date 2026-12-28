"""Worlds, networks and signature suites built from the parameters of a point (DESIGN.md, Section 9).

A world is the allocation, the roles (f = br n Byzantine and c = er n corrupted validators, rounded
as params.count_of does) and the replica states: each replica on a corrupted or Byzantine
validator is corrupted with probability eta (eta_byz = eta). Placement `uniform` gives every item
r holders; `zipf` gives item j a replication proportional to its Zipf popularity within a budget
of `budget` replicas per item on average, raised to at least `floor`.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from vbsim.allocation import Allocation, uniform, with_floor, with_replication, zipf_replication
from vbsim.bits import mask_of
from vbsim.encoding import SUITES, Suite
from vbsim.event.network import NetworkConfig
from vbsim.experiments.spec import Point
from vbsim.params import count_of
from vbsim.replicas import ReplicaStates, independent
from vbsim.roles import Roles, aware, oblivious
from vbsim.truth import ItemTruth, item_truths

MBIT = 1e6 / 8
PLACEMENTS = ("uniform", "zipf")
ADVERSARIES = ("oblivious", "aware")


@dataclass(frozen=True)
class World:
    alloc: Allocation
    roles: Roles
    states: ReplicaStates
    truths: tuple[ItemTruth, ...]


def place(rng: random.Random, p: Point) -> Allocation:
    n, m = int(p["n"]), int(p["m"])
    kind = str(p.get("placement", "uniform"))
    if kind == "uniform":
        return uniform(rng, n, m, int(p["r"]))
    if kind == "zipf":
        reps = zipf_replication(n, m, int(p["budget"]) * m, float(p["zipf_s"]))
        return with_replication(rng, n, with_floor(reps, int(p["floor"]), n))
    raise ValueError(f"unknown placement {kind!r}; choose one of {PLACEMENTS}")


def with_leader(roles: Roles, leader: int = 0) -> Roles:
    """The roles with validator `leader` Byzantine: it trades roles with the lowest-numbered
    Byzantine validator (no change if there is none, or if `leader` is Byzantine already)."""
    if roles.f == 0 or roles.byzantine >> leader & 1:
        return roles
    bit = 1 << leader
    other = roles.byzantine & -roles.byzantine
    corrupted = roles.corrupted & ~bit | (other if roles.corrupted & bit else 0)
    return Roles(roles.n, roles.byzantine & ~other | bit, corrupted)


def draw_roles(rng: random.Random, alloc: Allocation, br: float, er: float, adversary: str = "oblivious",
               leader: bool = False) -> Roles:
    """Byzantine validators chosen independently of the allocation or by the local search of
    Section VI-A; with `leader`, validator 0 (the first leader of design (b)) is one of them."""
    f, c = count_of(br, alloc.n), count_of(er, alloc.n)
    if adversary == "aware":
        roles = aware(rng, alloc, f, c)
    elif adversary == "oblivious":
        roles = oblivious(rng, alloc.n, f, c)
    else:
        raise ValueError(f"unknown adversary {adversary!r}; choose one of {ADVERSARIES}")
    return with_leader(roles) if leader else roles


def make_world(rng: random.Random, alloc: Allocation, roles: Roles, eta: float) -> World:
    states = independent(rng, alloc, roles, eta, eta)
    return World(alloc, roles, states, item_truths(alloc, roles, states))


def vb_world(rng: random.Random, p: Point, adversary: str = "oblivious", leader: bool = False) -> World:
    alloc = place(rng, p)
    roles = draw_roles(rng, alloc, float(p["br"]), float(p["er"]), adversary, leader)
    return make_world(rng, alloc, roles, float(p["eta"]))


def network_of(p: Point) -> NetworkConfig:
    """Link delay U(delay, delay + jitter), `bandwidth` Mbit/s up and down; before GST the policy
    `pre_gst`, with the first half of the validators on one side of a partition and random extra
    delays of up to GST."""
    bandwidth = float(p["bandwidth"]) * MBIT
    gst, policy = float(p.get("gst", 0.0)), str(p.get("pre_gst", "none"))
    side = mask_of(range(int(p["n"]) // 2)) if policy == "partition" else 0
    return NetworkConfig(latency=float(p["delay"]), jitter=float(p["jitter"]), uplink=bandwidth,
                         downlink=bandwidth, gst=gst, pre_gst=policy, pre_gst_max=gst if policy == "random" else 0.0,
                         side=side)


def suite_of(p: Point) -> Suite:
    name = str(p["suite"])
    if name not in SUITES:
        raise ValueError(f"unknown signature suite {name!r}; choose one of {tuple(SUITES)}")
    return SUITES[name]


def scheme_of(suite: Suite) -> str:
    """The signature scheme whose measured costs apply: rsa2048 or ed25519."""
    return suite.name.split("-")[0]
