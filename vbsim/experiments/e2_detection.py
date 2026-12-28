"""E2, detection: what each system concludes about the items, the replicas and the servers.

VectorBatch at vote level (votelevel.py), one series per Byzantine strategy: the item outcome
matrix and the replica confusion (honest and all scopes). EdgeBatch, ported (vbsim/edgebatch), on
the same allocation and replica states, one series per strategy of its Byzantine servers:
`rounds` rounds of one task per server, reputations carried, the last round scored per replica
and per server. CooperEDI and EdgeWatch at vote level (cooperedi.py, edgewatch.py; DESIGN.md,
Section 10), series coop_<strategy> and watch_<strategy> for VectorBatch's five strategies: the
replica confusion (honest and all scopes), the replicas of honest servers left without a verdict
(`replica_unjudged`), and in `conflicts` the items whose verdicts contradict each other
(peerscore.py).
"""
from __future__ import annotations

import random
from collections.abc import Callable

from vbsim.allocation import Allocation, server_items
from vbsim.cooperedi import coop_verdicts
from vbsim.edgebatch.params import EdgeParams
from vbsim.edgebatch.score import replica_confusion as edge_replica_confusion
from vbsim.edgebatch.score import server_confusion
from vbsim.edgebatch.task import STRATEGIES as EDGE_STRATEGIES
from vbsim.edgebatch.task import Adversary, EdgeTask, initial_state, make_proofs, run_round
from vbsim.edgewatch import watch_verdicts
from vbsim.experiments.measure import (EDGE_TASK_METRICS, ITEM_METRICS, Metrics, confusion_metrics, confusion_names,
                                       edge_task_metrics, item_metrics, timed)
from vbsim.experiments.spec import Context, Experiment, Point, Row, Sweep, sweep
from vbsim.experiments.world import World, vb_world
from vbsim.metrics import SCOPES, item_counts, replica_confusion
from vbsim.peerscore import ReplicaVerdicts, conflicting_items, judged_confusion, unjudged
from vbsim.replicas import ReplicaStates
from vbsim.roles import Roles
from vbsim.stats import run_seed
from vbsim.strategies import STRATEGIES, make_plan
from vbsim.votelevel import run_task

DEFAULTS = (("n", 60), ("m", 400), ("r", 40), ("br", 0.15), ("er", 0.10), ("eta", 1.0), ("k", 15), ("beta", 0.5),
            ("rounds", 3))
WORLD = ("n", "m", "r", "br", "er", "eta")
REPLICA_METRICS = tuple(name for scope in SCOPES for name in confusion_names(f"replica_{scope}"))
SERVER_METRICS = tuple(name for scope in SCOPES for name in confusion_names(f"server_{scope}"))
METRICS = ITEM_METRICS + REPLICA_METRICS + SERVER_METRICS + EDGE_TASK_METRICS + ("replica_unjudged",)
PeerRule = Callable[[Allocation, Roles, ReplicaStates, str], ReplicaVerdicts]
PEERS: tuple[tuple[str, PeerRule], ...] = (("coop", coop_verdicts), ("watch", watch_verdicts))


def sweeps(profile: str) -> tuple[Sweep, ...]:
    if profile == "quick":
        return (sweep("br", "br", (0.0, 0.15, 0.30)), sweep("er", "er", (0.03, 0.20)), sweep("eta", "eta", (0.1, 1.0)))
    return (sweep("br", "br", (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)),
            sweep("er", "er", (0.03, 0.05, 0.10, 0.15, 0.20)), sweep("eta", "eta", (0.05, 0.1, 0.25, 0.5, 1.0)))


def vectorbatch(world: World, strategy: str) -> Metrics:
    plan = make_plan(strategy, world.alloc, world.roles, world.states, world.truths)
    outcome = run_task(world.alloc.n, world.truths, plan)
    metrics = item_metrics(item_counts(world.truths, outcome))
    for scope in SCOPES:
        confusion = replica_confusion(world.alloc, world.roles, world.states, plan, scope)
        metrics = metrics | confusion_metrics(f"replica_{scope}", confusion)
    return metrics


def edge_tasks(world: World, p: Point, strategy: str, rng: random.Random) -> tuple[EdgeTask, ...]:
    """`rounds` rounds of one task per server, each in a fresh random order, the proofs drawn once
    and the reputations carried; the tasks of the last round."""
    n, rounds = world.alloc.n, int(p["rounds"])
    if rounds < 1:
        raise ValueError(f"EdgeBatch needs at least one round, got rounds = {rounds}")
    params = EdgeParams(k=int(p["k"]), beta=float(p["beta"]))
    holdings = server_items(world.alloc)
    proofs = make_proofs(rng, world.alloc, world.states, params.rho)
    adversary = Adversary(world.roles.byzantine, strategy)
    state, tasks = initial_state(holdings, params), ()
    for _ in range(rounds):
        tasks, state = run_round(rng, holdings, proofs, state, rng.sample(range(n), n), adversary, params)
    return tasks


def edgebatch(world: World, p: Point, strategy: str, rng: random.Random) -> Metrics:
    tasks = edge_tasks(world, p, strategy, rng)
    metrics = edge_task_metrics(tasks)
    byzantine = world.roles.byzantine
    for scope in SCOPES:
        metrics = (metrics
                   | confusion_metrics(f"replica_{scope}", edge_replica_confusion(world.alloc, world.states, tasks,
                                                                                  byzantine, scope))
                   | confusion_metrics(f"server_{scope}", server_confusion(world.alloc, world.states, tasks,
                                                                           byzantine, scope)))
    return metrics


def peer(world: World, rule: PeerRule, strategy: str) -> Metrics:
    """CooperEDI or EdgeWatch: verdicts per replica, scored as VectorBatch's replicas."""
    alloc, roles, states = world.alloc, world.roles, world.states
    verdicts = rule(alloc, roles, states, strategy)
    plan = make_plan(strategy, alloc, roles, states, world.truths)
    metrics = {"replica_unjudged": unjudged(alloc, roles, verdicts),
               "conflicts": conflicting_items(alloc, roles, states, verdicts)}
    for scope in SCOPES:
        metrics |= confusion_metrics(f"replica_{scope}", judged_confusion(alloc, roles, states, verdicts, plan, scope))
    return metrics


def run(point: Point, seed: int, context: Context) -> tuple[Row, ...]:
    world = vb_world(random.Random(seed), point)
    rows = [timed(strategy, lambda s=strategy: vectorbatch(world, s)) for strategy in STRATEGIES]
    for strategy in EDGE_STRATEGIES:
        series = f"eb_{strategy}"
        rng = random.Random(run_seed(seed, series))
        rows.append(timed(series, lambda s=strategy, g=rng: edgebatch(world, point, s, g)))
    for system, rule in PEERS:
        rows.extend(timed(f"{system}_{strategy}", lambda r=rule, s=strategy: peer(world, r, s))
                    for strategy in STRATEGIES)
    return tuple(rows)


def weight(point: Point) -> float:
    return float(point["n"]) * float(point["m"])


EXPERIMENT = Experiment("e2", "Detection: items, replicas and servers", DEFAULTS, WORLD, METRICS, sweeps,
                        (("quick", 2), ("full", 50)), run, weight=weight)
