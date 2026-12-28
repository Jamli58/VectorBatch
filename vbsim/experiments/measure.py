"""Metrics of the experiments' rows, read from the reports of vbsim's layers (DESIGN.md, Section 3.5).

Items: the outcome matrix of metrics.ItemCounts, a cell per pair (b_j, outcome) named
<truth>_<outcome>, with `undecisive` for the items that are not decisive; `wrong` counts decisive
items decided against b_j, `unverified` items left undecided. Replicas and EdgeBatch's servers: a
confusion per scope (honest, all), positives being corrupted replicas (servers holding one).
Traffic: bytes and messages sent by every host in the task, bytes and CPU seconds per honest
validator. Time: `latency` is the last decision of an honest validator, `end` the time at which
the last honest validator is done with the task, `finished` the share of honest validators that
decided every item they learn with a verdict (an item left unverified is not decided), in every
system alike.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from statistics import fmean

from vbsim.edgebatch.task import EdgeTask
from vbsim.event.baseline import BaselineReport
from vbsim.event.edgeflow import EdgeFlowReport
from vbsim.event.engine import RunLog
from vbsim.event.vbrun import EventReport
from vbsim.experiments.spec import Row, make_row
from vbsim.metrics import Confusion, ItemCounts, item_counts, item_counts_by_item
from vbsim.tally import Verdict
from vbsim.truth import ItemTruth

Metrics = dict[str, float]
ITEM_ROWS = ("correct", "corrupted", "undecisive")
ITEM_COLUMNS = ("as_correct", "as_corrupted", "unverified")
CELLS = tuple(f"{row}_{column}" for row in ITEM_ROWS for column in ITEM_COLUMNS)
OUTCOME_METRICS = ("not_regular", "not_decisive", "unverified", "wrong", "partial", "conflicts", "violations")
ITEM_METRICS = CELLS + OUTCOME_METRICS
CONFUSION_FIELDS = ("tp", "fp", "fn", "tn", "precision", "recall", "f1", "fnr")
TRAFFIC_METRICS = ("bytes_task", "bytes_validator", "messages_task", "cpu_mean", "cpu_max")
TIME_METRICS = ("latency", "end", "finished")
EDGE_TASK_METRICS = ("tasks_corrupt", "tasks_unverified", "tried_mean")
EDGE_ROUND_METRICS = ("bytes_round", "messages_round", "latency_max") + EDGE_TASK_METRICS


def timed(series: str, compute: Callable[[], Mapping[str, float]]) -> Row:
    began = time.perf_counter()
    metrics = compute()
    return make_row(series, metrics, time.perf_counter() - began)


def item_metrics(counts: ItemCounts) -> Metrics:
    cells = {name: counts.matrix[k // 3][k % 3] for k, name in enumerate(CELLS)}
    return cells | outcome_metrics(counts)


def outcome_metrics(counts: ItemCounts) -> Metrics:
    m = counts.matrix
    return {"not_regular": counts.not_regular, "not_decisive": sum(m[2]), "unverified": sum(row[2] for row in m),
            "wrong": m[0][1] + m[1][0], "partial": counts.partial, "conflicts": counts.conflicts,
            "violations": counts.bound_violations}


def confusion_names(prefix: str) -> tuple[str, ...]:
    return tuple(f"{prefix}_{field}" for field in CONFUSION_FIELDS)


def confusion_metrics(prefix: str, c: Confusion) -> Metrics:
    values = (c.tp, c.fp, c.fn, c.tn, c.precision, c.recall, c.f1, c.fnr)
    return dict(zip(confusion_names(prefix), values))


def _at(values: Sequence[float], host: int) -> float:
    """A host's entry; a validator that holds no item may run no node and have none."""
    return values[host] if host < len(values) else 0.0


def _per_host(logs: Sequence[RunLog], values: Callable[[RunLog], Sequence[float]]) -> list[float]:
    tables = [values(log) for log in logs]
    return [sum(_at(table, host) for table in tables) for host in range(max(map(len, tables), default=0))]


def traffic_over(logs: Sequence[RunLog], honest: Sequence[int]) -> Metrics:
    """Traffic and CPU of several runs (the tasks of a periodic run), added up host by host."""
    if not logs:
        raise ValueError("need at least one run log")
    sent = _per_host(logs, lambda log: [sum(counts.values()) for counts in log.sent_bytes])
    busy = _per_host(logs, lambda log: log.cpu_busy)
    cpu = [_at(busy, i) for i in honest]
    return {"bytes_task": sum(sent), "bytes_validator": fmean(_at(sent, i) for i in honest),
            "messages_task": sum(sum(counts.values()) for log in logs for counts in log.sent_messages),
            "cpu_mean": fmean(cpu), "cpu_max": max(cpu)}


def traffic_metrics(log: RunLog, honest: Sequence[int]) -> Metrics:
    return traffic_over((log,), honest)


def _last(values: Sequence[float]) -> float:
    return max(values) if values and not any(math.isnan(v) for v in values) else math.nan


def vb_event_metrics(report: EventReport, truths: tuple[ItemTruth, ...]) -> Metrics:
    honest = report.honest
    decisions = [t for i in honest for t in report.times(i, "decide")]
    ends = [_last(report.times(i, "complete") + report.times(i, "expire")) for i in honest]
    finished = fmean(bool(report.times(i, "complete")) for i in honest)
    timing = {"latency": _last(decisions), "end": _last(ends), "finished": finished}
    return traffic_metrics(report.log, honest) | outcome_metrics(item_counts(truths, report.outcome())) | timing


def _settled(report: BaselineReport, validator: int) -> bool:
    """Whether a validator decided by the deadline every item it learns, none of them unverified."""
    return report.finish(validator) is not None and all(
        verdict is not Verdict.INCONCLUSIVE
        for learners, verdict in zip(report.learners, report.outcome) if validator in learners)


def baseline_metrics(report: BaselineReport, truths: tuple[ItemTruth, ...], deadline: float) -> Metrics:
    decisions = [t for times in report.decided for t in times.values()]
    finishes = [report.finish(i) for i in report.honest]
    timing = {"latency": _last(decisions), "end": max(deadline if t is None else t for t in finishes),
              "finished": fmean(_settled(report, i) for i in report.honest)}
    counts = item_counts_by_item(truths, report.columns())
    return traffic_metrics(report.log, report.honest) | outcome_metrics(counts) | timing


def edge_task_metrics(tasks: Sequence[EdgeTask]) -> Metrics:
    return {"tasks_corrupt": sum(t.verdict == "corrupt" for t in tasks),
            "tasks_unverified": sum(t.verdict == "unverified" for t in tasks),
            "tried_mean": fmean(t.counts.tried for t in tasks)}


def edge_round_metrics(reports: Sequence[EdgeFlowReport], n: int) -> Metrics:
    """One round of EdgeBatch tasks: per task and per round over all hosts (the servers, VerSC,
    the DON); per server over the round; latency per task."""
    task_bytes = [sum(sum(c.values()) for c in r.log.sent_bytes) for r in reports]
    task_messages = [sum(sum(c.values()) for c in r.log.sent_messages) for r in reports]
    server_bytes = [sum(sum(r.log.sent_bytes[s].values()) for r in reports) for s in range(n)]
    server_cpu = [sum(r.log.cpu_busy[s] for r in reports) for s in range(n)]
    ends = [r.end for r in reports]
    return {"bytes_task": fmean(task_bytes), "bytes_round": sum(task_bytes), "bytes_validator": fmean(server_bytes),
            "messages_task": fmean(task_messages), "messages_round": sum(task_messages),
            "cpu_mean": fmean(server_cpu), "cpu_max": max(server_cpu), "latency": fmean(ends),
            "latency_max": max(ends)} | edge_task_metrics([r.task for r in reports])
