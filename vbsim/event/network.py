"""Links of the event-level simulator: latency, jitter, bandwidth, and partial synchrony.

After GST a copy crosses its link in latency + U(0, jitter), so delta = latency + jitter bounds
the propagation delay (serialization on the uplink and downlink, which depends on the message
sizes, comes on top and is modelled by the engine). A copy that leaves before GST is delayed by
the pre-GST policy, always within what partial synchrony allows, arrival by GST + delta:
  none       no extra delay (synchronous from the start);
  hold       every copy arrives as if sent at GST (the worst case the model allows);
  random     an extra delay U(0, pre_gst_max), capped at GST + delta;
  partition  copies between the two sides of the mask `side` are held until GST, others not.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

POLICIES = ("none", "hold", "random", "partition")


@dataclass(frozen=True)
class NetworkConfig:
    """Times in seconds, bandwidths in bytes per second per node (math.inf: no limit)."""
    latency: float = 0.02
    jitter: float = 0.0
    uplink: float = math.inf
    downlink: float = math.inf
    gst: float = 0.0
    pre_gst: str = "none"
    pre_gst_max: float = 0.0
    side: int = 0

    def __post_init__(self) -> None:
        if min(self.latency, self.jitter, self.gst, self.pre_gst_max) < 0 or self.side < 0:
            raise ValueError("latency, jitter, GST, pre_gst_max and the side mask must be non-negative")
        if not (self.uplink > 0 and self.downlink > 0):
            raise ValueError(f"bandwidths must be positive, got {self.uplink} and {self.downlink}")
        if self.pre_gst not in POLICIES:
            raise ValueError(f"unknown pre-GST policy {self.pre_gst!r}; choose one of {POLICIES}")

    @property
    def delta(self) -> float:
        return self.latency + self.jitter


def propagation(config: NetworkConfig, rng: random.Random, sender: int, dest: int, depart: float) -> float:
    """Time at which a copy that leaves the sender's uplink at `depart` reaches the receiver."""
    base = depart + config.latency + (config.jitter * rng.random() if config.jitter else 0.0)
    if depart >= config.gst or config.pre_gst == "none":
        return base
    held = config.gst + (base - depart)
    if config.pre_gst == "hold":
        return held
    if config.pre_gst == "partition":
        crossing = bool(config.side >> sender & 1) != bool(config.side >> dest & 1)
        return held if crossing else base
    return min(base + config.pre_gst_max * rng.random(), config.gst + config.delta)
