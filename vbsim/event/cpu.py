"""CPU costs of a validator, from primitive rates measured on the experiment machine (bench.py).

Phase 1 hashes every replica of S_i and the ceil(log2 M) nodes of its authentication path (the
proof pi_{S_i} that the owner sends at setup); the owner's signature on the root cm is checked
once at setup, not in every task. Every message is signed once by its sender and checked once
by each receiver. Tallying and commit counting touch each vote entry once; their cost per entry,
`entry`, is an assumption about a native implementation (default 1 ns), not a measurement.
"""
from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import astuple, dataclass
from pathlib import Path

from vbsim.bench import Rate

DEFAULT_ENTRY = 1e-9
NODE_BYTES = 128        # an openssl block up to this size stands for one Merkle node (65 bytes)
MERKLE_NODE = 65        # 0x01 || left || right, used when no small block was measured


@dataclass(frozen=True)
class CpuCosts:
    """Seconds per signature, per verification, per byte of bulk SHA-256, per Merkle node, and
    per vote entry counted."""
    sign: float
    verify: float
    hash_byte: float
    hash_node: float
    entry: float = DEFAULT_ENTRY

    def __post_init__(self) -> None:
        if any(not value >= 0 for value in astuple(self)):
            raise ValueError(f"CPU costs must be non-negative, got {self}")


def _per_second(rates: Sequence[Rate], primitive: str, operation: str) -> float:
    for rate in rates:
        if (rate.source, rate.primitive, rate.operation) == ("openssl", primitive, operation):
            return rate.per_second
    raise ValueError(f"no openssl rate for {primitive} {operation}")


def from_rates(rates: Sequence[Rate], scheme: str, entry: float = DEFAULT_ENTRY) -> CpuCosts:
    """Costs for the signature scheme `scheme` (rsa2048 or ed25519) from openssl rates; bulk
    hashing from the largest SHA-256 block measured, a Merkle node from the smallest one."""
    sign, verify = _per_second(rates, scheme, "sign"), _per_second(rates, scheme, "verify")
    hashes = sorted((r for r in rates if (r.source, r.primitive, r.operation) == ("openssl", "sha256", "hash")),
                    key=lambda r: r.size)
    if not hashes:
        raise ValueError("no openssl rate for SHA-256")
    hash_byte = 1.0 / (hashes[-1].per_second * hashes[-1].size)
    hash_node = 1.0 / hashes[0].per_second if hashes[0].size <= NODE_BYTES else MERKLE_NODE * hash_byte
    return CpuCosts(1.0 / sign, 1.0 / verify, hash_byte, hash_node, entry)


def load_costs(path: Path, scheme: str, entry: float = DEFAULT_ENTRY) -> CpuCosts:
    """Costs from the crypto.csv that `python3 -m vbsim.bench` writes."""
    try:
        with Path(path).open(newline="", encoding="utf-8") as handle:
            rates = [Rate(row["primitive"], row["operation"], int(row["size"]), float(row["per_second"]),
                          row["source"]) for row in csv.DictReader(handle)]
    except (OSError, KeyError, ValueError) as error:
        raise ValueError(f"cannot read the rates of {path}: {error}") from error
    return from_rates(rates, scheme, entry)


def path_length(m: int) -> int:
    """Nodes on an authentication path in a Merkle tree over M items: ceil(log2 M)."""
    if m < 1:
        raise ValueError(f"the dataset needs at least one item, got M = {m}")
    return (m - 1).bit_length()


def local_check_cost(costs: CpuCosts, held: int, m: int, item_bytes: int) -> float:
    """Phase 1 at one validator: hash its |S_i| replicas and their authentication paths."""
    if held < 0 or item_bytes < 0:
        raise ValueError(f"need non-negative |S_i| and item size, got {held} and {item_bytes}")
    return held * (item_bytes * costs.hash_byte + path_length(m) * costs.hash_node)
