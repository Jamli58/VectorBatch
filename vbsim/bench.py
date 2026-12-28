"""Costs of the cryptographic primitives on the experiment machine (E7; DESIGN.md, Section 7).

Runs `openssl speed -mr` for RSA-2048 and Ed25519 signatures and for SHA-256 on the given
block sizes, times SHA-256 through hashlib for reference (65 bytes is an interior Merkle node,
0x01 || left || right), and writes results/crypto.csv and results/host.csv. The CPU model of
the event-level simulator reads crypto.csv; the paper states the machine from host.csv.

Run: python3 -m vbsim.bench [--openssl PATH] [--seconds S] [--blocks 64 65536 ...] [--out DIR]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import os
import platform
import ssl
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

LOG = logging.getLogger("vbsim.bench")
OPENSSL = "openssl"
DEFAULT_BLOCKS = (64, 1024, 65536, 1048576)
HASHLIB_SIZES = (65, 1024, 65536)
REQUIRED = (("rsa2048", "sign"), ("rsa2048", "verify"), ("ed25519", "sign"), ("ed25519", "verify"),
            ("sha256", "hash"))
CSV_FIELDS = ("primitive", "operation", "size", "per_second", "microseconds", "source")


@dataclass(frozen=True)
class Rate:
    """`size` is the key size in bits for signatures and the bytes per call for hashing;
    `per_second` counts signatures, verifications or hash calls."""
    primitive: str
    operation: str
    size: int
    per_second: float
    source: str

    def __post_init__(self) -> None:
        if self.size < 1 or not self.per_second > 0:
            raise ValueError(f"invalid rate for {self.primitive} {self.operation}: size {self.size}, "
                             f"{self.per_second} per second")

    @property
    def microseconds(self) -> float:
        return 1e6 / self.per_second


def _numbers(fields: Sequence[str], line: str) -> tuple[float, ...]:
    try:
        return tuple(float(x) for x in fields)
    except ValueError as error:
        raise ValueError(f"cannot read the numbers of {line!r}") from error


def _need(fields: Sequence[str], count: int, line: str) -> None:
    if len(fields) < count:
        raise ValueError(f"{line!r} has {len(fields)} fields, expected at least {count}")


def _digest_name(name: str) -> str:
    return name.lower().replace("sha2-", "sha").replace("-", "")


def _signature_rates(name: str, bits: float, sign: float, verify: float) -> list[Rate]:
    return [Rate(name, "sign", int(bits), sign, OPENSSL), Rate(name, "verify", int(bits), verify, OPENSSL)]


def _parse_line(fields: Sequence[str], line: str, sizes: tuple[int, ...]) -> list[Rate]:
    tag = fields[0]
    if tag == "+F2":   # RSA: index, bits, sign/s, verify/s (OpenSSL 3.5+ appends more columns)
        _need(fields, 5, line)
        bits, sign, verify = _numbers(fields[2:5], line)
        return _signature_rates(f"rsa{int(bits)}", bits, sign, verify)
    if tag == "+F6":   # EdDSA: index, bits, name, sign/s, verify/s
        _need(fields, 6, line)
        bits, sign, verify = _numbers((fields[2],) + tuple(fields[4:6]), line)
        return _signature_rates(fields[3].lower(), bits, sign, verify)
    if tag == "+F":    # digest: index, name, then bytes per second for each block size of +H
        if not sizes:
            raise ValueError(f"{line!r} comes before the +H line that gives its block sizes")
        values = _numbers(fields[3:], line)
        if len(values) != len(sizes):
            raise ValueError(f"{line!r} gives {len(values)} rates for {len(sizes)} block sizes")
        return [Rate(_digest_name(fields[2]), "hash", s, v / s, OPENSSL) for s, v in zip(sizes, values)]
    return []


def parse_speed(text: str) -> tuple[Rate, ...]:
    """Rates from the machine-readable output of `openssl speed -mr` (OpenSSL 3.0 to 3.6)."""
    rates: list[Rate] = []
    sizes: tuple[int, ...] = ()
    for raw in text.splitlines():
        line = raw.strip()
        fields = line.split(":")
        if fields[0] == "+H":
            sizes = tuple(int(x) for x in _numbers(fields[1:], line))
            if not sizes or min(sizes) < 1:
                raise ValueError(f"{line!r} gives no valid block size")
        else:
            rates.extend(_parse_line(fields, line, sizes))
    return tuple(rates)


def require_rates(rates: Sequence[Rate]) -> None:
    have = {(r.primitive, r.operation) for r in rates}
    missing = [f"{p} {o}" for p, o in REQUIRED if (p, o) not in have]
    if missing:
        raise ValueError(f"no rate for {', '.join(missing)}; use OpenSSL 3 (the LibreSSL of macOS "
                         f"/usr/bin/openssl does not measure Ed25519)")


def speed_commands(openssl: str, seconds: int, blocks: Sequence[int]) -> tuple[tuple[str, ...], ...]:
    if seconds < 1 or not blocks or min(blocks) < 1:
        raise ValueError(f"need seconds >= 1 and positive block sizes, got {seconds} and {tuple(blocks)}")
    base = (openssl, "speed", "-mr", "-seconds", str(seconds))
    return (base + ("rsa2048", "ed25519"),) + tuple(base + ("-bytes", str(b), "-evp", "sha256") for b in blocks)


def _run(command: Sequence[str], timeout: float) -> str:
    try:
        done = subprocess.run(command, capture_output=True, text=True, check=True, timeout=timeout)
    except FileNotFoundError as error:
        raise RuntimeError(f"{command[0]!r} not found; install OpenSSL 3 or pass --openssl") from error
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"{' '.join(command)} exited with {error.returncode}: {error.stderr.strip()[:400]}") \
            from error
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"{' '.join(command)} took longer than {timeout} s") from error
    return done.stdout + "\n" + done.stderr


def hashlib_rate(size: int, min_seconds: float) -> Rate:
    """SHA-256 calls per second through Python's hashlib, timed for at least min_seconds."""
    if size < 1 or not min_seconds > 0:
        raise ValueError(f"need size >= 1 and min_seconds > 0, got {size} and {min_seconds}")
    data, calls, batch = bytes(size), 0, 1
    start = time.perf_counter()
    elapsed = 0.0
    while elapsed < min_seconds:
        for _ in range(batch):
            hashlib.sha256(data).digest()
        calls += batch
        batch *= 2
        elapsed = time.perf_counter() - start
    return Rate("sha256", "hash", size, calls / elapsed, "hashlib")


def measure(openssl: str, seconds: int, blocks: Sequence[int], hashlib_seconds: float) -> tuple[Rate, ...]:
    rates: list[Rate] = []
    for command in speed_commands(openssl, seconds, blocks):
        LOG.info("running %s", " ".join(command))
        rates.extend(parse_speed(_run(command, timeout=30 * seconds + 120)))
    rates.extend(hashlib_rate(size, hashlib_seconds) for size in HASHLIB_SIZES)
    require_rates(rates)
    return tuple(rates)


def _quiet(command: Sequence[str]) -> str:
    try:
        done = subprocess.run(command, capture_output=True, text=True, check=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as error:
        LOG.warning("%s failed: %s", " ".join(command), error)
        return "unknown"
    return done.stdout.strip() or "unknown"


def _read_text(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def cpu_model() -> str:
    for line in _read_text("/proc/cpuinfo").splitlines():
        if line.lower().startswith("model name"):
            return line.split(":", 1)[1].strip()
    if sys.platform == "darwin":
        return _quiet(("sysctl", "-n", "machdep.cpu.brand_string"))
    return platform.processor() or "unknown"


def memory_bytes() -> str:
    for line in _read_text("/proc/meminfo").splitlines():
        if line.startswith("MemTotal:"):
            return str(int(line.split()[1]) * 1024)
    if sys.platform == "darwin":
        return _quiet(("sysctl", "-n", "hw.memsize"))
    return "unknown"


def host_info(openssl: str) -> dict[str, str]:
    return {"platform": platform.platform(), "machine": platform.machine() or "unknown", "cpu": cpu_model(),
            "cpus": str(os.cpu_count() or "unknown"), "memory_bytes": memory_bytes(),
            "python": platform.python_version(), "openssl": _quiet((openssl, "version")),
            "python_openssl": ssl.OPENSSL_VERSION}


def write_rates(path: Path, rates: Sequence[Rate]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_FIELDS)
        writer.writerows((r.primitive, r.operation, r.size, repr(r.per_second), f"{r.microseconds:.6f}", r.source)
                         for r in rates)


def write_host(path: Path, info: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("key", "value"))
        writer.writerows(sorted(info.items()))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--openssl", default="openssl", help="the OpenSSL 3 binary")
    parser.add_argument("--seconds", type=int, default=3, help="seconds per openssl measurement")
    parser.add_argument("--blocks", type=int, nargs="+", default=list(DEFAULT_BLOCKS), help="SHA-256 input sizes")
    parser.add_argument("--hashlib-seconds", type=float, default=0.5)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        rates = measure(args.openssl, args.seconds, args.blocks, args.hashlib_seconds)
    except (RuntimeError, ValueError) as error:
        LOG.error("benchmark failed: %s", error)
        return 1
    write_rates(args.out / "crypto.csv", rates)
    write_host(args.out / "host.csv", host_info(args.openssl))
    for r in rates:
        LOG.info("%-8s %-6s %8d %16.1f /s %12.3f us  %s", r.primitive, r.operation, r.size, r.per_second,
                 r.microseconds, r.source)
    LOG.info("wrote %s and %s", args.out / "crypto.csv", args.out / "host.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
