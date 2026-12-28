"""Sizes in bytes of the protocol messages and the traffic of one task (experiment E1).

Header (DESIGN.md, Section 5): type (1 B), TaskID = (did 32 B, epoch 4 B, task 4 B), payload
length (4 B), the sender, and the signature. The sender is the public key, as in the message
format of Section IV-B (RSA-2048: the 270-byte DER RSAPublicKey; Ed25519: 32 B), or a 2-byte
index into the validator list of the signed allocation.

Data Vote v_i, by encoding:
  ternary     v_i in {0, 1, bot}^M at 2 bits per entry;
  positional  one bit per item of S_i, in increasing item order: bot needs no bits, because the
              signed allocation fixes S_i;
  adaptive    a 1-byte flag, then the positional form or the list of the positions in S_i that
              carry a 0 (a 4-byte count, then index_bits(|S_i|) bits per position).
Commit Vote gamma_i in {correct, corrupted, inconclusive}^M:
  ternary, positional  2 bits per entry;
  adaptive    a 1-byte flag, then 5 entries per byte (3^5 = 243 <= 256), or the list of the
              items whose entry is not `correct` (a 4-byte count, then index_bits(M) bits for
              the item and 1 bit for corrupted / inconclusive).
The codecs that produce exactly these sizes are in codec.py.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from vbsim.allocation import Allocation, server_items
from vbsim.bits import transpose
from vbsim.replicas import ReplicaStates
from vbsim.tally import Verdict

ENCODINGS = ("ternary", "positional", "adaptive")
HEADER_FIELDS = (("type", 1), ("did", 32), ("epoch", 4), ("task", 4), ("length", 4))
COUNT_BYTES = 4
FLAG_BYTES = 1
INDEX_BYTES = 2
TRITS_PER_BYTE = 5


@dataclass(frozen=True)
class Suite:
    name: str
    sender_bytes: int
    signature_bytes: int

    @property
    def max_validators(self) -> int:
        return 1 << (8 * INDEX_BYTES) if self.sender_bytes == INDEX_BYTES else 1 << 62


RSA2048_PK = Suite("rsa2048-pk", 270, 256)
RSA2048_INDEX = Suite("rsa2048-index", INDEX_BYTES, 256)
ED25519_PK = Suite("ed25519-pk", 32, 64)
ED25519_INDEX = Suite("ed25519-index", INDEX_BYTES, 64)
SUITES = {s.name: s for s in (RSA2048_PK, RSA2048_INDEX, ED25519_PK, ED25519_INDEX)}


def header_bytes(suite: Suite) -> int:
    return sum(size for _, size in HEADER_FIELDS) + suite.sender_bytes + suite.signature_bytes


def index_bits(size: int) -> int:
    """Bits that index the positions 0 .. size - 1."""
    if size < 1:
        raise ValueError(f"cannot index an empty sequence (size {size})")
    return max(1, (size - 1).bit_length())


def _bytes(bits: int) -> int:
    return -(-bits // 8)


def index_bytes(size: int) -> int:
    """Bytes of a field that indexes the positions 0 .. size - 1."""
    return _bytes(index_bits(size))


def _check_encoding(encoding: str) -> None:
    if encoding not in ENCODINGS:
        raise ValueError(f"unknown encoding {encoding!r}; choose one of {ENCODINGS}")


def _check_counts(m: int, part: int, name: str, whole: int, whole_name: str) -> None:
    if m < 1:
        raise ValueError(f"the dataset needs at least one item, got M = {m}")
    if not 0 <= part <= whole:
        raise ValueError(f"{name} must lie in 0..{whole_name} = {whole}, got {part}")


def exception_vote_bytes(held: int, zeros: int) -> int:
    return COUNT_BYTES + (_bytes(zeros * index_bits(held)) if zeros else 0)


def data_vote_bytes(encoding: str, m: int, held: int, zeros: int) -> int:
    """Payload of a Data Vote on `held` = |S_i| items, `zeros` of which fail verification."""
    _check_encoding(encoding)
    _check_counts(m, held, "|S_i|", m, "M")
    _check_counts(m, zeros, "the number of 0 entries", held, "|S_i|")
    if encoding == "ternary":
        return _bytes(2 * m)
    if encoding == "positional":
        return _bytes(held)
    return FLAG_BYTES + min(_bytes(held), exception_vote_bytes(held, zeros))


def exception_verdict_bytes(m: int, k: int) -> int:
    return COUNT_BYTES + _bytes(k * (index_bits(m) + 1))


def commit_vote_bytes(encoding: str, m: int, k: int) -> int:
    """Payload of a Commit Vote whose verdict list has k entries other than `correct`."""
    _check_encoding(encoding)
    _check_counts(m, k, "the number of entries other than correct", m, "M")
    if encoding in ("ternary", "positional"):
        return _bytes(2 * m)
    return FLAG_BYTES + min(-(-m // TRITS_PER_BYTE), exception_verdict_bytes(m, k))


@dataclass(frozen=True)
class VoterLoad:
    """What one validator votes on: |S_i|, the 0 entries of v_i, the entries of gamma_i other
    than `correct`."""
    held: int
    zeros: int
    exceptions: int

    def __post_init__(self) -> None:
        if not 0 <= self.zeros <= self.held or self.exceptions < 0:
            raise ValueError(f"invalid load: held {self.held}, zeros {self.zeros}, exceptions {self.exceptions}")


@dataclass(frozen=True)
class Traffic:
    """Signed messages and bytes sent, by message type; `content` counts the vote vectors only."""
    messages: int = 0
    init: int = 0
    data: int = 0
    commit: int = 0
    content: int = 0

    @property
    def total(self) -> int:
        return self.init + self.data + self.commit

    def __add__(self, other: Traffic) -> Traffic:
        return Traffic(self.messages + other.messages, self.init + other.init, self.data + other.data,
                       self.commit + other.commit, self.content + other.content)


def validator_traffic(n: int, m: int, load: VoterLoad, suite: Suite, encoding: str,
                      with_init: bool = True) -> Traffic:
    """One validator sends INIT (empty payload), its Data Vote and its Commit Vote to the n - 1
    others; honest validators do not relay."""
    if not 2 <= n <= suite.max_validators:
        raise ValueError(f"need 2 <= n <= {suite.max_validators} validators for suite {suite.name}, got {n}")
    header = header_bytes(suite)
    copies = n - 1
    dv = data_vote_bytes(encoding, m, load.held, load.zeros)
    cv = commit_vote_bytes(encoding, m, load.exceptions)
    return Traffic(messages=copies * (3 if with_init else 2), init=copies * header if with_init else 0,
                   data=copies * (header + dv), commit=copies * (header + cv), content=copies * (dv + cv))


def task_traffic(n: int, m: int, loads: Sequence[VoterLoad], suite: Suite, encoding: str,
                 with_init: bool = True) -> Traffic:
    if len(loads) != n:
        raise ValueError(f"need one load per validator: {len(loads)} loads for n = {n}")
    total = Traffic()
    for load in loads:
        total = total + validator_traffic(n, m, load, suite, encoding, with_init)
    return total


def vote_loads(alloc: Allocation, states: ReplicaStates, gamma: Sequence[Verdict]) -> tuple[VoterLoad, ...]:
    """Loads of all n validators, each voting as an honest one would on its own replicas and
    sending the verdict list gamma (Byzantine validators are costed as if they followed the
    protocol)."""
    if len(gamma) != alloc.m or len(states.bad) != alloc.m:
        raise ValueError(f"need one replica state and one verdict per item ({alloc.m} items), got "
                         f"{len(states.bad)} and {len(gamma)}")
    exceptions = sum(v is not Verdict.CORRECT for v in gamma)
    bad_items = transpose(states.bad, alloc.n)
    return tuple(VoterLoad(held.bit_count(), (held & bad).bit_count(), exceptions)
                 for held, bad in zip(server_items(alloc), bad_items))
