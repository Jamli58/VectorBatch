"""Encoders and decoders whose outputs have exactly the sizes given by encoding.py (E1).

Bit strings are little-endian: field k of width w occupies bits [k w, (k+1) w) of the integer
whose little-endian bytes are sent. Five ternary entries t0..t4 share one byte as
t0 + 3 t1 + 9 t2 + 27 t3 + 81 t4. Decoders accept only the canonical form (exact length, zero
padding, known flags and symbols, positions in range and increasing) and raise ValueError
otherwise. The simulator itself uses the size functions; these codecs show the sizes are met.
"""
from __future__ import annotations

from collections.abc import Sequence

from vbsim.encoding import COUNT_BYTES, ENCODINGS, TRITS_PER_BYTE, index_bits
from vbsim.tally import Verdict

TRIT = {Verdict.CORRECT: 0, Verdict.CORRUPTED: 1, Verdict.INCONCLUSIVE: 2}
VERDICT_OF = {t: v for v, t in TRIT.items()}
BOT = 2
FLAG_DENSE, FLAG_EXCEPTIONS = 0, 1


def _check_width(width: int) -> None:
    if width < 1:
        raise ValueError(f"a field needs at least one bit, got width {width}")


def pack_fields(values: Sequence[int], width: int) -> bytes:
    _check_width(width)
    if any(not 0 <= v < 1 << width for v in values):
        raise ValueError(f"every value must fit in {width} bits")
    if not values:
        return b""
    text = "".join(format(v, f"0{width}b") for v in reversed(values))
    return int(text, 2).to_bytes(-(-len(values) * width // 8), "little")


def unpack_fields(data: bytes, count: int, width: int) -> tuple[int, ...]:
    _check_width(width)
    total = count * width
    if count < 0 or len(data) != -(-total // 8):
        raise ValueError(f"{count} fields of {width} bits need {-(-total // 8)} bytes, got {len(data)}")
    value = int.from_bytes(data, "little")
    if value >> total:
        raise ValueError("the padding bits must be zero")
    text = format(value, f"0{total}b")[::-1] if total else ""
    return tuple(int(text[k * width:(k + 1) * width][::-1], 2) for k in range(count))


def pack_bits(bits: Sequence[int]) -> bytes:
    return pack_fields(bits, 1)


def unpack_bits(data: bytes, count: int) -> tuple[int, ...]:
    return unpack_fields(data, count, 1)


def pack_trits(values: Sequence[int]) -> bytes:
    out = bytearray()
    for start in range(0, len(values), TRITS_PER_BYTE):
        byte = 0
        for t in reversed(values[start:start + TRITS_PER_BYTE]):
            if t not in (0, 1, 2):
                raise ValueError(f"a ternary entry must be 0, 1 or 2, got {t}")
            byte = 3 * byte + t
        out.append(byte)
    return bytes(out)


def unpack_trits(data: bytes, count: int) -> tuple[int, ...]:
    if count < 0 or len(data) != -(-count // TRITS_PER_BYTE):
        raise ValueError(f"{count} ternary entries need {-(-count // TRITS_PER_BYTE)} bytes, got {len(data)}")
    values: list[int] = []
    for byte in data:
        if byte >= 3 ** TRITS_PER_BYTE:
            raise ValueError(f"byte {byte} does not hold {TRITS_PER_BYTE} ternary entries")
        for _ in range(TRITS_PER_BYTE):
            values.append(byte % 3)
            byte //= 3
    if any(values[count:]):
        raise ValueError("the padding entries must be zero")
    return tuple(values[:count])


def _check_encoding(encoding: str) -> None:
    if encoding not in ENCODINGS:
        raise ValueError(f"unknown encoding {encoding!r}; choose one of {ENCODINGS}")


def _check_increasing(positions: Sequence[int], limit: int, what: str) -> None:
    if any(not 0 <= p < limit for p in positions) or any(a >= b for a, b in zip(positions, positions[1:])):
        raise ValueError(f"{what} must be distinct positions in 0..{limit - 1}, in increasing order")


def _with_exceptions(values: Sequence[int], width: int) -> bytes:
    return len(values).to_bytes(COUNT_BYTES, "little") + pack_fields(values, width)


def _read_exceptions(body: bytes, width: int, limit: int) -> tuple[int, ...]:
    if len(body) < COUNT_BYTES:
        raise ValueError("an exception list needs its count field")
    count = int.from_bytes(body[:COUNT_BYTES], "little")
    if count > limit:
        raise ValueError(f"the exception list claims {count} entries, at most {limit} are possible")
    return unpack_fields(body[COUNT_BYTES:], count, width)


def _shorter(dense: bytes, exceptions: bytes) -> bytes:
    if len(dense) <= len(exceptions):
        return bytes([FLAG_DENSE]) + dense
    return bytes([FLAG_EXCEPTIONS]) + exceptions


def _split_flag(data: bytes) -> tuple[int, bytes]:
    if not data or data[0] not in (FLAG_DENSE, FLAG_EXCEPTIONS):
        raise ValueError(f"unknown or missing encoding flag in {data[:1]!r}")
    return data[0], data[1:]


def encode_data_vote(encoding: str, m: int, held: Sequence[int], votes: Sequence[int]) -> bytes:
    """v_i restricted to S_i = held (items in increasing order), entries 1 (passes) or 0."""
    _check_encoding(encoding)
    if m < 1 or len(votes) != len(held) or any(v not in (0, 1) for v in votes):
        raise ValueError("need M >= 1 and one 0/1 vote per held item")
    _check_increasing(held, m, "S_i")
    if encoding == "ternary":
        entries = [BOT] * m
        for j, v in zip(held, votes):
            entries[j] = v
        return pack_fields(entries, 2)
    positional = pack_bits(votes)
    if encoding == "positional":
        return positional
    zeros = [k for k, v in enumerate(votes) if v == 0]
    return _shorter(positional, _with_exceptions(zeros, index_bits(len(held)) if held else 1))


def decode_data_vote(encoding: str, m: int, held: Sequence[int], data: bytes) -> tuple[int, ...]:
    _check_encoding(encoding)
    if m < 1:
        raise ValueError(f"the dataset needs at least one item, got M = {m}")
    _check_increasing(held, m, "S_i")
    if encoding == "ternary":
        entries, mine = unpack_fields(data, m, 2), set(held)
        if any((j in mine) != (e in (0, 1)) or e > BOT for j, e in enumerate(entries)):
            raise ValueError("a ternary Data Vote must carry 0/1 exactly on S_i and bot elsewhere")
        return tuple(entries[j] for j in held)
    if encoding == "positional":
        return unpack_bits(data, len(held))
    flag, body = _split_flag(data)
    if flag == FLAG_DENSE:
        return unpack_bits(body, len(held))
    zeros = _read_exceptions(body, index_bits(len(held)) if held else 1, len(held))
    _check_increasing(zeros, len(held), "the positions of 0 entries")
    votes = [1] * len(held)
    for k in zeros:
        votes[k] = 0
    return tuple(votes)


def encode_commit_vote(encoding: str, gamma: Sequence[Verdict]) -> bytes:
    _check_encoding(encoding)
    if not gamma or any(v not in TRIT for v in gamma):
        raise ValueError("a verdict list needs at least one item and only Verdict entries")
    trits = [TRIT[v] for v in gamma]
    if encoding in ("ternary", "positional"):
        return pack_fields(trits, 2)
    flagged = [(j << 1) | (t == TRIT[Verdict.INCONCLUSIVE]) for j, t in enumerate(trits) if t]
    return _shorter(pack_trits(trits), _with_exceptions(flagged, index_bits(len(gamma)) + 1))


def decode_commit_vote(encoding: str, m: int, data: bytes) -> tuple[Verdict, ...]:
    _check_encoding(encoding)
    if m < 1:
        raise ValueError(f"the dataset needs at least one item, got M = {m}")
    if encoding in ("ternary", "positional"):
        trits = unpack_fields(data, m, 2)
        if any(t > 2 for t in trits):
            raise ValueError("a Commit Vote entry must be 0, 1 or 2")
        return tuple(VERDICT_OF[t] for t in trits)
    flag, body = _split_flag(data)
    if flag == FLAG_DENSE:
        return tuple(VERDICT_OF[t] for t in unpack_trits(body, m))
    flagged = _read_exceptions(body, index_bits(m) + 1, m)
    _check_increasing([v >> 1 for v in flagged], m, "the items of the exception list")
    gamma = [Verdict.CORRECT] * m
    for v in flagged:
        gamma[v >> 1] = Verdict.INCONCLUSIVE if v & 1 else Verdict.CORRUPTED
    return tuple(gamma)
