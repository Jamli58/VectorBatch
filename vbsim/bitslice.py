"""Per-item counters held bit-sliced: slice k is the mask of the items whose count has bit k set.

Adding a vote mask is a ripple-carry addition over the slices, and comparing every item's count
with its own threshold is a ripple-borrow subtraction, so a tally over M items costs O(log n)
big-integer operations per vote instead of M Python steps; the event-level simulator relies on
this at M = 10^5. tests/test_bitslice.py checks the masks against tally.tally item by item, so
the per-item rule itself exists once, in tally.py.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from vbsim.bits import bits_of


@dataclass(frozen=True)
class Counts:
    slices: tuple[int, ...]

    def add(self, mask: int) -> Counts:
        """The counts after one more vote for every item in mask."""
        if mask < 0:
            raise ValueError(f"a mask must be non-negative, got {mask}")
        out = []
        carry = mask
        for piece in self.slices:
            out.append(piece ^ carry)
            carry &= piece
        if carry:
            out.append(carry)
        return Counts(tuple(out))


def counts_of(masks: Iterable[int]) -> Counts:
    counts = Counts(())
    for mask in masks:
        counts = counts.add(mask)
    return counts


def count_at(counts: Counts, item: int) -> int:
    return sum((piece >> item & 1) << k for k, piece in enumerate(counts.slices))


def threshold_slices(values: Sequence[int]) -> tuple[int, ...]:
    """Bit-sliced form of one non-negative threshold per item."""
    if any(v < 0 for v in values):
        raise ValueError("thresholds must be non-negative")
    width = max(values, default=0).bit_length()
    rows = [bytearray((len(values) + 7) // 8) for _ in range(width)]
    for item, value in enumerate(values):
        for k in bits_of(value):
            rows[k][item >> 3] |= 1 << (item & 7)
    return tuple(int.from_bytes(bytes(row), "little") for row in rows)


def at_least(counts: Counts, thresholds: Sequence[int], universe: int) -> int:
    """Mask of the items of `universe` whose count is at least their threshold: the subtraction
    count - threshold, carried out on all items at once, ends without a borrow."""
    borrow = 0
    for k in range(max(len(counts.slices), len(thresholds))):
        c = counts.slices[k] if k < len(counts.slices) else 0
        t = thresholds[k] if k < len(thresholds) else 0
        borrow = ((~c & t) | (~(c ^ t) & borrow)) & universe
    return universe & ~borrow


def at_least_value(counts: Counts, value: int, universe: int) -> int:
    """Mask of the items of `universe` whose count is at least `value`."""
    if value < 0:
        raise ValueError(f"a threshold must be non-negative, got {value}")
    return at_least(counts, tuple(universe if value >> k & 1 else 0 for k in range(value.bit_length())), universe)
