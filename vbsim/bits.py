"""Sets of validators or items as non-negative Python ints (bit i set = member i)."""
from __future__ import annotations

from collections.abc import Hashable, Iterable, Iterator, Sequence


def bits_of(mask: int) -> Iterator[int]:
    """Positions of the set bits of a non-negative mask, in increasing order."""
    if mask < 0:
        raise ValueError(f"a mask must be non-negative, got {mask}")
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


def mask_of(indices: Iterable[int]) -> int:
    mask = 0
    for index in indices:
        if index < 0:
            raise ValueError(f"indices must be non-negative, got {index}")
        mask |= 1 << index
    return mask


def full_mask(n: int) -> int:
    if n < 0:
        raise ValueError(f"a set size must be non-negative, got {n}")
    return (1 << n) - 1


def transpose(masks: Sequence[int], width: int) -> tuple[int, ...]:
    """Row k of the result holds bit j iff bit k of masks[j] is set, for k < width; for
    example, the holder masks of the items become the item masks of the validators."""
    if width < 0:
        raise ValueError(f"a width must be non-negative, got {width}")
    span = (len(masks) + 7) // 8
    rows = [bytearray(span) for _ in range(width)]
    for j, mask in enumerate(masks):
        if mask < 0 or mask.bit_length() > width:
            raise ValueError(f"mask {j} = {mask} does not fit in {width} positions")
        index, bit = j >> 3, 1 << (j & 7)
        for k in bits_of(mask):
            rows[k][index] |= bit
    return tuple(int.from_bytes(bytes(row), "little") for row in rows)


def masks_by_label(labels: Sequence[Hashable]) -> dict[Hashable, int]:
    """For each label, the mask of the positions that carry it, built in linear time."""
    width = (len(labels) + 7) // 8
    rows: dict[Hashable, bytearray] = {}
    for position, label in enumerate(labels):
        row = rows.get(label)
        if row is None:
            row = rows[label] = bytearray(width)
        row[position >> 3] |= 1 << (position & 7)
    return {label: int.from_bytes(bytes(row), "little") for label, row in rows.items()}
